"""Run the preregistered 006 layer on the verified 005 I proxy, locally and one case at a time.

The original 005 outputs keep their clocks. roof[...,4] is structural q and
roof[...,5] is the outside surface displacement p+q+e. New arrays are
window summaries of committed microstep ends (SI units, zero if absent).

layer[480, blue/silver, 16, 12] contains end/min/max e, end spring energy,
right-end axial work (net, positive, negative), steps at the travel limit,
first/last/peak normal-load times and total absolute change in e.
guard[480, 13] contains downward-facing step count, bottom minimum and time,
bottom violations (count, duration), simultaneous total layer energy peak and
time, max sweeps, max final q change, max layer law error, max absolute loaded
height, total normal force peak time and count of infeasible point-steps for blue.
"""
import argparse
import ctypes as ct
import fcntl
import io
import json
import os
from pathlib import Path
import platform
import resource
import signal
import subprocess
import tempfile
import time

from solve005 import (ABI, BASE_HASH, COMMAND, HERE, KERNELS, assemble, inputs,
                      kernel as parent_kernel, once, require, run, secure_file, sha)
import numpy as np  # solve005 sets single-thread limits before importing NumPy

K = 500495.5313304466
L = .032
PLAN = ["C4800", "C9600", "C4800r"]
KERNEL = "020ffe5dbcb28aa9e4f6e1e72c9cc63b25e22be08b01dfc73225e0d876710c6c"
CONTROLS = "b3f9f4ea1d4cc50756be538ba7edc45ba37479fb2203c6d363e704dcb111ab5c"
PROTOCOL = "096b2c373994e1ab2f9c16d84ede1aed22924d38182970b0dc038a05303ffb83"


def kernel(base):
    """Change only the series contact law, its applied point and its observations."""
    require(sha(base.encode()) == BASE_HASH, "proxy source")
    src = parent_kernel(base, "I")
    require(sha(src.encode()) == KERNELS["I"], "005 I source")
    insert = f"constexpr double layerK={K},layerLimit={L};\n" + (HERE/"layer006.inc").read_text()
    src = once(src, "struct RoofContact {", insert + """
struct RoofContact {
 double skin[16]={},last_update=0.;
 int sweeps=0,infeasible=0;""")
    src = once(src, "gap[sites],contact[sites];", """gap[sites];
  bool active[sites]={};
  sweeps=infeasible=0;
  last_update=0.;""")
    # Remove the old, unused lagged penalty coefficient from I.
    start = src.index("   // Lag the contact velocity")
    end = src.index("   engaged|=", start)
    src = src[:start] + src[end:]
    src = once(src, "row[5]=permanent[i]+q[i];", "row[5]=permanent[i]+q[i]+skin[i];")
    src = once(src, "q[i]=elastic[i]=0.;", "skin[i]=q[i]=elastic[i]=0.;")
    start = src.index("    double u=0.,new_p=old_p[i];")
    end = src.index("    largest=max", start)
    src = src[:start] + """    const auto site=series006(gap[i],projection,rhs,diag[i],col[i],y0[i],hard,old_p[i],cap);
    const double u=site.q,new_p=site.p;
    active[i]=site.active;
    infeasible+=site.infeasible;
""" + src[end:]
    src = once(src, "   double largest=0.;", "   double largest=0.;\n   infeasible=0;")
    src = once(src, "   if(largest<1e-11)break;", """   sweeps=sweep+1;
   last_update=largest;
   if(largest<1e-11)break;""")
    start = src.index("   const double total=permanent[i]+q[i];")
    end = src.index("   const V material_velocity", start)
    src = src[:start] + """   double rhs=(damp[i]/dt)*old_q[i];
   for(int k=0;k<4;k++)rhs+=edge[i][k]*q[peer[i][k]];
   const double normal=active[i]?max(0.,(diag[i]*q[i]-rhs)/projection):0.;
   skin[i]=clamp(projection*normal/layerK,0.,layerLimit);
   const double total=permanent[i]+q[i]+skin[i];
   const V arm=pose(patch[i]-Z*total);
   const double penetration=-(position+arm).z;
""" + src[end:]
    src = once(src, "omega.cross(arm+Z*clamp(penetration,0.,.032))", "omega.cross(arm)")
    src = once(src, "apply_net(arm+Z*clamp(penetration,0.,.032),force);", "apply_net(arm,force);")
    src = once(src, "c.roof[a]+c.roof_contact.elastic[a]",
               "c.roof[a]+c.roof_contact.elastic[a]+c.roof_contact.skin[a]")
    src = once(src, "Car cars[2];", "Car cars[2]; Observer006 observer;")
    return once(src, "   if(n==0 && watch005){", """   if(layer006 && guard006)
    observer.record(c,nodes,frame,n,!micro && step%(10*sub)==0,(step+(micro+1.)/refine)*outer,dt);
   if(n==0 && watch005){""")


def control(folder, hz):
    tag = "S"+str(hz)
    archive = json.loads(secure_file(HERE.parent/"research/005", "runs.json", CONTROLS))
    ref = next(row for row in archive["attempts"] if row["case"] == tag)
    receipt = json.loads((folder/tag/"receipt.json").read_bytes())
    keys = ("case", "hz", "method", "abi", "cmd", "proxy_base", "kernel", "motion")
    require(all(receipt[k] == ref[k] for k in keys), "control receipt")
    raw = secure_file(folder/tag, "motion.npz", ref["motion"])
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        require(z["loads"][:, 1].max() > 0 and z["watch"][:, 3].sum() > 0,
                "non-discriminating control")
    return ref["motion"]


def solve(binary, data, hz):
    lib = ct.CDLL(str(binary))
    layer = np.zeros((480, 2, 16, 12))
    guard = np.zeros((480, 13))
    lib.observe006.argtypes = [ct.c_void_p, ct.c_void_p]
    lib.observe006.restype = None
    lib.observe006(layer.ctypes.data, guard.ctypes.data)
    pack, seconds = run(lib, data, hz)
    require(np.isfinite(layer).all() and np.isfinite(guard).all(), "nonfinite layer sensor")
    pack.update(layer=layer, guard=guard)
    return pack, seconds


def execute(folder, tag, retry, binary, data, hz, control_sha):
    # Keep the advisory lock through completion. Failed attempts retain their
    # original preallocation and staging directory. Only completed runs move.
    with (folder/"attempts.jsonl").open("a+") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_EX)
        ledger.seek(0)
        previous = [json.loads(line) for line in ledger]
        done = [case for case in PLAN if (folder/case/"receipt.json").is_file()]
        require(len(done) < len(PLAN) and done == PLAN[:len(done)] and tag == PLAN[len(done)],
                "unexpected order or already completed")
        require(len(previous) < 5 and len(previous)-len(done) <= 2, "budget")
        require(retry == any(row["case"] == tag for row in previous), "check previous attempt before retry")
        stage = folder/f"attempt-{len(previous)+1}"
        stage.mkdir()
        record = dict(case=tag, hz=hz, method="C", support="16 landmarks", cmd=COMMAND, abi=ABI,
                      proxy_base=BASE_HASH, parent_kernel=KERNELS["I"], kernel=KERNEL,
                      control_motion=control_sha, attempt=len(previous)+1, stiffness_N_m=K, limit_m=L,
                      python=platform.python_version(), numpy=np.__version__,
                      compiler=subprocess.check_output(["c++", "--version"], text=True).splitlines()[0],
                      time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
        ledger.write(json.dumps(record)+"\n")
        ledger.flush()
        os.fsync(ledger.fileno())
        started = time.monotonic()
        signal.alarm(90)
        try:
            pack, seconds = solve(binary, data, hz)
        finally:
            signal.alarm(0)
        elapsed = time.monotonic()-started
        np.savez_compressed(stage/"motion.npz", **pack)
        record.update(motion=sha((stage/"motion.npz").read_bytes()), cpu_s=seconds, wall_s=elapsed,
                      max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        (stage/"receipt.json").write_text(json.dumps(record, indent=2)+"\n")
        stage.rename(folder/tag)
        print(tag, seconds, record["motion"], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot", "definitions", "inputs", "controls", "work"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--case", choices=PLAN, required=True)
    p.add_argument("--build-only", action="store_true")
    p.add_argument("--retry", action="store_true", help="after verifying failure of a reserved run")
    args = p.parse_args()
    hz = int(args.case[1:].rstrip("r"))
    secure_file(HERE.parent/"research/006", "protocol.md", PROTOCOL)
    control_sha = control(args.controls, hz)
    data = inputs(args.inputs)
    code = kernel(assemble(args.snapshot, args.definitions, data[-1])).encode()
    require(sha(code) == KERNEL, "unexpected C source")
    folder = args.work.resolve()
    folder.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        binary = Path(tmp)/"engine.so"
        build = ["c++", "-std=c++17", "-O3", "-fPIC", "-shared", "-x", "c++", "-", "-o", str(binary)]
        subprocess.run(build, input=code, check=True, timeout=30)
        print("verified I and C", KERNELS["I"], KERNEL, flush=True)
        if not args.build_only:
            execute(folder, args.case, args.retry, binary, data, hz, control_sha)


if __name__ == "__main__":
    main()
