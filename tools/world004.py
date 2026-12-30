"""004-C. Lossless sampled-state replay with integer addressing, no inference or interpolation."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy
import tempfile

from kinematics import COUPLED, FUSION, SHA, TABLE, recorded_view, require
from physon_audit import MOTION, read

HERE = TABLE.parents[1]/"004/c"
TRAJECTORY = FUSION+"solver/shear10001/motion.npz"
VERSION = "cineverse.sampled-world/0.1"
LOADS = ("side_N","curb_N","roof_N")
SCOPE = {"side_N": ["A","B"], "curb_N": ["A","curb"], "roof_N": ["A","road"]}
WHEELS = {183:"A/front-right-tire", 190:"A/front-left-tire"}
CAMERA = "1c9822e571eb9da1830a0e19ef3d8ec0506ee9f57116281528840dceea4194e5"


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",",":"), allow_nan=False).encode("ascii")


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def header(profile):
    require(profile in ("public","full"), "profile")
    return dict(schema=VERSION, profile=profile, base="Union30/shear10001", clock_hz=120,
                solver_hz=4800, stop_exclusive=480, load_pairs={k:list(v) for k,v in SCOPE.items()},
                objects={"A":"blue", "B":"silver", "road":"ground", "curb":"short_obstacle"},
                source_sha256=MOTION if profile=="public" else SHA[TRAJECTORY],
                wheel_condition_source=SHA[FUSION+"memory.json"], camera_sha256=CAMERA,
                unavailable=["instantaneous_velocity_at_start","solver_substeps","per_wheel_curb_load",
                             "pixel_visibility","full_resume_state"])


def public_rows():
    for r in csv.DictReader(read(TABLE,MOTION).splitlines()):
        p = int(r["P"])
        yield dict(p=p, load_N={k:float(r[k]) for k in LOADS}, roof_ticks=int(float(r["roof_ticks"])),
                   wheel_condition=WHEELS.get(p), A=dict(door_mm=float(r["door_mm"]),
                   max_roof_set_mm=float(r["roof_set_mm"]), scan_gap_mm=float(r["scan_gap_mm"]),
                   node_gap_mm=float(r["node_gap_mm"])), B=None)


def source_rows(source):
    """Use exact authorized originals. The public table has a different rounding contract."""
    import numpy as np
    paths = [TRAJECTORY, FUSION+"memory.json", FUSION+"union30/render.json",
             COUPLED+"inputs/camera.npz", COUPLED+"code/camera.py"]
    for name in paths:
        require(hashlib.sha256((source/name).read_bytes()).hexdigest() == SHA[name], name)
    mem = json.loads((source/paths[1]).read_bytes())
    archived = json.loads((source/paths[2]).read_bytes())
    require(archived["camera"] == CAMERA and archived["trajectory"] == mem["trajectory"] == SHA[TRAJECTORY],
            "wrong version")
    wheel = [(e["sample_frame"], e["component"]) for e in mem["events"] if e["kind"]=="wheel"]
    require(sorted(wheel)==sorted(WHEELS.items()), "wheel evidence")
    with np.load(source/paths[3],allow_pickle=False) as path:
        track = path["path"]
    project = runpy.run_path(str(source/paths[4]))["project"]
    with np.load(source/TRAJECTORY,allow_pickle=False) as z:
        state = z["teacher"].astype(float)
        loads = z["loads"][:,[3,0,1]]
        cap, total = z["cap"][:,0], z["surface"][:,0]
        ticks, supported = z["duty"][:,0], z["roof"][:,0,:,1] > 0
    rows = list(public_rows())
    for p,r in enumerate(rows):
        eye, _, k = project(p,track)
        view = recorded_view(p,track,eye)
        r["camera"] = {"V":view.tolist(), "K":k.tolist()}
        for label,start in (("A",0),("B",10)):
            pose = state[p,start:start+6].copy()
            pose[2] += .56
            r[label] = dict(r[label] or {}, pose_m_rad=pose.tolist())
        r["A"].update(door_m=float(state[p,20]), cap_m=cap[p].tolist(),
                      elastic_m=(total[p]-cap[p]).tolist(), supported=supported[p].tolist())
        require(r["roof_ticks"] == ticks[p], "duty")
        for key,raw in zip(LOADS,loads[p]):
            require(abs(r["load_N"][key]-raw)<1e-8, "loads differ")
            r["load_N"][key] = float(raw)
    return rows


def build(source=None):
    return dict(header=header("full" if source else "public"),
                rows=source_rows(source) if source else list(public_rows()))


def partition(rows, hz):
    """Return consecutive, half-open spans at a clock exactly divisible into 120 Hz."""
    require(type(hz) is int and hz in (10,24,120), "unsupported clock")
    n = 120//hz
    require(len(rows)==480, "wrong coverage")
    for p in range(0,len(rows),n):
        span = rows[p:p+n]
        require([r["p"] for r in span]==list(range(p,p+n)), "missing or reordered samples")
        yield span


def window(rows,hz,index):
    require(type(index) is int and 0<=index<4*hz,"outside [0,4)")
    return next(group for j,group in enumerate(partition(rows,hz)) if j==index)


def summarize(rows):
    result = {}
    for key in LOADS:
        active = [r for r in rows if r["load_N"][key]>0]
        peak = max(active,key=lambda r:r["load_N"][key],default=None)
        result[key] = dict(positive=len(active), first=active[0]["p"] if active else None,
                           peak=peak["p"] if peak else None, peak_N=peak["load_N"][key] if peak else None)
    return result


def intervals(rows,key):
    spans = []
    for r in rows:
        if r["load_N"][key]>0:
            p=r["p"]
            if not spans or p!=spans[-1][1]:
                spans.append([p,p])
            spans[-1][1]=p+1
    return spans


def validate(world, expected=None):
    """Check this fixed regression against its receipt, even for an in-memory caller."""
    meta,rows=world["header"],world["rows"]
    require(meta==header(meta["profile"]), "clock, source or identity")
    require(len(rows)==480, "coverage")
    full=meta["profile"]=="full"
    last=None
    for p,r in enumerate(rows):
        a=r["A"]
        require(type(r["p"]) is int and r["p"]==p, "time index")
        require(r["wheel_condition"]==WHEELS.get(p), "wrong wheel witness")
        require(set(r["load_N"])==set(LOADS) and all(math.isfinite(v) and v>=0 for v in r["load_N"].values()),
                "load channel")
        require(0<=r["roof_ticks"]<=40, "solver count")
        if last:
            prev=last["A"]
            for field,key in (("door_mm","side_N"),("max_roof_set_mm","roof_N")):
                require(a[field]>=prev[field], "permanent damage reset")
                require(a[field]==prev[field] or last["load_N"][key]>0, "unsupported increase")
        if full:
            require(len(a["pose_m_rad"])==len(r["B"]["pose_m_rad"])==6, "pose")
            require(len(a["cap_m"])==len(a["elastic_m"])==len(a["supported"])==16, "roof shape")
            require(min(a["elastic_m"])>=0 and min(a["cap_m"])>=0, "negative deformation")
            if last:
                for cur,old,support in zip(a["cap_m"],prev["cap_m"],prev["supported"]):
                    require(cur>=old and (cur==old or (support and last["load_N"]["roof_N"]>0)), "roof history")
            require(abs(a["door_m"]*1000-a["door_mm"])<1e-8 and
                    abs(max(a["cap_m"])*1000-a["max_roof_set_mm"])<1e-8,"damage units")
        last=r
    approved=json.loads((HERE/"receipt.json").read_bytes())[meta["profile"]]["sha256"]
    require((expected is None or expected==approved) and digest(world)==approved,
            "not the approved record")


def restore(path, expected):
    raw=path.read_bytes()
    require(hashlib.sha256(raw).hexdigest()==expected,"archive bytes changed")
    doc=json.loads(raw)
    validate(doc,expected)
    return doc


def verify_detail(rows,source):
    """Independently compare the reopened arrays, camera receipt and the 003 damage digest."""
    import numpy as np
    camera = hashlib.sha256()
    for r in rows:
        for k in ("V","K"):
            camera.update(np.asarray(r["camera"][k],dtype="<f8").tobytes())
    require(camera.hexdigest()==CAMERA, "camera")
    door=np.array([r["A"]["door_m"] for r in rows])
    cap=np.array([r["A"]["cap_m"] for r in rows])
    elastic=np.array([r["A"]["elastic_m"] for r in rows])
    identity=json.loads((source/FUSION/"memory.json").read_bytes())["identity"]["contact_windows_physics"]
    for key,name in zip(LOADS,("pair","curb","roof")):
        require(intervals(rows,key)==identity[name], name)
    ledger = np.column_stack((door,cap,elastic)).astype("<f8")
    sha=hashlib.sha256(ledger.tobytes()).hexdigest()
    old=json.loads((HERE.parents[1]/"003/geometry.json").read_text())["source_only"]
    require(sha==old["preserved_sha256"], "003 memory")
    with np.load(source/TRAJECTORY,allow_pickle=False) as z:
        require(np.array_equal(door,z["teacher"][:,20]) and np.array_equal(cap,z["cap"][:,0])
                and np.array_equal(cap+elastic,z["surface"][:,0]), "damage readback")
        require(np.array_equal([[r["load_N"][k] for k in LOADS] for r in rows],z["loads"][:,[3,0,1]]),"loads")
        for label,offset in (("A",0),("B",10)):
            original=z["teacher"][:,offset:offset+6].astype(float)
            original[:,2]+=.56
            require(np.array_equal([r[label]["pose_m_rad"] for r in rows],original), "pose readback")
    return dict(camera_sha256=camera.hexdigest(),damage_sha256=sha,
                door_increments=int((np.diff(door)>0).sum()),node_increments=int((np.diff(cap,axis=0)>0).sum()),
                last_door_change_P=int(np.nonzero(np.diff(door))[0][-1]+1),
                last_roof_set_change_P=int(np.nonzero(np.diff(cap,axis=0))[0][-1]+1))


def trial(source, path):
    original=build(source)
    validate(original)
    with path.open("xb") as f:
        f.write(encode(original))
    expected=digest(original)
    opened=restore(path,expected)
    require(opened==original, "disk roundtrip")
    rows=opened["rows"]
    state=dict(sha256=expected, frames=len(rows), clocks={}, events=summarize(rows),
               contact_windows={k:intervals(rows,k) for k in LOADS})
    if source:
        state["detail"]=verify_detail(rows,source)
    for hz in (10,24,120):
        packets=list(partition(rows,hz))
        rows=[r for group in packets for r in group]
        require(digest(dict(header=opened["header"],rows=rows))==expected, "regrouping changed data")
        state["clocks"][str(hz)]=dict(groups=len(packets),per_group=len(packets[0]),
                                     first_sample_only=summarize([g[0] for g in packets]))
    state["curb_hits_per_10hz_phase"]=[summarize(rows[i::12])["curb_N"]["positive"] for i in range(12)]
    return state


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source",type=Path,help="archived research directory for the full profile")
    ap.add_argument("--export",type=Path,help="new local JSON archive, never overwritten")
    ap.add_argument("--read",type=Path,help="read an archive using the pinned receipt")
    ap.add_argument("--window",nargs=2,type=int,metavar=("HZ","INDEX"))
    ap.add_argument("--measure",action="store_true",help="emit a measurement without changing the pinned receipt")
    opts=ap.parse_args()
    if opts.read:
        if opts.source or opts.export or opts.measure or not opts.window:
            ap.error("--read takes only --window HZ INDEX")
        receipts=json.loads((HERE/"receipt.json").read_text())
        sha=hashlib.sha256(opts.read.read_bytes()).hexdigest()
        require(sha in [r["sha256"] for r in receipts.values()],"unrecognized archive")
        doc=restore(opts.read,sha)
        print(json.dumps(window(doc["rows"],*opts.window),allow_nan=False))
        return
    if opts.window:
        ap.error("--window needs --read")
    with tempfile.TemporaryDirectory() as tmp:
        result=trial(opts.source,opts.export or Path(tmp)/"trial.json")
    if opts.measure:
        print(json.dumps(result,indent=2,allow_nan=False))
    else:
        profile="full" if opts.source else "public"
        require(result==json.loads((HERE/"receipt.json").read_text())[profile],"receipt")
        print(profile, result["frames"],result["sha256"])


if __name__=="__main__":
    main()
