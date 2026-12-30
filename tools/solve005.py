"""Build and run a bounded, local 16-landmark proxy. Never fetch or change the originals."""
import argparse
import ast
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import platform
import runpy
import subprocess
import sys
import tempfile
import time
import resource
import signal

for name in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np
from kinematics import require
from roof004 import LOCK

HERE = Path(__file__).resolve().parent
OUT = HERE.parent/"research/005"
ABI = "6f912e473313ee7f369618abb9a4448be5bbb02a9a624e408e791e94fc99bcc5"
COMMAND = "faae15c6a0c58e0b2431e91e34d03e58a42176c824832efa2273f2af49d55f64"
COUPLED = "2026-12-29-coupled"
CONTACT = "2026-12-30-contact"
FUSION = "2026-12-30-fusion"
PLAN = ["S4800","H4800","I4800","S9600","H9600","I9600","S4800r","I4800r"]
BASE_HASH = "c2025a69bb44d73cca548079771547c42e14f7bb3befce41f041922feb589b23"
KERNELS = dict(S="dd28db571de3c8d23cc0bd5fd7b100e396f3a30534c266e95bdc3b11a5d8518a",
               H="6470ee00d62ed187d861b9ba307469079419303b548842ba63a0c49c0aa852ca",
               I="1aa1da08cf12b4a5863cecbcd286c2df7eebf065c9c61ec95ea07dee160164d0")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def secure_file(root, name, digest):
    content = (root/name).read_bytes()
    require(sha(content)==digest, "changed input "+name)
    return content


def inputs(path):
    arrays = []
    for name,checksum,keys in (("cmd-0.38726.npz",COMMAND,("init","cmd")),
                               ("static-abi.npz",ABI,("par","rim","hub","ns","ds","nodes"))):
        from io import BytesIO
        with np.load(BytesIO(secure_file(path,name,checksum)), allow_pickle=False) as z:
            arrays.extend(z[k].copy() for k in keys)
    require([a.shape for a in arrays]==[(20,),(4800,4),(33,),(480,3),(4,3),(14,3),(14,),(16,3)],
            "ABI shape")
    require(all(a.dtype==np.float64 and a.flags.c_contiguous and np.isfinite(a).all() for a in arrays),
            "ABI type")
    return arrays


def assemble(snapshot,definitions,nodes):
    """Apply verified historical transforms to one support per region, without invoking a solver."""
    require(__debug__, "historical builders require assertions")
    names = [COUPLED+"/code/layer128.cpp",*(CONTACT+"/"+p for p in
             ("unilateral.py","envelope.py","traction.py","solver/build_kernel.py","solver/run.py")),
             *(FUSION+"/"+p+".py" for p in ("engine","roof","patch","fracture"))]
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for name in names:
            folder=snapshot if name==FUSION+"/engine.py" else definitions
            data=secure_file(folder,name,LOCK["read_only"][name])
            (root/name).parent.mkdir(exist_ok=True,parents=True)
            (root/name).write_bytes(data)
        hull=root/"proxy.json"
        hull.write_text(json.dumps([[row] for row in nodes.tolist()]))
        # Capture Top before run.run would compile it. No near-neighbour file is synthesized.
        oldpath,argv=sys.path[:],sys.argv
        modules=("unilateral","run","build_kernel")
        require(all(k not in sys.modules for k in modules),"start a clean builder process")
        top=[]
        try:
            sys.path.insert(0,str(root/CONTACT))
            import unilateral
            runner=unilateral.run
            runner.run=lambda *args:top.append(runner.source())
            sys.argv=["traction.py",str(hull),"hullsoft","1","top"]
            runpy.run_path(str(root/CONTACT/"traction.py"))
        finally:
            sys.path[:],sys.argv=oldpath,argv
            for k in modules:
                sys.modules.pop(k,None)
        require(len(top)==1,"missing Top template")
        # Isolate the historical transform block from the original full-geometry entry point.
        # Do not pass a proxy to its original digest check or produce an original receipt.
        tree=ast.parse((root/FUSION/"engine.py").read_text())
        block=next(f for f in ast.walk(tree) if isinstance(f,ast.FunctionDef) and f.name=="execute")
        edits=block.body[2:-2]
        require([type(n) for n in edits]==[ast.For,ast.If,ast.If,ast.If],"transform sequence")
        ctx=dict(text=top[0],here=root/FUSION,runpy=runpy,arm="shear1000",shear=True,
                 tune=False,fracture=True,inactive=False)
        exec(compile(ast.Module(body=edits,type_ignores=[]),"verified_fusion_transforms","exec"),ctx)
        result=ctx["text"]
        require("T=T+spin*1.0;" in result and "dissipated_roof_work" in result,"wrong variant")
        return result


def once(s,anchor,replacement):
    require(s.count(anchor)==1,"not a unique anchor "+anchor[:60])
    return s.replace(anchor,replacement)


def kernel(base,method):
    """Every group gets the same passive end-of-step observations."""
    require(method in ("S","H","I"),"method")
    src=base
    if method!="S":
        i=src.index("    auto solve_site")
        j=src.index("    largest=max",i)
        src=src[:i]+'''    // Condense the unilateral lower bound through the plastic return map.
    u=rhs/diag[i];
    if(projection>1e-4 && gap[i]>projection*u){
     const double required=gap[i]/projection;
     const double trial=(col[i]*(required+old_p[i])-y0[i])/(col[i]+hard);
     new_p=clamp(trial,old_p[i],cap);
     u=required-(new_p-old_p[i]);
    }
'''+src[j:]
        i=src.index("   const double normal=contact[i]")
        j=src.index("   const V material_velocity",i)
        src=src[:i]+'''   double balance=diag[i]*q[i]-(damp[i]/dt)*old_q[i];
   for(int k=0;k<4;k++)balance-=edge[i][k]*q[peer[i][k]];
   const double normal=(projection>1e-4 && penetration>=-1e-9)
       ?max(0.,balance/projection):0.;
'''+src[j:]
    src=once(src,"struct RoofContact {", """struct RoofContact {
 double ground_work=0, diss_friction=0, invalid_set=0;""")
    src=once(src,"   record(i,force,column,", """   ground_work+=dt*force.dot(velocity+omega.cross(arm+Z*clamp(penetration,0.,.032)));
   diss_friction-=dt*(force.x*material_velocity.x+force.y*material_velocity.y);
   if(permanent[i]>old_p[i]+1e-12 && normal<=0) invalid_set+=1;
   record(i,force,column,""")
    src=once(src,"static void pairrun_impl", """
static thread_local double *watch005=nullptr;
extern "C" void observe005(double *dst){watch005=dst;}
static void pairrun_impl""")
    src=once(src,"   if(constrained)c.constrainedAdvance", "   int iterations=0; double error=0.;\n   if(constrained)c.constrainedAdvance")
    if method=="I":
        # Defer the force until after the non-roof force assembly. No extra steering or wheel kicks.
        src=once(src,"  top=roof_contact.ground(", "  if(in_refinement || a.z.z>=-.3)top=roof_contact.ground(")
        src=once(src,"   if(constrained)c.constrainedAdvance", (HERE/"step005.inc").read_text()+
                 "\n   else if(constrained)c.constrainedAdvance")
    src=once(src,"   if(micro+1==refine", """   if(n==0 && watch005){
    double *buf=watch005+frame*12;
    double gap=100.;
    for(int a=0;a<16;++a){
     const double height=c.p.z+c.a(nodes[a]-Z*(c.roof[a]+c.roof_contact.elastic[a])).z;
     if(!isfinite(height))throw 5;
     gap=min(gap,height);
    }
    if(buf[0]==0. || gap<buf[1]){buf[1]=gap;buf[2]=(step+(micro+1.)/refine)*outer;}
    buf[0]+=1;buf[3]+=(gap < -1.e-6);buf[4]+=dt*(gap < -1.e-6);
    buf[5]=max(buf[5],double(iterations));buf[6]=max(buf[6],error);
    buf[7]=c.roof_contact.ground_work;buf[8]=c.roof_contact.diss_friction;
    buf[9]=c.roof_contact.invalid_set;
    buf[10]=.5*(1550.-4.*par[0])*c.vel.dot(c.vel)+.5*c.L.dot(c.w);
    buf[11]=(1550.-4.*par[0])*9.81*c.p.z;
   }
   if(micro+1==refine""")
    return src


def run(lib,arrays,hz):
    fn=lib.pairrun_roof
    fn.argtypes=[ct.c_void_p]*8+[ct.c_int]*2+[ct.c_void_p]*3
    fn.restype=None
    lib.contact_limits.argtypes=[ct.c_double]*5
    lib.contact_limits.restype=None
    lib.contact_limits(0.,0.,.014,2.625,0.)
    watch=np.zeros((480,12))
    lib.observe005.argtypes=[ct.c_void_p]
    lib.observe005.restype=None
    lib.observe005(watch.ctypes.data)
    signal=np.zeros((480,104))
    tick=np.zeros((480,6))
    roof=np.zeros((480,2,16,16))
    start=time.process_time()
    fn(*[v.ctypes.data for v in arrays],14,hz//1200,signal.ctypes.data,tick.ctypes.data,roof.ctypes.data)
    seconds=time.process_time()-start
    require(all(np.isfinite(a).all() for a in (signal,tick,roof,watch)), "nonfinite")
    suspension=signal[:,28:52].reshape(480,2,4,3)
    pack=dict(teacher=signal[:,:28],mounts=suspension[:,0],mounts_b=suspension[:,1],
              loads=signal[:,84:],duty=tick[:,:3],duty_b=tick[:,3:],roof=roof,
              cap=signal[:,52:84].reshape(480,2,16),
              surface=np.concatenate([np.zeros((1,2,16)),roof[:-1,:,:,5]]),watch=watch)
    return pack,seconds


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("snapshot","definitions","inputs","work"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--case",choices=PLAN,required=True)
    p.add_argument("--build-only",action="store_true")
    a=p.parse_args()
    tag=a.case
    hz=int(tag[1:].rstrip("r"))
    data=inputs(a.inputs)
    base=assemble(a.snapshot,a.definitions,data[-1])
    code=kernel(base,tag[0])
    require(sha(base.encode())==BASE_HASH and sha(code.encode())==KERNELS[tag[0]],"unexpected proxy source")
    folder=a.work.resolve()
    folder.mkdir(exist_ok=True,parents=True)
    binary=folder/("engine-"+sha(code.encode())[:20]+".so")
    build=["c++","-std=c++17","-O3","-fPIC","-shared","-x","c++","-","-o",str(binary)]
    subprocess.run(build,input=code.encode(),check=True,timeout=30)
    base_sha=sha(base.encode())
    engine_sha=sha(code.encode())
    print("landmark proxy",base_sha,engine_sha,flush=True)
    if a.build_only:
        return
    dest=folder/tag
    if tag[0]!="S":
        require((folder/("S"+str(hz))/"receipt.json").exists(),"no same-rate control")
    if tag.endswith("r"):
        require((folder/tag[:-1]/"receipt.json").exists(),"no primary")
    with (folder/"attempts.jsonl").open("a+") as f:
        import fcntl
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        running=f.readlines()
        require(len(running)<12,"budget")
        dest.mkdir()
        record=dict(case=tag,hz=hz,method=tag[0],support="16 landmarks",cmd=COMMAND,
                    abi=ABI,proxy_base=base_sha,kernel=engine_sha,python=platform.python_version(),
                    numpy=np.__version__,compiler=subprocess.check_output(["c++","--version"],text=True).splitlines()[0],
                    time_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()))
        f.write(json.dumps(record)+"\n")
        f.flush()
        os.fsync(f.fileno())
    started=time.monotonic()
    signal.alarm(90)
    pack,seconds=run(ct.CDLL(str(binary)),data,hz)
    signal.alarm(0)
    elapsed=time.monotonic()-started
    np.savez_compressed(dest/"motion.npz",**pack)
    record.update(motion=sha((dest/"motion.npz").read_bytes()),cpu_s=seconds,wall_s=elapsed,
                  max_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (dest/"receipt.json").write_text(json.dumps(record,indent=2)+"\n")
    print(tag,seconds,record["motion"],flush=True)


if __name__=="__main__":
    main()
