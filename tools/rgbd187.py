"""Pixel-centred RGB-D from disjoint records of one 3DRealCar capture."""
import os
for name in ('OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
from source187 import BASE,ROOT,SPLIT
from functools import lru_cache
from dataclasses import dataclass
from pathlib import Path
import numpy as np, cv2, json,zlib,hashlib,time
cv2.setNumThreads(1)
LOCAL=BASE.parent
PUB=ROOT/'research/336'
META=json.loads(SPLIT.read_bytes())
KEYS=list(META['keys'])
DEV=[k for k in KEYS if META['keys'][k]=='dev']
TEST=[k for k in KEYS if k not in DEV]
Y,X=np.indices((192,256))
GRID=np.stack([X,Y,np.ones_like(X)],axis=-1).astype(float)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(fname):
    data=(BASE/fname).read_bytes()
    if zlib.crc32(data)!=META['crc32'][fname]:
        raise ValueError(fname)
    return data

def image(fname,flag):
    return cv2.imdecode(np.frombuffer(read(fname),np.uint8),flag)

@dataclass(frozen=True)
class Camera:
    key:str
    R:np.ndarray
    t:np.ndarray
    K:np.ndarray
    meta:dict

@dataclass(frozen=True)
class Record(Camera):
    rgb:np.ndarray
    depth:np.ndarray
    conf:np.ndarray

@lru_cache(None)
def camera(key):
    m=json.loads(read(f'frame_{key}.json'))
    pose=np.array(m['cameraPoseARFrame']).reshape(4,4)
    K=np.array(m['intrinsics']).reshape(3,3)
    K[:2,2]+=.5
    K[:2]/=7.5
    K[:2,2]-=.5
    R=pose[:3,:3]@np.diag([1.,-1.,-1.])
    if not np.allclose(pose[-1],(0,0,0,1)) or int(key)!=m['frame_index']:raise ValueError(key)
    return Camera(key,R,pose[:3,3],K,m)

@lru_cache(108)
def load(key):
    c=camera(key)
    rgb=image(f'frame_{key}.jpg',cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    depth=image(f'depth_{key}.png',-1)
    conf=image(f'conf_{key}.png',-1)
    assert rgb.shape==(1440,1920,3) and depth.shape==conf.shape==(192,256)
    assert depth.dtype==np.uint16 and conf.dtype==np.uint8
    rgb=cv2.resize(rgb,(256,192),interpolation=cv2.INTER_AREA)[:,:,::-1].copy()
    return Record(**vars(c),rgb=rgb,depth=depth.astype(np.float32)*.001,conf=conf)

def unproject(cam):
    return ((GRID@np.linalg.inv(cam.K).T)*cam.depth[...,None])@cam.R.T+cam.t

def project(cam,world):
    vec=(world-cam.t)@cam.R
    uv=vec@cam.K.T
    uv[...,:2]/=np.where(np.abs(uv[...,2:])<1e-9,1e-9,uv[...,2:])
    return uv

def write(path,data):
    def encode(obj):
        if isinstance(obj,(np.ndarray,np.generic)):return obj.tolist()
        raise TypeError(type(obj))
    with path.open('x') as out:json.dump(data,out,indent=1,ensure_ascii=False,allow_nan=False,default=encode)

def study(group,script,fn,first,run,extra=()):
    import sys
    if run not in ('trial','replay','repair'):raise ValueError(run)
    loc=LOCAL/group
    pub=PUB/group
    loc.mkdir(exist_ok=True)
    lock=loc/(run+'.json')
    frozen={str(p.relative_to(ROOT)):sha(p) for p in [SPLIT,pub/'protocol.md',Path(__file__),Path(script),*extra]}
    write(lock,dict(utc=time.time(),sha256=frozen,status='reserved'))
    if run=='replay':
        assert json.loads((loc/('repair.json' if (loc/'repair.json').exists() else 'trial.json')).read_bytes())['sha256']==frozen
    start=time.monotonic()
    try:
        data=fn(loc/run)
        assert list(map(int,data['rounds']))==list(range(first,first+25))
        result=loc/(run+'-out.json')
        write(result,data)
        if run=='replay':
            original=loc/('repair-out.json' if (loc/'repair-out.json').exists() else 'trial-out.json')
            if sha(original)!=sha(result):raise ValueError('replay mismatch')
            with (pub/'results.json').open('xb') as out:out.write(result.read_bytes())
            write(pub/'replay.json',dict(frozen=frozen,sha256=sha(result),attempts=[
                json.loads(f.read_bytes()) for f in sorted(loc.glob('*-time.json'))]+[dict(run=run,s=round(time.monotonic()-start,3),ok=True)]))
    except Exception as exc:
        write(loc/(run+'-time.json'),dict(run=run,s=round(time.monotonic()-start,3),ok=False,error=type(exc).__name__))
        raise
    write(loc/(run+'-time.json'),dict(run=run,s=round(time.monotonic()-start,3),ok=True))
    print(group,run,sha(result),round(time.monotonic()-start,3))

def answer(rows,q,v,ok,yes='支持',no='否决'):
    rows[str(int(next(reversed(rows)))+1 if rows else 0)]=dict(question=q,measured=v,decision=yes if ok else no)

