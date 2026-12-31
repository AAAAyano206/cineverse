"""Shared local-only, bounded jobs. No service or generation credentials."""
import datetime
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for name in ('VECLIB_MAXIMUM_THREADS','OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[name]='1'
import cv2
import numpy as np
cv2.setNumThreads(1)
ROOT=Path(__file__).resolve().parents[1]
PRIVATE=ROOT/'.local/b136'
PUBLIC=ROOT/'research/136'
HOLD={58,66,72,83,91,99,123,147,173,194,207}
MEDIA={k: ROOT/f'.local/{k:03}/screening/Cineverse-Rainline{v}.mp4'
       for k,v in [(6,''),(7,'-007B'),(8,'-008R'),(9,'-009C'),(10,'-010')]}
MEDIA[36]=ROOT/'research/036/runout.mp4'
SOURCE=MEDIA[10]
PIN='cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40'

def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def dump(p, data):
    with p.open('x') as h:
        json.dump(data,h,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)
        h.write('\n')

def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')

def job(group,mode,paths,action,home=PRIVATE):
    if mode not in ('trial','replay','repair','alternative'):
        raise ValueError(mode)
    if mode=='alternative' and group!='screen':
        raise ValueError(group)
    d=home/group/mode
    inputs={str(p.relative_to(ROOT)) if '.local' not in p.parts else p.name:sha(p)
            for p in [PUBLIC/'plan.md',PUBLIC/group/'protocol.md',Path(__file__).resolve(),SOURCE,*paths]}
    if inputs[SOURCE.name]!=PIN:
        raise ValueError('source changed')
    if mode=='replay':
        original=home/group/'trial'
        if (home/group/'repair'/'done.json').exists():
            original=home/group/'repair'
        if json.loads((original/'done.json').read_text())['inputs']!=inputs:
            raise ValueError('replay requires matching inputs')
    if mode=='repair' and not (home/group/'trial'/'error.json').exists():
        raise ValueError('repair only for errors')
    d.mkdir(parents=True,exist_ok=False)
    ticket=dict(inputs=inputs,group=group,mode=mode,start=utc(),requests=0)
    dump(d/'ticket.json',ticket)
    start=time.monotonic()
    try:
        result=action(d)
        dump(d/'result.json',result)
        ticket['result']=sha(d/'result.json')
        if mode=='replay' and ticket['result']!=sha(original/'result.json'):
            raise ValueError('replay mismatch')
    except BaseException as e:
        status='error'
        ticket['error']=type(e).__name__
        raise
    else:
        status='done'
    finally:
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        ticket.update(stop=utc(),wall_s=round(time.monotonic()-start,4),
                      parent_MiB=round(peak/(1024**(2 if sys.platform=='darwin' else 1)),2))
        dump(d/(status+'.json'),ticket)
    print(mode,ticket['wall_s'],ticket['result'])

def frames(path,need=None):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS)!=24:
        raise ValueError('clock or input')
    try:
        for f in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            if need is not None and f>max(need):
                break
            if not cap.grab():
                raise ValueError(f)
            if need is None or f in need:
                ok,b=cap.retrieve()
                if not ok:
                    raise ValueError(f)
                yield f,b
    finally:
        cap.release()

def gray(b):
    return cv2.cvtColor(b,cv2.COLOR_BGR2GRAY)

def put(p,b):
    if p.exists() or not cv2.imwrite(str(p),b,[cv2.IMWRITE_JPEG_QUALITY,96]):
        raise ValueError(str(p))
