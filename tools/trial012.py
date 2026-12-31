"""Offline 012–016 execution. Reserve slots before running, preserve exact reruns."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

for var in ('OMP_NUM_THREADS','VECLIB_MAXIMUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var] = '1'

BASE = Path(__file__).resolve().parents[1]
WORK = BASE/'.local/b16'
PLY = BASE/'.local/011/camry.ply'
POSES = BASE/'research/011/poses.json'


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2)+'\n')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(cond,msg):
    if not cond:
        raise ValueError(msg)


def save(path,img):
    import cv2
    require(cv2.imwrite(str(path),img),'write '+path.name)


def run(number, fn, deps):
    cli = argparse.ArgumentParser(description=fn.__doc__)
    cli.add_argument('slot',choices=['candidate','replay','repair'])
    cli.add_argument('--output',type=Path,default=WORK)
    cli.add_argument('--scan',type=Path,default=PLY)
    args = cli.parse_args()
    from scan011 import SHA
    import cv2
    cv2.setNumThreads(1)
    require(sha(args.scan)==SHA,'Camry input hash')
    key = f'{number:03}'
    home = args.output/key
    pub = BASE/'research'/key
    files = [pub/'protocol.md',POSES,Path(__file__).resolve()]
    files += [BASE/'tools'/k for k in ('scan011.py','cloud011.py','splat011.cpp','render011.py')]
    files += [BASE/k for k in deps]
    def stamps():
        return {str(p.relative_to(BASE)):sha(p) for p in files}
    inputs = stamps()
    inputs['camry.ply'] = SHA
    mode = args.slot
    prior = None
    if mode=='repair':
        failed = [p for p in home.glob('*/receipt.json') if read(p)['status']=='failed']
        require(len(failed)==1,'repair only after one recorded execution failure')
    if mode=='replay' or (mode=='repair' and (home/'replay').exists()):
        first = read(home/'candidate/receipt.json')
        if first['status']!='complete':
            first = read(home/'repair/receipt.json')
        require(first['status']=='complete' and first['inputs']==inputs,'freeze implementation')
        prior = first
    folder = home/mode
    folder.mkdir(parents=True,exist_ok=False)
    receipt = dict(round=key,slot=mode,utc=datetime.now(timezone.utc).isoformat(),inputs=inputs)
    write(folder/'reservation.json',receipt)
    out = folder/'out'
    out.mkdir()
    start = time.monotonic()
    try:
        result = fn(out,folder,args.scan)
        write(out/'metrics.json',result)
        receipts = {p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()}
        require(all(inputs[k]==v for k,v in stamps().items()),'source changed')
        if prior:
            require(receipts==prior['artifacts'],'nonidentical replay')
        receipt.update(status='complete',artifacts=receipts)
    except BaseException as e:
        receipt.update(status='failed',error=type(e).__name__)
        raise
    finally:
        receipt.update(wall_s=round(time.monotonic()-start,4),
                       process_peak_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/
                                              (1048576 if sys.platform=='darwin' else 1024),2))
        write(folder/'receipt.json',receipt)
    print(key,mode,receipt['status'],receipt['wall_s'],receipts['metrics.json'])
