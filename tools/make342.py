"""Bounded, exclusive local renders. 340 owns encoding and the stereo mix."""
import make340 as base
from print342 import *
import sys,resource,time
HOME342=ROOT/'.local/b342'
base.NAME='Cineverse-Rainline-342.mp4'
PIN=base.PIN+['tools/skin342.py','tools/pieces342.cpp','research/342/repair.md','tools/contact342.py','tools/print342.py','tools/make342.py','research/342/protocol.md']
def main(mode):
    assert mode in ('test1','test2','test3','render','repair','replay')
    deps={x:sha(ROOT/x) for x in PIN}
    deps['audio']=sha(base.AUDIO)
    prior=HOME342/('repair' if (HOME342/'repair').is_dir() else 'render')
    if mode=='replay':
        assert (prior/'done.json').exists() and base.read(prior/'ticket.json')['deps']==deps
    d=HOME342/mode;d.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    base.dump(d/'ticket.json',dict(job='CV342-'+mode,deps=deps,utc=time.time()))
    try:
        sc=Take()
        if mode.startswith('test'):
            base.SAMPLES=(0,4,10,16,22,28,33,39,45,55,63,78,84,107)
            data=base.preview(d,sc)
        else:data=base.encode(d,sc)
        data['parts']=[dict(spec=s,impacts=o.hits) for o,s in zip(sc.bodies,parts())]
        data['roof_boxes']=RAILS.tolist()
        base.dump(d/'result.json',data)
        if mode=='replay':assert sha(d/'result.json')==sha(prior/'result.json')
        base.dump(d/'done.json',dict(seconds=time.monotonic()-start,sha=sha(d/'result.json'),
            peak_parent_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1))))
        print(mode,time.monotonic()-start,data.get('sha256'))
    except Exception as e:
        base.dump(d/'error.json',dict(error=type(e).__name__,seconds=time.monotonic()-start))
        raise
if __name__=='__main__':main(sys.argv[1])
