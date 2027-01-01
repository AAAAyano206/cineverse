"""Bounded 344 jobs. The production source is the original 340 plate and vehicle."""
import make340 as base
from print344 import Chase,HOME344,ROOT,parts
from mesh340 import sha
import sys,resource,time
PIN=base.PIN+['tools/skin342.py','tools/pieces342.cpp','tools/contact342.py',
   'tools/print342.py','tools/pavement344.py','tools/print344.py','tools/make344.py',
   'research/344/protocol.md']
DEV=(0,4,9,16,22,28,33,39,45,55,63,78,84,107)
def main(mode):
    assert mode in ('test1','test2','test3','test4','render','repair','replay')
    files=PIN+([] if mode=='test1' else ['tools/shell344.py','tools/damage344.py','research/344/repair.md'])
    if not mode.startswith('test'):files+=['tools/encode344.py']
    if mode=='repair':assert (ROOT/'research/344/repair.md').exists()
    deps={x:sha(ROOT/x) for x in files}
    deps['audio']=sha(base.AUDIO)
    prior=HOME344/('repair' if (HOME344/'repair').is_dir() else 'render')
    if mode=='replay':
        assert (prior/'done.json').exists() and base.read(prior/'ticket.json')['deps']==deps
    d=HOME344/mode;d.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    base.dump(d/'ticket.json',dict(job='CV344-'+mode,deps=deps,utc=time.time()))
    try:
        sc=Chase(stock=mode=='test1')
        if mode.startswith('test'):
            base.SAMPLES=DEV if mode!='test1' else (0,16,39,63,84)
            data=base.preview(d,sc)
        else:
            from encode344 import encode
            data=encode(d,sc)
        data['parts']=[dict(spec=s,impacts=o.hits) for o,s in zip(sc.bodies,parts())]
        base.dump(d/'result.json',data)
        if mode=='replay':assert sha(d/'result.json')==sha(prior/'result.json')
        base.dump(d/'done.json',dict(seconds=time.monotonic()-start,sha=sha(d/'result.json'),
            peak_parent_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1))))
        print(mode,time.monotonic()-start,data.get('sha256'))
    except BaseException as e:
        base.dump(d/'error.json',dict(error=type(e).__name__,seconds=time.monotonic()-start))
        raise
if __name__=='__main__':main(sys.argv[1])
