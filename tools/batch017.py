"""One reservation / process. Keep all code, protocol and data hashes with the observation."""
from trial012 import BASE, PLY, run, read, require, save, sha, write
import sys

HOME=BASE/'.local/b36'
COMMON=['research/017/plan.md','research/016/trace.json','research/016/metrics.json',
        'tools/batch017.py','tools/trial012.py','tools/finish016.py','tools/scan011.py']


def launch(fn,extra=(),*,vehicle=True):
    n=int(sys.argv.pop(1))
    require(17<=n<=36,'round')
    if '--output' not in sys.argv:
        sys.argv.extend(['--output',str(HOME)])
    deps=COMMON+['tools/'+k for k in extra]
    if vehicle:
        from finish016 import DEPS
        deps+=DEPS
    def execute(out,scratch,scan):
        d=fn(n,out,scratch,scan)
        require(type(d['gate']) is bool and d['finding'],'decision')
        return d
    run(n,execute,sorted(set(deps)))
