"""Numerical regression by default. Two separately ticketed car-only previews."""
import json
import resource
import sys
import time

from shell344 import Wreck
from print342 import Body, EYE, KEY, LOAD, ROOT, RAILS, Shell, cv2, idx, np, parts, sha, state

HOME=ROOT/'.local/b344/shell'
DEV=(0,4,9,16,22,28,33,39,45,55,63,78,84,107)
PIN=('tools/mesh340.py','tools/road340.py','tools/tri340.cpp','tools/contact342.py',
     'tools/print342.py','tools/skin342.py','tools/shell344.py','tools/test_shell344.py',
     'research/344/protocol.md','research/339/rear.png')


def test():
    src=cv2.imread(str(KEY))
    old=Shell(src,True)
    car=Wreck(src,True)
    assert np.array_equal(old.points,car.points) and np.array_equal(old.pivot,car.pivot)
    assert np.array_equal(old.mask,car.mask) and np.array_equal(src,cv2.imread(str(KEY)))
    anchors=[]
    for spec in parts():
        _,f,x,y=spec[:4]
        a=(round((y-168)/4),round((x-80)/4))
        anchors.append(a)
        assert all(not use[a] for use,*_ in car.web)
        old_body,body=Body(old,spec),Body(car,spec)
        assert np.array_equal(old_body.source,body.source)
        assert np.array_equal(old_body.path,body.path)
        assert old_body.hits==body.hits
    assert len(anchors)==24
    anchors=tuple(np.array(anchors).T)
    stopped=car.xyz(state(84))
    for f in range(108):
        m=state(f)
        p=car.xyz(m)
        assert np.isfinite(p).all()
        ref=old.xyz(m)
        assert np.array_equal(p[anchors],ref[anchors])
        assert np.max(abs(p-ref))<.13
        # Moving the eye cannot pull the pressed web away from the car.
        shift=np.array([.16,0.,-.55],np.float32)
        moved=car.xyz(dict(m,offset=m['offset']+shift))
        assert np.max(abs(moved-p-shift))<2e-6
        floor=EYE-np.interp(car.points[...,0],RAILS[:,0],LOAD[idx(f),2:4])
        assert np.max(p[...,1]-floor)<2e-7
        for use,d,w,x in car.web:
            contact=(d>=0)&(d<=1)&(w>.999)
            gap=floor[use]-p[use,1]
            assert contact.any() and abs(gap[contact]).max()<2e-7
        if f>=84:
            assert np.array_equal(p,stopped)
    assert np.array_equal(car.texture(state(84)),car.texture(state(107)))
    print('344 shell OK: 24 unchanged anchors, paths and impacts, 108 floor and support checks, F84 stop')


def write(path,data):
    with path.open('x') as out:
        json.dump(data,out,indent=2)


def preview(job):
    if job not in ('dev1','dev2'):
        raise ValueError('invalid shell preview')
    folder=HOME/job
    folder.mkdir(exist_ok=False,parents=True)
    start=time.monotonic()
    deps={str(k):sha(ROOT/k) for k in PIN}
    write(folder/'ticket.json',dict(job='CV344-shell-'+job,utc=time.time(),deps=deps,
                                    frames=DEV,shutter=.79,observer='342',threads=1))
    try:
        import print342
        print342.SHUTTER=.79
        car=Wreck(cv2.imread(str(KEY)),True)
        hashes={}
        for f in DEV:
            col,alpha,_=car.draw(state(f))
            img=np.rint(col*alpha[...,None]+65.*(1.-alpha[...,None])).astype('uint8')
            file=folder/f'f{f}.png'
            assert cv2.imwrite(str(file),img)
            hashes[f]=sha(file)
        assert hashes[84]==hashes[107]
        seconds=time.monotonic()-start
        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1))
        write(folder/'done.json',dict(seconds=seconds,peak_MiB=peak,sha=hashes))
        print(job,seconds,peak)
    except BaseException as exc:
        write(folder/'error.json',dict(error=type(exc).__name__,seconds=time.monotonic()-start))
        raise


if __name__=='__main__':
    if len(sys.argv)==1:
        test()
    else:
        preview(sys.argv[1])
