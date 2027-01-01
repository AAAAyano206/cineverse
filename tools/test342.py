"""Offline SI dynamics invariants. No image renders or holdout inspection."""
from contact342 import *

def test():
    car=Vehicle(cv2.imread(str(KEY)),True)
    assert np.ptp(LOAD[1680:],axis=0).max()==0.
    assert np.isclose(LOAD[-1,-2:].sum(),1460*G)
    assert np.ptp(LOAD[:,0])>.007
    assert np.ptp(LOAD[:,1])>.003
    assert np.all(LOAD[:,-2:]>=0)
    objects=[Body(car,s) for s in parts()]
    for obj in objects:
        assert np.all(obj.dim>0)
        p=obj.path
        assert np.isfinite(p).all() and obj.hits
        assert np.allclose(p[0,:3],attached(obj.source,obj.pivot,obj.birth))
        extent=(np.sin(p[:,3,None])*obj.hull[:,0]+np.cos(p[:,3,None])*obj.hull[:,1]).max(axis=1)
        assert np.all(np.abs(obj.geom[0])<=obj.dim/2+1e-10)
        gap=EYE-p[:,1]-extent
        assert gap.min()>-1e-10,(obj.name,gap.min())
        hit=obj.hits[0][0]-obj.birth*20
        assert abs(gap[hit])<1e-10 and gap[hit-1]>0.
        assert np.max(gap[hit:])<.3
    print('342 dynamics OK:',len(objects),'objects, 480 Hz, support, release, first contact, rebound, nonpenetration')
if __name__=='__main__':test()
