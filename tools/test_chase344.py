"""No rendering. Verify registration, forward parallax, timing and stop."""
import unittest
import pavement344 as p
import road340
import print342
from print344 import observer
from mesh340 import np,cam,uv,state,S,F

class ChaseChecks(unittest.TestCase):
    def test_mapping_matches_camera(self):
        for f in (0,4,16,39,55,84):
            m=p.chase(f)
            x=np.array([55.,563.,820.,1171.],F)
            y=np.array([677.,552.,475.,381.],F)
            _,_,l,s,tx,tz,_=p.parallax(x/S,y/S,m)
            denom=p.DX**2+p.DZ**2
            X=(p.DX*l+p.DZ*s)/denom-tx
            Z=(p.DZ*l-p.DX*s)/denom-tz
            world=np.stack([X,np.full_like(X,p.EYE),Z],axis=-1)
            np.testing.assert_allclose(uv(cam(world,m)),np.stack([x,y],-1),atol=.001)

    def test_bands_and_atlas(self):
        yy,xx=np.indices((90,160),dtype=F)
        for f in range(85):
            m=p.chase(f)
            x,y,l,s,tx,tz,_=p.parallax(xx*8/S,yy*8/S,m)
            visible=y>=316.-.070*x
            self.assertTrue(np.all((l[visible]>.25)&(l[visible]<p.LENGTH-.25)))
            self.assertTrue(np.all((s[visible]<0)&(s[visible]>-p.WIDTH)))
            for z in (12.4,25.):
                self.assertGreater(np.diff(p.strip(x,tx,tz,z),axis=1).min(),0.)

    def test_world_unchanged(self):
        for f in range(108):
            a=state(f)
            b=p.chase(f)
            for k in ('v','travel','phase','yaw','time'):
                self.assertEqual(a[k],b[k])
            if f>=84:
                np.testing.assert_array_equal(b['offset'],p.chase(84)['offset'])
                self.assertEqual(b['yaw_cam'],p.chase(84)['yaw_cam'])
                self.assertEqual(p.span(b,4.5),0)

    def test_unwind(self):
        saved=print342.SHUTTER
        with self.assertRaises(RuntimeError):
            with observer():
                self.assertIs(road340.state,p.chase)
                self.assertIs(print342.state,p.chase)
                raise RuntimeError()
        self.assertIs(road340.state,state)
        self.assertIs(print342.state,state)
        self.assertEqual(print342.SHUTTER,saved)

if __name__=='__main__':unittest.main()
