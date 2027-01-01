"""Synthetic checks for the two rigid pieces and the glass. No plate access."""
import unittest
import parts341 as parts
from parts341 import np


class Parts341Tests(unittest.TestCase):
    def test_no_early_or_stationary_marks(self):
        b = np.full((768,1344,3),63,np.uint8)
        for f in (0,69,70,128,153,186,215):
            self.assertEqual(parts.apply(b,f),0)
        self.assertTrue(np.all(b==63))

    def test_arbitrary_order_on_flat_background(self):
        def render(f):
            b = np.full((768,1344,3),63,np.uint8)
            count = parts.apply(b,f)
            self.assertIs(type(count),int)
            self.assertGreater(count,0)
            self.assertTrue((b<38).any())
            self.assertTrue((b>78).any())
            return count,b
        a,b = render(80)
        render(114)
        render(74)
        c,d = render(80)
        self.assertEqual(a,c)
        np.testing.assert_array_equal(b,d)

    def test_impact_times_ballistic_centre_and_rigidity(self):
        # Infer the physical origin independently from the transformed mesh.
        for p,times in zip(parts.PARTS[:2],((72,84,89,90.9),(77,92,98,100.28))):
            v,_ = parts.GEOMETRY[p]
            inv = np.linalg.pinv(np.c_[v,np.ones(len(v))])
            for start,end in zip(times,times[1:]):
                for f in np.linspace(start,end,101):
                    _,_,r,_,clearance = parts.pose(p,f)
                    transform = inv@r
                    rotation = transform[:3]
                    np.testing.assert_allclose(rotation@rotation.T,np.eye(3),atol=1e-12)
                    z = .5*p.size[2] + .5*9.81*(f-start)*(end-f)/24**2
                    self.assertAlmostEqual(transform[3,2],z,places=10)
                    if f==start or f==end:
                        self.assertAlmostEqual(clearance,0.,places=10)
                    else:
                        self.assertGreater(clearance,0.)

    def test_slide_stops_and_support_is_nonnegative(self):
        for p in parts.PARTS:
            t = p.birth
            dist = []
            for f in np.arange(t,t+45,.25):
                self.assertGreaterEqual(parts.pose(p,f)[2][:,2].min(),-1e-12)
                dist.append(parts.motion(p,f)[0])
            self.assertTrue(np.all(np.diff(dist)>=-1e-12))
            self.assertEqual(parts.motion(p,186)[0],parts.motion(p,215)[0])
            # Include both aperture ends and the entire stationary stretch.
            for f in np.arange(127.8,215.3,.5):
                self.assertLess(parts.pose(p,f)[0][:,0].max(),-24.)

    def test_foreground_separation(self):
        for p in parts.PARTS[:2]:
            x,y,*_ = parts.camera(p.birth)
            q = parts.pose(p,p.birth)[0]
            self.assertLess(abs(q[:,0].mean()-x),45)
            self.assertLess(abs(q[:,1].mean()-y),8)
            f = p.birth+p.flight
            ground = parts.pose(p,f)[0]
            self.assertGreater(ground[:,1].min()-parts.camera(f)[1],100.)


if __name__=='__main__':
    unittest.main()
