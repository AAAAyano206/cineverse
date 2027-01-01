"""Offline controls for evidence accounting and separated construction/sensor views."""
from unittest import TestCase,skipUnless
from unittest.mock import patch
from importlib.util import find_spec
import check336 as audit

class PublicRecord(TestCase):
    def test_frozen(self):
        self.assertEqual(audit.verify()['questions'],200)
    def test_no_release(self):
        r=audit.verify()
        self.assertEqual(r['accepted_seconds'],0)
        self.assertFalse(r['film_accepted'])
    def test_denies_leak_and_inventory_drift(self):
        orig=audit.read
        def changed(path):
            result=orig(path)
            if path=='rebuild/results.json':
                k=next(iter(result['records']))
                result['records'][k]['donors'][0]=k
            return result
        with patch.object(audit,'read',side_effect=changed),self.assertRaisesRegex(ValueError,'test pixels donated'):
            audit.verify()
    def test_denies_unobserved_pose(self):
        orig=audit.read
        def changed(path):
            result=orig(path)
            if path=='pose/views.json':result['frames']['47']['use_for_coverage']=True
            return result
        with patch.object(audit,'read',side_effect=changed),self.assertRaisesRegex(ValueError,'unobserved pose'):
            audit.verify()

@skipUnless(find_spec('cv2') and find_spec('numpy'),'optional numerical checks')
class NovelCamera(TestCase):
    def test_donor_guard(self):
        import rebuild237 as p
        with self.assertRaisesRegex(ValueError,'held-out'):p.donor(p.TEST[0])
    def test_occlusion(self):
        import rebuild237 as p
        def surface(z,color):
            return p.View(p.np.ones((p.H,p.W,3))*color,p.np.ones_like(p.X)*z,p.np.ones_like(p.X),p.np.ones_like(p.X))
        v=p.fuse([surface(2,255),surface(4,4),surface(4.02,6)],[.5,.5,.5])
        self.assertTrue((v.n==2).all())
        self.assertTrue(p.np.allclose(v.c,5))
    def test_no_coverage(self):
        import rebuild237 as p
        z=p.np.zeros_like(p.X)
        vs=[p.View(p.GRID,z,z,z)]*3
        out=p.fuse(vs,[0,1,2])
        self.assertFalse(out.m.any())
        self.assertFalse(out.c.any())
    def test_direction_controls(self):
        import support287 as p
        v=p.sphere(p.np.array([-179.,179.,0.]),0)
        self.assertAlmostEqual(float(p.distance(v[:1],v[1:2])[0,0]),2.)
        self.assertEqual(p.greedy(v[:2],v[2:]),[0])
    def test_camera_projection(self):
        import rgbd187 as r
        c=r.Record('mock',r.np.diag([1.,-1.,-1.]),r.np.array([.2,2.,4.]),
                   r.np.array([[180.,0,130],[0,181.,90.5],[0,0,1.]]),{},None,
                   r.np.full((192,256),3.),None)
        y=r.project(c,r.unproject(c))
        self.assertTrue(r.np.allclose(y[:,:,:2],r.GRID[:,:,:2]))
        self.assertTrue(r.np.allclose(y[:,:,2],c.depth))
