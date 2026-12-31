import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from cloud011 import Raster, roll, metric, camera, binding
from scan011 import sh3, rotations, AXES


class TestProjection011(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.p = np.zeros((2,20))
        cls.p[:,3:12] = np.diag([.0003,.00004,.0007]).ravel()
        cls.p[:,12] = 1
        cls.p[:,15:18] = [[1,0,0],[0,0,1]]
        cls.p[:,18] = [.9,.8]
        cls.p[:,19] = -1
        cls.r = Raster(cls.temp.name,cls.p.copy())

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.r.p[:] = self.p

    def test_screen_covariance_matches_explicit_transform(self):
        # Compare the production pullback with J times a forward-transformed covariance.
        size = (193,137)
        center = np.array([12.,-.5,2.])
        self.r.p[0,:3] = [.4,.16,-.32]
        cam = camera(51,17,center,size)
        V, f = cam[3:12].reshape(3,3), cam[12]
        yy, xx = np.mgrid[:size[1],:size[0]]
        for angle in (0,45,90,120,180,270):
            R = roll(angle)
            img,_ = self.r.draw(R,center,cam,[1,0],size=size)
            x,y,z = V @ (R @ self.r.p[0,:3] + center - cam[:3])
            u, v = f*x/z+cam[13], f*y/z+cam[14]
            j = np.array([[1.,0.,-x/z],[0.,1.,-y/z]])*f/z
            C = R @ self.p[0,3:12].reshape(3,3) @ R.T
            Q = np.linalg.inv(j @ V @ C @ V.T @ j.T + np.eye(2)*.25)
            d = np.stack([xx-u, yy-v],axis=2)
            r2 = np.einsum('...i,ij,...j->...',d,Q,d)
            expected = np.where(r2<=9,.9*np.exp(-r2/2),0)
            np.testing.assert_allclose(img[:,:,3],expected,atol=6e-6,rtol=0)

    def test_depth_order_occlusion_and_influence(self):
        size = (65,65)
        cam = camera(0,0,size=size)
        self.r.p[1,0] = 1
        peaks = np.zeros(2,np.float32)
        self.r.draw(cam=cam,peaks=peaks,size=size)
        out, ids = self.r.draw(cam=cam,size=size)
        self.assertEqual(ids[32,32],1)
        np.testing.assert_allclose(out[32,32],[.18,0,.8,.98],atol=1e-6)
        self.assertAlmostEqual(peaks[1],.8,places=5)
        self.assertLess(peaks[0],.5)
        out, _ = self.r.draw(cam=cam,keep=[1,0],size=size)
        self.assertAlmostEqual(out[32,32,0],.9,places=5)

    def test_opaque_substitution_is_not_an_open_hole(self):
        full = np.ones((1,3,4))
        seen = full.copy()
        seen[0,2,3] = .1
        m = metric((full,np.array([[0,0,0]])),(seen,np.array([[0,1,-1]])),np.array([1,2]))
        self.assertEqual((m['opaque'],m['holes'],m['common'],m['wrong_part']),(3,1,2,1))
        self.assertEqual(m['bottom_missing_or_other'],2)

    def test_axes_quaternion_and_sh_basis(self):
        np.testing.assert_allclose(np.linalg.det(AXES),1)
        v = np.sqrt(.5)
        np.testing.assert_allclose(rotations(np.array([[v,v,0,0]]))[0],roll(90),atol=1e-12)
        direction = np.array([[1.,2.,3.]])
        sh = sh3(direction)
        np.testing.assert_allclose(sh3(-direction),sh*np.r_[[-1]*3,[1]*5,[-1]*7])
        self.assertAlmostEqual(float((sh*sh).sum()),15/(4*np.pi),places=9)

    def test_binding_rejects_reflection(self):
        data = json.loads((Path(__file__).resolve().parents[1]/'research/011/poses.json').read_bytes())
        data['sweep'][30]['R'] = np.diag([1,-1,1]).tolist()
        with self.assertRaises(ValueError):
            binding(self.p,data)
