"""Read exactly the pinned CC BY 4.0 Camry 3DGS. See research/011/scan.md."""
import hashlib

import numpy as np

from cloud011 import Raster, camera, require, SIZE

SHA = 'be79985176cc736a14228db9c367c30bffd133dde17b3ae50be4ef240c4a5b84'
# Source Y up and nose -Z. Proper rotation into X forward, Y left, Z up.
AXES = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


def rotations(q):
    w,x,y,z = (q / np.linalg.norm(q,axis=1,keepdims=True)).T
    return np.stack([1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w),
                     2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w),
                     2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],axis=1).reshape(-1,3,3)


def sh3(v):
    """Real spherical harmonics in standard radiance-field order, camera to sample."""
    x,y,z = (v / np.linalg.norm(v,axis=1,keepdims=True)).T
    a, b, c = x*x, y*y, z*z
    k = .48860251190292
    return np.stack([
        -k*y, k*z, -k*x,
        1.092548430592*x*y, -1.092548430592*y*z, .315391565253*(2*c-a-b),
        -1.092548430592*x*z, .546274215296*(a-b),
        -.590043589927*y*(3*a-b), 2.890611442641*x*y*z, -.457045799465*y*(4*c-a-b),
        .373176332590*z*(2*c-3*a-3*b), -.457045799465*x*(4*c-a-b),
        1.44530572132*z*(a-b), -.590043589927*x*(a-3*b)],axis=1)


def load(path):
    blob = path.read_bytes()
    require(hashlib.sha256(blob).hexdigest()==SHA, 'Camry SHA-256')
    header, _, data = blob.partition(b'end_header\n')
    require(b'element vertex 62029\n' in header and len(data)==62029*62*4, 'unexpected PLY')
    a = np.frombuffer(data, dtype='<f4').reshape(-1,62).astype(float)
    lo, hi = np.percentile(a[:,:3],[.1,99.9],axis=0)
    scale = 4.81/(hi[2]-lo[2])
    p = np.zeros((len(a),20))
    p[:,:3] = ((a[:,:3]-(lo+hi)/2)*scale) @ AXES.T
    axes = AXES @ rotations(a[:,58:62])
    basis = axes * (np.exp(a[:,55:58])*scale)[:,None,:]
    p[:,3:12] = (basis @ basis.transpose(0,2,1)).reshape(-1,9)
    p[:,12:15] = axes[:,:,2]  # probe local frame, unused for SH
    p[:,18] = 1/(1+np.exp(-a[:,54]))
    p[:,19] = -1
    require(np.isfinite(p).all() and np.isfinite(a).all(), 'nonfinite sample')
    return p, .5+.282094791774*a[:,6:9], a[:,9:54].reshape(-1,3,15)


class Capture:
    def __init__(self, folder, path):
        cloud, self.dc, self.rest = load(path)
        self.raster = Raster(folder,cloud)
        self.cloud = self.raster.p

    def draw(self, R, center, cam=None, size=SIZE):
        cam = camera(size=size) if cam is None else cam
        local_eye = (cam[:3]-center) @ np.asarray(R)
        rays = (self.cloud[:,:3]-local_eye) @ AXES
        self.cloud[:,15:18] = np.maximum(0.,self.dc+np.einsum('nci,ni->nc',self.rest,sh3(rays)))
        return self.raster.draw(R,center,cam=cam,size=size)
