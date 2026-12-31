"""Pose-driven anisotropic splatting. No network or model is used by the renderer."""
import ctypes as C
from pathlib import Path
import subprocess

import numpy as np

SIZE = (864, 552)
ANGLES = (0, 45, 90, 120, 150, 180, 270)
I = np.eye(3)
ZERO = np.zeros(3)


def require(cond, name):
    if not cond:
        raise ValueError(name)


def pack(asset):
    p = np.column_stack([asset[k].reshape(len(asset['part']), -1)
                         for k in ('xyz', 'cov', 'normal', 'rgb', 'roughness', 'part')])
    require(p.shape[1] == 20 and np.isfinite(p).all(), 'layout')
    cov = p[:, 3:12].reshape(-1, 3, 3)
    require(np.allclose(cov, cov.transpose(0, 2, 1)) and
            np.linalg.eigvalsh(cov).min() > 0, 'non-positive covariance')
    require(np.max(abs(np.linalg.norm(p[:, 12:15], axis=1)-1)) < 1e-4, 'normal')
    require(p[:, 15:19].min() >= 0 and p[:, 15:19].max() <= 1, 'RGB or roughness')
    return np.ascontiguousarray(p, np.float64)


def camera(az=57., el=12., target=ZERO, size=SIZE):
    az, el = np.deg2rad([az, el])
    toward = np.array([np.cos(az)*np.cos(el), np.sin(az)*np.cos(el), np.sin(el)])
    right = np.array([-np.sin(az), np.cos(az), 0.])
    down = np.cross(-toward, right)
    w, h = size
    return np.r_[target + 11.8*toward, right, down, -toward, w*2.01, (w-1)/2, (h-1)/2]


class Raster:
    def __init__(self, scratch, cloud):
        so = Path(scratch).resolve()/'splat011.so'
        source = Path(__file__).with_name('splat011.cpp')
        subprocess.run(['c++', '-std=c++17', '-O3', '-fPIC', '-shared',
                        str(source), '-o', str(so)], check=True)
        self.fn = C.CDLL(str(so)).raster
        self.fn.restype = None
        self.fn.argtypes = [C.c_int] + [C.c_void_p]*3 + [C.c_int]*2 + [C.c_void_p]*4
        self.p = np.ascontiguousarray(cloud, dtype='d')
        require(self.p.ndim == 2 and self.p.shape[1] == 20, 'incorrect column count')
        self.all = np.ones(len(cloud), np.uint8)

    def draw(self, R=I, center=ZERO, cam=None, keep=None, peaks=None, size=SIZE):
        w, h = size
        pose = np.ascontiguousarray(np.r_[np.asarray(R).ravel(), center], dtype='d')
        cam = np.ascontiguousarray(camera(size=size) if cam is None else cam, dtype='d')
        keep = self.all if keep is None else np.ascontiguousarray(keep, np.uint8)
        require(pose.shape == (12,) and cam.shape == (15,) and keep.shape == self.all.shape, 'camera')
        if peaks is not None:
            require(peaks.dtype == np.float32 and peaks.shape == keep.shape and
                    peaks.flags.c_contiguous and peaks.flags.writeable, 'peak buffer')
        out = np.zeros((h, w, 4), np.float32)
        ids = None if peaks is not None else np.full((h, w), -1, np.int32)
        self.fn(len(self.p), self.p.ctypes.data, pose.ctypes.data, cam.ctypes.data, w, h,
                keep.ctypes.data, out.ctypes.data, None if peaks is None else peaks.ctypes.data,
                None if ids is None else ids.ctypes.data)
        return out, ids

    def observed(self):
        peaks = np.zeros(len(self.p), np.float32)
        for elev in (4, 15, 30):
            for az in range(0, 360, 15):
                self.draw(cam=camera(az, elev), peaks=peaks)
        return (peaks >= .02).astype(np.uint8)


def roll(deg):
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]])


def binding(p, poses):
    """Round trips on distributed samples and independent controlled transforms."""
    sample = p[np.linspace(0, len(p)-1, min(2048, len(p)), dtype=int)]
    xyz = sample[:, :3]
    cov = sample[:, 3:12].reshape(-1, 3, 3)
    normals = sample[:, 12:15]
    require(len(poses['sweep']) == 121 and len(poses['native']) == 41, 'time grid')
    out = {}
    for kind in ('native', 'sweep'):
        worst = np.zeros(5)
        for j, pose in enumerate(poses[kind]):
            R, t = np.asarray(pose['R']), np.asarray(pose['center'])
            require(np.isfinite(t).all() and np.allclose(R.T @ R, I, atol=1e-7, rtol=0)
                    and abs(np.linalg.det(R)-1) < 1e-7, 'improper rotation')
            ref = roll(3*j) if kind == 'sweep' else R
            loc = ZERO if kind == 'sweep' else t
            world = xyz @ R.T + t
            ell = R @ cov @ R.T
            rel = R @ ref.T
            diff = np.linalg.norm(world - (xyz @ ref.T + loc), axis=1).max()
            angle = np.rad2deg(np.arccos(np.clip((np.trace(rel)-1)/2, -1, 1)))
            worst = np.maximum(worst, [diff, angle, abs((world-t)@R-xyz).max(),
                                       abs(ref.T @ ell @ ref-cov).max(),
                                       abs(normals @ R.T @ ref-normals).max()])
        out[kind] = dict(zip(('max_reference_m', 'max_reference_deg', 'inverse_xyz_m',
                              'inverse_cov_m2', 'inverse_normal'), worst.tolist()))
        if kind == 'native':
            # No reference motion for a deforming vehicle.
            del out[kind]['max_reference_m'], out[kind]['max_reference_deg']
    R = roll(90)
    out['unrotated_covariance_error_m2'] = float(abs(cov-R @ cov @ R.T).max())
    out['unrotated_position_error_m'] = float(np.linalg.norm(xyz-xyz @ R.T, axis=1).max())
    out['samples_per_pose'] = len(xyz)
    return out


def metric(full, seen, part):
    f, fid = full
    s, sid = seen
    fg = f[:, :, 3] >= .8
    missing = fg & (s[:, :, 3] < .3)
    common = fg & (s[:, :, 3] >= .8)
    different = common & (part[fid] != part[sid])
    bottom = fg & (part[fid] == 1)
    other = bottom & ((s[:, :, 3] < .3) | (part[sid] != 1))
    require(fg.any(), 'empty foreground')
    return dict(opaque=int(fg.sum()), holes=int(missing.sum()),
                hole_pct=100*float(missing.sum()/fg.sum()),
                wrong_part=int(different.sum()), common=int(common.sum()),
                bottom=int(bottom.sum()), bottom_missing_or_other=int(other.sum()),
                clipped_edge=bool(np.any(fg[[0,-1], :]) or np.any(fg[:, [0,-1]])))
