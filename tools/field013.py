"""World-space scan cleanup. All clipping is in the body frame before projection."""
from trial012 import BASE, POSES, read, require
import numpy as np
import cv2

from cloud011 import Raster, camera, SIZE
from scan011 import load, AXES, sh3
from render011 import finish, label, INK, LIGHT, GRAY, TEAL, GOLD

ANGLES = (0,45,90,120,150,180,270)
LAYOUT = BASE/'research/012/metrics.json'
FIELD_DEPS = ['research/012/metrics.json','tools/field013.py']


def to_body(p,layout):
    return (p-np.asarray(layout['origin'])) @ np.asarray(layout['R'])


def to_scan(p,layout):
    return p @ np.asarray(layout['R']).T + np.asarray(layout['origin'])


def trim(p,layout):
    """Clip covariance ellipsoids that cross a floor or emerge below a sill.
    The return mask selects original IDs. Transform the whole PSD covariance,
    including the off-diagonal terms. No per-view pruning.
    """
    A = np.asarray(layout['R'])
    x,y,z = to_body(p[:,:3],layout).T
    r = layout['radius']
    dx = np.minimum(*[abs(x-a) for a in layout['axles']])
    arch = (dx<=r+.035) & (abs(abs(y)-layout['half_track']) < .19)
    bottom = layout['hub_z']-r
    low = np.full(len(p),layout['hub_z']-.155)
    low[arch] = layout['hub_z']-np.sqrt(np.maximum(0.,(r+.011)**2-dx[arch]**2))
    low = np.clip(low,bottom-.005,layout['hub_z']-.155)
    keep = (z>=low-.003) & (abs(y)<1.12) & (abs(x)<2.50)
    cov = A.T @ p[:,3:12].reshape(-1,3,3) @ A
    limit = np.clip((z-low+.006)/3,.001,10.)
    fz = np.minimum(1.,limit/np.sqrt(cov[:,2,2]))
    # Bound tangent rays only around the undertray and lower wheel arches.
    cap = np.where(arch,.096,.130) + np.maximum(0.,z+.39)*.80
    s = np.minimum(1.,cap/np.sqrt(np.linalg.eigvalsh(cov)[:,-1]))
    f = np.stack([s,s,np.minimum(fz,s)],axis=1)
    new = f[:,:,None]*cov*f[:,None,:]
    # Nearly planar PLY samples have eigenvalues near double precision zero.
    # Reject material negatives. Correct only the transformed flat samples.
    minimum = np.linalg.eigvalsh(new)[:,0]
    require(minimum.min()>=-1.e-13,'negative covariance')
    flat = minimum<1.e-14
    new[flat] += np.eye(3)*1.e-13
    out = p.copy()
    change = ((f!=1).any(axis=1) & (z<-.16))
    out[change,3:12] = (A @ new[change] @ A.T).reshape(-1,9)
    require(np.all(np.linalg.eigvalsh(new[change])>0),'covariance degeneracy')
    return out,keep,dict(input=len(p),removed=int((~keep).sum()),
                         regularized=int((keep & change & flat).sum()),
                         bounded=int((keep & change).sum()),untouched=int((keep & ~change).sum()))


class Field:
    def __init__(self, scratch, scan, layout=None):
        self.layout = layout or read(LAYOUT)['layout']
        self.raw,self.dc,self.rest = load(scan)
        self.trimmed, self.keep, self.summary = trim(self.raw,self.layout)
        self.poses = read(POSES)['sweep']
        self.r = Raster(scratch,self.raw.copy())
        self.count = len(self.raw)
        self.local = to_body(self.raw[:,:3],self.layout)
        self.extra = None

    def attach(self, proxy):
        A = np.asarray(self.layout['R'])
        self.extra = proxy.copy()
        self.extra[:,:3] = to_scan(proxy[:,:3],self.layout)
        self.extra[:,3:12] = (A @ proxy[:,3:12].reshape(-1,3,3) @ A.T).reshape(-1,9)
        self.extra[:,12:15] = proxy[:,12:15] @ A.T
        self.r.p = np.vstack((self.raw,self.extra))
        self.r.all = np.ones(len(self.r.p),np.uint8)

    def render(self,deg,stage,cam=None,size=SIZE,rotation=None):
        if rotation is None:
            require(deg%3==0 and 0<=deg<=360,'pose clock')
            rotation = np.array(self.poses[deg//3]['R'])
        cam = camera(size=size) if cam is None else cam
        p = self.r.p[:self.count]
        p[:] = self.raw if stage==12 else self.trimmed
        active = self.r.all.copy()
        if stage>=13:
            active[:self.count] = self.keep
        if self.extra is not None:
            active[self.count:] = (self.extra[:,19] <= stage-13)
        ray = (p[:,:3]-cam[:3] @ rotation) @ AXES
        p[:,15:18] = np.maximum(0.,self.dc+np.einsum('nci,ni->nc',self.rest,sh3(ray)))
        return self.r.draw(rotation,cam=cam,keep=active,size=size)


def studio(buf):
    if buf.shape[:2]==SIZE[::-1]:
        return finish(buf)
    return np.clip((buf[:,:,2::-1]+(1-buf[:,:,3:])*.89)*255+.5,0,255).astype('uint8')


def board(a,b,heading,left,right,caption='NEEL GAJERA    /    CC BY 4.0'):
    h,w = a.shape[:2]
    sheet = np.full((h+112,2*w+2,3),INK,np.uint8)
    sheet[66:66+h,:w] = a
    sheet[66:66+h,w+2:] = b
    label(sheet,left,24,43,.77,GOLD,2)
    label(sheet,right,w+26,43,.77,TEAL,2)
    label(sheet,heading,24,h+96,.61,LIGHT)
    label(sheet,caption,2*w-365,h+96,.54,GRAY)
    return sheet
