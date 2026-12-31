"""Install a generic FWD undertray in the fitted frame. No edits to captured samples."""
from trial012 import BASE,run,read,save
import cv2
import numpy as np

from field013 import Field, FIELD_DEPS, studio, board, ANGLES, to_scan
from anchors012 import project
from cloud011 import camera, SIZE
from spill013 import compare
from chassis014 import build

MOUNT_DEPS = FIELD_DEPS + ['tools/anchors012.py','tools/fit012.py','tools/asset011.py',
                           'tools/chassis014.py','tools/spill013.py','tools/mount014.py']


def installed(layout):
    """Taper the generic nose and tuck the outer hems into this scan's bumper envelope."""
    p = build(layout)
    body = p[:,19]==1
    v = p[body,:3].copy()
    x,y,z = v.T
    t = np.clip((x-1.78)/.59,0,1)
    front = (.12+.35*y*y)
    w = np.clip((np.abs(y)-.61)/.21,0,1)
    middle = np.clip((1.17-np.abs(x))/.31,0,1)
    J = np.broadcast_to(np.eye(3),(len(v),3,3)).copy()
    J[:,0,0] -= front/.59*((x>1.78)&(x<2.37))
    J[:,0,1] = -.70*y*t
    J[:,2,0] = -.060*w*w*np.sign(x)/.31*((middle>0)&(middle<1))
    J[:,2,1] = .120*middle*w*np.sign(y)/.21*((w>0)&(w<1))
    v[:,0] -= t*front
    v[:,2] += .060*middle*w*w
    p[body,:3] = v
    C = p[body,3:12].reshape(-1,3,3)
    p[body,3:12] = (J @ C @ J.transpose(0,2,1)).reshape(-1,9)
    n = np.linalg.solve(J.transpose(0,2,1),p[body,12:15,None])[:,:,0]
    p[body,12:15] = n/np.linalg.norm(n,axis=1,keepdims=True)
    return p


def region(field,deg,cam,size=SIZE):
    R = np.asarray(field.poses[deg//3]['R'])
    rect = np.array([[x,y,-.48] for x,y in ((-.9,-.48),(-.9,.48),(.9,.48),(.9,-.48))])
    pts = project(to_scan(rect,field.layout) @ R.T,cam)
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillConvexPoly(mask,np.rint(pts).astype(np.int32),1)
    return mask.astype(bool)


def coverage(field,buf,deg,cam,size=SIZE):
    rgba,ids = buf
    part = field.r.p[ids,19]
    roi = region(field,deg,cam,size)
    selected = (part==1)&(rgba[:,:,3]>=.8)&(ids>=0)
    return dict(roi=int(roi.sum()),marked=int(selected[roi].sum()),fraction=float(selected[roi].mean()))


def test(out,scratch,scan):
    field = Field(scratch,scan)
    p = installed(field.layout)
    field.attach(p)
    rows = []
    for deg in ANGLES:
        a = field.render(deg,13)
        b = field.render(deg,14)
        row = compare(field,deg,a,b)
        if deg in (90,120):
            row.update(coverage(field,b,deg,camera()))
        for group,buf in [(13,a),(14,b)]:
            save(scratch/f'{group}-{deg}.png',studio(buf[0]))
        if deg in (0,90,120,180):
            save(out/f'pair-{deg}.jpg',board(studio(a[0]),studio(b[0]),
                 f'014   /   {deg:03} DEG    +    STRUCTURAL PROXY','01   CLEANED SCAN','02   WITH UNDERTRAY'))
        rows.append(row)
    gate = rows[0]['protected_mae']<=2 and min(r['fraction'] for r in rows if 'roi' in r)>=.90
    return dict(fixed_count=int((p[:,19]==1).sum()),main=rows,numeric_gate=gate,
                measured_underside=False)


if __name__=='__main__':
    run(14,test,MOUNT_DEPS)
