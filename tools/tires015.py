"""Local wheel substitution: keep the original captured hub faces, bound the shoulder."""
from trial012 import run, save
import numpy as np
import cv2

from asset011 import _Sampler, _xyz, TAU
from cloud011 import SIZE, camera, pack
from field013 import Field, studio, board, ANGLES, to_scan
from mount014 import installed, MOUNT_DEPS, project, coverage


def sidewalls(layout):
    s = _Sampler()
    track,r,h = (layout[k] for k in ('half_track','radius','hub_z'))
    for ax in layout['axles']:
        for sign in (-1,1):
            def shell(u,v):
                t = TAU*u
                q = r*(.610+.390*np.sin(v*np.pi*.5))
                shoulder = .075 + .028*np.sin(np.pi*(.22+.78*v))
                return _xyz(ax+q*np.cos(t),sign*(track+shoulder),h+q*np.sin(t))
            def tone(u,v,p):
                ring = .018*np.exp(-((v-.10)/.026)**2) + .015*np.exp(-((v-.62)/.021)**2)
                seam = .011*(np.cos(714*u+2*np.sin(49*u))>.76)*np.exp(-((v-.48)/.08)**2)
                y = (.085+ring+seam+.008*np.cos(41*v)+.008*np.sin(33*u))
                return _xyz(y*.96,y,1.045*y)
            def outward(p):
                return _xyz((p[...,0]-ax)*1.4,sign,(p[...,2]-h)*1.4)
            s.patch(shell,177,23,tone,2,.87,outward)
            def rim(u,v):
                t = TAU*u
                q = r*(.591+.037*v)
                return _xyz(ax+q*np.cos(t),sign*(track+.098+.006*np.sin(v*np.pi)),h+q*np.sin(t))
            # Preserve the uncovered steel front wheel on the -Y flank.
            color=(.16,.155,.15) if sign<0 and ax>0 else (.325,.335,.35)
            s.patch(rim,146,4,color,2,.4,(0,sign,0))
    return pack(s.result())


def wheels(field,p):
    """Return immutable alternatives. Source samples outside the wheel region are unchanged."""
    L = field.layout
    x,y,z = field.local.T
    dx = np.minimum(*[np.abs(x-a) for a in L['axles']])
    d = np.hypot(dx,z-L['hub_z'])
    track = L['half_track']
    wheel = (np.abs(np.abs(y)-track)<.235) & (d < L['radius']+.024)
    face = wheel & (d<.223) & (abs(y)>track+.014)
    keep = field.keep & (~wheel | face)
    scan = field.trimmed.copy()
    # Prevent widely supported face samples from spreading across the tread.
    local = np.asarray(L['R'])
    cov = local.T @ scan[face,3:12].reshape(-1,3,3) @ local
    limit = np.clip((.235-d[face])/2.6,.009,.055)
    scale = np.minimum(1.,np.stack((limit,limit*.40,limit),axis=1) /
                       np.sqrt(np.maximum(1e-16,cov.diagonal(axis1=1,axis2=2))))
    scan[face,3:12] = (local @ (cov*scale[:,:,None]*scale[:,None,:]) @ local.T).reshape(-1,9)
    parts = np.vstack((p,sidewalls(L)))
    return parts,keep,scan,dict(removed=int((field.keep & ~keep).sum()),face_kept=int((keep & face).sum()),
                                wheel_proxy=int((parts[:,19]==2).sum()))


def make(field):
    p=installed(field.layout)
    parts,keep,scan,summary=wheels(field,p)
    field.attach(parts)
    field.keep=keep
    field.trimmed=scan
    return summary


def centers(field,deg,cam,exterior=False):
    L = field.layout
    R = np.asarray(field.poses[deg//3]['R'])
    points = np.array([[ax,s*L['half_track'],L['hub_z']] for s in (1,-1) for ax in L['axles']])
    points = np.array(L['hubs']) if exterior else to_scan(points,L)
    pts = points @ R.T
    dist = (pts-cam[:3]) @ cam[9:12]
    return project(pts,cam),cam[12]/dist


def circles(field,deg,cam,faces=False,r=.4):
    xys,scale = centers(field,deg,cam,faces)
    y,x = np.indices(SIZE[::-1])
    return [((x-u)**2+(y-v)**2)<(r*s)**2 for (u,v),s in zip(xys,scale)]


def measure(field,deg,cam,left,right):
    a,b = left[0],right[0]
    masks=circles(field,deg,cam)
    roi = np.logical_or.reduce(masks)
    active = roi & (np.maximum(a[:,:,3],b[:,:,3])>=.5)
    imgs=[studio(x) for x in (a,b)]
    high=[int((np.ptp(x[active],axis=1)>90).sum()) for x in imgs]
    count=[int((x[roi,3]>=.8).sum()) for x in (a,b)]
    row=dict(deg=deg,high=high,opaque=count,relative_loss=1-count[1]/max(1,count[0]))
    if deg==0:
        diff=cv2.absdiff(*imgs)
        row['hub_mae']=[float(diff[m].mean()) for m in circles(field,deg,cam,True,.16)[:2]]
    if deg in (90,120):
        row['central_check']=coverage(field,right,deg,cam)
    return row


def test(out,scratch,scan):
    field=Field(scratch,scan)
    p=installed(field.layout)
    parts,keep,cloud,summary=wheels(field,p)
    field.attach(parts)
    rows=[]
    old_keep,old_cloud=field.keep,field.trimmed
    for deg in ANGLES:
        field.keep,field.trimmed=old_keep,old_cloud
        a=field.render(deg,14)
        field.keep,field.trimmed=keep,cloud
        b=field.render(deg,15)
        for g,buf in [(14,a),(15,b)]:
            save(scratch/f'{g}-{deg}.png',studio(buf[0]))
        rows.append(measure(field,deg,camera(),a,b))
        if deg in (0,45,90,180):
            save(out/f'pair-{deg}.jpg',board(studio(a[0]),studio(b[0]),f'015    /    {deg:03} DEG',
                 '01   FIXED PARTS','02   INNER WHEELS + TREAD'))
    totals=np.sum([row['high'] for row in rows[1:6]],axis=0).tolist()
    change=1-totals[1]/max(1,totals[0])
    gate=(totals[0]>0 and change>=.6 and max(i['relative_loss'] for i in rows[1:6])<=.1
          and max(rows[0]['hub_mae'])<=18)
    return dict(details=summary,main=rows,high_total=totals,relative_drop=change,numeric_gate=gate)


if __name__=='__main__':
    run(15,test,MOUNT_DEPS+['tools/tires015.py'])
