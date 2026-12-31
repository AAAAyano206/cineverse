"""Compare the original capture and spatially bounded capture on both sides."""
from trial012 import BASE, run, read, require, save, sha
import cv2
import numpy as np

from field013 import Field, FIELD_DEPS, studio, board, ANGLES
from cloud011 import camera


def side(field, sign):
    size = (1120,640)
    layout = field.layout
    A = np.array(layout['R'])
    origin = np.array(layout['origin'])
    cam = camera(sign*90,0,size=size)
    cam[:3] = origin + A[:,1]*(sign*120.)
    cam[3:12] = (cam[3:12].reshape(3,3)@A.T).ravel()
    cam[12] = 120*200
    y,x = np.indices(size[::-1])
    X = (cam[13]-x)*sign/200
    Z = (cam[14]-y)/200
    ground = layout['hub_z']-layout['radius']
    low = Z < ground-.020
    disks = [(X-a)**2+(Z-layout['hub_z'])**2<(.75*layout['radius'])**2 for a in layout['axles']]
    views = []
    info = []
    for stage in (12,13):
        image,_ = field.render(0,stage,cam,size)
        alpha = image[:,:,3]
        info.append(dict(spill=float(alpha[low].sum(dtype=float)),core=[float(alpha[m].mean()) for m in disks]))
        views.append(studio(image)[235:535].copy())
    before,after = info
    change = 1-after['spill']/max(before['spill'],1.e-6)
    loss = max(a-b for a,b in zip(before['core'],after['core']))
    return views,dict(side=sign,before=before,after=after,spill_reduction=change,
                      max_core_loss=loss,gate=before['spill']>=10 and change>=.85 and loss<=.03)


def compare(field,degree,before,after):
    a,ids = before
    b,idx = after
    mask = (a[:,:,3]>=.8) & (ids>=0) & (ids<field.count)
    protected = mask & (field.local[np.clip(ids,0,field.count-1),2]>-.16)
    diff = cv2.absdiff(studio(a),studio(b))
    coverage = [int((t[:,:,3]>=.8).sum()) for t in (a,b)]
    return dict(deg=degree,opaque=coverage,loss=1-coverage[1]/coverage[0],
                protected=int(protected.sum()),
                protected_mae=float(diff[protected].mean()) if protected.any() else None)


def test(out,scratch,scan):
    field = Field(scratch,scan)
    before,after = [],[]
    info = []
    for sign in [1,-1]:
        (a,b),row = side(field,sign)
        before.append(a)
        after.append(b)
        info.append(row)
    pair = board(np.vstack(before),np.vstack(after),'013   /   BOTH SIDES    +    BODY FRAME',
                 '01   INPUT','02   BOUNDED SUPPORT')
    save(out/'sides.png',pair)
    rows, tiles = [],[]
    original = read(BASE/'research/011/screening.json')['prints']
    for deg in ANGLES:
        a,b = (field.render(deg,s) for s in (12,13))
        name=f'scan-{deg}.png'
        save(scratch/name,studio(a[0]))
        require(sha(scratch/name)==original[name],'original 011 projection')
        rows.append(compare(field,deg,a,b))
        tiles.append(np.hstack([cv2.resize(studio(buf),(432,276),interpolation=cv2.INTER_AREA)
                                for buf in (a[0],b[0])]))
    save(out/'angles.jpg',np.vstack(tiles))
    gate = all(i['gate'] for i in info) and rows[0]['protected_mae']<=2 and rows[0]['loss']<=.07
    return dict(cleanup=field.summary,side=info,main=rows,numeric_gate=gate)


if __name__=='__main__':
    run(13,test,FIELD_DEPS+['tools/spill013.py','research/011/screening.json'])
