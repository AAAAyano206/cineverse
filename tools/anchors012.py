"""Compare frozen hub marks against a lateral fit and the 011 unregistered proxy."""
from trial012 import BASE, run, read, require, save
import cv2
import numpy as np
from cloud011 import camera
from scan011 import Capture
from fit012 import fit
from render011 import label, INK, LIGHT, TEAL, GOLD


def project(xyz, cam):
    x,y,z = ((np.asarray(xyz)-cam[:3]) @ cam[3:12].reshape(3,3).T).T
    return np.column_stack([x/z,y/z])*cam[12]+cam[13:]


def test(out, scratch, scan):
    """Score two obliques and label four independent crops."""
    ref = read(BASE/'research/012/labels.json')
    layout = fit()
    size = tuple(ref['size'])
    capture = Capture(scratch,scan)
    template = [[x,y,-.393] for y in (.88,-.88) for x in (-1.40,1.39)]
    points = np.array(layout['hubs'])
    errors = {k:[] for k in ('direct','fitted','swap')}
    sheet = np.full((546,1216,3),INK,np.uint8)
    label(sheet,'012    /    HUB REGISTRATION',25,42,.86,LIGHT,2)
    label(sheet,'+  OBSERVED',590,40,.6,LIGHT,1)
    label(sheet,'O  DIRECT',808,40,.6,GOLD,2)
    label(sheet,'O  FITTED',1008,40,.6,TEAL,2)
    from trial012 import sha
    for side, (az,el) in enumerate(ref['az_el_deg']):
        cam = camera(az,el,size=size)
        buf,_ = capture.draw(np.eye(3),np.zeros(3),cam=cam,size=size)
        img = np.clip((buf[:,:,2::-1]+(1-buf[:,:,3:])*.9)*255+.5,0,255).astype('uint8')
        path = scratch/f'obs{az}.png'
        save(path,img)
        require(sha(path)==ref['image_sha256'][side],'reference frame')
        for i in (side*2,side*2+1):
            xy = np.array(ref['xy_px'][i])
            x,y = xy
            tile = img[y-110:y+110,x-100:x+100].copy()
            for key,pts,col,rad in [('direct',template,GOLD,7),('fitted',points,TEAL,5),
                                    ('swap',points[[1,0,3,2]],None,0)]:
                off = project(pts,cam)[i]-xy
                errors[key].append(float(np.linalg.norm(off)))
                if col:
                    cv2.circle(tile,tuple(np.rint(off+np.array([100,110])).astype(int)),rad,col,1,cv2.LINE_AA)
            cv2.drawMarker(tile,(100,110),(255,255,255),cv2.MARKER_CROSS,9,1,cv2.LINE_AA)
            x0=12+302*i
            sheet[78:397,x0:x0+290] = cv2.resize(tile,(290,319))
            label(sheet,ref['order'][i].upper(),x0+9,437,.64,LIGHT,2)
            label(sheet,f"{errors['direct'][-1]:.1f} px",x0+9,482,.78,GOLD,2)
            label(sheet,f"{errors['fitted'][-1]:.1f} px",x0+158,482,.78,TEAL,2)
    label(sheet,'CAMRY    /    NEEL GAJERA    +    CC BY 4.0       |       1728 x 1104   REPROJECTION',24,526,.54,LIGHT)
    save(out/'hubs.png',sheet)
    means = {k:float(np.mean(v)) for k,v in errors.items()}
    gain = 1-means['fitted']/means['direct']
    gate = (gain>=.4 and max(errors['fitted'])<=12 and min(errors['swap'])>12
            and .26<=layout['radius']<=.39 and points[0,1]>points[2,1] and points[0,0]<points[1,0])
    return dict(layout=layout,error_px=errors,mean_px=means,relative_gain=gain,
                pass_registration=bool(gate),same_scan_reprojection=True,real_measurement=False)


if __name__=='__main__':
    run(12,test,['tools/anchors012.py','tools/fit012.py','research/012/labels.json'])
