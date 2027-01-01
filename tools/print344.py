"""Re-project a leading/lagging chase camera into all drawing passes."""
from contextlib import contextmanager
import road340,print342
from mesh340 import np,F,uv,cam,H,W
from print342 import (ROOT,KEY,cv2,Take,Body,Vehicle,parts,build_raster,albedo,Shell)
from pavement344 import WetRoad,SHUTTER,chase,span
HOME344=ROOT/'.local/b344'

@contextmanager
def observer():
    # 342's solver is untouched. The camera is shared by the car, wet road,
    # depth shadows, and the rolling fragments inside this one print process.
    prior=road340.state,print342.state,print342.SHUTTER
    try:
        road340.state=print342.state=chase
        print342.SHUTTER=SHUTTER
        yield
    finally:
        road340.state,print342.state,print342.SHUTTER=prior

def exposed(parent):
    class MovingCar(parent):
        def draw(self,m,mirror=False):
            if mirror:return super().draw(m,True)
            # Original depth and mask for part occlusion. Never drag an
            # unassociated black RGB value across a bright road.
            col,a,z=Vehicle.draw(self,m)
            self.mask_now=a
            self.z=z
            f=m['time']*24
            if f>=84:
                self.span=0.
                return col,a,z
            def markers(t):
                view=chase(t)
                pts=self.xyz(view)[[30,45,125],[68,264,156]]
                return uv(cam(pts,view))+view['jitter']
            mid=markers(f)
            first,last=markers(f-SHUTTER/2),markers(f+SHUTTER/2)
            self.span=float(np.linalg.norm(last-first,axis=1).max())
            samples=2*int(np.ceil(.60*self.span))+1
            rgba=np.dstack((np.rint(col*a[...,None]),np.rint(a*255))).astype(np.uint8)
            alpha_z=z*(rgba[:,:,3].astype(F)/255)
            total=np.zeros(rgba.shape,np.uint16)
            depth=np.zeros_like(z)
            for j in range(samples):
                t=((j+.5)/samples-.5)*SHUTTER
                aff=cv2.getAffineTransform(mid,markers(f+t))
                total+=cv2.warpAffine(rgba,aff,(W,H))
                depth+=cv2.warpAffine(alpha_z,aff,(W,H))
            mass=total[...,3].astype(F)/255
            straight=np.rint(total[:,:,:3]/np.maximum(mass,.001)[...,None])
            mean=depth/np.maximum(mass,.001)
            assert np.all(mean[mass>.5*samples]>0)
            return straight.clip(0,255).astype(np.uint8),mass/samples,mean
    return MovingCar

class Chase(Take):
    def __init__(self,stock=False):
        if stock:
            car=Shell
        else:
            from damage344 import Anchored as Wreck
            car=Wreck
        self.road=WetRoad()
        src=cv2.imread(str(KEY))
        self.blue=exposed(car)(src,True)
        self.silver=Vehicle(src,False)
        self.bodies=[Body(self.blue,s) for s in parts()]
        self.blue.draw_part=build_raster(HOME344,ROOT)
        for body in self.bodies:body.albedo=albedo(body)

    def frame(self,f,fx):
        with observer():
            b,row=super().frame(f,fx)
            m=chase(f)
            row.update(play_s=f/36.,source_s=f/24.,yaw_camera_rad=m['yaw_cam'],
                       tree_filter_px=span(m,25)*1.71,wall_filter_px=span(m,12.4)*1.26)
            if hasattr(self.blue,'joints'):
                from damage344 import impact
                row['impact_water']=sum(impact(b,f,m,o,self.blue.mask_now) for o in self.bodies)
            return b,row
