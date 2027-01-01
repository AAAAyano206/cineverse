"""Exposure and depth compositing for the 342 tracking shot."""
from road340 import *
from contact342 import *
from skin342 import build_raster,albedo
SHUTTER=.38   # fraction of a 24 Hz period
class Deck(Road):
    def render(self,m):
        img,tex=super().render(m)
        k=m['v']*SHUTTER/24
        if k==0:return img,tex
        u=(self.x-CX)/FY;v=(self.y-CY)/FY
        d=np.maximum(v,.06)/EYE
        dx=FY*S*k*d*(.717-.697*u);dy=-FY*S*k*d*.697*v
        x,y=self.x*S-.5,self.y*S-.5
        taps=[img]
        for t in (-.5,-.375,-.25,-.125,.125,.25,.375,.5):
            taps.append(wrap(img,lift(x+t*dx),lift(y+t*dy)))
        return (sum(frame.astype(np.uint16) for frame in taps)//len(taps)).astype('uint8'),tex

class Shell(Vehicle):
    def xyz(self,m):
        p=super().xyz(m)
        t=idx(m['time']*24)
        p[...,1]=solve(self.points[...,1],self.points[...,2],self.points[...,0],t)
        return p
    # Each line follows an existing chipped window surround, sill or light.
    tears=[
        (5,[(940,673),(965,665),(977,657),(1003,651),(1039,633)],9),
        (12,[(1113,562),(1130,561),(1143,550),(1165,533),(1174,529)],17),
        (22,[(483,656),(509,666),(522,664),(545,666)],23),
        (32,[(848,711),(867,705),(880,696),(894,691),(905,676)],10),
        (47,[(796,719),(812,714),(828,717),(842,708)],7)]
    def texture(self,m):
        tex=super().texture(m)
        for frame,outline,width in self.tears:
            loss=float(smooth((m['time']*24-frame+.3)/1.6))
            if not loss:continue
            poly=np.array(outline,np.int32)
            ox,oy=poly.min(0)-width
            ex,ey=poly.max(0)+width
            patch=tex[oy:ey,ox:ex]
            local=poly-[ox,oy]
            line=np.zeros(patch.shape[:2],np.uint8)
            cv2.polylines(line,[np.int32(local)],False,255,width,cv2.LINE_AA)
            weight=cv2.GaussianBlur(line,(0,0),.73).astype(F)*(loss/255.)
            # Split painted lip, short fresh aluminium nicks, exposed dark void.
            wear=patch*.19+np.array([7.,6.,5.])
            for i,(x,y) in enumerate(local[1:-1]):
                cv2.line(wear,(int(x)-4,int(y)-width//2),(int(x)+2,int(y)-width//2-3),
                         (106,103,95) if i%2 else (71,69,65),1,cv2.LINE_AA)
                cv2.circle(wear,(int(x)+1,int(y)),2,(11,9,8),-1)
            patch[:]=np.uint8(patch+(wear-patch)*weight[...,None])
        return tex
    def draw(self,m,mirror=False):
        col,alpha,z=super().draw(m,mirror)
        if mirror:return col,alpha,z
        f=m['time']*24
        self.mask_now=alpha;self.z=z
        # Measured pose-to-pose image velocities of three points on this mesh.
        if f>=84:self.span=0.;return col,alpha,z
        def markers(t):
            a=state(t)
            p=self.xyz(a)[[30,45,125],[68,264,156]]
            return uv(cam(p,a))+a['jitter']
        start,end=markers(f-SHUTTER/2),markers(f+SHUTTER/2)
        self.span=float(np.max(np.linalg.norm(end-start,axis=1)))
        delta=(end-start)*.5
        mid=markers(f)
        # Integrate color and coverage. Upper and lower corners move differently.
        layer=np.dstack((col,np.rint(alpha*255).astype('uint8')))
        for t in (-1.,1.):
            a=cv2.getAffineTransform(mid,mid+t*delta)
            off=cv2.warpAffine(layer,a,(W,H))
            layer0=off.astype(np.uint16) if t<0 else layer0+off
        layer=((layer0+layer+1)//3).astype('uint8')
        return layer[:,:,:3],layer[:,:,3].astype(F)/255,z

def parts_pass(b,car,body,f):
    # Prior to detachment, keep the photographed trim and avoid drawing any
    # duplicate proxy on top of the door skin. Glass also starts at release.
    if f<body.birth:return
    c,r=body.pose(f);m=state(f)
    view=project(c,m)
    if view[2]<.65:return
    x,y=uv(view)
    if y>H+210 or x<-220 or x>W+220:return
    verts,faces=body.geom
    def sample(t):
        a=state(t);o,R=body.pose(t)
        world=verts@R+o
        q=project(world,a)
        return uv(q)+a['jitter'],q,world,a
    a=max(f-SHUTTER*.5,body.birth)
    e=f+SHUTTER*.5
    first=sample(a)[0];last=sample(e)[0]
    span=float(np.max(np.linalg.norm(first-last,axis=1)))
    taps=int(np.clip(3+span*1.18,3,29))
    bounds=np.vstack([first,last])
    x0,y0=np.maximum(0,np.floor(bounds.min(0)-5)).astype(int)
    x1,y1=np.minimum([W,H],np.ceil(bounds.max(0)+5)).astype(int)
    if x1<=x0 or y1<=y0:return
    crop=np.s_[y0:y1,x0:x1]
    h,w=y1-y0,x1-x0
    acc=np.zeros((h,w,4),F)
    base=np.zeros((h*2,w*2,4),np.uint8)
    depth=np.zeros((h*2,w*2),F)
    # Registered occlusion at double resolution, including the exposure jitter.
    shift=np.array([[1.,0.,m['jitter'][0]-x0],[0.,1.,m['jitter'][1]-y0]],F)
    def match(arr):return cv2.resize(cv2.warpAffine(arr,shift,(w,h)),(w*2,h*2))
    car_mask=match(car.mask_now)
    car_depth=match(car.z)
    edge=body.kind!=2 and f<body.birth+4
    reflection=[]
    for t in np.linspace(a,e,taps):
        xy,points,world,ms=sample(t)
        v=np.ascontiguousarray(np.column_stack(((xy-[x0,y0])*2+.5,points[:,2],points,body.albedo)),F)
        assert v.shape[1]==8 and points[:,2].min()>.1
        base.fill(0);depth.fill(0)
        car.draw_part(v.ctypes.data,faces.ctypes.data,len(faces),body.kind,car.tex.ctypes.data,
                      car.tex.shape[1],h*2,w*2,base.ctypes.data,depth.ctypes.data)
        visibility=1.-car_mask*(car_depth>depth)
        if edge:
            # Initially the bent strip emerges from behind the broken lip.
            clear=float(smooth((t-body.birth-.6)/3.2))
            visibility=np.minimum(visibility,1.-car_mask*(1.-clear))
        acc+=cv2.resize(base.astype(F)*visibility[...,None],(w,h),interpolation=cv2.INTER_AREA)
        floor=world.copy();mirror=world.copy()
        floor[:,1]=EYE;mirror[:,1]=2*EYE-world[:,1]
        fp=uv(project(floor,ms))+ms['jitter']
        ref=uv(project(mirror,ms))+ms['jitter']
        reflection.append((fp,ref,EYE-world[:,1]))
    # Ground echo and footprint follow the same shutter. Near the support
    # corner, add a narrow contact core, separate from the broad soft shadow.
    both=np.vstack([p for fp,ref,_ in reflection for p in (fp,ref)])
    lower=np.maximum(0,np.floor(both.min(0)-20)).astype(int)
    upper=np.minimum([W,H],np.ceil(both.max(0)+20)).astype(int)
    l,t=lower;rw,rh=upper-lower
    if rw>0 and rh>0:
        roi=np.s_[t:t+rh,l:l+rw]
        shadow,echo,core=np.zeros((3,rh,rw),F)
        tmp=np.zeros((rh,rw),np.uint8)
        for fp,ref,alt in reflection:
            for buf,pts in [(shadow,fp),(echo,ref)]:
                tmp.fill(0)
                cv2.fillConvexPoly(tmp,cv2.convexHull(np.int32(np.rint((pts-lower)*8))),255,cv2.LINE_AA,3)
                buf+=tmp
            gap=max(0.,float(alt.min()))
            if gap<.034:
                tmp.fill(0)
                pts=fp[alt<gap+.018]-lower
                path=cv2.convexHull(np.int32(np.rint(pts*8)))
                cv2.fillConvexPoly(tmp,path,255,cv2.LINE_AA,3)
                cv2.polylines(tmp,[path],True,255,2,cv2.LINE_AA,3)
                core+=tmp*(1.-gap/.034)
        reveal=float(smooth((f-body.birth+.6)/1.6))
        clear=reveal*(1.-car.mask_now[roi])/(255.*taps)
        softness=2.2+max(0.,EYE-c[1])*20.
        amount=(.37*blur(shadow,softness,softness*.79)+.55*blur(core,.92,.72))*clear
        refl=.33*blur(echo,2.35,5.1)*clear
        tint=np.array([[54,52,49],[30,26,22],[19,20,84],[59,56,51]])[body.kind]
        b[roi]=np.clip(b[roi]*(1.-amount[...,None])*(1.-refl[...,None])+tint*refl[...,None],0,255).astype('uint8')
    # A slight lens PSF, shared by coverage and color. No unpremultiplied halo.
    gain=(.62 if body.kind==3 else 1.)*min(1.,f-body.birth+.53)
    acc=cv2.GaussianBlur(acc,(0,0),.69+min(.54,span*.018))*(gain/taps)
    alpha=acc[:,:,3]/255.
    b[crop]=np.clip(b[crop]*(1.-alpha[...,None])+acc[:,:,:3],0,255).astype('uint8')
    return [body.name,round(span,2),int((alpha>.2).sum()),round(float(EYE-c[1]),5),taps]

class Take(Scene):
    def __init__(self):
        self.road=Deck();src=cv2.imread(str(KEY))
        self.blue=Shell(src,True);self.silver=Vehicle(src,False)
        self.bodies=[Body(self.blue,s) for s in parts()]
        self.blue.draw_part=build_raster(ROOT/'.local/b342',ROOT)
        for body in self.bodies:body.albedo=albedo(body)
    def frame(self,f,fx):
        b,row=super().frame(f,fx)
        m=state(f)
        view=[]
        for obj in self.bodies:
            p=obj.pose(f)
            if p is not None:view.append((project(p[0],m)[2],obj))
        # World depth determines the far-to-near object order.
        readings=[]
        for _,body in sorted(view,key=lambda pair:-pair[0]):
            r=parts_pass(b,self.blue,body,f)
            if r:readings.append(r)
        row.update(roof=LOAD[idx(f)].tolist(),shell_span_px=self.blue.span,
                   parts=readings,deck_near_span_px=m['v']*SHUTTER/24*FY*S*.717/4.5)
        return b,row
