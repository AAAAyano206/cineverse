"""Exposure and depth compositing for the 342 tracking shot."""
from road340 import *
from contact342 import *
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
    def texture(self,m):
        tex=super().texture(m)
        # The lens leaves a chipped recess and the tungsten reflector behind.
        loss=float(smooth((m['time']*24-21.)/2.5))
        if loss:
            roi=tex[649:702,470:555]
            holes=matte(roi.shape[:2],[(10,7),(35,12),(59,11),(68,21),(54,39),(15,33)],1.4)
            roi[:]=(roi*(1.-.69*holes[...,None]*loss)).astype('uint8')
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

def surface(body):
    # Bent, torn-channel profiles inside the collision envelope. Front and back
    # colors differ, the broken ends expose unpainted material.
    k=body.kind
    rim=[(-.50,-.22),(-.42,-.49),(-.29,-.42),(.27,-.49),(.5,-.31),(.42,.06),(.48,.32),(.21,.49),(-.39,.32),(-.45,.12)]
    if k==3:rim=[(-.5,-.42),(.48,-.12),(.17,.48),(-.38,.20)]
    n=len(rim)
    a=np.array([[x,y,z] for z in [-.5,.5] for x,y in rim])
    faces=[(list(range(n)),0),(list(range(n,2*n)),1)]
    for i in range(n):
        j=(i+1)%n;faces.append(([i,j,n+j,n+i],2+i%3))
    if k!=3:
        for z in (-.5,.5):
            for r,u in [(-.25,.13),(.12,.065)]:
                j=len(a)
                a=np.vstack((a,[[-.38,r,z],[.34,r-.07,z],[.37,r+u-.07,z],[-.39,r+u,z]]))
                faces.append(([j,j+1,j+2,j+3],5 if r<0 else 6))
    return a*body.dim,faces
COLORS=[
 [(78,75,72),(44,40,37),(135,126,115),(40,35,31),(94,90,86),(166,161,158),(20,19,17)],
 [(50,40,32),(20,18,16),(98,90,82),(30,27,22),(59,50,45),(92,82,76),(18,15,13)],
 [(22,23,129),(27,28,66),(37,51,164),(19,20,67),(44,34,49),(99,103,233),(16,18,56)],
 [(127,119,97),(40,47,41),(205,201,178),(47,52,53),(113,106,89)]]
def parts_pass(b,car,body,f):
    p=body.pose(f)
    if p is None:return
    m=state(f);c,r=p
    view=project(c,m)
    if view[2]<.65:return
    x,y=uv(view)
    if y>H+210 or x<-220 or x>W+220:return
    # The attached trim is embedded in the source texture. Expose the
    # backing faces and full shadow as the clip tears away from that surface.
    reveal=.105+.895*float(smooth((f-body.birth+1.6)/3.))
    verts,faces=body.geom
    def sample(t):
        a=state(t);o,R=body.pose(t)
        q=project(verts@R+o,a)
        return uv(q)+a['jitter'],q,R
    a=max(f-SHUTTER*.5,body.birth if body.kind==3 else 0)
    e=f+SHUTTER*.5
    first,_,_=sample(a);last,_,_=sample(e)
    span=float(np.max(np.linalg.norm(first-last,axis=1)))
    taps=int(np.clip(1+span*.9,2,19))
    lo,hi=np.vstack([first,last]).min(0),np.vstack([first,last]).max(0)
    x0,y0=np.maximum(0,np.floor(lo-4)).astype(int)
    x1,y1=np.minimum([W,H],np.ceil(hi+4)).astype(int)
    if x1<=x0 or y1<=y0:return
    # Shadow projects the whole footprint, the wet echo is below it.
    floor=verts@r+c;mirror=floor.copy()
    mirror[:,1]=2*EYE-floor[:,1];floor[:,1]=EYE
    fp=uv(project(floor,m));ref=uv(project(mirror,m))
    lower=np.maximum(0,np.floor(np.minimum(fp.min(0),ref.min(0))-18)).astype(int)
    upper=np.minimum([W,H],np.ceil(np.maximum(fp.max(0),ref.max(0))+18)).astype(int)
    l,t=lower;w,h=upper-lower
    if w>0 and h>0:
        shade=np.zeros((h,w),np.uint8);echo=shade.copy()
        for buf,points in [(shade,fp),(echo,ref)]:
            cv2.fillConvexPoly(buf,cv2.convexHull(np.int32(points-lower)),255,cv2.LINE_AA)
        roi=np.s_[t:t+h,l:l+w]
        clear=reveal*(1-car.mask_now[roi])/255.
        amount=.49*blur(shade,2.+(EYE-c[1])*12,2.6+(EYE-c[1])*8)*clear
        refl=.35*blur(echo,2.1,6.1)*clear
        tint=np.array(COLORS[body.kind][0])*.76
        b[roi]=np.uint8(b[roi]*(1.-amount-refl)[...,None]+tint*refl[...,None])
    crop=np.s_[y0:y1,x0:x1]
    acc=np.zeros((y1-y0,x1-x0,4),np.uint16)
    base=np.zeros_like(acc,dtype=np.uint8)
    for t in np.linspace(a,e,taps):
        xy,points,R=sample(t)
        px=np.rint((xy-[x0,y0])*16).astype(np.int32)
        base.fill(0)
        # Face painter's order. Ridge overlays are coplanar with their panel.
        light=.78+.42*abs(R[0,1])+.32*max(0.,R[2,2])**12
        z=points[:,2]
        for ix,n in sorted(faces,key=lambda pair:-sum(z[j] for j in pair[0])/len(pair[0])+(1 if pair[1]>4 else 0)):
            if n>4 and np.mean(z[ix])>view[2]+.023:continue
            rgb=COLORS[body.kind][n]
            color=tuple(min(247,int(v*light)) for v in rgb)+(255,)
            cv2.fillPoly(base,[px[ix]],color,cv2.LINE_AA,4)
        acc+=base
    alpha=acc[:,:,3].astype(F)/(255*taps)
    vis=np.where(car.z[crop]>1/view[2],1-car.mask_now[crop],1.)
    vis*=reveal
    if body.kind==3:vis*=.83
    coverage=vis*alpha
    # Accumulated colors already include per-sample coverage.
    b[crop]=np.clip(b[crop]*(1-coverage[...,None])+acc[:,:,:3]*(vis/taps)[...,None],0,255).astype('uint8')
    return [body.name,round(span,2),int((coverage>.2).sum()),round(float(EYE-c[1]),5),taps]
class Take(Scene):
    def __init__(self):
        self.road=Deck();src=cv2.imread(str(KEY))
        self.blue=Shell(src,True);self.silver=Vehicle(src,False)
        self.bodies=[Body(self.blue,s) for s in parts()]
        for body in self.bodies:body.geom=surface(body)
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
