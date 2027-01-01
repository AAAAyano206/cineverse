"""Rear-camera wet asphalt. SI road coordinates, a separate shutter per depth."""
from road340 import Road, wrap, lift, blur, smooth, sat, CX,CY,FY,EYE,S,W,H,F,cv2,np,math
from mesh340 import state as reference
from contact342 import RAILS, yaw
SHUTTER=.79
# Road travel is the horizontal atlas axis. Keep the long filter parallel
# to the striping even where the projection turns diagonally through frame.
PX=124
PY=166
LENGTH=60
WIDTH=17
DX,DZ=.717,.697

def chase(f):
    m=reference(f)
    # The operator loses and recovers the front of the moving subject.
    # Change only the observer. World trajectory, strike time and yaw stay put.
    a=float(smooth((f+5)/24))
    b=float(smooth((f-14)/28))
    c=float(smooth((f-37)/39))
    m['yaw_cam']+=-.038+.047*a-.072*b+.045*c
    m['offset'][2]+=.113-.256*a+.253*b-.11*c
    return m

def pavement(im):
    rng=np.random.default_rng(34415)
    h,w=PY*WIDTH,PX*LENGTH
    def field(mx,my):
        return cv2.resize(rng.standard_normal((max(2,int(WIDTH/my)),max(2,int(LENGTH/mx))),dtype=F),
                          (w,h),interpolation=cv2.INTER_CUBIC)
    # Extract the aggregate of the original empty road. Keep only frequencies
    # smaller than a handspan. Clouds and reflected treetops have their own depth.
    grain=cv2.cvtColor(im[625:919,40:1475],cv2.COLOR_BGR2GRAY).astype(F)
    cut=grain-blur(grain,5,3)
    cut=cv2.copyMakeBorder(cut,0,h,0,w,cv2.BORDER_REFLECT_101)[:h,:w]
    long=np.arange(w,dtype=F)[None]/PX
    side=np.arange(h,dtype=F)[:,None]/PY
    small=field(.032,.027);water=field(1.18,.33)
    pools=field(.42,.16)*.47+water+.21*field(.12,.048)+.08*small
    beads=field(.08,.012)
    broken=field(.29,.09)
    chips=cut*.90+small*2.2+beads*2.1+broken*2.6+field(.6,.018)*1.95
    damp=smooth((pools+.36+cut*.009)/1.08)
    # Clear twin wheel paths. Never align these with the camera.
    for k in (1.14,2.97,4.93,6.78,8.76,10.59):
        r=side-k+.024*field(2.6,1.4)+.014*broken
        thin=np.exp(-((r/.115)**2))
        chips+=-thin*(8.3+water*2+small)+np.exp(-((r-.118)/.042)**2)*3.8
    # Repaired bitumen joints, including smaller branches dislodged from the main line.
    cracks=np.zeros((h,w),np.uint8)
    for k in (2.15,6.8,13.2,23.2,26.5,30.9,36.1,44.1):
        y=np.arange(0,h,6)
        x=k*PX+rng.uniform(-.15,.17)*y+np.cumsum(rng.normal(0,2.3,len(y)))
        verts=np.int32(np.column_stack((x,y)))
        cv2.polylines(cracks,[verts],False,190,3,cv2.LINE_AA)
        for i in rng.integers(0,len(y),12):
            branch=verts[i]+np.cumsum(rng.normal((rng.choice([-3.,3.]),4.),(3.,2.),(20,2)),axis=0)
            cv2.polylines(cracks,[branch.astype(np.int32)],False,130,1,cv2.LINE_AA)
    chips-=blur(cracks,.73,.63)*.18
    fine=chips*(.79-.19*damp)+water*3.75
    sheen=damp*.53+smooth((1.1+water+.18*beads)/2.7)*.47
    paint=np.zeros((h,w),F)
    for k in (2.06,5.87,9.68):
        r=abs(side-k+.004*small+.003*broken)
        band=smooth((.084-r)/.011)
        dist=np.abs((long+.38+4.5)%9.-4.5)
        dash=smooth((1.55-dist+.013*small+.02*broken)/.027)
        paint+=band*dash
    paint*=sat(.73+.06*small+.088*broken+.07*beads+.010*cut-.46*smooth((-pools-1.09)/.58))
    return cv2.merge([fine,sheen,paint])

def parallax(x,y,m):
    a=m['yaw_cam'];co,si=F(math.cos(a)),F(math.sin(a))
    u=(x-CX)/FY;v=(y-CY)/FY
    xp=co*u+si;zp=co-si*u
    bx=CX+xp*FY/zp;by=CY+v*FY/zp
    tx=m['travel']*DX-m['offset'][0];tz=m['travel']*DZ-m['offset'][2]
    d=EYE/np.maximum(v,.027)
    rx=xp*d+tx;rz=zp*d+tz
    return bx,by,DX*rx+DZ*rz,DZ*rx-DX*rz,tx,tz,d

def bands(im):
    # Unroll the wall. Add recessed expansion joints, reflectors and a wet toe.
    yy,xx=np.indices((144,1672),dtype=F)
    wall=wrap(im,xx,197.-.018*xx+(yy/143.)*(119.-.052*xx))
    wall=wall.astype(F)
    for x in (277,723,1115,1443):
        wall[:,x:x+5]*=.66
        wall[:,x+5:x+7]*=1.18
        y=43
        cv2.rectangle(wall,(x+14,y),(x+30,y+17),(29,31,33),-1)
        cv2.rectangle(wall,(x+16,y+2),(x+28,y+13),(72,160,228),-1)
        cv2.line(wall,(x+16,y+2),(x+28,y+2),(174,216,245),2)
    wall*=1.-.44*smooth((yy-121)/20.)[...,None]
    wall[2:5]*=1.32
    return wall.clip(0,255).astype('uint8')

def seamless(img):
    # Cross-dissolve the overlapping ends off-line in rectified coordinates.
    # Wrap by the resulting period instead of reflecting the direction of travel.
    pad=238
    y=np.arange(len(img),dtype=F)[:,None]
    x=np.arange(pad,dtype=F)[None,:]
    # Break up the join through the canopy instead of making a vertical seam.
    t=smooth((x-pad*.30+19.*np.sin(y*.041)+11.*np.sin(y*.15))/(.40*pad))[...,None]
    out=img[:,pad:].copy()
    out[:,-pad:]=np.rint(out[:,-pad:]*(1.-t)+img[:,:pad]*t).astype('uint8')
    return out

def strip(x,tx,tz,depth):
    # Parameterize a band parallel to the road by distance along its length.
    # The Jacobian must stay positive even when the camera travels farther
    # than the band's perpendicular distance.
    u=(x-CX)/FY
    denom=DX-DZ*u
    t=(DX*tx+DZ*tz)/(DX*DX+DZ*DZ)
    return CX+FY*(-DX/DZ*np.log(denom/DX)+t*DX/depth)

def span(m,z):
    return FY*S*SHUTTER*m['v']/24.*DX/z

def parallel_filter(img,width):
    # Two boxes give a trapezoidal temporal aperture with no separated ghosts.
    if width<1:return img
    margin=int(width+4)
    img=cv2.copyMakeBorder(img,0,0,margin,margin,cv2.BORDER_WRAP)
    for k in (.72,.28):
        n=1+2*int(width*k*.5+.5)
        if n>1:img=cv2.blur(img,(n,1))
    return img[:,margin:-margin]

class WetRoad(Road):
    def __init__(self):
        super().__init__()
        self.material=pavement(self.im)
        self.wall=seamless(bands(self.im))
        y,x=np.indices((205,1672),dtype=F)
        self.canopy=seamless(wrap(self.im,x,y-8.-.018*x))
        self.mip=cv2.resize(self.material,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA)
        self.base=blur(self.im,15.,8.)
        self.safe*=.73
        self.yy,self.xx=np.indices((H,W),dtype=F)
        self.yy/=S;self.xx/=S

    def render(self,m):
        bx,by,l,s,tx,tz,d=parallax(self.xx,self.yy,m)
        rail=197.-.018*bx
        seam=316.-.070*bx
        # Trees and concrete have different path lengths and rates of parallax.
        tall=265
        sky=np.s_[:tall,:]
        tree_depth,wall_depth=25.,12.4
        xr=strip(bx[sky],tx,tz,tree_depth)
        forest=wrap(parallel_filter(self.canopy,span(m,tree_depth)/S*1.71),
                    xr,np.clip(by[sky]-rail[sky]+205.,1.,203.),cv2.BORDER_WRAP)
        vx=strip(bx[sky],tx,tz,wall_depth)
        vy=143*(by[sky]-rail[sky])/(seam[sky]-rail[sky])
        wall=wrap(parallel_filter(self.wall,span(m,wall_depth)/S*1.26),vx,
                  np.clip(vy,.01,142.99),cv2.BORDER_WRAP)
        join=smooth((by[sky]-rail[sky]+.65)/1.9)[...,None]
        far=forest*(1.-join)+wall*join
        # Anisotropic exposure integrated in metres before perspective sampling.
        width=PX*SHUTTER*m['v']/24
        tex=wrap(parallel_filter(self.material,width),PX*l,-PY*s,cv2.BORDER_WRAP)
        sub=wrap(parallel_filter(self.mip,width*.25),PX*l*.25-.375,-PY*s*.25-.375,cv2.BORDER_WRAP)
        tex+=(sub-tex)*smooth((d-4.9)/5.2)[...,None]
        grit,rain,paint=cv2.split(tex)
        paint*=smooth((12.+s)/1.7)*smooth((-s+.1)/.5)
        rain=.5+(rain-.5)*(.22+.78*smooth((10.-d)/5.))
        sharp=smooth((16.-d)/10.)
        grit*=.25+.75*sharp
        # Wet glints from the sky and the receding dark trees, broken by puddles.
        u=bx*.95+45.+(tx-tz*(bx-CX)/FY)*FY/32.
        # Vary primarily the treetop pattern, retaining the bright right sky.
        base=wrap(self.base,bx*.96+32.,np.maximum(seam+34.,by)).astype(F)
        scape=wrap(self.base,u,np.maximum(seam+32.,by*.91+35.)).astype(F)
        shade=.65*base+.35*scape
        shade*=np.array([.88,.867,.842],F)
        lit=.62+.38*smooth((bx-90.)/1270.)
        shade+=(grit+lit*((rain-.5)*21.+5.2))[...,None]
        # A finer mist at distance and a dark gutter below the wall.
        shade*=(1.-.40*smooth((12.-(by-seam))/10.))[...,None]
        paint=np.maximum(paint,smooth((6.8-abs(by-seam-29.)+.10*grit)/3.6)*.55)
        shade+=(221.-shade)*paint[...,None]
        # Two rails scour wet asphalt, visible only downstream of the roof.
        # Small amber-black streaks pick up bare aggregate along displaced water.
        pivot=np.array([-.457,0.,4.695])
        for i,(x,z,*_) in enumerate(RAILS):
            x,_,z=(np.array([x,0.,z])-pivot)@yaw(m['yaw'])+pivot
            trail=m['travel']*(DX*DX+DZ*DZ)+DX*x+DZ*z-l
            sd=s-(DZ*x-DX*z)
            fade=smooth((trail+.06)/.22)*smooth((6.-trail)/4.)
            marks=-16.*np.exp(-(sd/.063)**2)+11.*np.exp(-((sd+.09)/.023)**2)
            marks+=19.*np.exp(-((sd-.018+.00056*grit)/.009)**2)
            shade+=(fade*marks*(.84+.033*grit))[...,None]
        edge=smooth((by[sky]-seam[sky]+1.3)/2.6)[...,None]
        shade[sky]=far*(1.-edge)+shade[sky]*edge
        shade[:365]=blur(shade[:365],.50,.64)
        return np.clip(shade,0,255).astype('uint8'),(grit*.75+10.*(rain-.5)).astype(F)
