"""Moving wet-road plane, ranging walls, mirror pass and track lighting."""
from mesh340 import *
REF=PUB/'clean.png'
def blur(a,x,y):
    return cv2.GaussianBlur(a,(0,0),x,sigmaY=y)
def lift(a,w=W,h=H):return cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR)
def wrap(a,x,y,mode=cv2.BORDER_REFLECT_101):
    return cv2.remap(a,np.asarray(x,F),np.asarray(y,F),cv2.INTER_LINEAR,borderMode=mode)

class Road:
    def __init__(self):
        self.im=cv2.imread(str(REF))
        y,x=np.indices((H//2,W//2),dtype=F)
        x=(x*2+.5)/S;y=(y*2+.5)/S
        self.x=x;self.y=y
        self.tree=self.im[:205]
        self.base=blur(self.im,24.,18.)
        grain=F(cv2.cvtColor(self.im[525:923,425:1440],cv2.COLOR_BGR2GRAY))
        self.grit=grain-blur(grain,7.,6.)
        rng=np.random.default_rng(523)
        self.grit+=rng.normal(0,2.1,grain.shape).astype(F)
        self.safe=np.random.default_rng(9024).normal(0,1.25,(H,W)).astype(F)

    def render(self,m):
        # Ground-plane intersection for every ray. Rain sheen, lane paint,
        # near asphalt and the concrete parapet have separate depth.
        x,y=self.x,self.y
        a=m['yaw_cam'];co,si=F(math.cos(a)),F(math.sin(a))
        u=(x-CX)/FY;v=(y-CY)/FY
        xp=co*u+si;zp=co-si*u
        baseX=CX+xp*FY/zp;baseY=CY+v*FY/zp
        tx=m['travel']*.717-m['offset'][0];tz=m['travel']*.697-m['offset'][2]
        d=EYE/np.maximum(v,.025)
        rx=xp*d+tx;rz=zp*d+tz
        long=.717*rx+.697*rz
        side=.697*rx-.717*rz
        # Receding wall and receding treeline. Translate samples along each
        # band at the distance of that band, keeping the horizon stable.
        seam=321.-.070*baseX;rail=197.-.018*baseX
        edge=smooth((baseY-rail+2.)/4.)[...,None]
        wall_start=smooth((baseY-seam+3.)/6.)[...,None]
        ux=baseX+.86*FY*(tx-tz*(baseX-CX)/FY)/53.
        fold=1671.-np.abs(np.mod(ux,3342.)-1671.)
        forest=wrap(self.im,fold,baseY+.018*(baseX-fold))
        gx=baseX+FY*(tx-tz*(baseX-CX)/FY)*np.maximum(.012,(seam-CY)/DEPTH)
        gx=1671.-np.abs(np.mod(gx,3342.)-1671.)
        gy=(baseY-rail)/(seam-rail)
        gy=197.-.018*gx+gy*(124.-.052*gx)
        wall=wrap(self.im,gx,gy)
        k=m['v']/14.
        far=blur(forest, .37+3.2*k,.45)*(1.-edge)+blur(wall,.43+6.4*k,.64)*edge
        # Broad reflection field, varied by the reflected environmental strip.
        tile=F(wrap(self.base,baseX*.94+42.,np.maximum(seam+38.,baseY)))
        texture=wrap(blur(self.grit,.42+6.6*k,.34+.59*k),long*128,side*134)
        mottled=wrap(self.grit,long*6.,side*11.)*.18
        deck=tile*(1.-.062*np.sin(.54*long+.18*side))[...,None]
        deck+=(texture*.75+mottled)[...,None]
        white=np.zeros_like(long)
        for center in (-2.06,-5.87,-9.68):
            r=np.abs(side-center)
            stripe=smooth((.085-r)/(.013+.0065*d))
            pulse=(long+.38)%9.
            fringe=.042+.18*k+.006*d
            visible=smooth((1.59-np.minimum(9.-pulse,pulse))/fringe)
            white+=stripe*visible
        # Damp road under the barrier.
        white=np.maximum(white,smooth((.045-np.abs(baseY-seam-23.)*.0065)/.029)*.58)
        deck+=sat(white)[...,None]*(229.-deck)*.81
        result=far*(1.-wall_start)+deck*wall_start
        return lift(result.clip(0,255).astype(np.uint8)),lift(texture)

def street_reflection(b,layer,matte,tex,m,amount):
    # Mirrored 3D surface, convolved by small ripples. Integrate premultiplied
    # RGB, avoiding an outline when the proxy is occluded by its own shell.
    h,w=H//2,W//2
    a=lift(matte,w,h)
    c=lift(layer,w,h).astype(F)
    mg=lift(tex,w,h)
    y,x=np.indices((h,w),dtype=F)
    u=x+mg*.30+np.sin(y*.49+x*.31)*1.1
    v=y+mg*.18
    echo=blur(wrap(c*a[...,None],u,v),3.0,7.0)
    support=blur(wrap(a,u,v),3.,7.)
    k=amount*np.clip(.93+mg*.028,.55,1.1)
    delta=(echo*.94-lift(b,w,h).astype(F)*support[...,None])*k[...,None]
    return (F(b)+lift(delta)).clip(0,255).astype('uint8')

def shade(b,m,p,scale,silver=False):
    h,w=H//2,W//2;y,x=np.indices((h,w),dtype=F)
    x=(2*x-p[0])/scale;y=(2*y-p[1])/scale
    if silver:
        shadow=np.exp(-.5*((x/100.)**2+((y+.065*x+8)/16.)**2))*.54
    else:
        # Contact darkening about the roof and a softer shadow cast by the trunk.
        x1=(x-29.);a=.94*x1-.34*y;c=.34*x1+.94*y
        shadow=.54*np.exp(-.5*((a/178.)**2+((c-4.)/19.)**2))
        shadow+=.51*np.exp(-.5*(((x+94.)/405.)**2+((y+.12*x+38.)/73.)**2))
    return (b*(1.-lift(np.minimum(.91,shadow)))[...,None]).clip(0,255).astype('uint8')

def loaded_edge(b,mask,center,scale,tex,m):
    # The pinched rear corner and the bent side rail sit at different
    # image heights. Follow their projected lower contour, leaving the
    # overhanging trunk clear. Measure the water lip normal to that edge.
    x0,x1=max(0,int(center[0]-192*scale)),min(W,int(center[0]+395*scale))
    y0,y1=max(0,int(center[1]-154*scale)),min(H,int(center[1]+56*scale))
    bottom=H-1-np.argmax(mask[::-1,x0:x1]>.53,axis=0)
    x=(np.arange(x0,x1,dtype=F)-center[0])/scale
    y=(np.arange(y0,y1,dtype=F)[:,None]-bottom)/scale
    foot=np.exp(-.5*((x+9)/69.)**2)+.85*np.exp(-.5*((x-191)/76.)**2)
    pressure=foot*smooth((x+185.)/80.)*smooth((380.-x)/85.)
    grit=tex[y0:y1,x0:x1]
    occl=.82*np.exp(-np.maximum(y,0.)/5.4)*pressure
    speed=m['v']/14.
    water=np.exp(-((y-6.-.12*grit-2.*np.sin(x*.07))/1.65)**2)*pressure
    glint=water*(17.+speed*28.)*np.clip(.61+.074*grit,.04,1.15)
    roi=b[y0:y1,x0:x1]
    roi[:]=np.clip(roi*(1.-occl[...,None])+glint[...,None],0,255).astype('uint8')

def wet_air(b,f,center,scale,mask,fx):
    # Diffuse the achromatic portion of the splashes before compositing.
    # Outside the silhouette the narrower pass retains a few sharp drops.
    if f>=84:return
    base=b.copy()
    fx.apply(b,f,center,scale,mask)
    y0=max(0,int(center[1]-396*scale))
    x1=min(W,int(center[0]+330*scale))
    out=b[y0:,:x1]
    visible=1.-mask[y0:,:x1]
    light=np.minimum.reduce(cv2.subtract(out,base[y0:,:x1]),axis=2).astype(F)
    cloud=blur(light,8.3,3.9)
    delta=.65*(cloud*visible-light)
    out[:]=np.clip(np.rint(out+delta[...,None]),0,255).astype('uint8')

class Scene:
    def __init__(self):
        self.road=Road()
        key=cv2.imread(str(KEY))
        self.blue=Vehicle(key,True)
        self.silver=Vehicle(key,False)

    def frame(self,f,fx=None):
        m=state(f)
        b,tex=self.road.render(m)
        center=self.blue.anchor(m)
        scale=S*self.blue.pivot[2]/cam(self.blue.pivot+m['offset'],m)[2]
        sil,sm,_=self.silver.draw(m)
        if sm.max()>.42:
            refl,rm,_=self.silver.draw(m,True)
            b=street_reflection(b,refl,rm,tex,m,.36)
            y,x=np.where(sm>.42)
            size=max(.24,(x.max()-x.min())/228)
            b=shade(b,m,(x.mean(),y.max()),size,True)
            # Thin mist around the other car's tyres.
            u,v=np.meshgrid(np.arange(W//2,dtype=F),np.arange(H//2,dtype=F))
            mist=np.exp(-.5*(((u*2-x.mean()+61*size)/(99*size))**2+
                 ((v*2-y.max()+5*size+.135*(u*2-x.mean()))/(17*size))**2))
            b=composite(b,np.full_like(b,[211,207,199]),lift(mist)*.36)
            b=composite(b,sil,sm)
        refl,rm,_=self.blue.draw(m,True)
        b=street_reflection(b,refl,rm,tex,m,.56)
        b=shade(b,m,center,scale)
        car,mask,inv=self.blue.draw(m)
        loaded_edge(b,mask,center,scale,tex,m)
        # A moving reflection of broad treetop light across the painted
        # door and trunk. Driven by world travel, fixed when the car stops.
        x=self.road.x;y=self.road.y
        phase=.66*m['travel']+.0068*x+.002*y
        gleam=(1.+.026*np.sin(phase)+.017*np.sin(1.71*phase+.19))
        car=np.rint(car*lift(gleam)[...,None]).clip(0,255).astype('uint8')
        b=composite(b,car,mask)
        if fx is not None:
            wet_air(b,f,center,scale,mask,fx)
        # A light intermittent wet-road stipple survives the last second,
        # when the vehicle, the friction particles and camera are at rest.
        rng=np.random.default_rng(72210+f)
        specks=np.zeros((H,W),F)
        for x,y,d in zip(rng.integers(1,W,118),rng.integers(259,H,118),rng.uniform(4,33,118)):
            if mask[y,x]<.01:
                cv2.ellipse(specks,(int(x),int(y)),(int(1+y/260.),1),0.,0.,180.,float(d),1)
        b=np.clip(b+blur(specks,.72,.64)[...,None],0,255).astype('uint8')
        if max(abs(m['jitter']))>.01:
            transform=np.array([[1,0,m['jitter'][0]],[0,1,m['jitter'][1]]],F)
            b=cv2.warpAffine(b,transform,(W,H),borderMode=cv2.BORDER_REFLECT_101)
        # Film response remains stationary after the stop.
        b=np.rint(F(b)+self.road.safe[...,None]).clip(0,255).astype('uint8')
        stats=dict(f=f,travel_m=m['travel'],v_m_s=m['v'],anchor=center.tolist(),scale=float(scale),
                   area=int(np.count_nonzero(mask>.5)),silver_visible=int(np.count_nonzero(sm>.5)),
                   depth_m=[float(1./inv[mask>.5].max()),float(1./inv[mask>.5].min())])
        return b,stats
