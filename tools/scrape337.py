"""Exposure-integrated fragments and puddle light for 337. No input plate leaves the workstation."""
from lab136 import np,cv2
from slide009 import sample
from sparks007 import origin,_splat
from matte008 import _contour
from functools import lru_cache
from math import exp
F=np.float32
RATE=24.
LINEAR=(np.arange(256,dtype=F)/255.)**2.2

@lru_cache(maxsize=27)
def sill(f):
    points=_contour(f)
    return points[points[:,0].argmax():][::-1]

def contact(f):
    if f<95:
        x=origin(max(69,f))[0]+np.interp(f,[69,73,78,88,95],[0,9,5,0,-4])
        e=sill(f)
        return np.array([x,np.interp(x,*e.T)+1.4])
    m=sample(f)
    return np.array([m['x']-(45.+10.*np.sin(m['yaw']))*m['scale'],m['y']-1.*m['scale']])

def step(f):
    # Keep the camera motion distinct from tangential fragment travel.
    if f<95:return 55.5+14.*min(1.,(95-f)/16.)
    m=sample(f)
    return 55.5*m['speed_mps']/17.*m['scale']

def spawn():
    rng=np.random.default_rng(707337)
    out=[]
    for f in range(71,155):
        envelope=.72*exp(-((f-73.9)/1.45)**2)+.36*exp(-((f-78.8)/1.2)**2)
        envelope+=.31*exp(-((f-85.4)/.87)**2)+.12*exp(-((f-94)/1.67)**2)
        envelope+=.18*exp(-((f-104.4)/1.24)**2)+.13*exp(-((f-115)/1.44)**2)
        envelope+=.097*exp(-((f-127)/1.13)**2)+.055*exp(-((f-138)/.7)**2)
        envelope+=rng.uniform(.008,.065)*(step(f)/65)**2
        for _ in range(rng.poisson(envelope*76)):
            t=f+rng.uniform(-.45,.5)
            value=rng.uniform(.28,1.7)*(.54+envelope*.95)
            lateral=rng.gamma(1.55,2.8)+.9
            speed=rng.uniform(.25,.92)*step(t)
            z=rng.uniform(.25,3.0)
            out.append((t,rng.normal(-7.,8.),rng.uniform(.3,3.),speed,lateral,z,
                        rng.uniform(.34,.71),rng.uniform(1.3,4.9),value,rng.uniform(2.,8.)))
    return out
PARTICLES=spawn()

def particles_at(f):
    x,y=contact(f)
    left=max(0,round(x)-346);top=round(y)-117
    h,w=288,492
    radiance=np.zeros((h,w,3),F)
    mirrored=np.zeros_like(radiance)
    count=0
    for birth,dx,dy,velocity,vlat,vz,rad,life,heat,drag in PARTICLES:
        if not -.25<f-birth<life+.33:continue
        phase=np.linspace(-.20,.20,37)
        age=(phase+f-birth)/RATE
        age=age[(age>0)&(age*RATE<life)]
        if not len(age):continue
        count+=1
        ds=-np.expm1(-drag*age)/drag
        cross=vlat*ds
        height=vz*age-4.905*age**2
        bounced=np.maximum(0.,age-vz/4.905)
        height=np.where(bounced>0,np.maximum(0.,.32*vz*bounced-4.905*bounced**2),height)
        travel=ds*RATE*velocity-age*RATE*step(birth)-bounced*velocity*6.
        xx=x+dx+travel-3*cross
        surface=y+dy+travel*.062+cross*42
        yy=surface-height*73
        p=np.stack([xx-left,yy-top],axis=1)
        amp=heat*np.clip(1.-age*RATE/life,0.,1.)**1.42
        warmth=np.column_stack((.018+.09*amp,.16+.27*amp,np.ones_like(amp)))
        energy=(amp*(1+abs(velocity-step(birth))*.028)/11.4)[:,None]*warmth
        _splat(radiance,p,energy,rad)
        p[:,1]=surface+height*56+3.6-top
        _splat(mirrored,p,energy*.085,rad*1.48)
    return (left,top),radiance,mirrored,count

def apply(b,f):
    if f<71 or f>160:return 0
    (left,top),source,echo,count=particles_at(f)
    if count==0:return 0
    s,t=contact(f)
    h,w=source.shape[:2]
    yy,xx=np.indices((h,w),dtype=F)
    xx+=left;yy+=top
    # The falling roof hides sparks above its contact edge. Beyond 95 the
    # contact and the local sill slope follow the same slide as the vehicle.
    if f<95:
        edge=sill(f)
        bound=np.interp(xx,*edge.T,left=-1000,right=-1000)
        mask=np.clip((yy-bound+1.3)*.40,0.,1.).astype(F)
    else:
        u=xx-s
        bound=np.interp(u,[-206,-133,-76,-35,0,56,126],[-93,-64,-33,-13,0,9,6])
        mask=np.clip((yy-t-bound+1.)*.5,0.,1.)
    source*=mask[...,None]
    emission=source+cv2.GaussianBlur(source,(0,0),1.44)*.53+cv2.GaussianBlur(source,(0,0),4.2)*.29
    reflection=cv2.GaussianBlur(echo,(0,0),1.35,sigmaY=4.2)
    roi=b[top:top+h,left:left+w]
    water=.46+.54*np.sin(.17*xx+1.03*yy+f*.31+.93*np.cos(xx*.24))**2
    emission+=reflection*(water*mask)[...,None]
    pulse=min(1.,float(source[:,:,2].sum())/58)
    m=np.exp(-.5*(((xx-s+7.)/17.)**2+((yy-t-3.)/4.6)**2))
    n=np.exp(-.5*(((xx-s+14.)/27.)**2+((yy-t-10.)/10.)**2))
    emission+=np.array([.030,.27,1.],F)*((.09*m+.038*n*water)*pulse*mask)[...,None]
    roi[:]=np.rint(255*np.minimum(1.,LINEAR[roi]+emission)**(1/2.2)).astype(np.uint8)
    return count
