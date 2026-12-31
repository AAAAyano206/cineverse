"""World-space contact shading, moving shutter and a second, reflected camera."""
from batch017 import launch,save,require
from street033 import STREET,SIZE,Scene,track,camera,ramp,project
from body031 import Rig,rx
from field013 import board
import numpy as np
import cv2

MIRROR=STREET+['mirror034.py']
W,H=SIZE
X,Y=np.meshgrid(np.arange(W,dtype='f'),np.arange(H,dtype='f'))


def virtual(cam,scale=1.):
    m=cam.copy()
    m[[2,5,8,11]]*=-1
    m[12]*=scale
    m[13:]=(m[13:]+.5)*scale-.5
    return m


def footprint(c,s):
    # At half resolution, intersect the bottom portion of the screen with z=0.
    u=(X[::2,::2]+.5-np.float32(c[13]))/np.float32(c[12])
    v=(Y[::2,::2]+.5-np.float32(c[14]))/np.float32(c[12])
    d=np.asarray(c,dtype='f')
    rz=d[11]+v*d[8]+u*d[5]
    depth=-d[2]/np.minimum(-.001,rz)
    x=d[0]-s['x']+depth*(d[9]+v*d[6]+u*d[3])
    y=d[1]-s['y']+depth*(d[10]+v*d[7]+u*d[4])
    valid=(rz<0)&(depth<21)&(abs(y+s['y'])<5.4)
    return x,y,depth,valid


def contact_shadow(x,y,valid,s):
    # Broad sky occlusion, then smaller penumbrae from individual support regions.
    a=s['roll']
    co,si=np.cos(a),np.sin(a)
    roof=max(0.,-co)
    side=abs(si)
    x=np.clip(x,-12,12)
    y=np.clip(y,-12,12)
    dist=(x+.18*roof)**2/(2.13-.33*roof)**2+(y-.20*si)**2/(.86+.25*side)**2
    density=.72*np.exp(-.88*dist**1.80)+.25*np.exp(-.48*dist)
    depth=s['crush']+s['roof_flex']
    for py in (-1,1):
        pairs=[(ax,py*.75,-.72,.24,.12) for ax in [-1.356,1.356]]
        pairs+=[(-.24,py*.54,.755-depth,1.06,.16),
                (-.06,py*.90,.08,1.62,.35)]
        for px,yy,zz,l,w in pairs:
            h=max(0.,s['z']+si*yy+co*zz)
            if h>.6:
                continue
            d=((x-px)/(l+.8*h))**2+((y-(co*yy-si*zz))/(w+.82*h))**2
            density+=(1.58*np.exp(-6*h))*np.exp(-d*1.25)
    if roof>.7:
        h=max(0.,s['z']+co*(.773-depth))
        density+=1.36*np.exp(-7*h)*np.exp(-((x+.24)/.98)**4-(y/.55)**4)
    return cv2.resize(np.exp(-density*valid).astype('f'),SIZE)


def background(image,c,s,depth):
    # Screen motion from camera translation. Depth goes to infinity above the skyline.
    v=np.clip(s['speed']/16.6,0,1)
    area=cv2.resize(depth,SIZE)
    height=max(2,int(c[14]-c[11]*c[12]/c[8]+55))
    base=cv2.GaussianBlur(image,(0,0),.65)
    far=cv2.GaussianBlur(image,(0,0),2.35)
    g=np.clip((height-Y)/53.,0,1)[:,:,None]
    photo=base*(1-g)+far*g
    if v<.01:
        return photo
    d=np.clip(area,4.,64.)
    dx=np.float32(((X-c[13])*c[9]-c[12]*c[3])*s['speed']/52./d)
    dy=np.float32(((Y-c[14])*c[9]-c[12]*c[6])*s['speed']/52./d)
    # Extra samples blend the tread-speed ground texture without moving the car.
    acc=photo.copy()
    for k in (-.5,-.35,-.21,-.08,.08,.21,.35,.5):
        acc+=cv2.remap(photo,X+dx*k,Y+dy*k,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return acc/9.


def ambient(buf,height):
    # A weak, cool hemispheric fill. The uncalibrated capture bakes in
    # golden sunlight on one side; temper that component for overcast light.
    rgb=buf[:,:,:3]
    a=buf[:,:,3]
    contact=np.clip(1.-height/.54,0.,1.)
    contact=cv2.GaussianBlur(contact*a,(0,0),5.5)
    warm=np.clip((rgb[:,:,0]-rgb[:,:,2]-.008)*6.,0,1)
    warm*=np.clip((rgb[:,:,2]-.12)*4.,0,1)
    warm=cv2.GaussianBlur(warm,(0,0),3.2)
    rgb[:,:,0]*=1.-.245*warm
    rgb[:,:,1]*=1.-.163*warm
    rgb[:,:,2]*=1.-.031*warm
    rgb*=(.979-.12*warm-.54*contact)[:,:,None]


def soften(buf):
    return cv2.GaussianBlur(buf,(0,0),.56)


class Shot:
    def __init__(self,scratch,scan):
        self.data=track()
        self.rig=Rig(scratch,scan)
        self.road=Scene(scratch,SIZE)

    def frame(self,i,compare=False):
        s=self.data['frames'][i]
        c=camera(s)
        rig=self.rig
        rig.update(s)
        x,y,depth,valid=footprint(c,s)
        image=self.road.render(c)
        sky=background(image,c,s,depth)
        shadow=contact_shadow(x,y,valid,s)
        road=sky*shadow[:,:,None]
        # Ripple amplitude and asphalt microcontrast are locked to the road.
        reflected=rig.view(s,virtual(c,.5),(W//2,H//2))[0]
        waves=np.float32(1.7*np.sin(44.7*y+4*x)+1.2*np.cos(24*x+143*y))
        reflection=cv2.remap(reflected,np.float32(X[::2,::2]*.5+.17*waves),
                    np.float32(Y[::2,::2]*.5+waves),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
        reflection=cv2.GaussianBlur(reflection,(0,0),1.15,sigmaY=2.7)
        strength=(.24+.12*np.sin(9*y+1.2*x)+.068*np.cos(41*y-7*x))*valid
        r=cv2.resize(np.float32(reflection*strength[:,:,None]),SIZE)
        wet=road*(1.-r[:,:,3:])+r[:,:,2::-1]*np.float32([216.,211.,197.])*np.sqrt(shadow[:,:,None])
        dry_ramp,depth_ramp=ramp(np.clip(road,0,255).astype('uint8'),c,self.data['trigger'])
        bits=depth_ramp<99999.
        wet[bits]=dry_ramp[bits]
        rgba,ids=rig.view(s,c,SIZE)
        # Depth-test the test hardware in front of the individual Gaussian centers.
        samples=rig.parts[:,:3]
        world=(samples-rig.offset)@(rx(s['roll'])@rig.A.T).T+[s['x'],s['y'],s['z']]
        d=((world-c[:3])@c[9:12]).astype('f')
        zbuf=np.where(ids>=0,d[ids],1.e6).astype('f')
        # At the tire and roof plane cut the Gaussian tails against the road.
        rz=np.float32(c[11]+(Y-c[14])*c[8]/c[12])
        signed=np.asarray(c[2]+rz*zbuf,dtype='f')
        clip=np.clip((signed+.023)/.035,0,1)
        clip[bits & (depth_ramp<zbuf-.015)]=0
        ambient(rgba,signed)
        rgba*=clip[:,:,None]
        rgba=soften(rgba)
        rgb=rgba[:,:,2::-1]*255.
        alpha=rgba[:,:,3:]
        def compose(bg):
            return np.uint8(np.clip(rgb+(1-alpha)*bg+.5,0,255))
        pic=compose(wet)
        if compare:
            return pic,compose(np.where(bits[:,:,None],dry_ramp,road)),c
        return pic,zbuf,c


def test(n,out,scratch,scan):
    require(n==34,'stage')
    shot=Shot(scratch,scan)
    rows=[]
    for i in [0,28,42,56,94,158]:
        wet,dry,c=shot.frame(i,True)
        s=shot.data['frames'][i]
        anchors=np.array([[s['x']+x,s['y']+y,0] for x in [-1.35,0.,1.35] for y in [-.74,.74]])
        offset=np.abs(project(anchors,c)-project(anchors,virtual(c))).max()
        above=Y<c[14]-c[11]*c[12]/c[8]
        diff=np.max(cv2.absdiff(dry,wet),axis=2)
        rows.append(dict(frame=i,px=int((diff>=4).sum()),sky=int(diff[above].max()),anchor=float(offset)))
        if i in (0,42,94):
            save(out/('pair.jpg' if i==0 else f'frame-{i}.jpg'),
                 board(dry,wet,f'034   /   F{i}','NO VEHICLE REFLECTION','MIRRORED CAMERA'))
    count=sum(r['px']>=300 for r in rows)
    peak=max(r['anchor'] for r in rows)
    sky=max(r['sky'] for r in rows)
    return dict(rows=rows,gate=peak<.1 and sky==0 and count>=4,
                finding=f'平面锚点最大投影差 {peak:.3f} px，地平线上最大差 {sky}，{count}/6 帧地面变化达标。')


if __name__=='__main__':
    launch(test,MIRROR)
