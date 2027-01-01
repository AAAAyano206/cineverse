"""Rainline 337: exposed wheel-face shading and loss of water at release.
Fitted dimensions are screen measurements, not a wheel alignment solution.
"""
from lab136 import cv2,np
from shell007 import observed,ease,AXLES
from math import pi
F=np.float32
# Centres and principal radii from the visible silver lip on the 010 plate.
# Use an unwrapped major axis and interpolate without peeking at 47 and 58.
LIP={
 44:[495,492,30,27,-107, 823,485,34,29,54],
 45:[489,483,31,28,-100, 820,448,34,30,55],
 46:[480,453,31,29,-85, 816,413,34,30,66],
 48:[458,396,31,30,-68,795,360,33,30,87],
 49:[446,366,32,30,-63,782,337,34,31,94],
 50:[436,336,32,29,-59,770,316,33,31,98],
 51:[427,310,31,28,-53,757,297,33,30,111],
 52:[418,284,31,27,-45,743,278,33,30,119],
 53:[410,260,31,26,-36,730,261,32,29,127],
 54:[402,239,31,24,-30,716,246,32,28,137],
 55:[397,223,30,23,-29,705,234,32,26,146],
 56:[392,208,30,21.5,-27,694,224,31,25,153],
 57:[388,194,29,19.5,-22,682,215,31,23,156],
 59:[382,176,28,16,-17,662,204,30,20,161],
 60:[381.5,170,27.5,14.5,-14,653.4,201,30,18,164],
 61:[382,166,27,12.5,-11,646,199.5,29,16,167],
 62:[384,164,27,11,-7,640,200,28,14,170],
 63:[387,164,26,8.5,-4,635,203,28,11,174],
 64:[393,166,25.5,6.5,0,632,206,26,8,178],
 65:[401,166,25,3.4,2,629,206,24,4.5,180],
}
def wheels(f):
    return np.array([np.interp(f,list(LIP),v) for v in zip(*LIP.values())]).reshape(2,5)

def darkmetal(b,f):
    if f<44 or f>65:return
    for j,(x,y,a,c,d) in enumerate(wheels(f)):
        gain=float(ease(45.7-j*1.5,48.1,f)*(.86+.14*ease(48,54,f)))
        if not gain:continue
        x0,y0=round(x)-48,round(y)-48
        patch=b[y0:y0+97,x0:x0+97]
        raw=patch.astype(F)
        yy,xx=np.indices(patch.shape[:2],dtype=F)
        u=xx+F(x0-x);v=yy+F(y0-y)
        co,si=F(np.cos(np.radians(d))),F(np.sin(np.radians(d)))
        p,q=(u*co+v*si)/F(a),(v*co-u*si)/F(c)
        r=np.hypot(p,q)
        phi=np.arctan2(q,p)+F(np.radians(d))
        light=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
        # The lip and hub retain the photographed pattern. The disc gets
        # integrated rotating rib shadows and a tyre-side occlusion band.
        tau=f-45
        phase=(2.28-j*.13)*tau-.009*tau*tau
        exposure=.59 if j else .65
        blades=np.zeros_like(r)
        for t in np.linspace(-.5,.5,11):
            ang=5*(phi-F(phase+t*exposure)+.185*r)
            blades+=np.clip((np.cos(ang)-.08)*2.1,0,1)/11.
        face=ease(.19,.29,r)*ease(.90,.76,r)
        weight=ease(1.25,1.04,r)*ease(24.,70.,light)
        weight=cv2.GaussianBlur(weight.astype(F),(0,0),.65)*gain
        roll=float(ease(46,57,f))
        shade=(.765-.215*roll)+.096*(v/F(a))-.025*u/F(a)
        shade+=face*(.37*(blades-.5)-.115)
        shade+=.16*np.exp(-((r-.82)/.036)**2)-.16*np.exp(-((r-.72)/.09)**2)
        shade+=(.064+.055*v/F(a))*np.exp(-((r-.945)/.047)**2)-.145*np.exp(-((r-.23)/.055)**2)
        shade+=.095*np.exp(-((r-.36)/.10)**2)
        shade+=.045*np.sin(2*phi+.4)*face
        # Compress broad overexposure before restoring only local metal relief.
        low=cv2.GaussianBlur(light,(0,0),1.2)
        metallic=raw*shade[...,None]+(light-low)[...,None]*.37
        metallic+=np.array([3.,1.,-2.],F)
        metallic=np.maximum(metallic,raw*.29)
        out=raw+weight[...,None]*(metallic-raw)
        patch[:]=np.clip(np.rint(out),0,255).astype('uint8')

def floor(b,f):
    if not 49<=f<=85:return
    strength=float(ease(49,60,f)*ease(85,74,f))
    a,c,d,e=observed(AXLES,f)
    outline=np.array([a,c,e,d]).astype(F)
    left,top=np.floor(outline.min(0)-15).astype(int)
    w,h=np.ceil(outline.max(0)-[left,top]+15).astype(int)
    roi=b[top:top+h,left:left+w]
    yy,xx=np.indices((h,w),dtype=F)
    m=np.zeros_like(xx)
    cv2.fillConvexPoly(m,np.rint(outline-[left,top]).astype(np.int32),1.)
    m=cv2.GaussianBlur(m,(0,0),8.)
    raw=roi.astype(F)
    Y=cv2.cvtColor(raw,cv2.COLOR_BGR2GRAY)
    diff=Y-cv2.GaussianBlur(Y,(0,0),1.8)
    # A broad ground bounce across the exposed chassis, occluded around rails.
    vx=xx+left-a[0];vy=yy+top-a[1]
    mat=np.linalg.inv(np.stack((c-a,d-a),axis=1))
    u=mat[0,0]*vx+mat[0,1]*vy
    v=mat[1,0]*vx+mat[1,1]*vy
    edge=ease(.02,.17,v)*ease(1.,.77,v)
    ridge=np.sin(u*6.9+v*3.2-.4)
    bounce=(6.8+ridge*3.6+v*4.3)*ease(3,20,Y)*ease(100,50,Y)
    lift=(bounce+.24*diff)*m*edge*strength
    roi[:]=np.clip(np.rint(raw+lift[...,None]*np.array([1.05,1.,.85])),0,255).astype('uint8')

def release(b,f):
    # A short-lived wake falling behind the last wheel to leave the wet road.
    if f<43 or f>56:return
    x0,y0=100,270
    roi=b[y0:610,x0:1030]
    drizzle=np.zeros(roi.shape[:2],F)
    for born,cx,cy,n in [(43,804,550,74),(44,781,527,53),(45,470,513,50),(46,469,481,130),(47,452,446,72),(48,439,420,37)]:
        rng=np.random.default_rng(75104+born)
        dt=(f-born)+rng.uniform(-.45,.45,n)
        vx=rng.normal(-51,15,n)
        vy=rng.normal(-7,8.3,n)
        x=cx+vx*dt+rng.normal(0,6,n)-x0
        y=cy+vy*dt+1.9*dt*dt+rng.normal(0,4,n)-y0
        bright=rng.uniform(3,21,n)*np.exp(-dt*.55)
        for i in np.flatnonzero((dt>=0)&(dt<6)):
            pt=(round(x[i]),round(y[i]))
            tail=(round(x[i]+.21*vx[i]),round(y[i]+(vy[i]+3.8*dt[i])*.21))
            cv2.line(drizzle,pt,tail,float(bright[i]),1)
    cloud=cv2.GaussianBlur(drizzle,(0,0),1.16)*1.1+cv2.GaussianBlur(drizzle,(0,0),8.)*2.1
    roi[:]=np.clip(np.rint(roi.astype(F)+cloud[...,None]*np.array([1.,.94,.82],F)),0,255).astype('uint8')

def apply(b,f):
    if 43<=f<=85:
        floor(b,f);darkmetal(b,f);release(b,f)
    return b
