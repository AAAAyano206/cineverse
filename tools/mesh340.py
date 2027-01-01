"""Limited-baseline projected vehicle meshes in a common pinhole frame.
Axes right, down, away. Metre estimates are authored from one view.
"""
import os
for flag in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):os.environ[flag]='1'
import cv2,numpy as np,ctypes,math,subprocess,hashlib
from pathlib import Path
from functools import lru_cache
cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'.local/b340'
PUB=ROOT/'research/340'
KEY=ROOT/'research/339/rear.png'
F=np.float32
H,W=720,1280
S=W/1672.
FY=1500.
CX,CY=836.,90.
EYE=2.05
DEPTH=FY*EYE
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def sat(a):return np.clip(a,0.,1.)
def smooth(u):
    u=sat(u);return u*u*(3.-2.*u)
def state(f):
    t=min(3.5,max(0.,f/24));v=14.-4.*t
    s=14.*t-2.*t*t
    k=t/3.5;q=float(smooth(k))
    shake=.75*(1-k)*(math.sin(53*t)+.3*math.sin(106*t))
    return dict(time=f/24,travel=s,v=v,offset=np.array([.018-.045*q+.022*math.sin(k*math.pi),
           .004*(1.-q)*math.cos(27*t),-.17+.92*q+.14*math.sin(k*math.pi)],F),
        yaw=.043-.128*q+.016*math.sin(k*math.pi*2),jitter=np.array([1.2*shake,shake],F),
        yaw_cam=-.032+.106*q,phase=-s/.335)
def ray(x,y,z):return np.stack(((x-CX)*z/FY,(y-CY)*z/FY,z),axis=-1).astype(F)
def uv(p):
    return (p[...,:2]*F(FY)/p[...,2:]+np.array([CX,CY],F))*F(S)
def cam(p,m):
    a=m['yaw_cam'];c=math.cos(a);s=math.sin(a)
    return np.einsum('...i,ij->...j',p,np.array([[c,0,s],[0,1,0],[-s,0,c]],F))
def build():
    HOME.mkdir(parents=True,exist_ok=True)
    lib=HOME/'tri340.dylib'
    if not lib.exists():
        subprocess.run(['clang++','-O3','-std=c++17','-fPIC','-shared',str(ROOT/'tools/tri340.cpp'),'-o',str(lib)],check=True)
    return lib

@lru_cache(None)
def library():
    lib=ctypes.CDLL(str(build()))
    a=lib.draw340
    a.argtypes=[ctypes.c_void_p]+[ctypes.c_int]*4+[ctypes.c_void_p]*2
    a.restype=None
    return a

def raster(p,t):
    verts=np.ascontiguousarray(np.concatenate([uv(p),p[...,2:],t],axis=-1),F)
    if not np.isfinite(verts).all() or p[...,2].min()<=0:raise ValueError('invalid surface')
    buf=np.full((H,W,2),-1.,F);z=np.zeros((H,W),F)
    library()(verts.ctypes.data,*verts.shape[:2],H,W,buf.ctypes.data,z.ctypes.data)
    return buf,z

def depthfield(shape,points):
    h,w=shape
    subdiv=cv2.Subdiv2D((0,0,w,h))
    ref={}
    for x,y,z in points:
        if (x,y) in ref:continue
        subdiv.insert((x,y));ref[x,y]=1./z
    field=np.zeros(shape,F)
    for tri in subdiv.getTriangleList().reshape(-1,3,2).astype(int):
        if not all(tuple(p) in ref for p in tri):continue
        a,b,c=np.linalg.solve(np.c_[tri,np.ones(3)],[ref[tuple(t)] for t in tri])
        x,y,bw,bh=cv2.boundingRect(np.int32(tri))
        flag=np.zeros((bh,bw),np.uint8)
        cv2.fillConvexPoly(flag,np.int32(tri-[x,y]),1)
        j,i=np.where(flag)
        field[j+y,i+x]=a*(i+x)+b*(j+y)+c
    # At extreme silhouette changes the proxy is intentionally smooth.
    if field.min()<=0:raise ValueError('incomplete inverse depth field')
    return 1./cv2.GaussianBlur(field,(0,0),9.)

HERO=[(107,459),(112,428),(124,388),(145,360),(172,345),(203,335),(229,326),(243,327),
 (245,294),(251,264),(266,231),(283,210),(303,196),(325,191),(355,193),(384,199),(407,208),
 (426,228),(437,249),(446,281),(458,279),(483,288),(514,293),(615,280),(701,271),
 (799,261),(845,264),(853,236),(861,216),(877,199),(893,191),(911,190),(936,195),
 (950,201),(962,215),(972,239),(974,256),(993,256),(1018,251),(1034,257),(1062,275),
 (1080,282),(1097,296),(1137,308),(1149,278),(1164,259),(1180,250),(1194,247),(1217,249),
 (1236,255),(1248,264),(1255,279),(1260,305),(1259,340),(1254,377),(1258,399),(1253,438),
 (1243,469),(1228,492),(1200,523),(1173,541),(1150,553),(1141,569),(1130,573),
 (1110,570),(1091,590),(1065,619),(1041,640),(985,665),(911,686),(887,706),(849,721),
 (807,728),(770,741),(712,754),(659,759),(592,756),(536,747),(480,745),(377,726),
 (299,705),(226,685),(176,661),(148,646),(131,632),(125,614),(123,583),(115,561),(112,530),(114,503)]
SILVER=[(1377,234),(1378,209),(1381,194),(1389,184),(1397,180),(1415,158),(1429,148),
 (1442,144),(1470,142),(1519,144),(1548,148),(1562,155),(1574,168),(1580,179),
 (1598,179),(1605,185),(1600,191),(1591,192),(1603,202),(1610,214),(1613,233),
 (1609,262),(1603,272),(1585,274),(1580,265),(1562,269),(1553,282),(1532,285),
 (1517,270),(1494,267),(1417,261),(1408,276),(1388,275),(1379,263)]

def matte(shape,outline,sigma):
    a=np.zeros(shape,np.uint8);cv2.fillPoly(a,[np.array(outline,np.int32)],255,lineType=cv2.LINE_AA)
    return cv2.GaussianBlur(a.astype(F)/255.,(0,0),sigma)

class Vehicle:
    def __init__(self,source,hero):
        self.hero=hero
        self.tex=source.copy()
        self.mask=matte(source.shape[:2],HERO if hero else SILVER,1.12 if hero else 1.65)
        if hero:
            # Smooth only the frozen spray flecks in the projected lower bumper.
            b=self.tex[501:766,100:790];base=cv2.medianBlur(b,5)
            noise=(cv2.cvtColor(b,cv2.COLOR_BGR2GRAY).astype(F)-cv2.cvtColor(base,cv2.COLOR_BGR2GRAY))
            b[noise>19]=base[noise>19]
            refs=[(0,0,5.7),(1671,0,7.9),(0,940,5.4),(1671,940,7.4),
               (123,467,5.07),(160,625,5.12),(225,340,5.22),(302,553,4.72),(540,460,4.10),
               (615,694,4.20),(685,748,4.67),(759,738,4.74),(829,722,4.86),(999,663,5.31),
               (1090,586,6.04),(1230,490,6.53),(1131,498,6.07),(944,564,5.13),
               (770,542,4.51),(1069,364,5.67),(990,443,5.31),(897,408,4.98),
               (335,253,5.60),(381,378,5.52),(714,345,4.54),(733,566,4.54),(739,452,4.45),
               (788,453,4.45),(960,241,7.68),(847,269,7.96),(541,307,6.02),
               (685,310,6.57),(820,338,6.86),(978,326,6.79),(1197,267,6.68),
               (1215,354,6.58),(1211,423,6.57),(1270,390,6.69),(923,656,5.02)]
            z=depthfield(source.shape[:2],refs)
            # Keep the metal wheel faces planar even when the cabin proxy bends.
            Y,X=np.indices(z.shape,dtype=F)
            for cx,cy,rx,ry,dz,sl in [(746,456,58,105,4.48,.0022),(1224,354,34,76,6.62,.0041)]:
                u=X-cx+.115*(Y-cy)
                r=np.hypot(u/rx,(Y-cy)/ry)
                target=dz+sl*u
                z+=(target-z)*smooth((1.68-r)/.68)
            # Remove warm pixels baked into the lower contact lip. All
            # visible heat must instead come from the timed emitter.
            low=self.tex[728:762,533:800]
            g=cv2.cvtColor(low,cv2.COLOR_BGR2GRAY)
            select=low[:,:,2].astype(F)-low[:,:,0]>19
            low[select]=g[select,None]*np.array([.77,.78,.8])
            self.pivot=ray(690,745,DEPTH/(745-CY))
            y,x=np.mgrid[168:785:4,80:1295:4]
            self.points=ray(x,y,z[y,x])
            self.contact=self.pivot.copy()
        else:
            y,x=np.mgrid[121:311:4,1355:1631:4]
            z=16.2+3.7*np.clip((x-1515)/105,0.,1.)+.005*(249-y)
            self.points=ray(x,y,z)
            self.pivot=ray(1496,278,16.4)
        self.texels=np.stack([x,y],-1).astype(F)

    def xyz(self,m):
        if self.hero:
            a=m['yaw'];co,si=math.cos(a),math.sin(a)
            rot=np.array([[co,0,si],[0,1,0],[-si,0,co]],F)
            return np.einsum('...i,ij->...j',self.points-self.pivot,rot)+self.pivot+m['offset']
        delta=18.0*m['time']-m['travel']
        return self.points+np.array([.758*delta,0,.652*delta],F)+m['offset']

    def texture(self,m):
        if not self.hero:return self.tex
        tex=self.tex.copy()
        for i,(cx,cy,rx,ry,lean) in enumerate([(746,456,46,91,-.132),(1224,354,23,65,-.10)]):
            # The hub, rotor and spokes move on a foreshortened, circular
            # plane, independently of the suspension and tyre silhouette.
            y,x=np.mgrid[cy-ry-5:cy+ry+6,cx-rx-21:cx+rx+22].astype(F)
            u=(x-cx-(y-cy)*lean)/rx;v=(y-cy)/ry
            rad=np.hypot(u,v)
            total=np.zeros((*x.shape,3),F)
            for dt in [-.17,0.,.17]:
                a=(m['phase']+dt*m['v']/8)*(1.-i*.08)
                co,si=math.cos(a),math.sin(a)
                h=u*si+v*co
                sample=cv2.remap(self.tex,cx+rx*(u*co-v*si)+lean*ry*h,cy+ry*h,cv2.INTER_LINEAR).astype(F)
                # Resolve spoke openings as shutter travel drops. Keep the
                # stationary hub and outer rim photographed in the source.
                theta=np.arctan2(h,u*co-v*si)
                stop=1.-float(smooth((m['v']-.45)/6.4))
                # A recessed disk seen through five split castings. The
                # disc is set back in screen space. The key light and
                # caliper stay fixed in the frame as the castings move.
                rotor=np.hypot(u-.113,v)
                disk=38.+(32.+5.*np.cos(133.*rotor)+17.*v)*smooth((.715-rotor)/.045)
                disk+=26.*np.exp(-((rotor-.691)/.015)**2)
                disk-=22.*smooth((u-.23)/.08)*smooth((.34-np.abs(v+.09))/.06)
                wave=5.*theta+.63-.38*rad
                arc=np.arccos(np.clip(np.cos(wave),-1.,1.))/5.*rad
                fork=.118*smooth((rad-.35)/.57)
                edge=np.abs(arc-fork)-(.134-.079*rad)
                spoke=smooth((.024-edge)/.045)
                ridge=np.exp(-((edge+.022)/.02)**2)
                side=np.sin(wave)*np.sign(arc-fork)
                light=152.+22.*v-16.*u+8.*np.cos(2*theta+.74)
                alloy=light+ridge*(37.-53.*side)-26.*side
                detail=disk+spoke*(alloy-disk)
                detail+=(light-45.-detail)*smooth((.35-rad)/.06)
                bolt=np.hypot(rad-.232,arc)
                detail-=76.*smooth((.063-bolt)/.035)
                detail+=62.*smooth((.035-bolt)/.018)
                detail+=(126.+v*46.-detail)*smooth((rad-.816)/.093)
                detail+=39.*np.exp(-((rad-.906)/.021)**2)
                detail-=36.*np.exp(-((rad-.852)/.025)**2)
                band=smooth((rad-.145)/.052)*smooth((.973-rad)/.067)
                sample+=(detail[...,None]-sample)*(.79*band*stop)[...,None]
                total+=sample/3
            cov=smooth((.99-rad)/.16)*smooth((rad-.09)/.09)
            area=tex[int(y.min()):int(y.max())+1,int(x.min()):int(x.max())+1]
            area[:]=np.rint(area+(total-area)*cov[...,None]).clip(0,255).astype(np.uint8)
        return tex

    def draw(self,m,mirror=False):
        pts=self.xyz(m)
        if mirror:
            pts=pts.copy();pts[...,1]=2*EYE-pts[...,1]
        lookup,z=raster(cam(pts,m),self.texels)
        mask=cv2.remap(self.mask,lookup,None,cv2.INTER_LINEAR)
        color=cv2.remap(self.tex if mirror else self.texture(m),lookup,None,cv2.INTER_LINEAR)
        return color,mask,z
    def anchor(self,m):
        return uv(cam(self.pivot+m['offset'],m))

def composite(img,layer,mask):
    m=mask[...,None]
    return np.clip(np.rint(img+(layer.astype(F)-img)*m),0,255).astype('uint8')
