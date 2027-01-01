"""Detached trim and glass for CV341. Local, single-thread development samples."""
from lab136 import ROOT, cv2, np, sha, dump, utc, frames
import time
from pathlib import Path
from dataclasses import dataclass
from math import pi, cos, sin, sqrt, exp
from scrape337 import contact, step
from slide009 import sample, METRES_PER_UNIT

SOURCE = ROOT/'.local/b337/revision/Cineverse-Rainline-337.mp4'
PIN = '7394fe75f0c7232fea775031bc0ea1d1eff72a873fab0a731d772c17c75cada2'
DEV = (72,74,77,80,85,93,101,114,128)
OUT = ROOT/'.local/b341/parts'


def preview(batch):
    if batch not in (1, 2, 3):
        raise ValueError('budget')
    d = OUT/str(batch)
    d.mkdir(exist_ok=False, parents=True)
    dump(d/'ticket.json', dict(source=PIN, script=sha(Path(__file__)), batch=batch,
                               start=utc(), frames=DEV, requests=0))
    start = time.monotonic()
    try:
        if sha(SOURCE) != PIN:
            raise ValueError('source')
        stats = {}
        for f, b in frames(SOURCE, set(DEV)):
            n = 0 if batch == 1 else apply(b, f)
            if not cv2.imwrite(str(d/f'{f}.png'), b[160:640,:920]):
                raise OSError('png')
            stats[str(f)] = [n, sha(d/f'{f}.png')]
        dump(d/'done.json', dict(stop=utc(), seconds=round(time.monotonic()-start,4), frames=stats))
    except BaseException as e:
        dump(d/'error.json', dict(stop=utc(), seconds=round(time.monotonic()-start,4), error=repr(e)))
        raise


@dataclass(frozen=True)
class Part:
    kind: str
    birth: float
    offset: float
    vx: float
    vy: float
    flight: float
    rebound: float
    yaw: float
    spin: float
    turns: int
    size: tuple


def emit():
    # Speeds in m/s in the road frame, dimensions in metres. Times in frames.
    yield Part('trim',72,-.13,18.9,7.6,12,5,.12,-4.3,3,(.89,.135,.059))
    yield Part('cap',77,.48,21.5,7.4,15,6,.09,6.2,-4,(.41,.24,.125))
    rng = np.random.default_rng(341)
    for beat, n in ((72,8),(74,4),(77,6),(80,3),(85,4)):
        for j in range(n):
            length = rng.uniform(.05,.16) if j else rng.uniform(.16,.22)
            flight = rng.uniform(5.8,15.2)
            yield Part('glass', beat+rng.uniform(.05,1.4), rng.uniform(-.32,.34),
                       rng.uniform(11.3,23.5), rng.uniform(3.8,10.8), flight,
                       flight*rng.uniform(.29,.52), rng.uniform(-.8,.8),
                       rng.uniform(-14,14), int(rng.choice([-3,-2,2,3])),
                       (length,length*rng.uniform(.4,.87),.009))


PARTS = tuple(emit())
FPS = 24.
U = 1/METRES_PER_UNIT
# The camera tracks 337's changing sill before the slide. Integrate the
# forward road clock once, independently of that changing screen anchor.
KEYS = np.arange(70,96)
SILL = np.array([contact(int(f)) for f in KEYS])
DIST = np.r_[0.,np.cumsum([step(f+.5) for f in KEYS[:-1]])]


def camera(f):
    if f < 95:
        x,y = [np.interp(f,KEYS,a) for a in SILL.T]
        return x,y,1.,np.interp(f,KEYS,DIST),0.
    m = sample(f)
    x,y = contact(f)
    return x,y,m['scale'],DIST[-1]+m['forward'],m['side']


def motion(p, f):
    """Horizontal air drag and impact losses, two rebounds, then sliding friction."""
    t = max(0.,(f-p.birth)/FPS)
    dt = p.flight/FPS
    speed = sqrt(p.vx**2+p.vy**2)
    drag = .43 if p.kind=='glass' else .145
    distance = angle = 0.
    for j, span in enumerate((dt,p.rebound/FPS,p.rebound*.38/FPS)):
        u = min(span,t)
        distance += speed*(1-exp(-drag*u))/drag
        angle += u * (.59**j)
        if t < span:
            phase = u/span
            if j==0:
                roll = pi*p.turns*phase
                pitch = .15*sin(pi*phase)**2*cos(2*pi*phase)
            else:
                # Rock progressively less on each return to the asphalt.
                roll = pi*p.turns+(.53 if j==1 else .072)*sin(pi*phase)*np.sign(p.turns)
                pitch = (.028 if j==1 else .004)*sin(pi*phase)
            return distance, 4.905*u*(span-u), angle, roll, pitch
        speed *= exp(-drag*span)*(.76 if j==0 else .87)
        t -= span
    decel = 7.3
    u = min(t,speed/decel)
    distance += u*(speed-.5*decel*u)
    angle += .09*(1-exp(-12*u))
    return distance,0.,angle,pi*p.turns,0.


def mesh(p):
    # Cross-sections of a bent, bevelled strip and a broken moulded cover.
    if p.kind=='glass':
        notch = .27*sin(50*p.birth)
        poly = np.array([[-.5,notch],[.19+notch,-.5],[.5,.12],[-.13-notch,.5]])
        v = np.vstack([np.c_[poly,np.full(4,h)] for h in (-.5,.5)])
        faces = [[0,3,2,1],[4,5,6,7]]+[[i,(i+1)%4,(i+1)%4+4,i+4] for i in range(4)]
        return v*p.size, faces
    profile = np.array([[-.45,-.5],[.39,-.5],[.5,-.25],[.5,.23],
                        [.34,.5],[-.31,.5],[-.5,.23],[-.5,-.29]])
    sections = ([(-.5,.59,-.13),(-.37,1.,-.08),(.31,1.,.01),(.5,.72,.23)]
                if p.kind=='trim' else [(-.5,.34,.05),(-.35,.86,0),(.18,1.,0),(.5,.66,-.12)])
    v = np.vstack([np.c_[np.full(8,x),profile[:,0]*w+offset,profile[:,1]*w]
                   for x,w,offset in sections])
    faces = [list(reversed(range(8))),list(range(24,32))]
    for a in (0,8,16):
        for i in range(8):
            k = (i+1)%8
            faces.append([a+i,a+k,a+8+k,a+8+i])
    return v*p.size,faces


GEOMETRY = {p:mesh(p) for p in PARTS}
VIEW = np.array([.033,.84,.54])
LIGHT = np.array([-.41,-.54,.73])
HALF = (VIEW+LIGHT)/np.linalg.norm(VIEW+LIGHT)
ROAD = np.array([[U,4.7],[-3.,44.],[0.,-70.]])


def pose(p,f):
    d,z,angle,roll,pitch = motion(p,f)
    x,y,scale,track,side = camera(f)
    travel = d/sqrt(p.vx**2+p.vy**2)
    dx = p.offset+p.vx*travel - (track-np.interp(p.birth,KEYS,DIST))/U
    dy = .055+p.vy*travel-side/U
    origin = np.array([x,y])+scale*(np.array([dx,dy,0.])@ROAD)
    yaw = p.yaw + p.spin*angle
    a,b,c,e,g,h = cos(yaw),sin(yaw),cos(roll),sin(roll),cos(pitch),sin(pitch)
    rot = np.array([[a*g,b*g,-h],[a*h*e-b*c,b*h*e+a*c,g*e],[a*h*c+b*e,b*h*c-a*e,g*c]])
    v,faces = GEOMETRY[p]
    r = v@rot
    # Ballistic centre with support from the lowest vertex. The two large
    # pieces clear every vertex through each arc. A tumbling glass flake can
    # tip onto one edge earlier, so constrain its support against the road.
    r[:,2] += max(z+.5*p.size[2],-r[:,2].min())
    size = scale*min(1.42,1.+dy*.049)
    proj = origin+size*(r@ROAD)
    floor = origin+size*(r[:,:2]@ROAD[:2])
    return proj,floor,r,faces,float(r[:,2].min())


def faces_at(p,r,faces):
    normals = np.cross(r[[a[1] for a in faces]]-r[[a[0] for a in faces]],
                       r[[a[2] for a in faces]]-r[[a[0] for a in faces]])
    normals /= np.linalg.norm(normals,axis=1)[:,None]
    for i in np.flatnonzero(normals@VIEW>0):
        n = normals[i]
        light = max(0.,n@LIGHT)
        glint = max(0.,n@HALF)**22
        if p.kind == 'glass':
            value = 30+76*light+162*glint if i<2 else 134+88*light
        elif i>=2 and (i-2)%8 in (1,3,5,7):
            value = 66+98*light+126*glint
            if i in (5,13,21):
                value += 25
        else:
            value = 12+21*light+79*glint
        yield faces[i], (min(247.,value*1.12+3),min(245.,value*1.03),min(242.,value*.88),255.)


def paint(b,p,f):
    if f+.2<p.birth:
        return 0
    mid,_,_,_,z = pose(p,f)
    if mid[:,0].max() < -24 or mid[:,1].min()>790 or mid[:,0].min()>1368:
        return 0
    n = 9 if p.kind!='glass' else 6
    samples = [pose(p,t) for t in f+np.linspace(-.17,.17,n) if t>=p.birth]
    if not samples:
        return 0
    cloud = np.vstack([q for s in samples for q in s[:2]])
    x,y = np.maximum(0,np.floor(cloud.min(axis=0)-9).astype(int))
    x1,y1 = np.minimum([1344,768],np.ceil(cloud.max(axis=0)+10).astype(int))
    if x1<=x or y1<=y:
        return 0
    roi = b[y:y1,x:x1]
    h,w = roi.shape[:2]
    base = np.array([x,y])
    layer = np.zeros((h*2,w*2,4),np.float32)
    tile = np.zeros_like(layer,dtype=np.uint8)
    shade = np.zeros((h,w),np.float32)
    for q,g,r,faces,height in samples:
        tile.fill(0)
        pts = np.rint((q-base)*2).astype(np.int32)
        for face,color in faces_at(p,r,faces):
            cv2.fillConvexPoly(tile,pts[face],color)
            # Recessed centre and one machined lip along the broad faces.
            if p.kind!='glass' and len(face)==4 and face[0]%8 in (0,4):
                a,c,d,e = pts[face]
                u = np.rint(.68*a+.32*c).astype(int)
                v = np.rint(.68*e+.32*d).astype(int)
                cv2.line(tile,u,v,(15,11,8,255),2)
                cv2.line(tile,a,e,(116,109,92,255),1)
        layer += tile
        mask = np.zeros_like(shade)
        floor = np.rint(g-base+[height*9,1]).astype(np.int32)
        cv2.fillConvexPoly(mask,cv2.convexHull(floor),1.)
        shade += mask
    exposure = cv2.resize(layer,(w,h),interpolation=cv2.INTER_AREA)/n
    exposure = cv2.GaussianBlur(exposure,(0,0),.59)
    if exposure[:,:,3].max()<1:
        return 0
    shadow = cv2.GaussianBlur(shade,(0,0),1.34+z*8)*(.59/(1+z*4)/n)
    opacity = .76 if p.kind=='glass' else .99
    bg = roi*(1-shadow[...,None])*(1-exposure[:,:,3:]*opacity/255.)
    if p.kind!='glass' and z<.15:
        # A low, diffuse return on wet asphalt, restricted to the road.
        glints = cv2.GaussianBlur(np.maximum(0.,exposure[:,:,:3]-22), (0,0),1.4,sigmaY=3.)
        bg[5:] += glints[:-5]*(.10*(1-z/.15))
    roi[:] = np.rint(bg+exposure[:,:,:3]*opacity).clip(0,255).astype(np.uint8)
    return 1


def apply(b,f):
    """In-place 1344x768 BGR; f is zero-based at 24 fps. Return visible count."""
    if f<72 or f>=128:  # Every vertex has already exited to camera left.
        return 0
    return sum(paint(b,p,f) for p in PARTS if f+.2>=p.birth)


if __name__ == '__main__':
    import sys
    preview(int(sys.argv[1]))
