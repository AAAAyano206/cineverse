"""Exposure by camera-space velocity and an impact-driven local volume response."""
from lab136 import cv2, np
from contact341 import row
from matte008 import _contour
from body009 import BLUE
from fold077 import follow, MAIN, joints
from scrape337 import contact
from slide009 import sample
from functools import lru_cache
import math

F = np.float32
H,W=768,1344
LINEAR=(np.arange(256,dtype=F)/255.)**2
cv2.ocl.setUseOpenCL(False)


def ramp(t):
    z=np.clip(t,0.,1.)
    return z*z*(3.-2.*z)


@lru_cache(4)
def outline(f):
    if f<=95:
        return _contour(max(69,f))
    # Depth-dependent foreshortening follows the camera used for the slide.
    return follow(np.array(BLUE,F),f,MAIN).astype(F)


def roi(f,margin=42):
    p=outline(f)
    x,y,w,h=cv2.boundingRect(F(p))
    return max(0,x-margin),max(0,y-margin),min(W,x+w+margin),min(H,y+h+margin)


def mask_of(f,x0,y0,x1,y1,soft):
    alpha=np.zeros((y1-y0,x1-x0),np.uint8)
    points=np.rint((outline(f)-[x0,y0])*16).astype(np.int32)
    cv2.fillPoly(alpha,[points],255,cv2.LINE_AA,4)
    return cv2.GaussianBlur(F(alpha)/255.,(0,0),soft)


def response(f):
    r=row(f)
    p=np.array(r['plastic'])
    e=np.array(r['elastic'])
    compression=p+e
    # Model centre of compression on each of the three cross-sections.
    sections=.72*compression[:3]+.28*compression[3:]
    # Heave measured from the first loaded pose, not the initial air gap.
    drop=1.066-r['pose'][0]
    lift=max(0.,r['closest_m'])
    return sections,drop,lift


def damp_sparks(b,f,clean):
    # The old baked spark texture survives into an air gap. Reconstitute
    # only that difference using the registered, unlit 010 door insert.
    if not 71<=f<=91:return
    from air337 import apply as rims
    from damage337 import apply as door
    base=door(rims(clean.copy(),f),f)
    cx,cy=contact(f)
    x0=max(0,int(cx-360)); x1=int(cx+104)
    y0=int(cy-84); y1=int(cy+147)
    target=b[y0:y1,x0:x1]
    delta=target.astype(F)-base[y0:y1,x0:x1]
    hot=np.maximum(delta[:,:,2],0.)
    active=float(row(f)['peak_N'])
    trailing=float(row(f-1)['peak_N'])
    weight=min(1.,(active+.28*trailing)/20000.)
    k=.59*weight
    # Avoid propagating the two encoders' small quantisation differences.
    mask=ramp((hot-4.)/18.)*(1.-k)
    target[:]=np.rint(np.clip(target-delta*mask[...,None],0,255)).astype(np.uint8)


def load_shell(b,f):
    if f<70:return
    l,t,r,d=roi(f)
    shape=mask_of(f,l,t,r,d,1.05)
    body=b[t:d,l:r]
    yy,xx=np.indices(shape.shape,dtype=F)
    nodes=joints(f).astype(F)
    mid=nodes[:,0,0]-l
    scale=sample(f)['scale']
    comp,drop,lift=response(f)
    cx,cy=contact(f); cx-=l;cy-=t
    # Keep the grounded lip locked. Let the springs lower the running
    # gear as a connected assembly above it, including the wheel contour.
    rail=nodes[:,1].copy()-[l,t]
    floor=F(np.interp(xx,rail[:,0],rail[:,1]))
    plane=cy+.115*(xx-cx)
    end=ramp((xx-rail[-1,0])/46.)+ramp((rail[0,0]-xx)/48.)
    floor=(1.-end)*floor+end*plane
    z=floor-yy
    local=F(np.interp(xx,mid,comp))
    stroke=scale*(48.*local+52.*drop)
    # The tracked contour already carries the gross vehicle motion.
    # Constrain the extra shell closure to the inside of that contour.
    # Guard the wet road, the passing silver car and the sky-facing tyre
    # silhouettes. Use the loaded depth inboard to articulate the panels.
    lateral=(xx-mid[1])/180.
    flex=1.+.11*np.tanh(lateral)
    anchor=ramp((z+2.)/(48.*scale))
    dist=cv2.distanceTransform(np.uint8(shape>.45),cv2.DIST_L2,5)
    weight=ramp((dist-3.)/(35.*scale))
    # Image-plane compression of the upper side transmits the contact
    # impulse to the belt and floor while the bent rail stays planted.
    shift=F((stroke*anchor*flex-78.*lift)*weight)
    sideways=F((29.*row(f)['pose'][1]-9.*local)*anchor*weight)
    sx=xx-sideways
    sy=yy-shift
    moved=cv2.remap(body,sx,sy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    cov=shape
    # Small fold shadows move with the loaded pillar. Ground occlusion
    # and the squeezed wet lip are strongest when the boxes carry load.
    width=mid[-1]-mid[0]
    hinge=(xx-mid[1])/width
    narrow=np.exp(-((hinge-.10+.004*z)/.088)**2)
    panel=np.exp(-((z-20.*scale)/(19.*scale))**2)*narrow
    crease=panel*np.minimum(.36,local*3.4)
    ground=yy-(cy+.126*(xx-cx))
    pad=np.exp(-((xx-cx+4)/(64.*scale))**2-(ground/(6.*scale))**2)
    damp=.32*pad*(1.-cov)*max(.12,1.-lift*13.)
    body[:]=np.rint(np.clip(moved*(1.-crease*cov-damp)[...,None],0.,255.)).astype(np.uint8)


def kick(f):
    # A small, short lived camera response coupled to excess contact impulse.
    out=np.zeros(2)
    for k in range(max(70,int(f)-11),min(93,int(f)+1)):
        force=np.array(row(k)['impulse_Ns'])
        amp=max(0.,force.sum()-720.)/3900.
        h=f-k
        out+=amp*math.exp(-.385*h)*np.array([1.85*math.sin(1.84*h),
                                               4.2*math.sin(2.38*h)])
    return out


def plate(b,f,clean=None):
    out=b.copy()
    damp_sparks(out,f,clean)
    load_shell(out,f)
    return out


def low(image):
    small=cv2.resize(image,(W//2,H//2),interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)


def estimate(prev,b,after):
    # Forward and backward correspondences at the current pixel. Only the
    # centre frame contributes colour, avoiding temporal double contours.
    flow=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    flow.setFinestScale(1)
    flow.setVariationalRefinementIterations(2)
    a=low(b)
    v=flow.calc(a,low(after),None)-flow.calc(a,low(prev),None)
    return cv2.GaussianBlur(v,(5,5),1.1)


def expose(prev,b,after,f):
    if f<42 or f>=186:
        return b.copy(),(0.,0.,0.)
    v=estimate(prev,b,after)
    # Derive the road contribution from the known travel between frames.
    # Credit the plate for the shutter already present in the wet texture.
    if f>=69:
        l,t,r,d=roi(f,56)
        mask=mask_of(f,l,t,r,d,3.)
        cut=np.zeros((H,W),F)
        cut[t:d,l:r]=mask
        shell=cv2.resize(cut,(W//2,H//2),interpolation=cv2.INTER_AREA)
        speed=sample(f)['speed_mps']
        ped=F(np.linspace(.58,1.3,H//2))[:,None]
        extra=F(ramp((f-69)/19.)*(1.-shell))
        pan=F(sample(f+.5)['x']-sample(f-.5)['x'])
        sky=F(ramp((np.arange(H//2)[:,None]*2-130.)/240.))
        lane=extra*sky
        v[:,:,0]+=(-speed*2.65*ped+pan-v[:,:,0])*.78*lane
        v[:,:,1]+=(-speed*.11*ped-v[:,:,1])*.62*lane
        # The lens tracks the blue car, so small image motions may be real.
        # Protect the contour from the highway's much larger background flow.
        if f>=95:
            ax=sample(f+.5); bx=sample(f-.5)
            for c,key in enumerate(('x','y')):
                v[:,:,c]+=(F(ax[key]-bx[key])-v[:,:,c])*shell*.54
    mag=np.hypot(v[:,:,0],v[:,:,1])
    length=mag*F(.49 if f<=94 else .53)
    # Short exposures for stationary surfaces, smooth half-frame integration
    # on fast edges. Cap long streaks to avoid uniform fog over the road.
    length=F(18.*np.tanh(length/18.)*ramp((f-41)/5.)*ramp((186-f)/8.))
    v*=np.divide(length,np.maximum(.001,mag))[...,None]
    vel=cv2.resize(v,(W,H))
    yy,xx=np.indices((H,W),dtype=F)
    output=np.zeros_like(b,F)
    current=LINEAR[b]
    # Midpoint quadrature. These are optical samples, not output frames.
    n=15 if f<=102 else 11
    for dt in ((np.arange(n)+.5)/n-.5):
        dx,dy=kick(f+dt*.54)
        uvx=xx-vel[:,:,0]*F(dt)-F(dx)
        uvy=yy-vel[:,:,1]*F(dt)-F(dy)
        output+=cv2.remap(current,uvx,uvy,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    speed_px=length[::6,::6]
    stats=(float(np.median(speed_px)),float(np.percentile(speed_px,95)),float(np.max(length)))
    if f>=69:
        stats=stats+(float(np.median(length[shell>.93])),float(np.median(length[shell<.02])))
    return np.rint(255*np.sqrt(np.minimum(1.,output/n))).astype(np.uint8),stats

