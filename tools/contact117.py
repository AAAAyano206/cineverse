"""Validation of a zero-slope cutoff and a view-dependent response of the dent."""
from lab136 import cv2,np,gray,ROOT,PRIVATE,PUBLIC,SOURCE,frames,put,Path,sha,dump,utc,sys
from unittest.mock import patch
import ground097 as ground
import fold077 as fold
from slide009 import sample
import time, resource
F=np.float32
DIAG=(74,79,88,95,96,110,128,150,168,186,215)

class Smooth(ground.Wet):
    def apply(self,b,f,*,debug=False,**kw):
        if f<=95 and not debug:
            return b
        out,info=super().apply(b,f,debug=True,**kw)
        _,region,v,_,_=info
        # Ratio of smoothstep(t) to t. Only the old outer shoulder is changed.
        t=np.clip((105.-v)/44.,0.,1.)
        ratio=t*(3.-2.*t)
        orig=b[region].astype(F)
        out[region]=np.clip(np.rint(orig+(out[region]-orig)*ratio[...,None]),0,255).astype('uint8')
        return (out,info) if debug else out

def card(b,f):
    # The visible road and roadside are only a low-frequency incident light proxy.
    # Avoid the car itself. No RGB patch from another frame is used.
    x,y=(438,292) if f<=95 else (round(sample(f)['x']),round(sample(f)['y']))
    span=gray(b[max(0,y-295):y+175,x+215:x+445]).astype(F)
    return cv2.resize(cv2.GaussianBlur(span,(0,0),6.,sigmaY=4.),(64,96))

def light(b,f,*,spring=False,flat=False,debug=False):
    if f<70:
        return b
    nodes,(x0,y0,x1,y1),x,y,u,v,_=fold._geometry(b,f,fold.MAIN)
    load=fold.amount(f,fold.Treatment(spring=spring))
    # Compact folds radiating from the B-pillar. Gradients in material
    # coordinates perturb the reflected view, never the lens or whole car.
    def relief(a,c):
        w=fold.band(a,-.03,.25,.78,1.04)*fold.band(c,-1.46,-.97,.17,.56)
        q=a-.52+.13*c
        return w*(-.155*np.exp(-.5*((q/.129)**2+((c+.24)/.51)**2))
                  +.045*np.exp(-.5*((c+.39-.72*q)/.127)**2)
                  -.027*np.exp(-.5*((c+.20+1.68*q)/.076)**2))
    nx=(relief(u+.005,v)-relief(u-.005,v))*100.*load
    ny=(relief(u,v+.005)-relief(u,v-.005))*100.*load
    scene=card(b,f)
    def reflect(dx,dy):
        a=F(9+u*44+dx*20)
        c=F(46+v*13+dy*65+dx*19)
        return cv2.remap(scene,a,c,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)
    baseline=reflect(0,0)
    view=reflect(nx,ny) if not flat else baseline
    # Sky-to-asphalt contrast is estimated from the plate, not from a painted stripe.
    span=np.clip(np.percentile(scene,95)-np.percentile(scene,8),18.,62.)
    tilt=0 if flat else np.tanh(ny*2.45+.71*nx)
    difference=np.clip(.35*(view-baseline)+.58*span*tilt,-18.,36.)
    region=np.s_[y0:y1,x0:x1]
    src=b[region].astype(F)
    cover=fold.band(u,.02,.17,.85,.987)*fold.band(v,-1.32,-.95,.18,.59)
    # Low chroma spray and bright highlights stay in front of the metal.
    fog=(src.mean(2)>48)&(np.ptp(src,axis=2)<14)
    cover*=np.clip((68.-src.mean(2))/21.,0,1)
    cover*=1.-cv2.dilate(fog.astype(F),np.ones((3,3),np.uint8))
    value=difference*cover
    value=np.clip(value,np.minimum(0.,5.-src.min(2)),np.maximum(0.,245.-src.max(2)))
    out=b.copy()
    out[region]=np.rint(src+value[...,None]).astype(np.uint8)
    if debug:
        return out,(region,cover,fog,scene.mean())
    return out

def preflight(mode):
    d=PRIVATE/'surface'/mode
    d.mkdir(parents=True,exist_ok=False)
    paths=[PUBLIC/'screen/protocol.md',SOURCE,Path(__file__).resolve(),
           *[ROOT/'tools'/f'{n}.py' for n in ['ground097','lab136','fold077','cabin008','body009','cage008','slide009','matte008']]]
    ticket=dict(start=utc(),inputs={p.name:sha(p) for p in paths},mode=mode)
    dump(d/'ticket.json',ticket)
    start=time.monotonic()
    with patch.object(ground,'Wet',Smooth):
        repeat=ground.run(d)
    read=dict(frames(SOURCE,set(DIAG+ground.CAL)))
    wet=Smooth(ground.course(read),read[95])
    planet=[]
    for f in DIAG:
        b=read[f]
        a=fold.apply(b,f,reflection=False,spray=False)
        p,(reg,cover,fog,sun)=light(a,f,debug=True)
        x,y=np.rint(fold.joints(f)[1,0]).astype(int)
        box=np.s_[y-107:y+96,x-137:x+192]
        c=wet.apply(p,f)
        if f in (74,88,128,186,215):
            put(d/f'pair{f}.jpg',cv2.resize(np.hstack([b[box],c[box]]),None,fx=2,fy=2))
        planet.append(dict(f=f,active=int(np.sum(cover>.1)),range=int(cv2.absdiff(p,a).max())))
    dump(d/'result.json',dict(taper=repeat,light=planet))
    ticket.update(stop=utc(),wall_s=round(time.monotonic()-start,4),
                  parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576,2),
                  result=sha(d/'result.json'))
    dump(d/'done.json',ticket)
    print(repeat['allowed'],repeat['tests']['115'],planet)

if __name__=='__main__':
    if sys.argv[1] not in ('trial','replay'):
        raise ValueError('preflight only')
    preflight(sys.argv[1])
