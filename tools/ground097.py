"""Estimate a spatial response from exactly the same take. No transfer of RGB patches."""
from lab136 import ROOT, SOURCE, np, cv2, gray, frames, put, job, sys, Path
from body009 import Shell
from matte008 import _contour
from slide009 import sample, smooth

CAL=(78,79,81,85,86,87,89,90,93)
VAL=(80,84,88,92,94)
LATE=(95,96,98,104,110,118,128,139,150,161,168,178,185,186,198,215)
F=np.float32
W=295
D=155

def blur(a,sx,sy):
    return cv2.GaussianBlur(a,(0,0),sx,sigmaY=sy)

def support(f,shell=None):
    if f<95:
        a=np.zeros((410,785),np.uint8)
        cv2.fillPoly(a,[np.rint(_contour(f)).astype(np.int32)],1)
        x,y=0,0
    else:
        x,y,_,a=shell.project(sample(f))
    p=a>=.05
    ok=np.flatnonzero(p.any(axis=0))
    start,end=ok[0],ok[-1]+1
    edge=len(a)-1+y-np.argmax(p[::-1,start:end],axis=0)
    return int(x+start),edge.astype(F)

def chart(b,g,flat=False):
    x,rim=g
    s=len(rim)/W
    u=np.arange(W,dtype=F)*s
    v=np.arange(D,dtype=F)[:,None]*s
    base=np.full(W,np.max(rim),F) if flat else np.interp(u,np.arange(len(rim)),rim).astype(F)
    return cv2.remap(b.astype(F),np.broadcast_to(x+u,(D,W)),v+base,cv2.INTER_LINEAR)

def measure(b,g,flat=False):
    a=chart(gray(b),g,flat)
    return a,float(np.median(a[125:]))

def build(data,flat=False):
    obs=[measure(data[f],support(f),flat) for f in CAL]
    raw=np.stack([a for a,e in obs])
    z=raw/np.float32([e for a,e in obs])[:,None,None]
    return z,raw

def center(z):
    return blur(np.median(z,axis=0),9,3.5)

def course(data):
    return center(build(data)[0])

class Wet:
    def __init__(self,template,plate):
        self.template=template
        self.shell=Shell(plate)

    def apply(self,b,f,*,mist=True,protect=True,lamps=True,ramp=True,debug=False):
        if f<=95 and not debug:
            return b
        geo=support(f,self.shell)
        x,rim=geo
        w=len(rim)
        s=w/W
        top=int(min(rim))
        bottom=int(max(rim)+s*117)+1
        region=np.s_[top:bottom,x:x+w]
        patch=b[region]
        source=gray(patch).astype(F)
        g=sample(f)
        h=np.arange(w,dtype=F)[None,:]/s
        v=(np.arange(top,bottom,dtype=F)[:,None]-rim)/s
        shade=cv2.remap(self.template,np.broadcast_to(h,v.shape),v,cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE)
        _,ref=measure(b,geo)
        # Only transfer the smooth brightness residual. Road grain stays native.
        local=blur(source,9*s,3.6*s)
        open_sky=blur(np.minimum(source,ref*1.35),12,7)
        ambient=.86*ref+.14*open_sky
        velocity=g['speed_mps']/17.
        bright=np.clip((shade-.85)*ambient,0.,42.)
        target=ambient*np.minimum(.85,shade)
        if mist:
            target+=bright*velocity
        shoulder=np.clip((h-3)/28,0,1)*np.clip((W-h-4)/26,0,1)
        weight=np.clip((v-.9)/4.,0,1)*np.clip((105-v)/44.,0,1)*shoulder
        if ramp:
            weight*=smooth((f-95)/14.)
        pigment=(patch[...,1].astype(F)-patch[...,0].astype(F)>38)&(patch[...,2]>117)
        if protect:
            weight*=1.-cv2.dilate(pigment.astype(F),np.ones((3,5),np.uint8))
        # Bright paint or highlights are not wet asphalt.
        weight*=np.clip((165-source)/75,0,1)
        if lamps:
            pools=np.exp(-.5*((h-182)/15)**2)+np.exp(-.5*((h-279)/12)**2)
            weight*=1.-np.clip(pools*.93,0,1)*np.clip((v-6)/15,0,1)
        delta=np.clip((target-local)*.78,-24.,29.)*weight
        # Preserve the original chroma and never create a clipped channel.
        delta=np.minimum(np.maximum(delta,np.minimum(0.,3.-patch.min(axis=2).astype(F))),
                         np.maximum(0.,252.-patch.max(axis=2).astype(F)))
        out=b.copy()
        out[region]=np.rint(patch+delta[...,None]).astype(np.uint8)
        if debug:
            return out,(geo,region,v,h,pigment)
        return out

def run(d):
    data=dict(frames(SOURCE,set(CAL+VAL+LATE)))
    result={}
    def test(i,hyp,*v):
        result[str(i)]={'supported':bool(hyp),'observed':[round(float(x),6) for x in v]}
    z,raw=build(data)
    mid=center(z)
    flat=center(build(data,True)[0])
    series=[]
    for f in VAL:
        geo=support(f)
        a,e=measure(data[f],geo)
        y=np.s_[6:65,24:-24]
        def err(b):
            return np.mean(abs((b-a)[y]))
        shift=(np.max(geo[1])-geo[1])*W/len(geo[1])
        off=np.interp(np.arange(W)*len(shift)/W,np.arange(len(shift)),shift).astype(F)
        vv,uu=np.indices(flat.shape,dtype=F)
        projected=cv2.remap(flat,uu,vv-off,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
        series.append([err(mid*e),err(center(raw)),err(blur(np.sort(z,axis=0)[:-2].mean(0),9,3.5)*e),
                       err(blur(z.mean(0),9,3.5)*e),err(mid.mean(1,keepdims=True)*e),err(projected*e)])
    n,r,cut,plain,single,horizontal=np.mean(series,axis=0)
    test(97,n<r,n,r)
    test(98,cut<plain,cut,plain)
    test(99,single<=n*1.1,single,n)
    test(100,n<horizontal,n,horizontal)
    a=mid[6:41,30:260].mean()
    b=center(z[:-1])[6:41,30:260].mean()
    test(101,abs(a-b)<=.05,a,b)
    rear,front=mid[4:24,30:112].mean(),mid[4:24,180:263].mean()
    test(102,rear-front<=.15,rear,front)
    wet=Wet(mid,data[95])
    errors=[]
    energy=[]
    temporal=[]
    overlap=paint=peak=unprotected=tail=mistiness=initial=last=light=clipped=0
    full=0
    mask=np.s_[6:65,24:-24]
    for f in LATE:
        src=data[f]
        out,(geo,region,v,h,pigment)=wet.apply(src,f,debug=True)
        if f in (110,128,168,215):
            x,rim=geo
            box=np.s_[int(min(rim))-138:int(max(rim))+125,x-38:x+len(rim)+38]
            put(d/f'{f}.jpg',np.hstack((src[box],out[box])))
        delta=cv2.absdiff(src[region],out[region]).max(2)
        overlap+=int(np.count_nonzero(delta[v<=0]))
        tail=max(tail,delta[v>=102].max(initial=0))
        clipped+=int(np.count_nonzero(((out==0)|(out==255))&(src!=out)))
        paint+=int(pigment.sum())
        peak=max(peak,delta[pigment].max(initial=0))
        if pigment.any():
            free=wet.apply(src,f,protect=False)
            unprotected=max(unprotected,cv2.absdiff(src[region],free[region])[pigment].max(initial=0))
        if 110<=f<=178:
            orig,e=measure(src,geo)
            edit,_=measure(out,geo)
            def loss(m):
                return np.abs(m[mask]/e-mid[mask]).mean()
            uniform=orig*edit[mask].mean()/orig[mask].mean()
            errors.append([loss(orig),loss(edit),loss(uniform)])
            energy.append(np.sqrt(np.mean(np.diff(edit[mask],axis=1)**2))/
                          np.sqrt(np.mean(np.diff(orig[mask],axis=1)**2)))
            open_lamp=wet.apply(src,f,lamps=False)
            def highlight(b):
                return np.percentile(chart(gray(b),geo)[19:58,170:195],90)
            light=max(light,highlight(src)-highlight(out))
            full=max(full,highlight(src)-highlight(open_lamp))
        if f==96:
            initial=delta.max()
            snap=cv2.absdiff(src,wet.apply(src,f,ramp=False)).max()
        if f==110:
            steady=cv2.absdiff(out,wet.apply(src,f,ramp=False)).max()
        gap=cv2.absdiff(out,wet.apply(src,f,mist=False)).max()
        if f<=150:
            mistiness=max(mistiness,gap)
        if f>=186:
            last=max(last,gap)
        if f==186:
            still=out[region]
            base=src[region]
        if f>186:
            sel=(v>5)&(v<82)
            def rms(p,q):
                return np.sqrt(((p[sel].astype(F)-q[sel])**2).mean())
            temporal.append(rms(out[region],still)/rms(src[region],base))
    prev,new,scalar=np.median(errors,axis=0)
    test(103,prev<=.1,prev)
    test(104,new<=.9*prev,prev,new)
    test(105,scalar<=new,scalar,new)
    test(106,.75<=np.median(energy)<=1.3,np.median(energy))
    test(107,overlap==0,overlap)
    test(108,paint>0 and peak<=1,paint,peak,unprotected)
    test(109,mistiness>0 and last==0,mistiness,last)
    test(110,mistiness>=3,mistiness)
    test(111,min(temporal)>=.7 and max(temporal)<=1.3,*temporal)
    test(112,light<=5,light,full)
    test(113,initial<=1 and steady==0,initial,snap,steady)
    drift=70*abs(len(support(186,wet.shell)[1])-len(support(95,wet.shell)[1]))/W
    test(114,drift>5,drift)
    test(115,tail<=1,tail)
    test(116,clipped==0,clipped)
    return dict(tests=result,allowed=all(result[str(k)]['supported'] for k in
             (104,106,107,108,112,113,115,116)) and not result['105']['supported'],
              mist=all(result[str(k)]['supported'] for k in (109,110)))

if __name__=='__main__':
    job('ground',sys.argv[1],[Path(__file__).resolve(),*(ROOT/'tools'/(n+'.py') for n in
        ['body009','slide009','matte008','impact007','shell007'])],run)
