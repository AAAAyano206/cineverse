"""Matched historical visual comparisons and plate transfer tests."""
from lab136 import (Path, sys, job, MEDIA, ROOT, frames, dump, sha, put, gray, cv2, np)
from shell007 import observed, AXLES, FRONT
from cabin008 import aperture_stats
from slide009 import sample

PAIRS=[(6,7,14,35),(7,10,6,38),(6,8,57,63),(8,7,74,78),(6,8,82,92),
       (8,9,80,94),(9,10,113,142),(9,10,188,211),(10,36,12,32),(10,36,130,201)]
def sheet(d):
    rng=np.random.default_rng(370892)
    key={}
    data={}
    for i,(a,b,s,t) in enumerate(PAIRS,37):
        ids=[[a,[s,t]],[b,{45:[7,21],46:[86,158]}.get(i,[s,t])]]
        if rng.integers(2):
            ids.reverse()
        key[str(i)]=ids
        for tag,ns in ids:
            for f in ns:
                data[tag,f]=None
    for tag,path in MEDIA.items():
        for f,p in frames(path,{n for t,n in data if t==tag}):
            data[tag,f]=p
    hashes={}
    for i,ids in key.items():
        cols=[]
        for tag,ns in ids:
            rows=[]
            for f in ns:
                p=data[tag,f]
                if int(i)<=38:
                    crop=p[218:612,270:1060]
                elif int(i)<=42:
                    crop=p[85:405,227:799]
                elif int(i)<=44:
                    m=sample(f)
                    x,y=round(m['x']),round(m['y'])
                    crop=p[y-244:y+66,x-219:x+219]
                else:
                    crop=cv2.resize(p,(568,324),interpolation=cv2.INTER_AREA)
                rows.append(crop)
            cols.append(np.vstack(rows))
        path=d/(i+'.png')
        put(path,np.hstack(cols))
        hashes[i]=sha(path)
    dump(d/'key.json',key)
    return dict(assets=hashes,mapping=sha(d/'key.json'))

def match(src,template,center,r=35):
    x,y=map(round,center)
    h,w=template.shape
    left=x-r-w//2
    top=y-r-h//2
    scores=cv2.matchTemplate(src[top:top+h+r*2,left:left+w+r*2],template,cv2.TM_CCOEFF_NORMED)
    _,c,_,(u,v)=cv2.minMaxLoc(scores)
    return c,float(np.hypot(x+u-r-center[0],y+v-r-center[1]))

def run(d):
    a=sheet(d)
    result=a['tests']={}
    def test(n,v,ok,**extra):
        result[str(n)]=dict(value=round(float(v),6),supported=bool(ok),**extra)
    l=[np.linalg.norm(np.diff(observed(FRONT,f)[:2],axis=0)) for f in range(43)]
    q=max(l)/min(l)
    test(47,q,q<=1.10)
    v=max(np.linalg.norm(b-c-r+p) for r,b,p,c in (observed(AXLES,f) for f in range(52,69)))
    test(48,v,v<=5)
    v=max(abs(np.linalg.norm(r-b)/np.linalg.norm(p-c)-1) for r,b,p,c in
          (observed(AXLES,f) for f in range(70,96)))
    test(49,v,v<=.05)
    v=max(np.ptp(np.subtract(m['rest_height_px'],m['height_px']))
          for m in (aperture_stats(f) for f in range(70,96)))
    test(50,v,v<=2)
    v=min(aperture_stats(f)['height_px'][1] for f in (75,85,95))
    test(51,v,v>=16)
    values,offset,seam,noise=[],[],{},[]
    for f,b in frames(MEDIA[10],set(range(90,216))):
        g=gray(b)
        if f==95:
            light=g[250:274,452:496].copy()
            plate=g[233:250,515:554].copy()
        if 91<=f<=100:
            seam[f]=cv2.absdiff(g,last).mean()
        if f>95:
            m=sample(f)
            center=[m['x']+97*m['scale'],m['y']-27*m['scale']]
            tpl=cv2.resize(plate,None,fx=m['scale'],fy=m['scale'])
            offset.append(match(g,tpl,center,44))
        if f>=186:
            values.append(match(g,light,(685,420))[0])
            if f==186:
                base=g
            if f>186:
                sq=(g.astype(np.float32)-last)**2
                noise.append([np.sqrt(sq[316:346,535:582].mean()),np.sqrt(sq[318:348,350:397].mean())])
        last=g
    v=min(values)
    test(52,v,v>=.85)
    rim=match(g,base[333:386,620:651],(635,359),6)[0]
    fixed=match(g,base[384:402,748:792],(770,393),6)[0]
    test(53,rim,rim>=.98 and abs(rim-fixed)<=.01,plate=round(fixed,5))
    v=seam[96]/np.median([seam[i] for i in range(92,101) if i!=96])
    test(54,v,v>2)
    v=max(e for c,e in offset)
    test(55,v,v<=3,min_match=round(min(c for c,e in offset),4))
    v=np.median(noise,axis=0)
    test(56,v[0]/v[1],.8<=v[0]/v[1]<=1.25,door_road=v.tolist())
    return a

if __name__=='__main__':
    job('history',sys.argv[1],[*MEDIA.values(),Path(__file__).resolve(),
        *(ROOT/'tools'/(n+'.py') for n in ['shell007','cabin008','cage008','slide009'])],run)
