"""Small CPU benchmark. No held-out RGB, depth or confidence is accessible from predict()."""
from questions336 import *
from dataclasses import dataclass,replace
import sys,warnings
G=(X>=40)&(X<216)&(Y>=48)&(Y<144)
ALL=np.ones_like(G)
H,W=G.shape
@dataclass
class View:
    c:np.ndarray
    d:np.ndarray
    w:np.ndarray
    n:np.ndarray
    @property
    def m(self):return self.d>0

def donor(k):
    if k not in DEV:raise ValueError('held-out sensor cannot donate')
    return load(k)

def paint(src,target,soft=False,high=False):
    p=project(target,unproject(src)).reshape(-1,3)
    u,v,z=p.T
    a=(src.depth.ravel()>=.5)&(src.depth.ravel()<=30)&(z>0)
    if high:a&=src.conf.ravel()==2
    delta=0 if soft else .5
    x=np.floor(u+delta).astype(int);y=np.floor(v+delta).astype(int)
    steps=((0,0),(0,1),(1,0),(1,1)) if soft else [(0,0)]
    pts=[]
    buf=np.full(H*W,1e6)
    for dx,dy in steps:
        i=x+dx;j=y+dy
        s=np.flatnonzero(a&(i>=0)&(i<W)&(j>=0)&(j<H))
        t=j[s]*W+i[s]
        w=(1-abs(i[s]-u[s]))*(1-abs(j[s]-v[s])) if soft else np.ones(len(s))
        m=w>1e-4;s=s[m];t=t[m]
        np.minimum.at(buf,t,z[s]);pts.append((s,t,w[m]))
    weight=np.zeros(H*W);rgb=np.zeros((H*W,3));q=np.zeros(H*W)
    for s,t,w in pts:
        keep=z[s]<=buf[t]+(.06 if soft else 0.)
        s=s[keep];t=t[keep];w=w[keep]
        weight+=np.bincount(t,weights=w,minlength=H*W)
        q+=np.bincount(t,weights=w*(src.conf.ravel()[s]+1.),minlength=H*W)
        for i in range(3):
            rgb[:,i]+=np.bincount(t,weights=w*src.rgb.reshape(-1,3)[s,i],minlength=H*W)
    ok=weight>0
    weight[~ok]=1;buf[~ok]=0
    return View((rgb/weight[:,None]).reshape(H,W,3),buf.reshape(H,W),
                (q/weight).reshape(H,W),ok.reshape(H,W).astype(int))

def choose(vs,i):
    at=(i,Y,X)
    return View(*(np.stack([getattr(v,k) for v in vs])[at] for k in ('c','d','w','n')))

def fuse(vs,dist,conf=True,baseline=True):
    z=np.stack([v.d for v in vs]);c=np.stack([v.c for v in vs])
    w=np.stack([v.w for v in vs]) if conf else (z>0)*1.
    if baseline:w=w/(np.asarray(dist)[:,None,None]+.10)
    s=np.stack([(w*(abs(z-d)<=.12)).sum(0)*(d>0) for d in z])
    peak=np.argmax(s,axis=0)
    depth=z[peak,Y,X]
    keep=(abs(z-depth)<=.12)&(z>0)
    w=w*keep;total=w.sum(0)
    color=(c*w[...,None]).sum(0)/np.maximum(total[...,None],1e-8)
    return View(color,depth,total,keep.sum(0))

def predict(target,cams,center,fetch=donor):
    if any(c.key not in DEV for c in cams) or target.key in DEV:raise ValueError('split')
    dist=lambda c:np.linalg.norm(c.t-target.t)
    ns=sorted(cams,key=dist)[:4];a=fetch(ns[0].key)
    ds=[dist(c) for c in ns]
    hard=[paint(fetch(c.key),target) for c in ns]
    vs=[paint(fetch(c.key),target,True) for c in ns]
    front=np.stack([v.d for v in vs])
    idx=np.argmin(np.where(front>0,front,1e6),axis=0)
    nearest=choose(vs,idx)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        median=np.nanmedian(np.stack([np.where(v.m[...,None],v.c,np.nan) for v in vs]),axis=0)
    bytime=min(cams,key=lambda c:abs(c.meta['time']-target.meta['time']))
    byangle=min(cams,key=lambda c:angle(c.R[:,2],target.R[:,2]))
    plane=np.full_like(a.depth,(center-a.t)@a.R[:,2])
    identity=View(a.rgb.astype(float),np.ones_like(a.depth),np.ones_like(a.depth),np.ones_like(a.depth))
    return dict(copy=identity,one=hard[0],rotation=paint(replace(a,t=target.t),target),
        plane=paint(replace(a,depth=plane),target),time=paint(fetch(bytime.key),target),
        axis=paint(fetch(byangle.key),target),soft=vs[0],high=paint(a,target,high=True),
        two=choose(hard[:2],(~hard[0].m).astype(int)),front=nearest,
        median=replace(nearest,c=np.nan_to_num(median)),flatconf=fuse(vs,ds,False),
        flatdist=fuse(vs,ds,True,False),fill=choose(hard,np.argmax(np.stack([v.m for v in hard]),axis=0)),
        four=fuse(vs,ds)),dict(donors=[c.key for c in ns],distance_m=ds,time=bytime.key,axis=byangle.key)

def gradient(c):
    g=cv2.cvtColor(np.clip(np.rint(c),0,255).astype('uint8'),cv2.COLOR_RGB2GRAY)
    return np.hypot(cv2.Sobel(g,cv2.CV_32F,1,0),cv2.Sobel(g,cv2.CV_32F,0,1))

def score(views,ref):
    e={k:np.mean(abs(v.c-ref.rgb),axis=2) for k,v in views.items()}
    penalty={k:np.where(v.m,e[k],64) for k,v in views.items()}
    v=views['four'];w=views['one'];common=G&v.m&w.m
    o=e['one'];f=e['four']
    gray=ref.rgb.mean(2);edge=gradient(ref.rgb)>90
    element=np.ones((3,3),np.uint8)
    jump=cv2.dilate(ref.depth,element)-cv2.erode(ref.depth,element)>.30
    def pack(a,m):
        return [float(a[m].sum()),int(m.sum())]
    def masked(m):return dict(one=pack(o,common&m),four=pack(f,common&m))
    grad=lambda x:pack(gradient(x.c),common&edge)
    same=(abs(v.d-ref.depth)<=.05)&G&v.m
    return dict(E={k:np.mean(x[G]) for k,x in penalty.items()},whole=penalty['four'].mean(),
        coverage={k:v.m[G].mean() for k,v in views.items()},edge=masked(edge),
        grad=dict(one=grad(w),four=grad(v)),bright=masked(gray>=190),dark=masked(gray<=60),
        bad=pack(f>20,same),many=pack(f,G&(v.n>=3)),lone=pack(f,G&(v.n==1)),
        tails=[percentile(o[common],95),percentile(f[common],95)],new=pack(f,G&v.m&~w.m),
        boundary=pack(f,G&v.m&jump),boundcover=pack(v.m,G&jump),
        hi=pack(f,G&v.m&(ref.conf==2)),hicover=pack(v.m,G&(ref.conf==2)))

def reduce_scores(rows):
    b=Book('rebuild',237);add=b.add
    E={k:np.array([v['E'][k] for v in rows]) for k in rows[0]['E']}
    mu={k:v.mean() for k,v in E.items()}
    def avg(k,sub=None):
        a,n=np.sum([r[k] if sub is None else r[k][sub] for r in rows],axis=0)
        if not n:raise ValueError('empty stratum '+k)
        return a/n
    def test(i,k,j,criterion):
        x,y=mu[k],mu[j]
        add(i,criterion(x,y),method=k,E=x,control=j,reference_E=y)
    add(237,mu['copy']<=10,E=mu['copy'])
    test(238,'one','copy',lambda x,y:x<=.9*y)
    for i,k in enumerate(['rotation','plane','time','axis','soft','high','two'],239):
        test(i,k,'one',{242:lambda x,y:x<=.95*y,243:lambda x,y:x<=.95*y,244:lambda x,y:x<y,245:lambda x,y:x<=y-1}.get(i,lambda x,y:x<=y))
    test(246,'front','four',lambda x,y:x<=y);test(247,'median','four',lambda x,y:x<y)
    test(248,'flatconf','four',lambda x,y:x<=y-.5);test(249,'flatdist','four',lambda x,y:abs(x-y)<=.25)
    test(250,'four','fill',lambda x,y:x<=.95*y)
    win=(E['four']<E['one']).sum()
    add(251,win>=20,wins=win,one=mu['one'],four=mu['four'])
    add(252,E['four'].max()<=20,worst_E=E['four'].max(),above20=(E['four']>20).sum())
    for i,k in enumerate(['grad','bright','dark'],253):
        x,y=avg(k,'one'),avg(k,'four')
        add(i,[y<.90*x,y>=x+2,y<=8][i-253],one=x,four=y)
    add(256,avg('bad')<=.1,over20=avg('bad'))
    add(257,avg('many')<=.8*avg('lone'),many=avg('many'),lone=avg('lone'))
    x,y=np.mean([r['tails'] for r in rows],axis=0)
    add(258,y<=.85*x,single_p95=x,four_p95=y)
    add(259,avg('new')<=54,mae=avg('new'))
    add(260,avg('boundcover')>=.95 and avg('boundary')<=12,cover=avg('boundcover'),mae=avg('boundary'))
    whole=np.mean([r['whole'] for r in rows])
    add(261,whole>1.2*mu['four'],full_E=whole,G_E=mu['four'])
    return b.rows

def measure(dest):
    dest.mkdir()
    records={};digests={}
    cams=[camera(k) for k in DEV];center=focus(cams)
    for key in TEST:
        views,info=predict(camera(key),cams,center)
        # Freeze all variants for this frame before looking at its observations.
        proof=hashlib.sha256()
        for name,v in views.items():
            proof.update(name.encode());proof.update(v.c.tobytes());proof.update(v.d.tobytes())
        ref=load(key)
        records[key]=dict(**info,**score(views,ref),prediction_sha256=proof.hexdigest())
        for tag in ['real','one','four','votes']:
            if tag=='real':rgb=ref.rgb
            elif tag=='votes':
                rgb=np.array([[167,46,49],[234,168,69],[86,131,161],[31,157,138],[18,99,90]])[views['four'].n]
            else:
                v=views[tag];rgb=np.where(v.m[...,None],v.c,[39,42,53])
            p=dest/f'{key}-{tag}.png'
            assert cv2.imwrite(str(p),np.clip(np.rint(rgb),0,255).astype(np.uint8)[:,:,::-1])
            digests[p.name]=sha(p)
    return dict(rounds=reduce_scores(list(records.values())),records=records,png=digests)
if __name__=='__main__':study('rebuild',__file__,measure,237,sys.argv[1],[ROOT/'tools/questions336.py'])

