"""R187–211. Evaluate competing camera conventions against development observations."""
import sys
from questions336 import *
from dataclasses import replace

def transform(c,k):
    K=c.K.copy()
    if k==190:return replace(c,R=c.R.T,t=-c.R.T@c.t)
    if k==191:return replace(c,R=c.R@np.diag([1,-1,-1]))
    if k==192:return replace(c,R=c.R@np.diag([1,-1,1]))
    if k==195:K[0,0]=K[1,1]=camera(DEV[0]).K[0,0]
    if k==196:K[:2,2]=[127.5,95.5]
    if k==197:K[:2,2]+=.5-.5/7.5
    return replace(c,K=K)

def predict(a,b,uv,z,k):
    v=np.column_stack([uv,np.ones(len(uv))])@np.linalg.inv(a.K).T
    if k in (189,207):v/=np.linalg.norm(v,axis=1,keepdims=True)
    w=(v*z[:,None])@a.R.T+a.t
    p=project(b,w)
    u,y=np.rint(p[:,:2]).astype(int).T
    inside=(u>=0)&(u<256)&(y>=0)&(y<192)&(p[:,2]>0)
    depth=b.depth[y.clip(0,191),u.clip(0,255)]
    if k==189:
        observed=np.linalg.norm(w-b.t,axis=-1)
    else:observed=p[:,2]
    return p,inside,np.abs(depth-observed)

def flow(a,b):
    gray=lambda c:cv2.cvtColor(c.rgb,cv2.COLOR_RGB2GRAY)
    x,y=gray(a),gray(b)
    u=cv2.goodFeaturesToTrack(x,300,.004,5)
    def track(x,y,u):
        v,g,_=cv2.calcOpticalFlowPyrLK(x,y,u,None,winSize=(15,15),maxLevel=2)
        return v,g.ravel()>0
    v,g=track(x,y,u);w,h=track(y,x,v)
    uv=u.reshape(-1,2)
    i,j=uv.astype(int).T
    z=a.depth[j,i]
    m=g&h&(np.linalg.norm(w-u,axis=2).ravel()<=1)&(z>=1)&(z<=9)
    p,inside,err=predict(a,b,uv,z,0)
    r,_,_=predict(a,b,uv,z,207)
    diff=lambda p:np.linalg.norm(p[:,:2]-v.reshape(-1,2),axis=1)
    return np.column_stack([diff(p),diff(r),a.conf[j,i],np.linalg.norm(uv-[127.5,95.5],axis=1),inside&(err<=.1)])[m]

def measure(_):
    bk=Book('calibration',187);add=bk.add
    cams=[load(k) for k in DEV];c0=focus(cams)
    t=np.array([c.t for c in cams]);d=np.array([c.R[:,2] for c in cams])
    angle90=percentile(angle(c0-t,d),90);add(187,angle90<=10,p90_deg=angle90,center=c0)
    uv=GRID[48:144:3,51:205:3,:2].reshape(-1,2)
    x,y=uv.astype(int).T
    score={k:[] for k in [0,*range(188,201)]}
    drift=[];tracks=[]
    for i,(a,b) in enumerate(zip(cams,cams[1:])):
        tracks.append(flow(a,b))
        m=(a.depth[y,x]>=1)&(a.depth[y,x]<=9)
        for k in score:
            if k in (199,200) and not i:continue
            src=transform(a,k);dst=transform(b,k)
            z=src.depth[y,x]
            if k==188:z=z*10;dst=replace(dst,depth=dst.depth*10)
            if k==193:src=replace(src,t=dst.t)
            if k==194:src=replace(src,R=dst.R)
            if k==198:z=src.depth[191-y,x];dst=replace(dst,depth=dst.depth[::-1])
            if k==199:z=cams[i-1].depth[y,x]
            if k==200:src=replace(src,t=cams[i-1].t,R=cams[i-1].R)
            p,inside,err=predict(src,dst,uv[m],z[m],k)
            score[k].append(float(np.mean(inside&(err<=(1 if k==188 else .10)))))
            if k==0:drift.extend(err[inside].tolist())
    for k,(eps,expect_drop) in enumerate([(.10,1),(.01,0),(.02,0),(.02,0),(.02,1),(.03,0),(.03,0),(.005,0),(.005,0),(.005,1),(.10,1),(.02,1),(.05,1)],188):
        ref=np.mean(score[0][-len(score[k]):]);alt=np.mean(score[k]);delta=ref-alt
        ok=delta<=eps
        if expect_drop:ok=delta>=eps if k in (188,198) else delta>eps
        if k==197:ok=abs(delta)>=eps
        add(k,ok,reference=ref,alt=alt,delta=delta,pairs=len(score[k]))
    dt=np.diff([c.meta['time'] for c in cams])
    add(201,dt.min()>0 and dt.max()<=1.5*np.median(dt),dt_s=np.percentile(dt,[0,50,100]))
    vel=np.linalg.norm(np.diff(t,axis=0),axis=1)/dt
    add(202,vel.std()/vel.mean()<=.2,cv=vel.std()/vel.mean(),mean_m_s=vel.mean())
    pitch=np.degrees(np.arcsin(d[:,1]))
    add(203,abs(pitch).max()<=5,range_deg=[pitch.min(),pitch.max()])
    gap=np.linalg.norm(t[0]-t[-1]);turn=angle(d[0],d[-1])
    add(204,gap<=.40 and turn<=8,m=gap,deg=turn)
    e,r,q,u,ok=np.vstack(tracks).T
    hi=e[q==2];lo=e[q<2]
    add(205,min(len(hi),len(lo))>=100 and np.median(lo)-np.median(hi)>=.25,high_px=np.median(hi),other_px=np.median(lo),count=[len(hi),len(lo)])
    q90=percentile(e[ok==1],90);add(206,q90<=1,p90_px=q90,count=int(ok.sum()))
    add(207,np.median(r)-np.median(e)>=.1,optical_px=np.median(e),radial_px=np.median(r),count=len(e))
    inner=np.median(e[u<72]);outer=np.median(e[u>=72]);add(208,outer<=1.25*inner,inner_px=inner,outer_px=outer)
    normals=[];floor=[]
    for c in cams:
        w=unproject(c)[(Y>=162)&((X<54)|(X>201))&(c.depth>1)&(c.depth<9)]-c0
        if len(w)<100:continue
        D=np.column_stack([w[:,0],w[:,2],np.ones(len(w))])
        mask=np.ones(len(w),bool)
        for j in range(3):
            v=np.linalg.lstsq(D[mask],w[mask,1],rcond=None)[0]
            err=abs(D@v-w[:,1]);mask=err<=np.percentile(err,75)
        normals.append(np.degrees(np.arctan(np.linalg.norm(v[:2]))));floor.append(v[2]+c0[1])
    a=percentile(normals,90);gap=percentile(floor,90)-percentile(floor,10)
    add(209,a<=8,p90_deg=a,count=len(floor));add(210,gap<=.15,p10_p90_m=gap,median_m=np.median(floor))
    a=percentile(drift,90);add(211,a<=.05,p90_m=a,median_m=np.median(drift),count=len(drift))
    return dict(rounds=bk.rows)
if __name__=='__main__':study('calibration',__file__,measure,187,sys.argv[1],[ROOT/'tools/questions336.py'])

