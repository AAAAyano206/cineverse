"""Body-fixed adjustments of roof radiance coefficients and mechanical materials."""
from batch017 import launch,BASE,save,read,require
import cv2
import numpy as np
from field013 import Field,studio,board
from shell021 import Skin,install,errors,SHELL
from cloud011 import camera
import patina026

FINISH=SHELL+['finish024.py','patina026.py']


def neutral(f):
    x,y,z=f.local.T
    w=np.clip((z-.43)/.18,0,1)*np.clip((.89-np.abs(x+.26))/.23,0,1)
    L=np.array([.299,.587,.114])
    for u in (f.dc[:,:,None],f.rest):
        mean=np.einsum('nci,c->ni',u,L)
        u+=.83*w[:,None,None]*(mean[:,None,:]-u)
    return int((w>0).sum())


def calm(f):
    # Approximate Gaussian smoothing in world units with a coarse 3-D lattice.
    # The same weights affect all views and all 16 SH coefficients.
    x,y,z=f.local.T
    w=np.clip((z-.525)/.14,0,1)*np.clip((.875-np.abs(x+.26))/.235,0,1)
    ids=np.flatnonzero(w>0)
    pos=f.local[ids]/np.array([.095,.095,.065])
    co=np.concatenate([f.dc[ids,:,None],f.rest[ids]],axis=2).reshape(len(ids),-1)
    accum=np.zeros_like(co)
    for k in range(8):
        offsets=np.array([k&1,(k>>1)&1,(k>>2)&1])*.5
        _,i=np.unique(np.floor(pos+offsets),axis=0,return_inverse=True)
        weights=f.raw[ids,18].clip(.03,1)
        sums=np.zeros((i.max()+1,co.shape[1]))
        np.add.at(sums,i,co*weights[:,None])
        accum+=sums[i]/np.bincount(i,weights=weights)[i,None]
    v=(co+(.87*w[ids,None])*(accum/8-co)).reshape(len(ids),3,16)
    f.dc[ids]=v[:,:,0]
    f.rest[ids]=v[:,:,1:]
    return len(ids)


def readout(im):
    rgb=im[185:358,465:605]
    y=cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY)
    lap=np.abs(cv2.Laplacian(y,cv2.CV_32F))
    return dict(chroma99=float(np.percentile(np.ptp(rgb,axis=2),99)),luma=float(y.mean()),
                deviation=float(y.std()),lap99=float(np.percentile(lap,99)))


def test(n,out,scratch,scan):
    f=Field(scratch,scan)
    install(f)
    skin=Skin(scratch,f)
    if n in (24,25):
        raw=studio(f.render(0,12)[0])
        if n==25:
            neutral(f)
        images=lambda:[studio(skin.frame(a)[0]) for a in (0,270)]
        before=images()
        count=neutral(f) if n==24 else calm(f)
        after=images()
        a,b=readout(before[1]),readout(after[1])
        entry=errors(raw,after[0])
        up=float(cv2.absdiff(before[0],after[0])[155:188,345:550].mean())
        for k,name in [(0,'upright'),(1,'pair')]:
            save(out/(name+'.jpg'),board(before[k],after[k],f'0{n}   /   ROOF','REFERENCE',
                 'CHROMA LIMIT' if n==24 else 'LOCAL RADIANCE'))
        if n==24:
            gate=a['chroma99']>0 and b['chroma99']<=a['chroma99']*.7 and abs(b['luma']-a['luma'])<=4 and max(entry.values())<=3
            finding=f"顶盖色差 P99 从 {a['chroma99']:.1f} 到 {b['chroma99']:.1f}，平均灰度变化 {abs(b['luma']-a['luma']):.2f}。"
        else:
            gate=a['lap99']>0 and b['lap99']<=a['lap99']*.8 and b['deviation']>=.45*a['deviation'] and up<=8
            finding=f"高频响应 P99 从 {a['lap99']:.1f} 到 {b['lap99']:.1f}，明暗标准差保留 {b['deviation']/a['deviation']:.1%}，正立顶盖变化 {up:.2f}。"
        return dict(before=a,after=b,boxes=entry,upright=up,points=count,gate=bool(gate),finding=finding)
    require(n==26,'material')
    angles=[(90,camera(139,6)),(270,camera(312,19))]
    old=[skin.frame(d,c) for d,c in angles]
    frozen=f.r.p.copy()
    summary=patina026.apply(f)
    diff=f.r.p!=frozen
    diff[f.r.p[:,19]==1,15:19]=False
    same=not diff.any()
    rows=[]
    for j,(d,c) in enumerate(angles):
        v=skin.frame(d,c)
        u=old[j]
        same&=np.array_equal(v[1],u[1]) and np.array_equal(v[0][:,:,3],u[0][:,:,3])
        region=(u[1]>=0)&(f.r.p[u[1],19]==1)&(u[0][:,:,3]>=.80)
        imgs=[studio(x[0]) for x in (u,v)]
        dist=[float(np.diff(np.percentile(cv2.cvtColor(x,cv2.COLOR_BGR2GRAY)[region],[5,95]))[0]) for x in imgs]
        rows.append(dict(angle=d,pixels=int(region.sum()),range=dist))
        save(out/('pair.jpg' if j==0 else 'side.jpg'),board(*imgs,f'026   /   {d} DEG','016   STOCK','026   MATERIALS'))
    gate=bool(same and all(i['range'][1]>i['range'][0] for i in rows))
    return dict(summary=summary,rows=rows,unchanged=bool(same),gate=gate,
                finding='B、C 底板灰度跨度分别为 '+'、'.join(f"{r['range'][0]:.1f} → {r['range'][1]:.1f}" for r in rows)+'。')


if __name__=='__main__':
    launch(test,FINISH)
