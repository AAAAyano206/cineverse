"""Interventions on ordering, opacity and the Gaussian footprint."""
from batch017 import launch,BASE,read,require,save
from pathlib import Path
import ctypes
import subprocess
import numpy as np
import cv2

from field013 import Field,studio,board
from tires015 import make
from ownership016 import interior
from cloud011 import camera
from mount014 import coverage
from render011 import label,INK,LIGHT,TEAL

BOX=read(BASE/'research/016/trace.json')['boxes_xyxy_exclusive']


def box(img,key):
    x,y,u,v=BOX[key]
    return img[y:v,x:u]


def errors(a,b):
    diff=cv2.absdiff(a,b)
    return {k:float(box(diff,k).mean()) for k in BOX}


def install(f):
    make(f)
    f.keep,_=interior(f)


def isolated(f):
    # The ordering ablation changes only the stable sort key, never projected covariance.
    text=(BASE/'tools/splat011.cpp').read_text()
    marker='return a.d==b.d'
    require(text.count(marker)==1,'sort mark')
    return text.replace(marker,'if ((a.id<62029)!=(b.id<62029)) return a.id<62029; '+marker)


def replace_order(f,scratch):
    path=scratch/'order.cpp'
    path.write_text(isolated(f))
    lib=scratch/'order.so'
    subprocess.run(['c++','-std=c++17','-O3','-shared','-fPIC',str(path),'-o',str(lib)],check=True)
    old=f.r.fn
    fn=ctypes.CDLL(str(lib)).raster
    fn.argtypes=old.argtypes
    fn.restype=None
    f.r.fn=fn
    return old


def interference(f,scratch,front=False):
    # Encode the fixed parts as zero/one radiance at unchanged opacity. Source draw
    # supplies angular colors; the scan flag only bypasses procedural proxy shading.
    f.render(0,14)
    p=f.r.p
    on=np.r_[f.keep,p[f.count:,19]==1].astype('uint8')
    part=np.flatnonzero(p[:,19]==1)
    p[part,19]=-2
    p[part,18]=.96
    upper=np.r_[(f.local[:,2]>-.16)&f.keep,np.zeros(len(f.extra),bool)]
    def layer(mask):
        return f.r.draw(keep=mask.astype('uint8'))[0]
    a=layer(upper) if front else None
    pair=[]
    for color in [0.,1.]:
        p[part,15:18]=color
        z=layer(on & ~upper) if front else layer(on)
        pair.append(a+(1.-a[:,:,3:])*z if front else z)
    diff=pair[1]-pair[0]
    require(np.max(abs(diff[:,:,3]))==0.,'opacity changed')
    weight=diff[:,:,:3].mean(axis=2)
    values={k:float(box(weight,k).mean()) for k in BOX}
    values['empty_max']=float(np.max(np.abs(weight[:50,:100])))
    return values,[studio(buf) for buf in pair]


def test(n,out,scratch,scan):
    f=Field(scratch,scan)
    if n in (17,18):
        # Reproduce the fixed 014 setup, including the original 013 wheel regions.
        from mount014 import installed
        f.attach(installed(f.layout))
        ref,images=interference(f,scratch)
        obs=ref
        if n==18:
            f=Field(scratch,scan)
            f.attach(installed(f.layout))
            obs,images=interference(f,scratch,True)
        save(out/'pair.jpg',board(*images,f'0{n}   /   FIXED OPACITY','BLACK PROBE','WHITE PROBE'))
        gate=obs['hood']>.10 and obs['empty_max']<=.001 and obs['hood']>=ref['hood']*.50
        return dict(unmodified_order=ref,weight=obs,gate=gate,
                    finding=f"机盖底板权重 {obs['hood']:.2%}，门板 {obs['door']:.2%}，常规排序机盖 {ref['hood']:.2%}。")
    raw=studio(f.render(0,12)[0])
    require(np.array_equal(raw,cv2.imread(str(BASE/'research/016/upright/011.png'))),'reference')
    if n==19:
        keep,shape=f.keep,f.trimmed
        variants={}
        for k,mask,p in [('remove',keep,f.raw),('cov',np.ones_like(keep),shape),('both',keep,shape)]:
            f.keep,f.trimmed=mask,p
            variants[k]=studio(f.render(0,13)[0])
        require(np.array_equal(variants['both'],cv2.imread(str(BASE/'research/016/upright/013.png'))),'013')
        save(out/'pair.jpg',board(variants['remove'],variants['cov'],'019   /   CLEANUP','REMOVAL ONLY','COVARIANCE ONLY'))
        delta={k:errors(img,raw) for k,img in variants.items()}
        add=variants['remove'].astype(float)+variants['cov']-raw
        interaction=float(np.abs(box(add-variants['both'],'door')).mean())
        a,b=delta['remove']['door'],delta['cov']['door']
        return dict(effects=delta,interaction=interaction,gate=max(a,b)>max(5,2*min(a,b)),
                    finding=f'前门删点单独变化 {a:.2f}，协方差单独变化 {b:.2f}，叠加残差 {interaction:.2f}。')
    require(n==20,'round')
    install(f)
    normal=[f.render(a,16) for a in (0,90,120)]
    replace_order(f,scratch)
    alt=[f.render(a,16) for a in (0,90,120)]
    box_mae=errors(raw,studio(alt[0][0]))
    scores=[coverage(f,b,deg,camera()) for b,deg in zip(alt[1:],(90,120))]
    for k,i in [(0,0),(90,1)]:
        save(out/('pair.jpg' if k==0 else 'base.jpg'),board(studio(normal[i][0]),studio(alt[i][0]),
             f'020   /   {k} DEG','016   DEPTH ORDER','SCAN FIRST'))
    minimum=min(q['fraction'] for q in scores)
    return dict(mae=box_mae,coverage=scores,gate=max(box_mae.values())<=3 and minimum>=.90,
                finding=f"扫描整体前置时机盖差 {box_mae['hood']:.2f}，门板差 {box_mae['door']:.2f}，底面最低覆盖 {minimum:.2%}。")


if __name__=='__main__':
    launch(test,['lab017.py'])
