"""Two radiance evaluations, one analytic, camera-independent body boundary."""
from batch017 import launch,BASE,save,require
from lab017 import install,errors
from field013 import Field,studio,board
from cloud011 import camera,SIZE
from tires015 import circles
from mount014 import coverage
from finish016 import CAMERAS
import ctypes as C
import subprocess
import cv2
import numpy as np

SHELL=['lab017.py','shell021.py','shell021.cpp']


class Skin:
    def __init__(self,scratch,f):
        self.f=f
        lib=scratch/'shell.so'
        subprocess.run(['c++','-O3','-std=c++17','-shared','-fPIC',str(BASE/'tools/shell021.cpp'),'-o',str(lib)],check=True)
        self.fn=C.CDLL(str(lib)).visibility
        self.fn.restype=None
        self.fn.argtypes=[C.c_void_p]*2+[C.c_int]*3+[C.c_void_p]*3
        L=f.layout
        self.geo=np.array([2.385,.889,*L['axles'],L['half_track'],L['hub_z'],L['radius']],float)
        self.axes=np.asarray(L['R'])
        self.origin=np.asarray(L['origin'])

    def merge(self,cam,R,raw,layer,arches=True):
        cam=np.asarray(cam,dtype='d')
        c=cam.copy()
        c[:3]=(cam[:3]@R-self.origin)@self.axes
        c[3:12]=(cam[3:12].reshape(3,3)@R@self.axes).ravel()
        w,h=raw[0].shape[1::-1]
        mask=np.zeros((h,w),np.float32)
        require(all(im[0].flags.c_contiguous and im[0].dtype==np.float32 and
                    im[0].shape==(h,w,4) for im in (raw,layer)),'float buffers')
        self.fn(c.ctypes.data,self.geo.ctypes.data,w,h,int(arches),
                raw[0].ctypes.data,layer[0].ctypes.data,mask.ctypes.data)
        q=mask[:,:,None]
        # Independent premultiplied radiance at the same ray. No reference plates.
        result=raw[0]*q+layer[0]*(1-q)
        ids=np.where(mask>=.5,raw[1],layer[1])
        return (result,ids),mask

    def images(self,deg,cam=None,size=SIZE,R=None):
        cam=camera(size=size) if cam is None else cam
        if R is None:
            R=np.array(self.f.poses[deg//3]['R'])
        return (self.f.render(deg,12,cam,size,R),self.f.render(deg,16,cam,size,R),cam,R)

    def frame(self,*args,**kwargs):
        base,alt,cam,R=self.images(*args,**kwargs)
        return self.merge(cam,R,base,alt)[0]


def protected(f,cam,raw,after):
    p,id=raw
    upper=f.local[np.clip(id,0,f.count-1),2]>-.16
    wheel=np.logical_or.reduce(circles(f,0,cam,r=.36))
    mask=(p[:,:,3]>=.8)&(id>=0)&upper&~wheel
    delta=cv2.absdiff(studio(p),studio(after[0]))
    return dict(pixels=int(mask.sum()),mae=float(delta[mask].mean()),
                p95=float(np.percentile(delta[mask],95)))


def test(n,out,scratch,scan):
    require(21<=n<=23,'round')
    f=Field(scratch,scan)
    install(f)
    skin=Skin(scratch,f)
    rows=[]
    for name,az,el,_,exposed in (CAMERAS if n==23 else CAMERAS[:1]):
        cam=camera(az,el)
        for deg in (0,*exposed):
            raw,layer,cam,R=skin.images(deg,cam)
            shell=skin.merge(cam,R,raw,layer,False)[0]
            chosen=shell if n==21 else skin.merge(cam,R,raw,layer,True)[0]
            row=dict(view=name,deg=deg)
            if deg==0:
                a,b,c=map(lambda t:studio(t[0]),(raw,layer,chosen))
                row['protected']=protected(f,cam,raw,chosen)
                if name=='A':
                    row['boxes']=errors(a,c)
                    wheel=np.logical_or.reduce(circles(f,0,cam,r=.23)[:2])
                    row['wheel']=[float(cv2.absdiff(b,studio(m[0]))[wheel].mean()) for m in (shell,chosen)]
            else:
                row['floor']=coverage(f,chosen,deg,cam)
            if deg==0 or (name=='A' and deg==90):
                ref=shell if n==22 else (raw if n==23 else layer)
                file='pair.jpg' if name=='A' and deg==0 else f'view-{name}-{deg}.jpg'
                save(out/file,board(studio(ref[0]),studio(chosen[0]),f'0{n}   /   {name}   /   {deg:03} DEG',
                     {21:'016   MIXED',22:'021   SOLID SHELL',23:'011   ORIGINAL'}[n],
                     '021   SOLID SHELL' if n==21 else '022   OPEN ARCHES'))
            rows.append(row)
    floors=min(r['floor']['fraction'] for r in rows if 'floor' in r)
    boxes=rows[0]['boxes']
    a,b=rows[0]['wheel']
    gate=max(boxes.values())<=3 and floors>=.90
    msg=f"机盖差 {boxes['hood']:.2f}，门板差 {boxes['door']:.2f}，最低底板覆盖 {floors:.2%}。"
    if n==22:
        gate&=a>0 and b<=a/2
        msg+=f'轮区差 {a:.2f} → {b:.2f}。'
    if n==23:
        scores=[r['protected']['mae'] for r in rows if 'protected' in r]
        gate=max(scores)<3 and floors>=.9
        msg='三个机位保护区差为 '+'、'.join(f'{i:.3f}' for i in scores)+f'，六个底面最低 {floors:.2%}。'
    return dict(rows=rows,gate=bool(gate),finding=msg)


if __name__=='__main__':
    launch(test,SHELL)
