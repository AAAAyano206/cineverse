"""Bind the measured shell and mechanical points to the same road trajectory."""
from batch017 import launch,BASE,read,sha,require,save,write
from confirm027 import CONFIRM,decorate
from shell021 import Skin,install
from field013 import Field,to_body,to_scan,studio,board
from cloud011 import camera,SIZE
from motion029 import roof_crush_weight
import numpy as np
from math import sin,cos
import cv2

BODY=CONFIRM+['motion029.py','body031.py']
TRACK=BASE/'research/029/trajectory.json'


def track():
    require(sha(TRACK)=='ccd6b5f55dec480a76a89824e14cba9a5932919e7f3470a8f539fb7729dfdc96','motion')
    return read(TRACK)


def rx(a):
    c,s=cos(a),sin(a)
    return np.array([[1.,0,0],[0,c,-s],[0,s,c]])


def ry(a):
    c,s=cos(a),sin(a)
    return np.array([[c,0,s],[0,1.,0],[-s,0,c]])


def roof_delta(p):
    x,y,z=p.T
    weight=roof_crush_weight(y,z)
    # Inward creases near the roof rails. A visual displacement field, with
    # amplitudes proportional to the single solver coordinate. No fracture model.
    edge=np.exp(-((abs(y)-.552)/.138)**2)
    ripple=np.sin(34.*(x+.23)+5.*y)*np.exp(-((x+.17)/.71)**2)
    dent=(.08+.08*ripple)*edge
    side=-.115*edge*np.sign(y)*(.6+.4*ripple)
    return np.stack([.035*ripple*edge,side,-1.-dent],axis=1)*weight[:,None]


class Rig:
    def __init__(self,scratch,scan):
        self.f=f=Field(scratch,scan)
        install(f)
        self.choice=decorate(f)
        self.skin=Skin(scratch,f)
        self.L=L=f.layout
        self.A=A=np.array(L['R'])
        self.offset=np.array(L['origin'])
        self.parts=f.r.p
        self.n=f.count
        pos=f.local
        x,y,z=pos.T
        dx=np.minimum(*[abs(x-u) for u in L['axles']])
        radius=np.hypot(dx,z-L['hub_z'])
        track=L['half_track']
        face=(radius<.223)&(np.abs(y)>track+.014)&(np.abs(y)<track+.235)
        self.faces=np.flatnonzero(face)
        self.tires=np.flatnonzero(self.parts[:,19]==2)
        self.top=np.flatnonzero((z>.22)&(np.abs(y)<.98))
        self.roof=f.local[self.top]
        self.delta=roof_delta(self.roof)
        eps=.0001
        jac=np.stack([(roof_delta(self.roof+v*eps)-roof_delta(self.roof-v*eps))/(2*eps)
                     for v in np.eye(3)],axis=2)
        self.J=A@jac@A.T
        self.reset=(f.raw.copy(),f.trimmed.copy(),self.parts[self.tires].copy())
        self.wheels=[]
        self.axles=np.array(L['axles'])
        for ids,p in [(self.faces,pos[self.faces]),(self.tires,to_body(self.reset[2][:,:3],L))]:
            hub=np.column_stack([np.where(p[:,0]<0,*self.axles),np.sign(p[:,1])*track,
                                 np.full(len(p),L['hub_z'])])
            self.wheels.append((ids,hub,p-hub))
        self.max_error=0.

    def update(self,state,spin=True,damage=True):
        angle=state['spin'] if spin else 0.
        R=ry(angle)
        rot=self.A@R@self.A.T
        for which,(ids,hub,d) in enumerate(self.wheels):
            projected=to_scan(hub+d@R.T,self.L)
            streams=[(self.parts,self.reset[2])] if which else [(self.f.raw,self.reset[0]),(self.f.trimmed,self.reset[1])]
            for data,source in streams:
                q=source if which else source[ids]
                data[ids,:3]=projected
                data[ids,3:12]=(rot@q[:,3:12].reshape(-1,3,3)@rot.T).reshape(-1,9)
                data[ids,12:15]=q[:,12:15]@rot.T
        amount=(state['crush']+state['roof_flex']) if damage else 0.
        ids=self.top
        if amount or getattr(self,'used',False):
            jac=np.eye(3)+amount*self.J
            target=to_scan(self.roof+amount*self.delta,self.L)
            for data,q in [(self.f.raw,self.reset[0]),(self.f.trimmed,self.reset[1])]:
                data[ids,:3]=target
                data[ids,3:12]=(jac@q[ids,3:12].reshape(-1,3,3)@jac.transpose(0,2,1)).reshape(-1,9)
        self.used=amount>0

    def view(self,state,cam,size):
        R=rx(state['roll'])@self.A.T
        c=np.array([state['x'],state['y'],state['z']])
        cam=cam.copy()
        cam[:3]+=R@self.offset-c
        return self.skin.frame(0,cam,size,R)

    def radii(self):
        result=[]
        for j,(ids,hub,d) in enumerate(self.wheels):
            data=self.parts if j else self.f.trimmed
            observed=to_body(data[ids,:3],self.L)-hub
            a=np.linalg.norm(d[:,[0,2]],axis=1)
            b=np.linalg.norm(observed[:,[0,2]],axis=1)
            result.append(float(max(np.max(abs(a-b)),np.max(abs(d[:,1]-observed[:,1])))))
        return result


def test(n,out,scratch,scan):
    frames=track()['frames']
    rig=Rig(scratch,scan)
    if n==31:
        cam=camera(az=72,el=5)
        s=frames[18]
        cam[:3]+=[s['x'],s['y'],s['z']]
        rig.update(s,spin=False)
        a=studio(rig.view(s,cam,SIZE)[0])
        rig.update(s)
        b=studio(rig.view(s,cam,SIZE)[0])
        save(out/'pair.jpg',board(a,b,'031   /   RUNNING GEAR','LOCKED','SPINNING'))
        times=[0,1,14,24,30,50,78,96,140,167]
        samples=[]
        for i in times:
            rig.update(frames[i])
            samples.append(dict(frame=i,error_m=rig.radii()))
        distance=frames[24]['x']-frames[0]['x']
        travel=(frames[24]['spin']-frames[0]['spin'])*rig.L['radius']
        omega=np.diff([v['spin'] for v in frames])*24
        rate=float(omega[-1]/omega[0])
        result=bool(abs(distance-travel)<=.05 and max(max(r['error_m']) for r in samples)<.001
                    and omega[95]>0 and 0<=rate<.05)
        return dict(locked_error=distance,distance=distance,rolled=travel,samples=samples,
                    omega=[float(omega[k]) for k in (0,95,-1)],end_ratio=rate,gate=result,
                    finding=f'首秒轮地行程差 {1000*abs(distance-travel):.1f} mm，第四秒余转 {omega[95]:.2f} rad/s，末帧为初速的 {rate:.2%}。')
    require(n==32,'round')
    points=rig.f.local
    ids=(points[:,2]>.45)&(abs(points[:,1])<.84)&(rig.f.raw[:,18]>.1)
    p=points[ids]
    delta=roof_delta(p)
    gaps=[]
    for i,s in enumerate(frames):
        row=[float(np.min((p+delta*v)@rx(s['roll'])[2])+s['z'])
             for v in (0,s['crush']+s['roof_flex'])]
        gaps.append(row)
    for i in [65,145]:
        s=frames[i]
        cam=camera(az=74,el=3)
        cam[:3]+=[s['x'],s['y'],s['z']]
        pair=[]
        for damage in (False,True):
            rig.update(s,damage=damage)
            pair.append(studio(rig.view(s,cam,SIZE)[0]))
        save(out/('pair.jpg' if i==65 else 'stop.jpg'),board(*pair,f'032   /   F{i}   /   IDENTICAL POSE',
             'RIGID CONTROL','LOAD DEFORMATION'))
    start=track()['events']['roof_impact']
    after=[row for s,row in zip(frames,gaps) if s['t']>=start]
    old,new=np.min(after,axis=0)
    late=max(abs(g[1]) for g in gaps[-12:])
    gate=old<0 and new>=old*.5 and new>=-.02 and late<=.02
    return dict(samples=len(p),gaps=gaps,after_min=[float(old),float(new)],late=late,gate=bool(gate),
                finding=f'扫描点中心最低高度从 {old*1000:.1f} 到 {new*1000:.1f} mm，尾段最大绝对间隙 {late*1000:.1f} mm。')


if __name__=='__main__':
    launch(test,BODY)
