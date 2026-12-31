"""Contact-cued ballistic sparks. World units, no frame-index emitters."""
from batch017 import launch,save,require,write
from mirror034 import MIRROR,Shot,track,project,board,W,H
from body031 import rx
from motion029 import ROOF_POINTS,roof_crush_weight
import cv2
import numpy as np

SPARKS=MIRROR+['sparks035.py']


class Scrape:
    def __init__(self,states,enabled=True):
        rng=np.random.default_rng(35091)
        self.sources=[]
        particles=[]
        for i,s in enumerate(states):
            if not enabled or s['roof_load']<=0 or s['speed']<.8:
                continue
            rot=rx(s['roll'])
            hits=[]
            c=np.array([s['x'],s['y'],s['z']])
            for name,x,y,z in ROOF_POINTS:
                if name not in s['contact']:
                    continue
                depth=(s['crush']+s['roof_flex'])*roof_crush_weight(y,z)
                hits.append(c+rot@np.array([x,y,z-depth]))
            if not hits:
                continue
            p=min(hits,key=lambda t:abs(t[2]))
            if abs(p[2])>.03:
                continue
            energy=min(1,s['roof_load']/34000)*min(1,s['speed']/11)
            count=int(np.ceil((16+70*rng.random())*energy**1.17))
            self.sources.append(dict(i=i,time=s['t'],x=float(p[0]),y=float(p[1]),
                                     gap=float(p[2]),count=count,load=s['roof_load']))
            for j in range(count):
                pos=p.copy()
                pos[0]+=rng.uniform(-.18,.13)
                pos[1]+=rng.uniform(-.069,.069)
                pos[2]=rng.uniform(.002,.017)
                vx=s['speed']*rng.uniform(-.21,.62)
                vy=rng.normal(.45,1.72)
                vz=rng.uniform(.44,3.05)*(.65+.35*energy)
                age=rng.uniform(.054,.264)
                particles.append([s['t'],*pos,vx,vy,vz,age,rng.uniform(.36,1.05)])
        self.p=np.array(particles).reshape(-1,9)

    def burning(self,t):
        return self.p[(self.p[:,0]<=t)&(t-self.p[:,0]<self.p[:,7])]

    @staticmethod
    def position(ps,time):
        xyz=ps[:,1:4]+ps[:,4:7]*time[:,None]
        xyz[:,2]-=4.905*time*time
        xyz[:,2]=np.maximum(xyz[:,2],-.28*xyz[:,2])
        return xyz

    def draw(self,frame,zbuf,c,s):
        ps=self.burning(s['t'])
        if len(ps)==0:
            return frame
        age=s['t']-ps[:,0]
        head=self.position(ps,age)
        tail=self.position(ps,age+.012)
        tail[:,0]-=.012*s['vx']
        a,b=project(head,c),project(tail,c)
        depths=(head-c[:3])@c[9:12]
        heat=(1.-age/ps[:,7])**.72*ps[:,8]
        bright=np.zeros_like(frame)
        for q,t,d,k in zip(a,b,depths,heat):
            x,y=np.rint(q).astype(int)
            if d<.1 or x<0 or x>=W or y<0 or y>=H or d>float(zbuf[y,x])+.035:
                continue
            if k<.08:
                continue
            p1,p2=tuple(np.rint(q*8).astype(int)),tuple(np.rint(t*8).astype(int))
            color=(max(0.,float((k-.52)*274)),float(44*k+169*k*k),float(255*k**.41))
            cv2.line(bright,p1,p2,color,1,cv2.LINE_AA,3)
            if k>.78:
                cv2.circle(bright,p1,5,(123,213,255),-1,cv2.LINE_AA,3)
        if not np.any(bright):
            return frame
        # Diffuse optical glow without duplicating the projected streaks.
        glow=cv2.GaussianBlur(bright,(0,0),2.2)
        sm=cv2.resize(bright,(W//4,H//4),interpolation=cv2.INTER_AREA)
        wide=cv2.resize(cv2.GaussianBlur(sm,(0,0),2.65),(W,H))
        grain=cv2.addWeighted(bright,1.36,glow,1.42,0)
        grain=cv2.addWeighted(grain,1.,wide,1.1,0)
        return cv2.add(frame,grain)


def test(n,out,scratch,scan):
    require(n==35,'stage')
    shot=Shot(scratch,scan)
    frames=shot.data['frames']
    control=Scrape([dict(v,roof_load=0.) for v in frames])
    src=Scrape(frames)
    events=shot.data['events']
    old=max(abs(r['gap']) for r in src.sources)
    bad=sum(r['load']<=0 or frames[r['i']]['speed']<.8 or r['time']>=events['stop'] for r in src.sources)
    first=src.sources[0]['time']
    delay=first-events['roof_impact']
    remaining=len(src.burning(events['stop']+.3))
    changes=[]
    for i in (52,65,79,125):
        left,depth,c=shot.frame(i)
        right=src.draw(left,depth,c,frames[i])
        changes.append(int((cv2.absdiff(left,right).max(axis=2)>8).sum()))
        save(out/('pair.jpg' if i==65 else f'frame-{i}.jpg'),board(left,right,
             '035   /   F%d'%i,'NO SPARKS','CONTACT SPARKS'))
    gate=(0<=delay<=1/24 and old<=.03 and not bad and remaining==0 and not control.sources)
    write(out/'sources.json',src.sources)
    return dict(seed=35091,emissions=len(src.p),delay=delay,control=len(control.p),invalid=bad,
                max_gap=old,remaining=remaining,pixels=changes,gate=gate,
                finding=f'首发落后初触 {delay*1000:.1f} ms，发射支点最大绝对离地差 {old*1000:.1f} mm，无载荷发射 {len(control.p)}，停后 0.3 秒存活 {remaining}。')


if __name__=='__main__':
    launch(test,SPARKS)
