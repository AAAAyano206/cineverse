"""Directional sufficiency and negative controls. Never infer a hidden pose as evidence."""
from questions336 import *
import itertools,sys
POSE=PUB/'pose/views.json'
CAM=PUB/'calibration/results.json'
COMPARE=PUB/'rebuild/results.json'

def unit(v):return v/np.linalg.norm(v,axis=-1,keepdims=True)
def sphere(az,el):
    a=np.radians(az);e=np.radians(el)+0*a
    return np.stack([np.cos(a)*np.cos(e),np.sin(a)*np.cos(e),np.sin(e)],axis=-1)
def ae(v):
    x,y,z=unit(v).T
    return np.rad2deg(np.arctan2(y,x)),np.rad2deg(np.arctan2(z,np.hypot(x,y)))
def distance(v,w):
    return np.degrees(np.arccos(np.clip(unit(v)@unit(w).T,-1,1)))
def closest(v,w):return distance(v,w).min(1)
def diff(a,b):return abs((a[:,None]-b[None,:]+180)%360-180)

def greedy(q,real):
    left=closest(q,real)>12
    chosen=[]
    while np.any(left):
        m=(distance(q,q)<=12)&left[None,:]
        i=int(np.argmax(m.sum(1)))
        assert np.any(m[i])
        chosen.append(i);left&=~m[i]
    return chosen

def measure(_):
    book=Book('support',287);add=book.add
    frames=json.loads(POSE.read_bytes())['frames']
    records=json.loads(COMPARE.read_bytes())['records']
    floor=json.loads(CAM.read_bytes())['rounds']['210']['measured']['median_m']
    cams=[camera(k) for k in DEV]
    c=focus(cams)
    pos=np.array([a.t for a in cams])
    front=(pos[0]-c)*[1,0,1]
    up=np.array([0,1.,0]);x=unit(front)
    basis=np.stack([x,np.cross(up,x),up],axis=1)
    real=unit((pos-c)@basis)
    az,el=ae(real)
    gap=np.diff(np.sort(az),append=az.min()+360).max()
    add(287,gap<=24,max_gap_deg=gap)
    grid=np.arange(-180,180,5)
    h=closest(sphere(grid,0),real)
    add(288,h.max()<=12,hits=(h<=12).sum(),total=len(h),max_deg=h.max())
    height=pos[:,1]-floor;add(289,height.min()<.15,minimum_m=height.min(),under=(height<.15).sum())
    pitch=np.degrees(np.arcsin([a.R[1,2] for a in cams]))
    add(290,el.min()<0,negative=(el<0).sum(),el_deg=[el.min(),el.max()],camera_axis_deg=[pitch.min(),pitch.max()])
    limits=[ae((pos-c-offset)@basis)[1].min() for offset in itertools.product([-.25,.25],repeat=3)]
    add(291,min(limits)<0,worst_deg=min(limits))
    match=diff(az,az)<=6
    spread=np.where(match,el,-90).max(1)-np.where(match,el,90).min(1)
    add(292,(spread>=12).mean()>.5,fraction=(spread>=12).mean(),max_deg=spread.max())
    d=closest(sphere(grid,45),real);add(293,(d<=12).mean()>=.8,fraction=(d<=12).mean(),min_deg=d.min())
    ht=closest((np.array([camera(k).t for k in TEST])-c)@basis,real)
    add(294,(ht<=12).mean()>=.9,hit=(ht<=12).sum(),count=len(ht),max_deg=ht.max())
    E=np.array([records[k]['E']['four'] for k in TEST])[ht<=12]
    add(295,len(E)>0 and (E<=12).mean()>=.9,hits=(E<=12).sum(),supported=len(E))
    ids=[k for k,r in frames.items() if r['camera_direction_vehicle_xyz'] is not None]
    q=unit(np.array([frames[k]['camera_direction_vehicle_xyz'] for k in ids]))
    a,e=ae(q)
    span=np.array([frames[k]['sensitivity']['view_max_pairwise_deg'] for k in ids],float)
    ok=span<=12
    u=closest(q,real)
    h=diff(a,az).min(1);fake=(h<=12)&(u>12)
    add(296,fake.mean()>.5,horizontal_false=fake.sum(),count=len(q))
    add(297,u.max()<=12,supported=(u<=12).sum(),count=len(q),range_deg=[u.min(),u.max()])
    v=abs(e[:,None]-el[None,:]).min(1)
    add(298,(v<=12).mean()>=.8,hits=(v<=12).sum(),count=len(q),min_vertical_gap_deg=v.min())
    def augmented(p):return np.minimum(u,closest(q,np.array(p)))
    twin=augmented(real*[1,-1,1]);add(299,(twin<=12).mean()>=.8,hits=(twin<=12).sum(),total=len(q))
    mirror=augmented(real*[1,1,-1])
    add(300,(mirror<=12).sum()>(u<=12).sum(),false_hits=((mirror<=12)&(u>12)).sum())
    line=augmented(np.vstack([(1-t)*real[:-1]+t*real[1:] for t in [.25,.5,.75]]))
    add(301,(line<=12).sum()>(u<=12).sum(),gain=((line<=12)&(u>12)).sum())
    pair=distance(real,real)>=5
    hits=distance(q,real)<=12
    many=sum(int(pair[np.ix_(m,m)].any()) for m in hits)
    add(302,many>len(q)/2,hit=many,total=len(q))
    add(303,ok.mean()>=.9,low_span=ok.sum(),total=len(q),median_span_deg=np.median(span))
    bound=np.maximum(0,v-span)
    add(304,bound.max()<=12,failed=(bound>12).sum(),max_lower_bound_deg=bound.max())
    steps=angle(q[1:],q[:-1]);steps[np.diff(list(map(int,ids)))!=1]=0
    add(305,steps.max()<=15,max_deg=steps.max(),first_frame=ids[int(np.argmax(steps))])
    eligible=[k for k in ids if frames[k]['use_for_coverage'] and frames[k]['direct_hub_count']>=3 and frames[k]['sensitivity']['view_max_pairwise_deg']<=12]
    add(306,bool(eligible),eligible=eligible,max_direct=max(z['direct_hub_count'] for z in frames.values()))
    known=sum(str(i) in ids and frames[str(i)]['use_for_coverage'] for i in range(40,48))
    add(307,known==8,usable=known,has_angle=sum(str(i) in ids for i in range(40,48)))
    more=augmented(sphere(grid[::2],0));inc=((more<=12)&(u>12)).sum()
    add(308,inc>=5,gain=inc)
    low=augmented([[0,0,-1.]])
    add(309,(low<=12).mean()>=.8,hit=(low<=12).sum(),count=len(q))
    idx=np.flatnonzero(ok)[greedy(q[ok],real)] if ok.any() else np.array([],int)
    proposals=[dict(frame=ids[i],az_deg=a[i],el_deg=e[i]) for i in idx]
    add(310,bool(ok.any() and len(idx)<=4),proposals=proposals,count=len(idx),small_span=ok.sum())
    cond=closest(q,np.vstack([real,q[idx]]))<=12
    used=sum(bool(m and frames[k]['use_for_coverage']) for k,m in zip(ids,cond))
    add(311,used/len(frames)>=.90,geometric_hits=cond.sum(),usable=used,total=len(frames))
    return dict(rounds=book.rows,reference=dict(id=DEV[0],basis_columns=basis,center=c),
                observations={k:dict(az=a[i],el=e[i],nearest_angle=u[i],nearest=DEV[int(distance(q[i:i+1],real).argmin())],span=span[i]) for i,k in enumerate(ids)})
if __name__=='__main__':study('support',__file__,measure,287,sys.argv[1],[ROOT/'tools/questions336.py',POSE,CAM,COMPARE])

