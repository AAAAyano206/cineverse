"""Reduced normal-contact dynamics for the overturned greenhouse in 337.

This local solve uses an authored touchdown state. The shot supplies horizontal
travel and yaw. The three independent coordinates here are heave, roll and
pitch. Axis X forward, Y toward the far rail, Z up. All dimensions in metres.
"""
from functools import lru_cache
import math
import itertools
import numpy as np

FPS=24
N=40
DT=1/(N*FPS)
MASS=1485.
INERTIA=np.array([MASS,710.,2270.])
# Six thick rail sectors, with the centre bow proud of the end bows.
SECTORS=np.array([(x,y,z) for y in (-.58,.58)
                  for x,z in ((-.69,-.891),(0.,-.929),(.69,-.903))])
BOXES=SECTORS[:,None]+np.array(list(itertools.product([-.321,.321],[-.112,.112],[-.104,.104])))
K=1.46e6
HARDEN=80000.
YIELD=np.array([19600.,24300.,21800.,19200.,24400.,21800.])
DAMP=4450.
LIMIT=.34


def support(roll,pitch):
    # Vertical support map of oriented boxes against the ground half-space.
    cr,sr=math.cos(roll),math.sin(roll)
    cp,sp=math.cos(pitch),math.sin(pitch)
    row=np.array([-sp,cp*sr,cp*cr])
    dots=BOXES@row
    points=BOXES[np.arange(6),dots.argmin(1)]
    x,y,z=points.T
    projection=points@row
    jac=np.column_stack((np.ones(6),cp*(cr*y-sr*z),-cp*x-sp*(sr*y+cr*z)))
    return projection,jac


@lru_cache(None)
def solve(drop=4.85,lean=.121):
    # A height constraint absorbs overlap as local plastic stroke (one-way
    # return map) and reversible compression. A gap never pulls on the road.
    q=np.array([0.,lean,.024])
    q[0]=.092-support(*q[1:])[0].min()
    v=np.array([-drop,-1.06,-.015])
    plastic=np.zeros(6)
    rows=[]
    force_max=0.; impulses=np.zeros(6)
    energy=0.; deepest=0.
    for i in range((215-69)*N+1):
        foot,J=support(*q[1:])
        gap=q[0]+foot+plastic
        speed=J@v
        shortening=np.maximum(0.,-gap)
        new=np.maximum(0.,(K*shortening-YIELD-HARDEN*plastic)/(K+HARDEN))
        new=np.minimum(new,LIMIT-plastic)
        energy+=float((new@(YIELD+HARDEN*(plastic+.5*new))))
        plastic+=new
        elastic=np.minimum(.090,shortening-new)
        residual=gap+new+elastic
        deepest=max(deepest,float(-np.min(residual)))
        force=np.where(gap<0,np.maximum(0.,K*elastic-DAMP*speed),0.)
        force_max=max(force_max,float(force.sum()))
        impulses+=force*DT
        if i%N==0:
            rows.append(dict(f=69+i//N,pose=q.tolist(),velocity=v.tolist(),
                             elastic=elastic.tolist(),plastic=plastic.tolist(),
                             closest_m=float(residual.min()),active=int(np.sum(force>0)),
                             peak_N=force_max,impulse_Ns=impulses.tolist(),
                             irreversible_J=energy,max_unresolved_m=deepest))
            force_max=0.;impulses[:]=0.
        # The first sample of each photographed interval is not a new impact.
        a=(J.T@force)/INERTIA
        a[0]-=9.81
        # While loaded, the trapped glazing, abraded rails and constrained
        # tow direction dissipate angular motion. No virtual lift force.
        a[1:]-=min(1.,float(force.sum())/16000.)*np.array([6.,13.])*v[1:]
        v+=a*DT
        q+=v*DT
    return rows


def row(f):
    return solve()[min(215,max(69,f))-69]

if __name__=='__main__':
    for r in solve():
        if r['f']<95 or r['f'] in (101,114,137,186,215):
            print(r['f'],np.round(r['pose'],3),round(r['peak_N']/1e3,1),
                  np.round(np.array(r['plastic'])*100).astype(int),
                  round(r['closest_m'],4),round(r['max_unresolved_m'],5))

