"""One pinhole tracking camera in road coordinates for primary, shadow and reflection."""
from batch017 import launch,save,require
from body031 import BODY,track
from field013 import board
from anchors012 import project
from road033 import Scene,ramp
from math import sin,cos,radians,exp
import numpy as np
import cv2

STREET=BODY+['street033.py','road033.cpp','road033.py']
SIZE=(1024,576)


def eased(x):
    q=min(1.,max(0.,x))
    return q*q*(3-2*q)


def camera(s,size=SIZE):
    w,h=size
    t=s['t']
    turn=eased((t-.5)/2.9)
    finish=eased((t-3.35)/4.1)
    az=radians(52+16*turn-19*finish)
    dist=10.25+.62*turn-1.55*finish
    shake=sum(p*exp(-max(0,t-d)*7)*sin(34*(t-d)) if t>d else 0.
              for p,d in ((.023,1.15),(.044,1.57),(.043,2.1),(.072,2.61)))
    eye=np.array([s['x']+dist*cos(az), s['y']*.6+dist*sin(az),
                  1.37+.20*turn-.45*finish+.014*sin(6*t)+shake])
    target=np.array([s['x']+.34-.53*turn+.45*finish,
                     s['y']*.53, .796+.142*eased((t-1.)/.51)-.18*eased((t-2.17)/.71)
                     +.012*sin(4.5*t)+.35*shake])
    z=target-eye
    z/=np.linalg.norm(z)
    right=np.cross(z,[0.,0.,1.])
    right/=np.linalg.norm(right)
    down=np.cross(z,right)
    return np.r_[eye,right,down,z,w*1.495,(w-1)/2,(h-1)/2]


def rays(c,uv):
    return c[9:12]+((uv-c[13:])/c[12])@c[3:9].reshape(2,3)


def test(n,out,scratch,scan):
    require(n==33,'scene')
    road=Scene(scratch,SIZE)
    path=track()
    rows=[]
    for i in (0,24,28,56,120):
        s=path['frames'][i]
        c=camera(s)
        a,b=[road.render(c,x) for x in (False,True)]
        corners=np.array([[x,y,0] for x in [19.92,21.07] for y in [.42,1.28]])
        r=rays(c,project(corners,c))
        pts=c[:3]-c[2]*r/r[:,2:]
        residual=float(np.linalg.norm(pts-corners,axis=1).max())
        d=cv2.absdiff(a,b)
        sky=np.arange(SIZE[1])<c[14]-c[11]/c[8]*c[12]
        rows.append(dict(frame=i,sky_delta=int(d[sky].max()),road_delta=float(d[461:].mean()),
                         corner_error=residual,all_corners_ahead=bool(np.all((corners-c[:3])@c[9:12]>0))))
        if i in (24,28):
            imgs=[ramp(v,c,path['trigger'])[0] for v in (a,b)]
            save(out/('pair.jpg' if i==24 else 'ramp.jpg'),board(*imgs,'033    /    F%d'%i,'FLAT','WET ASPHALT','CINEVERSE   /   ROAD'))
    peak=max(x['corner_error'] for x in rows)
    top=max(x['sky_delta'] for x in rows)
    low=min(x['road_delta'] for x in rows)
    return dict(rows=rows,gate=peak<.001 and top==0 and low>2,
                finding=f'路面角点最大回投误差 {peak:.2g} m，地平线上最大差 {top}，下方纹理平均差最小为 {low:.2f}。')


if __name__=='__main__':
    launch(test,STREET)
