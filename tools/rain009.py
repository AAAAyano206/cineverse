"""Wet-road shadows, rough reflected light, spray and settling atmosphere."""
import cv2
import numpy as np
from math import exp, sin
from road009 import Ground, W, H, F, noise, grade
from body009 import Shell, Passing
from slide009 import sample, smooth, CUT, STOP, SLOPE


def composite(frame,part):
    x,y,rgb,a = part
    h,w = a.shape
    target = frame[y:y+h,x:x+w]
    h,w = target.shape[:2]
    target[:] += (rgb[:h,:w]-target)*a[:h,:w,None]


def bell(x,y,u,v,rx,ry):
    return np.exp(-.5*(((x-u)/rx)**2+((y-v)/ry)**2))


def wetprint(frame, part, cx, cy, scale, rng, silver=False):
    """Rain-darkened footprint, then a wavy, vertically attenuated reflection."""
    x0,y0,rgb,alpha = part
    x,y = max(0,int(cx-252*scale)),max(0,int(cy-95*scale))
    zone = frame[y:int(cy+218*scale),x:int(cx+252*scale)]
    h,w = zone.shape[:2]
    if not w or not h:
        return
    u = (np.arange(w,dtype=F)[None,:]+x-cx)/scale
    v = (np.arange(h,dtype=F)[:,None]+y-cy)/scale
    disturbance = noise(rng,w,h,29.,1.22)
    d2 = noise(rng,w,h,9,1.4)
    if silver:
        depth = v+2.+u*.016
        shade = .83*np.exp(-.68*((u/159.)**6+((depth+3.)/19.)**2))
        shade += .14*bell(u,depth,0,12,114,39)
        horizon = cy-(u*.016+1.)*scale
    else:
        depth = v-.17*u-3.
        shade = .64*np.exp(-.6*(((u-2.)/136.)**4+((depth-1.)/25.)**2))
        shade += .22*bell(u,depth,14,11,116,39)
        shade += .22*bell(u,depth,-16,1,67,6)
        shade += .44*bell(u,v-.37*u,-67,5,53,9)
        shade += .23*bell(u,v-.3*u,-97,0,48,20)
        horizon = cy+np.clip(.15*u+7.,-18.,22.)*scale
    zone *= (1.-np.minimum(shade,.91))[...,None]
    rv = np.maximum(0,(np.arange(h,dtype=F)[:,None]+y-horizon)/scale)
    shift = .5+.09*rv
    xs = u*scale+(cx-x0)+shift*(disturbance+.65*d2)
    ys = horizon-y0-rv*scale*.92+shift*(d2+disturbance)
    reflect = np.dstack([rgb*alpha[...,None],alpha])
    reflect = cv2.GaussianBlur(reflect,(0,0),sigmaX=3.4,sigmaY=6.)
    wet = cv2.remap(reflect,xs,ys,cv2.INTER_LINEAR)
    fade = .48*np.exp(-rv/79.)*(.9+.11*d2)
    fade *= np.clip((depth+10.)/14.,0,1)
    zone += (wet[:,:,:3]*.72-zone*wet[:,:,3:4])*fade[:,:,None]
    if silver:
        # Back light and leading headlamp have different wet-road spectra.
        shiver = np.clip(1.+.28*d2+.18*disturbance,.2,1.9)
        for xi,yi,tone in ((-146,51,[7.,11.,46.]),(143,38,[66.,88.,102.])):
            glow = bell(u+2.*disturbance,v,xi,yi,7.5,19.)*shiver
            zone += glow[...,None]*np.array(tone,F)
    else:
        # Diffuse headlight echoes and narrow blue reflection from plate.
        for xi,yi,rx,ry,tone in ((39,49,13,20,(10,12,15)),(134,37,7,24,(8,10,12)),
                                (94,56,15,27,(10,5,1))):
            glow = bell(u+2.*disturbance,v,xi,yi,rx,ry)*np.clip(1.+.35*d2,.1,1.7)
            zone += glow[...,None]*np.array(tone,F)


class Mist:
    def __init__(self):
        rng = np.random.default_rng(9116)
        # Frozen noise in the plume's moving frame plus per-frame droplets.
        self.field = noise(rng,2350,304,43,19)*.21+noise(rng,2350,304,13,7)*.095
        self.field += noise(rng,2350,304,5,3)*.064

    def trail(self,frame,cx,cy,m,passing=False):
        n = m['frame']-CUT
        s = m['scale'] if not passing else 1.
        ratio = m['speed_mps']/17.
        if not passing:
            ratio = .82*ratio+.18*max(0.,1.-(n-11.)/(STOP-CUT))
        elif cx>W:
            ratio = max(0.,1.-(cx-W)/441.)
        else:
            ratio = 1.
        if ratio<=0 or cx>W+480:
            return
        x,y = max(0,round(cx-870.)),max(0,round(cy-230.))
        zone = frame[y:round(cy+65.),x:round(cx+140.)]
        h,w = zone.shape[:2]
        if not w or not h:
            return
        u = (np.arange(w,dtype=F)[None,:]+x-cx)/s
        v = (np.arange(h,dtype=F)[:,None]+y-cy)/s
        along = np.maximum(0.,-u)
        width = (13.+.154*along)*(.42+.58*ratio)
        center = .168*u if not passing else .059*u
        reach = max(19.,ratio*(335 if not passing else 232))
        a = np.exp(-.5*((v-center)/width)**2-.5*(along/reach)**2)
        a *= np.clip((12.-u)/45.,0.,1.)
        advect = n*12 if passing else m['forward']*.43
        haze = cv2.remap(self.field,np.broadcast_to(u+796.+advect,(h,w)),
                         np.broadcast_to(v+185.+n*.21,(h,w)),cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_REFLECT)
        haze = np.clip(1.+haze*.64,.2,1.6)
        strength = ratio**.86*(.31 if passing else .42)
        if not passing:
            # Bright core at the rear-view seam disperses in the first second.
            strength += .24*exp(-n/10.)
        a *= haze*strength
        zone += (np.array([191.,184.,174.],F)-zone)*np.minimum(a,.7)[...,None]

    def spatter(self,frame,m,rng):
        n = m['frame']-CUT
        rate = m['speed_mps']/17.
        if not rate:
            return
        s = m['scale']
        # Near contact is in front of the window. Spray is advected toward
        # the trailing edge, with a fan of short ballistic bead trajectories.
        cx = m['x']-52.*s
        cy = m['y']-s*(1.+23.*m['yaw'])
        x0,y0 = round(cx-230.),round(cy-65.)
        zone = frame[y0:y0+113,x0:x0+315]
        h,w = zone.shape[:2]
        u = (np.arange(w,dtype=F)[None,:]+x0-cx)/s
        v = (np.arange(h,dtype=F)[:,None]+y0-cy)/s
        turbulence = noise(rng,w,h,5.,1.75)
        core = bell(u,v-.19*u,-12.,1.,33.*rate+6.,4.*rate+1.6)
        plume = bell(u,v-.09*u,-42.,-2.,59.*rate+8.,11*rate+2.)
        a = rate**.73*(core*.48+plume*.19)*np.clip(1.+turbulence*.19,.04,1.55)
        zone += (np.array([199,188,168],F)-zone)*a[...,None]
        specks = np.zeros((h,w),F)
        count = int(164*rate)
        age = rng.random(count)
        x = rng.normal(0,12,count)-age*rng.uniform(30.,164.,count)*rate
        y = (.14*x+2.+rng.normal(0.,2.,count)-age*(1.-age)*rng.uniform(-40.,84.,count)*rate)
        pts = (np.rint(y*s+cy-y0).astype(int),np.rint(x*s+cx-x0).astype(int))
        ok = (pts[0]>=0)&(pts[0]<h)&(pts[1]>=0)&(pts[1]<w)
        specks[pts[0][ok],pts[1][ok]] = ((1.-age)*rng.uniform(20.,205.,count)*rate)[ok]
        zone += cv2.GaussianBlur(specks,(0,0),sigmaX=1.,sigmaY=.5)[...,None]


class Grit:
    """Small dark trim chips with two damped bounces, locked to the wet road."""
    def __init__(self):
        rng = np.random.default_rng(20261231)
        self.chips = []
        for seconds in (4.12,4.48,4.60,5.03,5.72,6.25,6.47,7.09,7.63):
            for i in range(int(rng.integers(5,10))):
                f = round(seconds*24)+int(rng.integers(-2,3))
                station = sample(f)
                s = station['speed_mps']/17.
                self.chips.append((f,station['forward']+rng.uniform(-79.,-41.),
                    station['side']+rng.uniform(-6.,2.),s*rng.uniform(6.,29.),
                    rng.uniform(-1.45,3.25)*(.6+s),rng.uniform(6.,27.)*(.5+s),
                    rng.uniform(.5,1.6) if i else rng.uniform(2.,4.),rng.uniform(0,6.28),
                    rng.uniform(0.,1.)))
    def draw(self,frame,m):
        s = m['scale']
        # Integrate the moving flecks and their shadows into the shutter
        # footprint instead of stamping high-contrast points over the wet road.
        under = frame.copy()
        for f,u,v,vx,vy,height,r,phase,gloss in self.chips:
            t = m['frame']-f
            if t<0:
                continue
            # Friction arrest and successive short ballistic hops.
            dt = min(21.,t)
            path = dt*(1.-dt/42.)
            travel = u+path*vx-m['forward']
            row = v+path*vy
            x = m['x']+s*travel*(1.+.00179*row)
            if x<4 or x>W-5:
                continue
            ground = m['y']+(row-m['side'])*(s+.000107*(x-m['x']))+SLOPE*(x-m['x'])
            h = 0.
            for start,period,e in ((0,7,1.),(7,4,.31),(11,2,.08)):
                if start<=t<start+period:
                    w = (t-start)/period
                    h = height*4.*w*(1.-w)*e
            angle = phase+min(t,13)*1.07
            diffuse = np.array([37.,31.,25.])
            spec = (max(0.,sin(angle))**5)*gloss
            color = diffuse + np.array([134.,128.,124.])*spec
            dy = h*.34
            y = ground-dy
            if h>1:
                cv2.ellipse(frame,(round(x),round(ground)),(round(r),1),0,0,360,(28,23,16),-1)
            dx,dy = r*np.cos(angle),r*np.sin(angle)*.6
            cv2.line(frame,(round(x-dx),round(y-dy)),(round(x+dx),round(y+dy)),
                     tuple(map(float,color)),2 if r>2.4 else 1)
        frame[:] = under + cv2.GaussianBlur(frame-under,(0,0),sigmaX=.68+.205*m['speed_mps'],sigmaY=.61)


class Shot:
    def __init__(self,plate):
        self.ground = Ground(plate)
        self.wreck = Shell(plate)
        self.silver = Passing(plate)
        self.spray = Mist()
        self.grit = Grit()
        self.residual = None
        # At exactly the source viewpoint, compare diffuse light on the
        # replacement layers with the photographed illumination and plume.
        # Transfer the low frequencies only, without copying any silhouettes.
        predicted = self.frame(CUT)
        diffuse = plate.astype(F)-predicted.astype(F)
        self.residual = cv2.GaussianBlur(diffuse,(0,0),sigmaX=15.,sigmaY=8.4)
        self.residual[360:] *= .18

    def frame(self,f):
        m = sample(f)
        n = f-CUT
        rng = np.random.default_rng(90210+f)
        shot = self.ground.render(m).astype(F)
        car = self.wreck.project(m)
        silver = self.silver.project(m)
        sx,sy = 799.+12.8*n+.237*n*n,201.-.62*n+.058*n*n
        if silver is not None:
            wetprint(shot,silver,sx,sy,1.-.0017*n,rng,True)
        self.spray.trail(shot,sx-86.,sy-3.,m,True)
        if silver is not None:
            composite(shot,silver)
        wetprint(shot,car,m['x'],m['y'],m['scale'],rng)
        self.spray.trail(shot,m['x']-39.*m['scale'],m['y']-6.,m)
        self.grit.draw(shot,m)
        composite(shot,car)
        self.spray.spatter(shot,m,rng)
        if self.residual is not None and n<13:
            shift = np.float32([[1.,0.,m['x']-437.],[0.,1.,m['y']-268.]])
            fill = cv2.warpAffine(self.residual,shift,(W,H),borderMode=cv2.BORDER_REPLICATE)
            shot += fill*(1.-smooth((n-1.)/12.))
        finish(shot,m,rng)
        return grade(shot+.5)


def finish(shot,m,rng):
    """Fine rain and wet microglints persist after the camera comes to rest."""
    n = m['frame']-CUT
    fade = smooth(n/19.)
    ratio = m['speed_mps']/17.
    # In the last beat an occasional rain streak and rings provide movement
    # independent of the stopped vehicle. Keep them below highlight levels.
    glint = np.zeros((H,W),F)
    for i in range(int(550*fade)):
        x,y = int(rng.integers(0,W)),int(rng.integers(0,H))
        length = int(rng.integers(3,16))
        angle = int(-length*(.18+ratio*1.96))
        cv2.line(glint,(x,y),(x+angle,y+length),float(rng.uniform(2.,14.)),1)
    # Soft, sparse splashes on the road in the foreground.
    if fade:
        for i in range(126):
            x,y = int(rng.integers(0,W)),int(rng.integers(488,H))
            r = int(rng.integers(1,6))
            cv2.ellipse(glint,(x,y),(r,1),3,0,195,float(rng.uniform(4.,20.)),1)
    shot += cv2.GaussianBlur(glint,(0,0),.64)[...,None]
    shot += rng.standard_normal((H,W,1),dtype=F)*1.13
