"""A single lens response and a ground-constrained reflection of the roof."""
import cv2
import numpy as np

from body009 import Passing
from rain009 import Mist, Grit, composite, wetprint, finish
from road009 import H, W, F, grade
from slide009 import CUT, sample, smooth
import street010
import surface010


def near_field(shot, car, m):
    """Couple the close reflection to the projected edge of the actual shell.

    At the contact the reflection meets the metal, then spreads over wet
    asphalt. Mask away the tires, lifted rear quarter and unsupported nose.
    """
    cx, cy, rgb, alpha = car
    s = m['scale']
    h, w = alpha.shape
    start = round(m['y'])-76
    zone = shot[start:start+206, cx:cx+w]
    x = (np.arange(w,dtype=F)+cx-m['x'])/s
    rim = h-1-np.argmax(alpha[::-1]>.54,axis=0).astype(F)
    envelope = np.clip((x+123.)/31.,0.,1.)*np.clip((27.-x)/38.,0.,1.)
    rim = cv2.GaussianBlur(rim[None,:],(13,1),1.7)[0]
    d = (np.arange(len(zone),dtype=F)[:,None]+start-cy-rim)/s
    # No frame-seeded moving shadow at rest. The waviness belongs to the road.
    phase = (x+m['forward'])*.14
    waves = np.sin(phase*.41+d*1.24)+.71*np.sin(phase+d*1.87)
    distance = np.maximum(d,0.)
    xx = np.arange(w,dtype=F)[None,:]+waves*(.49+distance*.17)
    yy = rim[None,:]-distance*s*.86+(waves*.21-1.)*np.minimum(distance*.5,3.)
    echo = cv2.remap(cv2.GaussianBlur(rgb,(0,0),1.4, sigmaY=2.7),
                     xx,yy,cv2.INTER_LINEAR)
    weight = smooth((m['frame']-CUT)/18.)*envelope
    wet = weight*np.exp(-distance/21.)*np.clip(d*.4,0.,1.)
    zone += (echo*.76-zone)*(wet*.44)[...,None]
    occlusion = np.exp(-.5*((d-.2)/2.05)**2)*weight
    zone *= 1.-.55*occlusion[...,None]
    # The upside-down lamps are above the ground. Find their projected
    # brightness centroid instead of painting an unchanging light streak.
    f = smooth((m['frame']-CUT)/23.)
    for span in [(4.,59.),(110.,155.)]:
        xn = (x>span[0]) & (x<span[1])
        region = rgb[204:255, xn]
        bright = np.maximum(region[:,:,1]-111.,0.) * alpha[204:255,xn]
        mass = bright.sum()
        if mass < 1:
            continue
        center = float((bright*x[xn]).sum()/mass)
        ylamp = float((bright.sum(axis=1)*(np.arange(51)+204.+cy)).sum()/mass)
        elevation = (m['y']-ylamp)/s+20.
        y = (np.arange(len(zone),dtype=F)[:,None]+start-m['y'])/s
        glint = np.exp(-.5*((x-center+waves*2.6)/10.)**2-.5*((y-19.-elevation)/17.)**2)
        glint *= np.clip((y-16.)/15.,0.,1.)*np.clip(1.+.22*waves,.22,1.65)
        zone += glint[...,None]*np.float32([23.,28.,30.])*f*min(1.,mass/6100.)


class Shot:
    """Keep the original time and splash clocks. Re-light before projection."""
    def __init__(self, plate, strip, shell=surface010.Shell):
        self.ground = street010.Ground(plate, strip)
        self.wreck = shell(plate)
        self.silver = Passing(plate)
        self.spray, self.grit = Mist(), Grit()
        self.residual = None
        diffuse = plate.astype(F)-self.frame(CUT).astype(F)
        self.residual = cv2.GaussianBlur(diffuse,(0,0),sigmaX=15.,sigmaY=8.4)
        self.residual[360:] *= .18

    def frame(self, f):
        m = sample(f)
        n = f-CUT
        rng = np.random.default_rng(90210+f)
        frame = self.ground.render(m).astype(F)
        car = self.wreck.project(m)
        silver = self.silver.project(m)
        sx,sy = 799.+12.8*n+.237*n*n,201.-.62*n+.058*n*n
        if silver is not None:
            wetprint(frame,silver,sx,sy,1.-.0017*n,rng,True)
        self.spray.trail(frame,sx-86.,sy-3.,m,True)
        if silver is not None:
            composite(frame,silver)
        # Keep reflected skylight under the raised ends of the car.
        y = round(m['y'])
        area = frame[y-80:y+90,car[0]:car[0]+car[3].shape[1]]
        original = area.copy()
        wetprint(frame,car,m['x'],m['y'],m['scale'],rng)
        delta = np.maximum(original-area,0.)
        gain = smooth(n/22.)*.29
        col = (np.arange(area.shape[1],dtype=F)-242.)/m['scale']
        fade = np.clip((abs(col+39.)-40.)/70.,0.,1.)
        row = np.clip((86.-abs(np.arange(170,dtype=F)-80.))/36.,0.,1.)
        area += delta*(gain*row[:,None]*fade)[...,None]
        near_field(frame,car,m)
        self.spray.trail(frame,m['x']-39.*m['scale'],m['y']-6.,m)
        self.grit.draw(frame,m)
        composite(frame,car)
        self.spray.spatter(frame,m,rng)
        if self.residual is not None and n<13:
            shift = np.float32([[1.,0.,m['x']-437.],[0.,1.,m['y']-268.]])
            fill = cv2.warpAffine(self.residual,shift,(W,H),borderMode=cv2.BORDER_REPLICATE)
            frame += fill*(1.-smooth((n-1.)/12.))
        finish(frame,m,rng)
        return grade(frame+.5)


def rain(f):
    """Sparse, slanted drops and expanding, road-relative rain rings."""
    a = np.zeros((H,W),np.uint8)
    m = sample(f)
    velocity = m['speed_mps']/17.
    rng = np.random.default_rng(47600+f)
    for _ in range(260):
        x,y = int(rng.integers(W)),int(rng.integers(H))
        length = rng.uniform(3.,18.)
        dx = length*(.215+1.1*velocity)
        cv2.line(a,(x,y),(round(x-dx),round(y+length)),int(rng.uniform(6.,31.)),1,cv2.LINE_AA)
    # Front third stays clear of both cars at every visible instant.
    if f>121:
        for age in range(7):
            old = sample(f-age)
            rng = np.random.default_rng(128347+f-age)
            for _ in range(63):
                x,y = rng.uniform(-50,W+380),rng.uniform(486,H+18.)
                y = (y-old['y'])*m['scale']/old['scale']+m['y']
                x = (x-old['x'])*m['scale']/old['scale']+m['x']
                x -= (m['forward']-old['forward'])*m['scale']*(1.+.0014*(y-m['y']))
                r = (age+1)*rng.uniform(1.05,1.86)
                gain = rng.uniform(35.,91.)*smooth((f-121)/32.)*(1.-age/7.)**1.35
                cv2.ellipse(a,(round(x),round(y)),(round(r),round(.26*r)),4.,0,192,
                            round(gain),1,cv2.LINE_AA)
    return cv2.GaussianBlur(a,(5,5),.66)


class Lens:
    """Shared highlight roll-off, weak light scatter and restrained print curve."""
    def __init__(self):
        u = np.arange(W,dtype=F)[None,:]/W-.5
        v = np.arange(H,dtype=F)[:,None]/H-.5
        self.field = 1.035-.185*(u*u+v*v)
        ramp = np.arange(256)
        anchors = [0,8,18,34,56,89,128,165,201,230,255]
        # These are artistic response curves, not a measured film stock.
        b = np.interp(ramp,anchors,[5,11,21,36,57,90,128,162,194,221,246])
        g = np.interp(ramp,anchors,[4,10,20,36,58,93,133,168,203,230,249])
        r = np.interp(ramp,anchors,[3,8,17,33,55,91,132,170,206,233,251])
        self.table = np.float32([b,g,r]).T.reshape(256,1,3)

    def apply(self, frame, f):
        color = cv2.LUT(frame,self.table)
        y = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        luminance = cv2.resize(y,(W//4,H//4),interpolation=cv2.INTER_AREA).astype(F)
        energy = np.maximum(luminance-95.,0.)**2/155.
        bloom = .15*cv2.GaussianBlur(energy,(0,0),1.18)
        bloom += .17*cv2.GaussianBlur(energy,(0,0),4.8)
        flare = cv2.resize(bloom,(W,H),interpolation=cv2.INTER_LINEAR)
        color *= self.field[...,None]
        color += flare[...,None]*np.float32([.83,.96,1.07])
        color += rain(f)[...,None]*np.float32([.85,.8,.75])
        return grade(color+.5)
