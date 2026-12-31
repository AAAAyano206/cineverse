"""Road-registered light, distant architecture and water for one tracking shot."""
import cv2
import numpy as np

from road009 import Ground as Original, A, TOP, LEFT, SLOPE, W, H, F, noise, grade, chart_speed
from slide009 import CUT, smooth
from surface010 import sky

# Warm windows are sparse and grouped. The warm streak in the water and the
# opening above the kerb refer to the same longitudinal station.
WINDOWS = (884., 1016., 1794., 2030., 2092., 2785., 2876., 3431.)
FAR = float(chart_speed(-22.))


def plant(rng, canvas, x, y, s):
    """Clumps of wet leaves at the base of the glass wall."""
    for i in range(round(125*s)):
        a, b = rng.normal(0., 1., 2)
        tone = rng.uniform(15., 41.) + 5.*b
        xy = round(x+14*a*s), round(y-(abs(b)*7.+6.)*s)
        cv2.ellipse(canvas, xy, (int(rng.integers(2, 6)), 2), rng.uniform(-60,60),
                    0., 360., (tone*.65, tone*1.06, tone*.83), -1)


def frontage(rng, strip):
    """Build the glass and concrete backdrop from the opening's roadside band.

    Rectify a narrow material strip above the guardrail at F20. It contains
    neither vehicle nor any of the road. Use its hue and stained-concrete
    variation along the sill, behind the closer barrier.
    """
    h, w = 230, 3460
    y, x = np.indices((h, w), dtype=F)
    world = (x-LEFT-A)/FAR
    s = sky(world)
    t = (x+8.) % 67.
    panel = ((x+8.)//67.).astype(np.int32)
    glass = 31. + 14.*s + rng.normal(0., 5., panel.max()+1).astype(F)[panel]
    glass += noise(rng, w, h, 11., 62.)*7. + noise(rng, w, h, 70., 16.)*4.
    glass -= 12.*(abs(t-8.)<1.5) + 19.*(t<3.) + 9.*((y+13.) % 28.<1.9)
    wall = glass[..., None]*np.float32([1.06, 1., .86])
    # Rectangular light sources seen behind glazing, partially occluded by fins.
    for j, station in enumerate(WINDOWS):
        dx = x-(LEFT+A+station*FAR)
        dy = y-(157. if j%3 else 137.)
        lamp = np.clip(((8.+(j*5)%11)-abs(dx))*.55, 0., 1.)*np.clip(((2.8+(j*7)%3)-abs(dy))*.83, 0., 1.)
        lamp *= np.where((t<4.) | (abs(t-8.)<1.3), .12, 1.)
        wall += (lamp*(.53+.19*(j%3))+cv2.GaussianBlur(lamp,(0,0),6.)*.99)[...,None]*np.float32([74.,139.,214.])
    wall -= ((y%28.<2.) | (abs(t-30.)<1.2))[...,None]*9.
    # F20 rail is y = 39 + .039*x. Sampling remains above it.
    u = (x*.96+115.) % 2530.
    u = np.where(u>1265.,2530.-u,u)+40.
    v = np.clip(39.+.039*u-5.-(209.-y)*.88,0.,94.)
    material = cv2.remap(strip[:96],u,v,cv2.INTER_LINEAR)
    sill = np.clip((y-176.)/2.,0.,1.)[...,None]
    wall += (material*.78+10.-wall)*sill
    for p in range(15, w, 259):
        wall[:,p:p+13] *= .49
        wall[:,p+13:p+16] *= 1.17
    for i in range(105):
        plant(rng,wall,int(rng.integers(w)),217,rng.uniform(.38,1.32))
    # Roadside steel rail, its bevels, seam bolts and reflectors.
    for p in range(13,w,74):
        wall[207:,p:p+6] = (33,32,29)
        wall[209:,p:p+2] += 29.
    for j,level in enumerate((73,124,79,45,37,32,44,69,56,28,19)):
        wall[202+j] = level + np.float32([7,3,-2]) + noise(rng,w,1,107.,2.).T*7.
    for p in range(15,w,259):
        wall[202:212,p:p+1] *= .6
        wall[203:207,p+3:p+8] = (106,161,189)
    wall += noise(rng,w,h,2.2,1.2)[...,None]*3.
    wall += (np.float32([85.,79.,71.])-wall)*.095
    return cv2.GaussianBlur(grade(wall), (0,0), 1.14)


def illumination(rng):
    """Banded wet and dry patches alter the width and colour of reflected light."""
    h, w = 756, 4910
    y, x = np.indices((h,w),dtype=F)
    x -= LEFT+A
    y -= 24.
    def field(sx,sy):
        return noise(rng,w,h,sx,sy)
    station = x/chart_speed(y)
    ripple = field(6.,1.45)*4. + field(19.,3.)*6. + field(63.,11.)*9.
    wetness = np.clip(.57+field(111.,26.)*.21+field(36.,7.)*.25+field(12.,2.)*.18,0.,1.)
    gap = sky(station+ripple)
    reflection = (gap-.51)*(4.+wetness*10.) + wetness*field(17.,2.)*5.1
    # Preserve local pavement contrast in the darks and break the regular
    # distribution of directionally stretched highlights.
    reflection += np.clip(gap-.64,0.,1.)*np.maximum(field(82.,46.),0.)*wetness*34.
    reflection += field(156.,102.)*3.2 + field(43.,23.)*1.75
    return np.dstack([reflection, ripple, wetness])


def window_glow(u, v, m, field):
    # The virtual image stays directly below the pane as the camera moves.
    # The roughness/distortion map moves with the pavement.
    column = u-LEFT-A + m['forward']*FAR
    dx = column + field[...,1]*.58
    pattern = np.zeros_like(v)
    for i, pos in enumerate(WINDOWS):
        x = pos*FAR
        a, b = np.searchsorted(column[0],[x-104.,x+104.])
        if a == b:
            continue
        dy = v[:,a:b]-(42.+i%2*31.)
        dist = dx[:,a:b]-x
        pattern[:,a:b] += np.exp(-.5*((dist/(11.+i%3*1.5))**2+(dy/78.)**2))
    return field[...,0:1]*np.float32([.97,1.,1.04])+(
        52.*pattern*field[...,2])[...,None]*np.float32([.37,.71,1.])


class Ground(Original):
    def __init__(self, plate, strip):
        super().__init__(plate)
        rng = np.random.default_rng(101512)
        wall = frontage(rng,strip)
        self.facade = [wall,cv2.blur(wall,(5,1)),cv2.blur(wall,(12,1))]
        tex = illumination(rng)
        self.light = [tex,cv2.blur(tex,(6,1)),cv2.blur(tex,(17,1))]

    def render(self, m):
        road = super().render(m)
        fade = smooth((m['frame']-CUT-1.)/17.)
        if not fade:
            return road
        x = self.u-m['x']
        v = (self.v-m['y']-SLOPE*x)/(m['scale']+.000107*x)+245.+m['side']
        u = x/m['scale'] + LEFT+A
        index = 2.*m['speed_mps']/17.
        k = min(1,int(index))

        def pick(stack, mx, my):
            args = dict(interpolation=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            a = cv2.remap(stack[k],mx,my,**args)
            b = cv2.remap(stack[k+1],mx,my,**args)
            return cv2.addWeighted(a,1.-index+k,b,index-k,0.)

        light = pick(self.light,u+m['forward']*chart_speed(v),v+24.)
        # Attenuate the extra light on diffusely reflecting road paint.
        a = np.clip((148.-road[:,:,1])*.018,0.,1.)*fade
        a *= np.clip((v+32.)/18.,0.,1.)
        output = road.astype(F) + window_glow(u,v,m,light)*a[...,None]
        # Retain the boundary of the 009 roadside. A vertical object shares
        # the station of its base, not the velocity of each road scanline.
        n = min(225, int(max(0, m['y'] - (245.+m['side']+5.)*m['scale']+65.)))
        if n:
            h = v[:n]
            xx = np.broadcast_to(u+m['forward']*FAR,h.shape)
            wall = pick(self.facade,xx,h+252.)
            mix = np.clip((-h-22.)/7.,0.,1.)*fade
            output[:n] += (wall-output[:n])*mix[...,None]
        return grade(output+.5)
