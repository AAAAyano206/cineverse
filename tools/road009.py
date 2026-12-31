"""Wet ground in a road-fixed chart. Paint and wear share a common surface."""
import cv2
import numpy as np
from slide009 import A, B, SLOPE, smooth

H, W = 768, 1344
TOP, LEFT = 280, 260
TH, TW = 1170, 6440
F = np.float32


def chart_speed(v):
    # Empirical perspective along parallel lines on this one wet road.
    return np.maximum(.34, 1.+.00179*(v-245.))


def noise(rng, w, h, sx, sy):
    return cv2.resize(rng.standard_normal((max(2,int(h/sy)),max(2,int(w/sx))),
                      dtype=F), (w,h), interpolation=cv2.INTER_CUBIC)


def grade(src):
    return np.clip(src,0,255).astype(np.uint8)


# Road coordinates at x=437. The far rows become thinner in projection.
# Start, length and gap come from the last source frame, in native pixels.
MARKS = [
    (-23, 699, 91, 266, 1.3), (-5, 679, 108, 286, 1.55),
    (16, 666, 114, 313, 1.65), (43, 646, 128, 347, 1.85),
    (77, 622, 146, 394, 2.15), (116, 592, 179, 445, 2.35),
    (188, 550, 211, 531, 2.9), (243.45, 0, 0, 0, 5.25),
    (290, 447, 231, 738, 3.8), (447, 331, 313, 913, 6.5),
    (749, 102, 431, 1194, 9.1)
]


def shoulder(bed, u, v, rng):
    """Wet verge beyond the last lane and a galvanized double wave rail."""
    h,w = 269,bed.shape[1]
    def field(sx,sy):
        return noise(rng,w,h,sx,sy)
    y = v[:h]+42.
    trees = field(29.,74.)*6.3+field(8,41)*3.8+field(5,8)*3.
    trees += field(2.,2.)*2.7+field(88.,38.)*7.2
    tree = np.array([32.,35.,23.],F)+trees[...,None]
    tree += np.clip(y+75.,0.,60.)[...,None]*.16
    # Soft roadside shapes behind the guard rail.
    treescape = cv2.GaussianBlur(tree,(0,0),2.8)
    seam = np.clip((-y+8.)/7.,0.,1.)[...,None]
    zone = bed[:h]
    zone += (treescape-zone)*seam
    # Concrete base, expansion seams, rail posts and beads.
    posts = abs((u+26.)%87.-43.5)
    rails = np.interp(y,[-20.,-19.,-17.,-15.,-13.,-11.,-10.,-8.,-6.,-5.,-3.,-1.,0.,3.,6.,10.,11.,14.,16.],
                      [25.,65.,130.,99.,62.,52.,60.,91.,73.,59.,49.,38.,27.,23.,50.,65.,48.,25.,32.]).astype(F)
    rails = rails + field(195,17)*8.+field(18,2.)*3.+field(2,1.)*4.
    rails += np.clip((posts-2.)*-9.,-19.,0.)*np.clip((y+2.)/3.,0.,1.)
    rails -= ((abs((u+1)%352.-176.)<.82)&(y<2.))*18.
    rails += ((abs((u+29)%438.-219.)<4.)&(y< -13.)&(y> -17.))*63.
    coat = np.array([8.,2.,-5.],F)+rails[...,None]
    trim = (np.clip((y+20.)/1.3,0.,1.)*np.clip((19.-y)/4.,0.,1.))[...,None]
    zone += (cv2.GaussianBlur(coat,(0,0),1.2)-zone)*trim
    bed[:h] = zone


def scorebed(bed,u,v,rng):
    """Gouges and fine wash in road space, left behind by the contact patch."""
    from slide009 import D, V
    world = (u-A)/chart_speed(v)
    q = np.clip(1.-2.*world/(D*V),0.,1.)
    f = D*(1.-np.sqrt(q))
    # Last scrub follows the same path as the shell, with a gap at each edge.
    y = 245.-68.*(1.-np.exp(-f/18.)*np.maximum(0.,1.-f/D)**.45)
    strip = noise(rng,bed.shape[1],1,29,1)
    fade = np.clip((world+48.)/100.,0.,1.)*np.clip((V*D*.5-world)/34.,0.,1.)
    for offset,amp,width in [(-5,6.,1.7),(1,11.,1.1),(7.,8.,.65),(10.,3.,2.1)]:
        dist = (v-y-offset-strip*.55)/width
        scar = np.exp(-.5*dist*dist)*fade*amp*np.clip(.86+.28*strip,.15,1.2)
        bed -= scar[...,None]


def build():
    """Compose a nonrepeating extended road surface once for this take."""
    rng = np.random.default_rng(90917)
    u = np.arange(TW,dtype=F)[None,:]-LEFT
    v = np.arange(TH,dtype=F)[:,None]-TOP
    def layer(sx,sy):
        return noise(rng,TW,TH,sx,sy)
    # Striated aggregate, pavement repairs, moving wet specular fields.
    bed = 54. + 3.9*layer(175,56) + 3.3*layer(81,14)
    bed += 2.3*layer(30,3.7)+2.15*layer(10,1.5)+1.7*layer(65,1.2)
    bed += 3.4*layer(3.,1.)+3.9*layer(1.,1.)
    bed -= np.clip((v-465.)*.035,0,13)
    for y in (12,69,142,212,225,319,402,477,526,552,605,666):
        k = noise(rng,TW,1,460,1)
        width = rng.uniform(1.8,5.2)
        bed -= (5.5+1.4*k)*np.exp(-.5*((v-y-k*3.)/width)**2)
    wet = np.maximum(0,layer(192,195)-.68)**2
    wet = np.minimum(22, wet*6.2)
    bed += wet * np.clip(.84+.29*layer(8,2)+.32*layer(21,8),0.,2.1)
    for x0,y0,sx,sy,brightness in (
            (100,548,61,85,28),(1420,218,56,112,23),(1728,138,48,60,28),
            (1925,455,52,98,25),(2742,515,43,142,49),(2924,42,30,62,12),
            (3352,151,57,105,26),(3885,432,63,146,20),(4032,288,45,111,23)):
        y0 += TOP
        x0 += LEFT
        a,b = max(0,x0-3*sx),min(TW,x0+3*sx)
        c,d = max(0,y0-3*sy),min(TH,y0+3*sy)
        ripple = noise(rng,b-a,d-c,6,1.3)
        warp = noise(rng,b-a,d-c,56,5)
        glow = np.exp(-.5*(((u[:,a:b]+LEFT-x0+warp*10.)/sx)**2+
                          ((v[c:d]+TOP-y0)/sy)**2))
        bed[c:d,a:b] += glow*brightness*np.clip(.53+.48*ripple+.42*warp,0.,3.)
    # Soft reflected light shafts and puddles are anchored to the plane
    # at paired stations. Compensate longitudinal perspective for the streak.
    for x0,y0,sy,w,gain in [(1380,335,52,39,35),(1790,148,69,18,52),
             (2350,335,77,43,42),(2080,510,94,46,47),(2485,112,45,33,30),
             (2700,356,67,32,48),(2897,144,68,57,17)]:
        yy = (v-y0)/sy
        warp = layer(51,3)*7.+layer(6,1.4)*2.
        xx = (u-A-x0*chart_speed(v)+warp)/w
        bed += gain*np.exp(-.5*(yy**2+xx**2))*np.clip(.81+layer(9,1.6)*.46,.08,1.85)
    del wet
    bed = np.stack([bed+6.5,bed,bed-10.8],axis=2)
    shoulder(bed, u, v, rng)
    for y,x0,span,period,thick in MARKS:
        # Feather chipped edges and discolour the road paint in material space.
        a,b = int(TOP+y-thick-4),int(TOP+y+thick+5)
        dist = abs(v[a:b]-y+noise(rng,TW,b-a,5,4)*.13)
        alpha = np.clip((thick/2.+.68-dist)/1.36,0,1)
        if period:
            p = (u-x0+period*.5)%period - period*.5
            if y==188:
                # Continue the last visible dash, then widen the next gap
                # where the road straightens. Keep paint clear of the final roof.
                p = np.where(u>1400.,(u-1639.+319.5)%639.-319.5,p)
            end = np.clip((np.minimum(p,span-p)+2.)/4.,0,1)
            alpha *= end*(.73+.24*np.clip((y+15.)/240.,0.,1.))
            if y<84:
                alpha *= 1.-np.clip((u-1070.)/900.,0.,1.)*(.77 if y in (4,43) else .24)
            tint = [196,192,183] if y<300 else [194,194,192]
        else:
            tint = [107,200,220]
        scratch = noise(rng,TW,b-a,1.4,1.2)
        variation = noise(rng,TW,b-a,66.,4.)
        color = np.array(tint,F)+(10*scratch+8*variation)[...,None]
        bed[a:b] += (color-bed[a:b])*alpha[...,None]
    # Air light for the distance, in the continuation above the old crop.
    haze = np.clip((-v-48.)/140.,0.,1.)
    bed += (np.array([87,80,67],F)-bed)*haze[...,None]*.28
    # Gouges have their own visibility pass behind the roof.
    return grade(bed)


class Ground:
    def __init__(self,plate):
        self.u = np.arange(W,dtype=F)[None,:]
        self.v = np.arange(H,dtype=F)[:,None]
        asphalt = build()
        rng = np.random.default_rng(9177)
        drag = np.zeros((TH,TW,1),F)
        scorebed(drag,np.arange(TW,dtype=F)[None,:]-LEFT,np.arange(TH,dtype=F)[:,None]-TOP,rng)
        self.trail = drag[:,:,0]
        self.atlas = [asphalt,cv2.blur(asphalt,(6,1)),cv2.blur(asphalt,(19,1))]
        # Match the last photographed texture at hand-off only. Discard all
        # moving objects, mist, shadows and their light streaks from this map.
        mask = np.ones((H,W),F)
        for x,y,rx,ry in ((333,190,348,99),(436,225,183,132),(774,172,222,133),
                           (926,228,66,68),(132,162,180,78)):
            mask *= np.clip((((self.u-x)/rx)**2+((self.v-y)/ry)**2-.84)*2.,0.,1.)
        mask *= np.clip(np.minimum(np.minimum(self.u,W-1-self.u),
                        np.minimum(self.v,H-1-self.v))/14.,0.,1.)
        # Never mix two different line centres where the real plate ends.
        # Handle the lane paint as part of the new road all the way across.
        v0 = (self.v-B-SLOPE*(self.u-A))/(1.+.000107*(self.u-A))+245.
        for y, *_ in MARKS:
            mask *= np.clip((abs(v0-y)-8.)/5.,0.,1.)
        mask *= np.clip((1350.-self.u)/162.,0.,1.)
        bright = (plate[:,:,1]>137).astype(np.uint8)
        bright = cv2.dilate(bright, np.ones((13,17),np.uint8))
        # Exclude paint remnants but keep soft, bright puddles intact.
        mask *= 1.-cv2.GaussianBlur(bright.astype(F),(0,0),4.8)
        guide = np.minimum(np.minimum(self.u,W-1-self.u),np.minimum(self.v,H-1-self.v))
        clear = np.maximum(np.clip((self.v-362.)/55.,0.,1.),
                           np.clip((84.-self.v)/35.,0.,1.))
        # The right-hand dash is truncated on the real plate. Its
        # continuation uses the new painted line instead of splicing tips.
        clear = clear * (1.-np.clip((self.u-775.)/230.,0.,1.)*np.clip((self.v-365.)/55.,0.,1.))
        mask = np.maximum(mask,clear*np.clip(guide/42.,0.,1.))
        # A short, road-registered transfer on the unobstructed outer rows.
        # It keeps fine highlight structure up to the first lane transition.
        self.edge = np.clip((np.maximum(self.v-350.,96.-self.v))/55.,0.,1.)
        self.source = np.dstack((plate,grade(mask*255.)))

    def render(self,m):
        fscale = m['scale']
        x = self.u-m['x']
        v = (self.v-m['y']-SLOPE*x)/(fscale+.000107*x) + 245. + m['side']
        # Vertical roadside members and painted strokes share station
        # velocity across their thickness. Interpolate in the gaps.
        row = np.maximum(v, -22.)
        for station,_,_,_,width in MARKS:
            dv = row-station
            radius = width*.65+1.2
            row = row-dv*np.clip((2.*radius-abs(dv))/radius,0.,1.)
        u = x/fscale + A + m['forward']*chart_speed(row)
        mx, my = u+LEFT,v+TOP
        blur_index = 2*(m['speed_mps']/17.)**1.24
        i = min(1,int(blur_index))
        a = cv2.remap(self.atlas[i],mx,my,cv2.INTER_LINEAR)
        b = cv2.remap(self.atlas[i+1],mx,my,cv2.INTER_LINEAR)
        road = cv2.addWeighted(a,1.-blur_index+i,b,blur_index-i,0)
        n = m['frame']-95
        if n<22:
            src_y = B+(v-245.)+(SLOPE+.000107*(v-245.))*(u-A)
            plate = cv2.remap(self.source, u,src_y,cv2.INTER_LINEAR)
            fade = plate[:,:,3:4].astype(F)*((1.-smooth((n-1.)/21.))/255.)
            # Gradually replace the high-contrast photographed lane marks.
            paint = np.clip((plate[:,:,1].astype(F)-95.)/28.,0.,1.)
            paint = cv2.dilate(paint, np.ones((11,21),np.uint8))
            fade *= 1.-(paint*self.edge*smooth((n-1.)/4.))[:,:,None]
            road = grade(road.astype(F)+(plate[:,:,:3].astype(F)-road)*fade+.5)
        gouge = cv2.remap(self.trail,mx,my,cv2.INTER_LINEAR)
        fade = np.clip((-x-17.)/48.,0.,1.)
        return grade(road.astype(F)+(gouge*fade*1.49)[...,None]+.5)
