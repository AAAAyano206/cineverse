"""Tracked body stations for one authorized shot. Coordinates are image observations.
The transverse offsets follow the visible cabin and the four rolling axle ends.
No camera calibration or recovered engineering dimensions are implied.
"""
import numpy as np
import cv2

# Rear/front hub, near/far foot of windshield, near light outer edge, far nose.
# The last two rows run into a side view, where the nose correction disappears.
FRONT = {
    0: [442,455, 716,517, 662,414, 771,386, 787,470, 903,442],
    5: [430,462, 710,526, 656,422, 762,390, 780,476, 900,445],
    10:[414,470, 699,530, 646,427, 745,394, 771,485, 883,449],
    16:[414,472, 708,528, 652,425, 747,390, 780,479, 882,443],
    20:[429,466, 723,517, 666,417, 756,383, 795,471, 889,435],
    24:[444,459, 742,510, 680,409, 770,377, 808,463, 902,428],
    28:[454,459, 753,510, 689,410, 779,376, 823,462, 913,427],
    32:[464,465, 770,515, 704,413, 790,381, 843,465, 927,430],
    36:[473,475, 792,525, 722,424, 806,385, 866,476, 946,437],
    38:[478,480, 804,530, 734,428, 815,389, 876,478, 955,442],
    40:[483,486, 814,535, 745,432, 822,393, 888,482, 965,446],
    42:[487,489, 824,535, 755,433, 829,394, 899,482, 974,447],
    43:[489,490, 829,515, 760,422, 830,390, 907,463, 977,429],
    44:[489,492, 830,482, 759,398, 825,367, 908,414, 971,390],
    45:[488,483, 826,451, 753,371, 810,350, 905,376, 960,367],
    46:[479,452, 821,410, 744,342, 794,315, 892,334, 938,327],
    47:[468,427, 810,385, 734,308, 774,288, 878,314, 924,311],
    48:[457,397, 798,358, 723,280, 760,263, 865,288, 902,286],
    50:[436,336, 772,315, 698,229, 731,223, 844,244, 870,240],
    52:[419,282, 743,279, 671,190, 703,184, 816,209, 847,203],
}
# Axle centers R0,F0 on initially visible side, then R1,F1 on opposite side.
# R1,F1 are interpolated through occlusion. The wheel axes rotate with the plate.
AXLES = {
    48:[457,397,798,358,535,428,834,392],
    50:[436,336,772,315,516,365,809,353],
    52:[419,282,743,279,491,350,779,342],
    54:[406,240,718,245,473,330,753,334],
    56:[394,207,694,224,454,320,733,329],
    59:[383,177,662,205,428,307,696,338],
    62:[385,165,640,201,408,312,658,347],
    65:[400,165,627,205,395,326,625,359],
    67:[405,158,619,197,376,323,594,357],
    68:[404,149,614,188,365,309,583,344],
    69:[402,139,611,178,353,295,569,332],
    70:[401,132,608,170,344,277,557,309],
    71:[402,129,606,164,336,253,547,290],
    72:[405,128,599,160,328,238,537,275],
    74:[409,128,594,162,321,218,521,254],
    77:[414,135,586,169,317,205,502,239],
    79:[419,140,582,175,316,197,493,233],
    82:[422,145,573,181,315,188,480,228],
    86:[425,143,563,190,312,171,460,217],
    90:[426,138,551,183,311,159,442,211],
    95:[425,135,537,177,309,152,423,204],
}


def observed(keys, frame):
    times = list(keys)
    return np.array([np.interp(frame,times,vs) for vs in zip(*keys.values())]).reshape(-1,2)


def ease(a,b,x):
    u = np.clip((x-a)/(b-a),0.,1.)
    return u*u*(3.-2.*u)


class Stations:
    """Compact support interpolation of projected offsets, evaluated backwards."""
    def __init__(self):
        self.points = []
        self.shift = []

    def add(self, point, delta=(0.,0.)):
        self.points.append(np.asarray(point))
        self.shift.append(np.asarray(delta))

    def hub(self, p, d, radius, tread=0.):
        self.add(p,d)
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            self.add(p+radius*np.array([dx,dy]), d+[tread*dx,0.])

    @staticmethod
    def basis(d):
        t = np.maximum(0.,1.-d)
        return t**4*(4.*d+1.)

    def displacements(self, radius):
        # Sample a compact, smooth motion field on a four-pixel grid. No optical
        # interpolation between frames. The input is always the corresponding frame.
        p = np.array(self.points)
        delta = np.array(self.shift)
        dest = p+delta
        A = self.basis(np.linalg.norm(dest[:,None]-dest[None],axis=-1)/radius)
        weights = np.linalg.solve(A+np.eye(len(p))*.003,-delta)
        x,y = np.floor((dest.min(0)-radius)/4).astype(int)*4
        x1,y1 = np.ceil((dest.max(0)+radius)/4).astype(int)*4
        x,y = max(0,x),max(0,y)
        x1,y1 = min(1344,x1),min(768,y1)
        # Grid locations match the pixel-center convention of cv2.resize.
        gy,gx = np.mgrid[y+1.5:y1:4,x+1.5:x1:4].astype(np.float32)
        field = np.zeros((*gx.shape,2),np.float32)
        for (cx,cy),w in zip(dest.astype(np.float32),weights.astype(np.float32)):
            j,i = max(0,int((cy-y-radius)//4)),max(0,int((cx-x-radius)//4))
            rect = np.s_[j:j+int(radius/2)+3,i:i+int(radius/2)+3]
            d = np.hypot(gx[rect]-cx,gy[rect]-cy)/radius
            coeff = self.basis(d)
            field[rect+(0,)] += coeff*w[0]
            field[rect+(1,)] += coeff*w[1]
        return x,y,cv2.resize(field,(x1-x,y1-y),interpolation=cv2.INTER_CUBIC)


def upright(f):
    r,b,a,far,lamp,nose = observed(FRONT,f)
    s = Stations()
    # Lateral correction is split between the two ends of each cross-section.
    # The cabin and bumper share depth, but have different projected spans.
    view = 1.-ease(40.,50.,f)
    width = .24*view
    axis = (b-r)/np.linalg.norm(b-r)
    mid = (r+b)*.5
    # Keep hub ellipses nearly rigid and preserve ground height.
    dr = np.array([7.8,0.])
    df = np.array([-11.,0.])
    s.hub(r,dr,36,1.7*view)
    s.hub(b,df,39,1.9*view)
    s.add(mid,(-1,0))
    s.add(r-72*axis+[0,-26],[9,-1])
    s.add(r-56*axis+[0,-78],[9,-3])
    s.add(r+[4,-99],[5,-4])
    s.add(r+[52,-131],[4,-6])
    s.add(mid+[0,-90],[-5,-3])
    s.add(mid+[-30,-143],[-4,-6])
    # Move the visible A-pillar and its reflection as a unit.
    cross = (far-a)*width
    near_d = np.array([-9.,-2.])-.36*cross
    far_d = np.array([-6.,-1.])+.64*cross
    h = 78.-26.*ease(42,49,f)
    near_d[1],far_d[1] = -.5,-3.5
    s.add(a,near_d)
    s.add(a+[-29,-h*.5],near_d+[1,-1.5])
    s.add(far+[-44,-h*.36],far_d)
    s.add(a+[-58,-h],near_d+[2,-3])
    s.add(far,far_d)
    s.add(far+[-88,-h*.72],far_d+[0,-.5])
    s.add(a+[-38,-14],near_d+[3,0])
    # Width is applied across the fascia, not to the whole image.
    dc = (nose-lamp)*width
    near_l = np.array([-11.,-1.])-.27*dc
    far_l = np.array([-7.,-1.])+.73*dc
    near_l[1],far_l[1] = .8,-2.
    for x,y in [(0,0),(14,44)]:
        s.add(lamp+[x,y],near_l)
    s.add(nose,far_l)
    s.add(nose+[8,43],far_l)
    s.add(.5*(far+nose),.5*(far_d+far_l))
    s.add(.5*(a+lamp),.5*(near_l+near_d))
    s.add(.5*(lamp+nose)+[13,52],.5*(near_l+far_l))
    # Anchor the unfixed side of the silver car and the road outside the cage.
    for t in (0,.33,.66,1.):
        s.add(r*(1.-t)+b*t+[0,86])
    for t in (0,.5,1.):
        s.add(r*(1.-t)+b*t+[0,-194])
    s.add(r+[-112,-70])
    s.add(nose+[65,10])
    return s


def overturned(f):
    r,b,q,c = observed(AXLES,f)
    s = Stations()
    u = ease(48,59,f)
    v = ease(65,78,f)
    span = .08*u+.042*v
    # As the body rolls onto its side, keep the contact-side axle near the
    # road. Alter the transverse sections on the exposed underfloor instead.
    far_weight = .53+.44*ease(55,62,f)-.35*v
    left = np.array([7.8,0.])*(1.-u)
    right = np.array([-11.,0.])*(1.-u)
    dr,db = left+(r-q)*span*far_weight, right+(b-c)*span*far_weight
    dq,dc = left+(q-r)*span*(1.-far_weight), right+(c-b)*span*(1.-far_weight)
    for p,d in [(r,dr),(b,db),(q,dq),(c,dc)]:
        s.hub(p,d,22 if f>=60 else 26)
    for p,d in ((.5*(r+b),.5*(dr+db)),(.5*(q+c),.5*(dq+dc))):
        s.add(p,d)
    # Project the overhangs past the centers of the wheels.
    for i,j,di,dj in ((r,b,dr,db),(q,c,dq,dc)):
        s.add(i-.29*(j-i),di)
        s.add(j+.34*(j-i),dj)
    s.add((r+b+q+c)*.25,(dr+db+dq+dc)*.25)
    return s


def project(frame,f,extra=None):
    """Inverse-sample color once, with damage and section shifts in one field."""
    field = np.zeros((768,1344,2),np.float32)
    blend = float(ease(48,52,f))
    for cage,scale in ((upright if blend<1. else None,1.-blend),
                       (overturned if blend>0. else None,blend)):
        if cage is None:
            continue
        x,y,local = cage(f).displacements(222 if cage is upright else 144)
        field[y:y+local.shape[0],x:x+local.shape[1]] += local*scale
    if f<=49:
        r,b,a,far,lamp,nose = observed(FRONT,f)
        # Keep lane-paint outside the bumper tangent to the road vanishing line.
        xx = np.arange(1344,dtype=np.float32)
        yy = np.arange(768,dtype=np.float32)[:,None]
        u = ease(nose[0]-15,nose[0]+20,xx)
        field[:,:,1] += u*(field[:,:,0]*(.215-.0014*f)-field[:,:,1])
        # Tie the roof projection to the glass, pin the passing car beyond it.
        t = np.clip((xx-(r[0]+10))/(a[0]-r[0]-10),0.,1.)
        roof = (1.-t)*(r[1]-132.)+t*(a[1]-101.)
        roof += np.clip((xx-a[0]+7.)/(far[0]-a[0]),0.,1.)*(far[1]-roof)
        t = np.clip((xx-r[0]+55)/95,0.,1.)
        roof = t*roof+(1.-t)*(r[1]-97.)
        ymask = ease(roof-24.,roof+9.,yy)
        field *= ymask[...,None]
    if 41<=f<=47:
        # Foreground block runs in front of the hubs. Hold its leading edge.
        anchors = {41:[1010,523],42:[818,566],43:[770,557],44:[615,543],
                   45:[480,519],46:[400,486],47:[285,463]}
        x,y = anchors[f]
        xx = np.arange(1344,dtype=np.float32)
        yy = np.arange(768,dtype=np.float32)[:,None]
        field *= (1.-ease(x-160,x-100,xx)*ease(x+185,x+130,xx)*
                  ease(y-32,y-5,yy+.16*(xx-x)))[...,None]
    if extra is not None:
        extra(field,f)
    if f>=68:
        r,b,q,c = observed(AXLES,f)
        x = np.arange(1344,dtype=np.float32)
        y = np.arange(364,dtype=np.float32)[:,None]
        top = r[1]+np.clip((x-r[0])/(b[0]-r[0]),0,1)*(b[1]-r[1])
        # Move the wheel rim and tread together. Fade in before the axle,
        # rather than stretching the tire down toward the sill on landing.
        field[:364] *= ease(top-40.,top+6.,y)[...,None]
    # Protect the long yellow divider where it passes close behind the car.
    # Erode along the lane so occlusion boundaries can still follow the car.
    if f>=44:
        blue,green,red = cv2.split(frame[:374])
        yellow = ((cv2.subtract(red,blue)>53)&(cv2.subtract(green,blue)>24)&(green>103)).astype(np.uint8)
        if f>=46:
            row = green.astype(np.int16)
            bright = (row > 89)&(row-np.roll(row,5,axis=0)>22)&(row-np.roll(row,-5,axis=0)>22)
            # Only consider paint above the tracked roof or on either side.
            edge = np.interp(f,[46,48,49,50,52,54,57,62,67,70],[263,226,197,181,143,124,105,102,106,94])
            if f>=68:
                r,b,q,c = observed(AXLES,f)
                yy,xx = np.mgrid[0:374,0:1344]
                top = r[1]+np.clip((xx-r[0])/(b[0]-r[0]),0,1)*(b[1]-r[1])
                horizon = np.interp(f,[68,72,76,80,85,90,95],[116,118,120,125,131,136,142])
                lane = (abs(yy-horizon-.033*(xx-325))<5)&(xx<r[0]-14.)
                bright &= (yy<top-35.) | lane | ((xx<r[0]-92.)&(yy<194)) | ((xx>b[0]+65.)&(yy<165))
            else:
                bright[int(edge):,302:939] = False
            yellow |= bright.astype(np.uint8)
        runs = cv2.dilate(yellow,np.ones((6,2),np.uint8))
        runs = cv2.erode(runs,np.ones((1,25),np.uint8))
        paint = cv2.dilate(runs,np.ones((19,5),np.uint8))
        w = cv2.GaussianBlur(paint.astype(np.float32),(0,0),sigmaX=6,sigmaY=5)
        field[:374] *= (1.-np.minimum(1.,1.15*w))[...,None]
    if f>=68:
        # Avoid a sharp change in the sampling map between sky-side tires
        # and bright road markings. Keep the damaged side's folds intact.
        region = field[:248,160:850]
        ceiling = np.arange(248,dtype=np.float32)[:,None,None]
        low = cv2.GaussianBlur(region,(0,0),8.5)
        region += (low-region)*ease(217.,163.,ceiling)
        # The input stripe can vanish behind an expanding silhouette.
        # Extend reliable runs to the occlusion edge and let texture travel
        # only along the road tangent there, even after smoothing the rims.
        margin = cv2.dilate(runs,np.ones((25,61),np.uint8))
        pin = cv2.GaussianBlur(margin.astype(np.float32),(0,0),sigmaX=6,sigmaY=9)
        # In dense spray the chroma detector loses the last centimeters of
        # the yellow stripe. Pin its left approach up to the rear body edge.
        side = np.interp(f,[68,70,72,74,77,81,85,90,95],[304,291,277,273,276,282,306,326,363])
        marker = np.interp(f,[68,72,76,80,85,90,95],[211,215,221,227,237,248,259])
        taper = ease(side+33,side-4,xx)*ease(33,5,abs(yy-marker-.047*(xx-273)))
        pin = np.maximum(pin,taper)
        dy = field[:374,:,1]
        dy += np.minimum(1.,1.20*pin)*(.047*field[:374,:,0]-dy)
        # As the camera comes round, the receding rear tire crosses a
        # white stripe. Keep its outline independent of stripe visibility.
        dy *= 1.-.82*ease(73,80,f)*ease(482,342,xx)*ease(237,152,yy)
    # The far field must remain exactly static even for subpixel kernel tails.
    field[600:] *= ease(668.,600.,np.arange(600,768,dtype=np.float32))[:,None,None]
    field[:,1040:] *= ease(1132.,1040.,np.arange(1040,1344,dtype=np.float32))[None,:,None]
    y,x = np.mgrid[:768,:1344].astype(np.float32)
    changed = np.sum(np.abs(field),axis=2)>.015
    loc = np.nonzero(changed)
    roi = np.s_[loc[0].min():loc[0].max()+1,loc[1].min():loc[1].max()+1]
    # Only the local motion field enters the inverse sampling pass.
    out = frame.copy()
    out[roi] = cv2.remap(frame,x[roi]+field[roi][...,0],y[roi]+field[roi][...,1],
                         cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return out,field
