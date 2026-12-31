"""Single-view relief reconstruction with rotating rim surfaces for Rainline.

The photographed plate supplies identity. Depth knots and outlines describe
only the visible half of the wreck and do not support large camera orbits.
"""
from math import sin, cos, exp
import cv2
import numpy as np
from slide009 import A, B, smooth

F = np.float32
BLUE = [(288,166),(290,161),(297,160),(300,144),(304,136),(311,134),
        (319,133),(326,134),(331,137),(334,146),(364,142),(384,142),
        (405,146),(408,134),(414,128),(425,125),(433,126),(439,130),
        (443,137),(446,153),(453,153),(475,161),(494,168),(514,176),
        (520,169),(526,165),(537,164),(546,165),(553,169),(559,176),
        (563,188),(564,200),(569,201),(576,206),(581,213),(583,223),
        (583,235),(581,248),(580,262),(572,267),(558,272),(546,275),
        (527,278),(502,280),(475,281),(457,280),(449,283),(442,280),
        (427,279),(421,276),(408,270),(391,266),(371,259),(339,240),
        (326,227),(309,216),(293,206),(290,198),(288,183)]
GREY = [(640,150),(643,137),(644,120),(647,117),(675,113),(704,99),
        (728,91),(749,88),(797,88),(821,93),(837,100),(866,114),
        (897,117),(922,121),(939,125),(953,133),(955,145),(961,154),
        (959,171),(954,176),(929,182),(924,192),(916,198),(903,201),
        (893,200),(883,196),(877,187),(759,188),(736,190),(730,199),
        (722,202),(708,202),(696,196),(692,187),(653,181),(645,175),(641,166)]
# x, y and distance toward the camera in ground coordinates. The hood is
# nearer than the rear quarter. The far axle is behind the exhaust bridge.
DEPTH = [
    (286,158,-55),(285,215,-49),(337,137,-52),(309,165,-18),(307,210,-20),
    (329,223,0),(351,157,-7),(351,214,35),(361,238,47),(340,254,-5),
    (379,262,53),(393,206,96),(423,216,135),(421,278,118),(430,249,142),
    (449,275,151),(471,275,153),(477,228,154),(487,246,147),(521,254,127),
    (548,258,105),(580,227,83),(582,263,85),(566,200,64),(554,224,91),
    (533,193,54),(511,175,17),(483,194,65),(458,206,102),
    (433,195,92),(396,175,19),(366,171,-6),(337,155,-42),(378,143,-69),
    (407,142,-89),(424,144,-97),(439,137,-101),(455,160,-57),
    (488,170,-9),(538,168,50),(567,178,59),(535,288,118),(480,289,150),
    (260,101,-95),(260,300,-60),(605,101,-20),(605,300,89),
]


def relief(shape, x0, y0, knots):
    """Interpolate camera depths on the irregular vehicle shell triangulation."""
    h,w = shape
    subdiv = cv2.Subdiv2D((0,0,w,h))
    index = {}
    for x,y,z in knots:
        index[(x-x0,y-y0)] = z
        subdiv.insert((x-x0,y-y0))
    surface = np.zeros((h,w),F)
    for tri in subdiv.getTriangleList().reshape(-1,3,2).astype(int):
        if not all(tuple(p) in index for p in tri):
            continue
        z = np.array([index[tuple(p)] for p in tri],F)
        a,b,c = np.linalg.solve(np.column_stack((tri,[1,1,1])),z)
        x,y,bw,bh = cv2.boundingRect(tri.astype('int32'))
        stencil = np.zeros((bh,bw),np.uint8)
        cv2.fillConvexPoly(stencil,np.int32(tri-[x,y]),1)
        yy,xx = np.nonzero(stencil)
        surface[y+yy,x+xx] = a*(x+xx)+b*(y+yy)+c
    return cv2.GaussianBlur(surface,(0,0),4.2)


def cutout(image, y, x, shape, edge):
    p = np.asarray(shape,F)-[x,y]
    a = np.zeros(image.shape[:2],np.uint8)
    cv2.fillPoly(a,[np.int32(p)],255,lineType=cv2.LINE_AA)
    a = cv2.GaussianBlur(a,(0,0),edge).astype(F)/255.
    return a


def wheel(image, center, rx, ry, lean, angle, spin, amount):
    """Integrate a rotating elliptical rim over part of a frame's exposure."""
    cx,cy = center
    x0,y0 = int(cx-ry-4),int(cy-ry-4)
    region = image[y0:int(cy+ry+5),x0:int(cx+ry+5)]
    y,x = np.indices(region.shape[:2],dtype=F)
    u = (x+x0-cx-lean*(y+y0-cy))/rx
    v = (y+y0-cy)/ry
    r = np.hypot(u,v)
    out = np.zeros_like(region,F)
    for off in (-.21,-.105,0.,.105,.21):
        theta = angle + spin*off
        i = u*cos(theta)+v*sin(theta)
        j = v*cos(theta)-u*sin(theta)
        srcx = cx-x0+i*rx+j*ry*lean
        srcy = cy-y0+j*ry
        out += cv2.remap(region,srcx,srcy,cv2.INTER_LINEAR)*.2
    # Keep static top light and rim lip, rotate the recessed spokes.
    mix = np.clip((1.03-r)*6.,0.,1.)*amount
    region[:] += (out-region)*mix[:,:,None]


class Shell:
    def __init__(self,plate):
        self.image = plate[90:318,245:618].astype(F)
        self.alpha = cutout(self.image,90,245,BLUE,.78)
        self.z = relief(self.image.shape[:2],245,90,DEPTH)
        sy,sx = np.indices(self.z.shape,dtype=F)
        self.x = sx+245.-A
        self.y = sy+90.-B
        # Suppress the old bright mist fringe along the rear and tires.
        self.edge = np.clip((2.9-cv2.distanceTransform(
            np.uint8(self.alpha>.57),cv2.DIST_L2,3))/3.,0.,1.)
        self.dx = np.arange(-242,241,dtype=F)[None,:]
        self.dy = np.arange(-232,70,dtype=F)[:,None]
        # Remove most of the old wet veil from the metal just above the
        # road. The new plume lives in road coordinates and leaves at rest.
        self.clear = np.exp(-.5*((self.x+89.)/44.)**2-.5*
                            ((self.y-.46*(self.x+62.)+8.)/7.)**2)
        self.panel = np.clip((sy-70.-.38*(sx-75.))/18.,0.,1.)
        self.panel *= np.clip((172.-sx)/28.,0.,1.)
        self.crisp = self.image-cv2.GaussianBlur(self.image,(0,0),1.26)

    def project(self,m):
        n = m['frame']-95
        scale = m['scale']
        x,y = round(m['x']),round(m['y'])
        dx = (self.dx+x-m['x'])/scale
        dy = (self.dy+y-m['y'])/scale
        # Ground-plane yaw, elevation change, and a short roll about the
        # contact. Invert the surface projection to preserve the shot texture.
        cy,sy = cos(m['yaw']),sin(m['yaw'])
        cp,sp = cos(.327+m['pitch']),sin(.327+m['pitch'])
        cr,sr = cos(m['roll']),sin(m['roll'])
        down = (self.y-self.z*sin(.327))/cos(.327)
        new_x = self.x*cy-self.z*sy
        toward = self.z*cy+self.x*sy
        new_y = down*cp+toward*sp
        move = np.dstack((new_x*cr-new_y*sr-self.x,new_y*cr+new_x*sr-self.y)).astype(F)
        u = np.broadcast_to(dx+A-245.,(len(dy),dx.size)).copy()
        v = np.broadcast_to(dy+B-90.,u.shape).copy()
        for _ in range(5):
            off = cv2.remap(move,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            u = dx+(A-245.)-off[:,:,0]
            v = dy+(B-90.)-off[:,:,1]
        src = self.image.copy()
        strength = smooth(n/27.)
        src += self.crisp*(.10+.24*strength)
        src -= self.edge[...,None]*np.maximum(0.,src-19.)*(.18+.52*strength)
        src -= (self.clear*strength*.52)[:,:,None]*np.maximum(0.,src-14.)
        # Travelling soft sky reflection on the wet doors, tied to the
        # panel and road travel. The paint stays put when movement stops.
        shine = np.exp(-.5*((self.x+124.+24.*np.sin(m['forward']*.004)
                            +m['forward']*.058)/31.)**2)
        src += (self.panel*shine*2.6*strength)[:,:,None]*np.array([1.4,1.2,1.],F)
        for (cx,cy,rx,ry,lean,k,life) in ((309.,164.,7.7,18.9,.11,1.82,116.),
                                          (423.,216.,11.5,22.4,.20,1.42,91.)):
            elapsed = min(n,life)
            angle = -k*elapsed*(1.-elapsed/(2.*life))
            wheel(src,(cx-245,cy-90),rx,ry,lean,angle,k*(1.-elapsed/life),.86)
        a = cv2.remap(self.alpha,u,v,cv2.INTER_LINEAR)
        rgb = cv2.remap(src,u,v,cv2.INTER_CUBIC)
        return x-242,y-232,rgb,a


class Passing:
    def __init__(self,plate):
        self.image = plate[63:224,617:988].astype(F)
        self.alpha = cutout(self.image,63,617,GREY,.9)
        self.u = np.arange(-192,193,dtype=F)[None,:]
        self.v = np.arange(-156,39,dtype=F)[:,None]

    def project(self,m):
        t = m['frame']-95
        center = 799.+12.8*t+.237*t*t
        if center>1555:
            return None
        base = 201.-.62*t+.058*t*t
        scale = 1.-.0017*t
        x,y = round(center),round(base)
        v = (self.v+y-base)/scale
        u = (self.u+x-center)/scale
        src = self.image.copy()
        for cx,cy in ((718,181),(903,177)):
            wheel(src,(cx-617,cy-63),16,16,0.,2.83*t,2.83,.86)
        # Mild change of frontal aspect as the sedan leaves frame.
        u1 = u+(799.-617.)+.0028*t*(v+48.)
        v1 = v+(201.-63.)-.0008*t*u
        rgb = cv2.remap(src,u1,v1,cv2.INTER_LINEAR)
        a = cv2.remap(self.alpha,u1,v1,cv2.INTER_LINEAR)
        footprint = 1.0+t*.083
        alpha = cv2.GaussianBlur(a,(0,0),sigmaX=footprint,sigmaY=.45)
        blur = cv2.GaussianBlur(rgb*a[...,None],(0,0),sigmaX=footprint,sigmaY=.45)
        return x-192,y-156,blur/np.maximum(alpha[...,None],.001),alpha
