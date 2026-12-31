"""Project the near side of the linked 3D roof and shade the remaining aperture.

Positions are tracked in the untouched plate. Hidden corners in the spray are
interpolated estimates. The local three-axis camera is not a metric solve.
"""
import numpy as np
import cv2

from cage008 import REST, WIDTH, HINGES, pose
from shell007 import AXLES, observed

# Rear, middle, front pillars at the belt and at the roof in the undamaged plate.
TRACK = {
    69:[393,301,467,317,547,333, 449,335,508,348,534,352],
    71:[376,290,452,305,526,318, 417,317,482,331,506,337],
    73:[364,275,436,288,506,301, 401,302,461,314,486,323],
    74:[362,269,430,284,499,297, 396,297,453,309,478,318],
    76:[354,260,420,274,483,288, 386,288,438,301,460,309],
    78:[346,252,409,266,468,281, 376,280,422,295,447,301],
    80:[341,244,399,260,454,274, 368,274,407,290,432,295],
    82:[336,234,391,252,442,268, 360,266,398,284,422,290],
    85:[330,220,381,240,429,256, 350,256,386,273,407,280],
    87:[329,218,376,237,421,254, 347,253,381,271,401,278],
    90:[328,216,370,234,412,250, 344,250,375,267,395,274],
    93:[326,211,365,229,401,245, 341,245,370,261,389,269],
    95:[325,208,362,225,393,240, 339,241,366,257,384,263],
}
# Residuals from the narrow highlight along the original and settled belt.
# Around F79-83 the plate itself dips relative to the sparse track. The
# whole aperture follows this motion without dragging its hinge along x.
ORIGINAL_Y = (0, 4.3, 4.25, 3.2, 1.45, .25, -.25, .25, 1., 3., 3.75, .75,
              -2.75,-5.,-4.,-1.5,.75,1.,2.,2.5,3.,2.5,2.,1.25,.5,.25,0.)
SETTLED_Y = (0,4.3,4.25,3.2,1.4,.25,-.25,.25,1.,1.75,2.25,0.,
             -3.,-5.,-4.25,-2.,.25,.25,.5,.75,1.,.5,.25,0.,-.25,0.,-.25)


def project(f):
    foot, roof = observed(TRACK,f).reshape(2,3,2)
    r,b,q,c = observed(AXLES,f)
    x = (foot[2]-foot[0])/2.12
    y = ((r-q)+(b-c))*.5/WIDTH
    z = (roof[1]-foot[1]+x*.01-y*.143)/.545
    axes = np.stack((x,y,z))
    knee = foot+(roof-foot)*HINGES[:,None]
    flat = np.stack((foot,knee,roof),axis=1)
    sides, crown, dy, log = pose(f)
    joints = flat + (sides[0]-REST[0]) @ axes + [0.,dy]
    flat[:,:,1] += ORIGINAL_Y[f-69]
    joints[:,:,1] += SETTLED_Y[f-69]
    return flat, joints, axes


def cross(a,b):
    return a[...,0]*b[...,1]-a[...,1]*b[...,0]


def aperture_stats(f):
    base, joints, v = project(f)
    n = np.array([-v[0,1],v[0,0]])/np.linalg.norm(v[0])
    h0 = (base[:,2]-base[:,0])@n
    h = (joints[:,2]-joints[:,0])@n
    spans = np.diff(joints,axis=1)@n
    if np.min(spans)<=0 or np.any(np.diff(joints[:,:,0],axis=0)<=0):
        raise ValueError('Reversed projected link')
    return dict(belt_knee_rail_xy=joints.round(3).tolist(),
                rest_height_px=h0.round(3).tolist(),height_px=h.round(3).tolist(),
                smallest_link_projection_px=round(float(spans.min()),4))


def tint(plate, lowered, f, *, native=False):
    """Rasterise four articulated side panels and their shared folded edges.

    Use the current plate for transmission and highlights. Only the visible
    aperture is sampled. The stock image supplies the spray in front of it.
    """
    sides, _, dy, log = pose(f)
    if dy == 0:
        return lowered
    rest, target, axes = project(f)
    p = min(1., log['permanent']/.8)
    # Pixel-centred, oversampled working area, with a small optical footprint.
    ox,oy = np.floor(target.min(axis=(0,1))-[19,26]).astype(int)
    ex,ey = np.ceil(target.max(axis=(0,1))+[18,11]).astype(int)
    s = 4
    X,Y = (ex-ox)*s,(ey-oy)*s
    region = lowered[oy:ey,ox:ex]
    back = cv2.resize(region.astype(np.float32),(X,Y),interpolation=cv2.INTER_LINEAR)
    def raster(v):
        return (v-[ox,oy]+.5)*s-.5
    nodes = raster(target)
    sy,sx = np.mgrid[0:Y,0:X].astype(np.float32)
    coords = np.stack((sx,sy),axis=2)
    uv = np.full_like(coords,-1.)
    luma = np.ones((Y,X),np.float32)
    xyz = sides[0]
    view = np.cross(axes[:,0],axes[:,1])
    view /= np.linalg.norm(view)
    for i in range(2):
        for j in range(2):
            # Two triangular fragments of each pane meet on a shared hinge.
            a,b,c,d = (i,j),(i+1,j),(i+1,j+1),(i,j+1)
            for tri in ((a,b,d),(b,c,d)):
                dst = np.array([nodes[k] for k in tri])
                src = np.float32([rest[k] for k in tri])
                t,u,v = (xyz[k] for k in tri)
                normal = np.cross(u-t,v-t)
                facing = abs(normal@view)/np.linalg.norm(normal)
                A,B,C = dst
                area = cross(B-A,C-A)
                if area <= 0.:
                    raise ValueError('Reversed pane triangle')
                w1 = cross(coords-A,C-A)/area
                w2 = cross(B-A,coords-A)/area
                mask = (w1>=-1.e-6)&(w2>=-1.e-6)&(w1+w2<=1.000001)
                uv[mask] = src[0]+w1[mask,None]*(src[1]-src[0])+w2[mask,None]*(src[2]-src[0])
                luma[mask] = .77+.62*(1.-facing)+.09*i-.13*j
    glass = cv2.remap(plate,uv,None,cv2.INTER_LINEAR).astype(np.float32)
    # Dark open area under the lost glazing. Existing water veils bright pixels.
    ink = back.copy()
    mask = uv[:,:,0]>=0
    ink[mask] = glass[mask]*luma[mask,None]+np.float32([3.,4.,5.])
    if native:
        transmit(region, nodes, coords, uv, glass, luma, back, s, dy)
        return lowered
    # Highlights on the flattened structural lips use preselected paint
    # samples. The deformed beam and its glint share vertices at every join.
    def stroke(points, width, bgr, strength=1., offset=(0.,0.)):
        path = np.rint(points+np.array(offset)*s).astype(np.int32)
        alpha = np.zeros((Y,X),np.uint8)
        cv2.polylines(alpha,[path],False,255,max(1,round(s*width)),lineType=cv2.LINE_AA)
        ink[:] += ((np.float32(bgr)-ink)*(alpha[:,:,None]*(np.float32(strength/255))))
    slate = [30,21,15]
    metal = [106,93,81]
    pale = [176,164,144]
    span = np.clip(np.linalg.norm(axes[0])/60,.68,1.)
    for i,w in enumerate((3.2,4.7,3.3)):
        beam = nodes[i]
        stroke(beam,w*span+1.2,[17,13,10],.75)
        stroke(beam,w*span,slate,.81)
        stroke(beam[1:],1.08,metal,.79,(-.6,.65))
        stroke(beam[:2],.68,metal,.54,(.4,-.65))
        # The metal folds over a short length at the knee, not along the sill.
        u,v,z = beam
        stroke([v*.82+u*.18,v,v*.8+z*.2],.6,pale,.64,(-.2,.45))
    # Longitudinal roof lip: a continuous dark seal and an interrupted wet edge.
    rail = nodes[:,2]
    stroke(rail,4.1,slate,.76)
    stroke(rail,1.15,[113,97,84],.61,(0.,-1.))
    stroke([rail[0]*.44+rail[1]*.56,rail[1],rail[1]*.75+rail[2]*.25],
           .72,pale,.58,(0.,-.65))
    # Short radiating compression scores stuck to the front window's folds.
    b,k,a = nodes[1]
    x,y,z = nodes[2]
    for u0,u1,brightness in ((.24,.44,.52),(.34,.61,.26),(.62,.70,.38)):
        q = (1-u0)*a+u0*z
        tip = (1-u1)*k+u1*y
        stroke([q,q*.56+tip*.44+[s*1.4,-s*.34],tip],.42,pale,brightness*p)
    # Abrasion is carried by the folded leading section of the rail. The
    # fine score pattern is fixed in material coordinates across frames.
    for j in range(11):
        t = .08 + (.087*j) % .86
        q = (1-t)*a+t*z
        run = (.04+.022*(j%4))*(z-a)
        q = q+[.5*s*np.sin(j),s*(.9*np.cos(j*1.72)-.12)]
        stroke([q,q+run],.42,pale,p*(.42+.11*(j%4)))
    # Keep the exterior window trim straight. Shade the door immediately
    # above the B-pillar foot with a short, stable triangular compression scar.
    along = axes[0]*s
    up = -np.array([-along[1],along[0]])/np.linalg.norm(along)*s
    score = [b-.15*along+up*1.4, b-.035*along+up*5.6, b+.08*along+up*1.7]
    # A shallow closed crease in the door skin where the pillar loads it.
    fold = np.array([score[0], score[1],score[2],b+.01*along+up*1.1])
    fill = np.zeros((Y,X),np.uint8)
    cv2.fillConvexPoly(fill,np.rint(fold).astype(np.int32),255)
    ink *= 1.-(fill[:,:,None].astype(np.float32)/255.)*(.60*p)
    stroke(score,2.1,[14,10,7],.67*p)
    stroke(score,.72,metal,.39*p,(.15,-.8))
    # Leave the actual bright belt untouched. A second analytic highlight,
    # even if close to it, would double the chrome during the relative dip.
    distance_to_belt = (coords-nodes[1,0])@(up/s)/s
    preserve = np.clip((1.9-np.abs(distance_to_belt))/1.2,0.,1.)
    ink += (back-ink)*preserve[:,:,None]
    # Estimate atmospheric attenuation from the original leading edge of spray.
    normal = up/s
    dist = (coords-nodes[1,2])@normal/s
    wet = np.clip((back[:,:,1]-52.)/70.,0.,1.)*np.clip((5.-dist)/6.,0.,1.)
    alpha = (.91-.64*wet)*min(1.,dy/8.)
    delta = (ink-back)*alpha[...,None]
    soft = cv2.GaussianBlur(delta,(0,0),sigmaX=3.1,sigmaY=2.7)
    fused = cv2.resize(soft,(ex-ox,ey-oy),interpolation=cv2.INTER_AREA)
    region[:] = np.clip(np.rint(region.astype(np.float32)+fused),0,255).astype(np.uint8)
    return lowered


def transmit(region, nodes, coords, uv, glass, luma, back, s, travel):
    """Post-review treatment. Shade only transmitted plate light, no line art."""
    def distance(a, b):
        axis = b-a
        u = np.clip(((coords-a)@axis)/(axis@axis),0.,1.)
        delta = coords-a-u[...,None]*axis
        return np.hypot(delta[...,0],delta[...,1])/s

    # The inspected material is narrow. Boundary pixels must keep the
    # original seal and spray, even when the pane is only six pixels tall.
    valid = (uv[:,:,0] >= 0).astype(np.uint8)
    inside = cv2.distanceTransform(valid,cv2.DIST_L2,3)/s
    envelope = np.clip((inside-.23)/1.95,0.,1.)
    light = np.clip(.83+.15*luma,.93,1.06)
    transmitted = glass*light[...,None]
    # Sampled rear, centre and front posts have dark cores. The projected
    # metal width tapers toward the roof. Never lay a new chrome line over it.
    for i, radius in enumerate((1.45,2.8,1.75)):
        a,k,b = nodes[i]
        d = np.minimum(distance(a,k),distance(k,b))
        shade = np.exp(-.5*(d/radius)**2)*.60
        transmitted += (np.float32([25.,17.,12.])-transmitted)*shade[...,None]
    # Transmitted, mist-obscured detail and wet specular highlights from
    # the same input exposure. Blur the *difference*, leaving the plate grain.
    veil = np.clip((back[...,1]-54.)/52.,0.,1.)
    mix = envelope*(1.-.75*veil)*min(1.,travel/7.)
    delta = (transmitted-back)*mix[...,None]
    soft = cv2.GaussianBlur(np.float32(delta),(0,0),sigmaX=4.4,sigmaY=3.9)
    edit = cv2.resize(soft,(region.shape[1],region.shape[0]),interpolation=cv2.INTER_AREA)
    region[:] = np.clip(np.rint(region+edit),0,255).astype(np.uint8)
