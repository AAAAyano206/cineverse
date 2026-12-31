"""Uncalibrated screen-space roof response for the single Rainline shot.

An inferred strike drives a dimensionless bilinear element. Its shape controls
the closing of the projected cabin and permanent folds in the measured strip.
The rest of the shell settles toward the track. This is never a vehicle solve.
"""
import numpy as np
import cv2
from functools import lru_cache
from shell007 import observed, AXLES, ease

# Contact-side glass corners in the unmodified frame, rear to front along
# the belt, then front and rear at the roof. Fit only while the side is exposed.
STRIP = {
    69:[407,308,545,335,530,351,446,335],
    71:[377,293,515,318,492,339,423,324],
    73:[370,275,502,304,476,323,406,304],
    75:[357,265,485,292,460,314,394,296],
    77:[348,255,474,285,449,307,385,288],
    80:[339,241,458,272,431,296,377,284],
    83:[332,224,448,261,417,286,369,273],
    86:[330,218,437,253,410,282,365,267],
    90:[328,211,417,246,396,274,357,257],
    95:[321,206,400,242,380,262,346,245],
}
# Center of visible wet contact in this camera, independent of the simulation.
GROUND = {69:[557,360],70:[531,351],71:[506,347],72:[484,337],73:[475,329],
          74:[471,324],76:[457,312],78:[445,306],80:[434,300],84:[418,290],
          87:[411,283],90:[405,276],95:[396,271]}


def state(f):
    # The observed spray onset and visible roll are timing cues. The envelope
    # is prescribed for the effect. Neither travel nor force is in SI units.
    permanent = 0.
    elastic = 0.
    contact = False
    for k in range(69,f+1):
        contact = True
        approach = np.interp(k,[69,70,71,72,73,74,75,76,77,79,95],
                               [0.,.045,.16,.34,.70,.96,1.,.91,.83,.82,.82])
        # Return to the compressive yield curve. Plastic work cannot be
        # reversed during unloading. No additional damage after peak travel.
        trial = max(0.,approach-permanent)
        excess = max(0.,trial-(.14+.075*permanent))
        permanent += excess/1.075 if excess>1.e-12 else 0.
        elastic = max(0.,approach-permanent)
    return dict(contact=contact, permanent=float(permanent),elastic=float(elastic),
                closure=float(permanent+elastic))


def settle(field,f):
    response = state(f)
    if response["closure"]<=0:
        return
    (cx,cy), = observed(GROUND,f)
    r,b,q,c = observed(AXLES,f)
    left = min(q[0]-.23*(c[0]-q[0]),r[0]-38)
    right = b[0]+(82.-35.*ease(72,95,f))
    Y,X = np.mgrid[40:396,210:806].astype(np.float32)
    # Lift/settle is tapered at the silhouette and weighted along the floor.
    # Hold the contact strip against the ground. A shallow pitch toward the
    # damaged pillar avoids translating the whole car by a constant vector.
    front = np.clip((X-left)/(right-left),0.,1.)
    inside = ease(left-33,left+55,X)*ease(right+20,right-55,X)
    upper = r[1]+(X-r[0])*(b[1]-r[1])/(b[0]-r[0])
    upper = np.minimum(upper, q[1]+(X-q[0])*(c[1]-q[1])/(c[0]-q[0]))
    cover = ease(upper-48.,upper+28.,Y)
    h = cy-Y+np.minimum(0.,(X-cx)*.27)
    support = ease(0.,51.,h)
    depth = 19.*response["closure"]*(1.-.15*ease(72,95,f))
    dip = depth*inside*cover*support*(.73+.27*front)
    roi = field[40:396,210:806]
    # Move load-bearing structure toward the contact, shorten the glass band.
    roi[:,:,1] -= dip
    roi[:,:,0] += dip*.135
    # Stable crease at the base of the pillar, in track coordinates.
    u = (X-cx)/(c[0]-q[0])
    ridge = np.exp(-((u+.19+.002*h)/.075)**2)*np.exp(-((h-28)/19)**2)
    ridge -= .66*np.exp(-((u+.36+.001*h)/.08)**2)*np.exp(-((h-26)/18)**2)
    roi[:,:,1] += 5.0*ridge*response["permanent"]
    roi[:,:,0] -= 3.6*ridge*response["permanent"]


@lru_cache(maxsize=1)
def facets():
    """Stable tiny faces in the side-glass material, not independently seeded frames."""
    rng = np.random.default_rng(9441)
    h,w = 126,480
    shine = np.zeros((h,w),np.float32)
    seeds = np.column_stack((rng.uniform(0,w,195),rng.uniform(0,h,195)))
    mesh = cv2.Subdiv2D((0,0,w,h))
    for p in seeds:
        mesh.insert(tuple(p))
    for tri in mesh.getTriangleList():
        p = np.rint(tri.reshape(3,2)).astype(np.int32)
        energy = rng.exponential(16.)-10.
        cv2.fillConvexPoly(shine,p,float(np.clip(energy,-13,56)))
        if rng.random()<.53:
            cv2.polylines(shine,[p],True,float(rng.uniform(32,126)),1)
    # Short branching fissures taper out toward the glass seals.
    for angle in np.linspace(-3.04,-.07,23):
        x,y = 294.,119.
        dx = 14*np.cos(angle)
        dy = 10*np.sin(angle)
        for j in range(int(rng.integers(3,14))):
            a,b = x,y
            x,y = x+dx+rng.normal(0,4),y+dy+rng.normal(0,4)
            cv2.line(shine,(int(a),int(b)),(int(x),int(y)),float(162.-7*j),2 if j<3 else 1)
    t,s = np.mgrid[0:1:complex(h),0:1:complex(w)].astype(np.float32)
    mask = ease(.0,.08,t)*ease(1.,.86,t)*ease(0.,.08,s)*ease(1.,.93,s)
    mask *= .16+.84*np.exp(-((s-.63)/.29)**2-((t-.78)/.77)**2)
    # Preserve the dark division between the panes.
    mask *= 1.-.95*np.exp(-((s-.48+.04*t)/.026)**2)
    texture = (shine+13.)*mask
    return cv2.GaussianBlur(texture,(0,0),1.05)


def patina(frame,f):
    """Modulate the pre-existing paint/glass under the same deformation map."""
    amount = min(1.,state(f)["permanent"]/.8)
    if amount==0.:
        return frame
    tex = facets()
    xy = observed(STRIP,f).astype(np.float32)
    h,w = tex.shape
    corner = np.float32([[0,0],[w,0],[w,h],[0,h]])
    xy -= (280,180)
    M = cv2.getPerspectiveTransform(corner,xy)
    sheen = cv2.warpPerspective(tex,M,(310,190),flags=cv2.INTER_LINEAR)
    # The crease follows the belt seam and stays on the same material station.
    a,b,c,d = xy
    tangent = b-a
    n = np.float32([-tangent[1],tangent[0]])/np.linalg.norm(tangent)
    rng = np.random.default_rng(177)
    ridges = np.zeros_like(sheen)
    for k in range(13):
        u0 = rng.uniform(.15,.87)
        q = rng.uniform(0,.17)
        p0 = a+tangent*u0-n*rng.uniform(1.,8.)
        p1 = p0+tangent*q+n*rng.uniform(-3.,5.)
        cv2.line(ridges,tuple(np.rint(p0).astype(int)),tuple(np.rint(p1).astype(int)),
                 float(rng.uniform(20,110)),1)
    shade = cv2.GaussianBlur(ridges,(0,0),.68)
    spec = (sheen+shade-.42*np.roll(shade,2,axis=0))*amount
    area = frame[180:370,280:590]
    area[:] = np.clip(area.astype(np.float32)+spec[...,None]*np.float32([1.03,.98,.87]),0,255)
    return frame
