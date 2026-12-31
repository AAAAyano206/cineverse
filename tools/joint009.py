"""Composite the folded near B-pillar and its roof rail into the 008R plate.

The shell follows the existing shot-space cage. Its section dimensions and
illumination are previs estimates. All composite work stays in the local
window aperture, behind the original spray and belt trim.
"""

import cv2
import numpy as np

from cabin008 import project
from cage008 import pose, unit


# Small observed residual of the dark B-pillar core in the revised plate.
# The belt and the roof retain their own independent registrations.
CORE_FRAMES = [69, 71, 73, 76, 79, 85, 90, 95]
CORE_SHIFT_X = [0., 0., .6, .7, .9, 1.25, 1.8, 2.1]
SAMPLE_RATE = 4


def section(center, wide, deep, half_width, depth):
    """Bevel a closed sheet-metal section, with most depth inside the cabin."""
    profile = np.array([
        [-.72, -.18], [.72, -.18], [1., .05], [1., .66],
        [.70, .82], [-.70, .82], [-1., .66], [-1., .05],
    ])
    return center + profile[:, :1]*half_width*wide + profile[:, 1:]*depth*deep


def surfaces(joints, axes, f):
    """Generate connected cross-sections on the pillar and the roof collar."""
    sides, _, _, response = pose(f)
    world = sides[0]
    belt, knee, roof = world[1]
    a, b, c = joints[1]
    b = b + [np.interp(f, CORE_FRAMES, CORE_SHIFT_X), 0.]
    lower, upper = unit(knee-belt), unit(roof-knee)
    deep = np.array([0., 1., 0.])
    set_amount = response['permanent']/.8
    stations = (
        (belt, a, lower, .062, .041, .26, 0.),
        (belt+.77*(knee-belt), a+.77*(b-a), lower, .069, .047, .88, 0.),
        (knee, b, unit(lower+upper), .068+.016*set_amount, .049, .97, .026*set_amount),
        (knee+.20*(roof-knee), b+.20*(c-b), upper, .071, .045, .88, 0.),
        (roof, c, upper, .085, .050, .72, 0.),
    )
    pillar = []
    for center, pixel, tangent, width, depth, opacity, folded in stations:
        # The crease collapses inward at the same material station every frame.
        wide = unit(np.cross(deep, tangent))
        normal = unit(np.cross(tangent, wide))
        ring = section(center+folded*normal, wide, normal, width, depth)
        pillar.append((ring, pixel+(ring-center)@axes, center, opacity))

    rail = []
    for offset, width, depth, opacity in (
        (-.25, .038, .059, 0.), (-.13, .039, .064, .50),
        (0., .047, .069, .82), (.10, .041, .063, .56),
        (.23, .035, .057, 0.),
    ):
        neighbor = 0 if offset < 0 else 2
        displacement = world[neighbor, 2]-roof
        ratio = offset/displacement[0]
        center = roof+ratio*displacement
        pixel = c+ratio*(joints[neighbor, 2]-c)
        tangent = unit(displacement*np.sign(displacement[0]))
        wide = unit(np.cross(tangent, deep))
        normal = unit(np.cross(wide, tangent))
        ring = section(center, wide, normal, width, depth)
        rail.append((ring, pixel+(ring-center)@axes, center, opacity))
    return pillar, rail, (a, b, c)


def cross2(a, b):
    return a[..., 0]*b[..., 1]-a[..., 1]*b[..., 0]


def rasterize(meshes, position, view):
    """Depth-test the two intersecting shells with finite-area coverage."""
    shape = position.shape[:2]
    depth = np.full(shape, -np.inf)
    light = np.zeros(shape, np.float32)
    alpha = np.zeros(shape, np.float32)
    sky = unit(np.array([.35, -.65, -.68]))
    ground = unit(np.array([.50, -.34, .79]))
    for mesh in meshes:
        for (first, xy0, c0, op0), (last, xy1, c1, op1) in zip(mesh, mesh[1:]):
            for i in range(len(first)):
                j = (i+1) % len(first)
                xyz = np.array([first[i], first[j], last[j], last[i]])
                xy = np.array([xy0[i], xy0[j], xy1[j], xy1[i]])
                normal = unit(np.cross(xyz[1]-xyz[0], xyz[3]-xyz[0]))
                if normal@(xyz.mean(axis=0)-(c0+c1)*.5) < 0.:
                    normal = -normal
                if normal@view <= 0.:
                    continue
                # Broad overcast and wet-road fill. There is no specular stroke.
                shade = 23.*max(0., normal@sky)+7.*max(0., normal@ground)-11.
                levels = xyz@view
                opacity = np.array([op0, op0, op1, op1])
                for indexes in ([0, 1, 3], [1, 2, 3]):
                    a, b, c = xy[indexes]
                    area = cross2(b-a, c-a)
                    if abs(area) < 1e-5:
                        continue
                    u = cross2(position-a, c-a)/area
                    v = cross2(b-a, position-a)/area
                    z0, z1, z2 = levels[indexes]
                    z = z0+u*(z1-z0)+v*(z2-z0)
                    o0, o1, o2 = opacity[indexes]
                    visible = (u >= 0.) & (v >= 0.) & (u+v <= 1.) & (z > depth)
                    depth[visible] = z[visible]
                    light[visible] = shade
                    alpha[visible] = o0+u[visible]*(o1-o0)+v[visible]*(o2-o0)
    return light, alpha


def apply(frame_bgr_uint8, f):
    """Return an independent BGR uint8 frame with the localized joint edit."""
    out = frame_bgr_uint8.copy()
    if not 70 <= f <= 95:
        return out

    _, joints, axes = project(f)
    pillar, rail, (a, b, c) = surfaces(joints, axes, f)
    points = np.concatenate([ring[1] for mesh in (pillar, rail) for ring in mesh])
    ox, oy = np.floor(points.min(axis=0)-8).astype(int)
    ex, ey = np.ceil(points.max(axis=0)+8).astype(int)
    patch = out[oy:ey, ox:ex]
    w, h = (ex-ox)*SAMPLE_RATE, (ey-oy)*SAMPLE_RATE
    back = cv2.resize(patch.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    iy, ix = np.mgrid[:h, :w].astype(np.float32)
    position = np.stack((ox+(ix+.5)/SAMPLE_RATE-.5, oy+(iy+.5)/SAMPLE_RATE-.5), axis=-1)
    view = unit(np.cross(axes[:, 0], axes[:, 1]))
    light, shell = rasterize((pillar, rail), position, view)

    t = np.linspace(.2, .77, 6)[:, None]
    source = np.float32(np.vstack((a+t*(b-a), b+t*(c-b)))+[1.1, 0.])
    samples = cv2.remap(frame_bgr_uint8, source.reshape(-1, 1, 2), None, cv2.INTER_LINEAR)
    base = np.clip(np.median(samples, axis=(0, 1)), [31., 23., 13.], [51., 43., 26.])
    soft = cv2.GaussianBlur(back, (0, 0), .95*SAMPLE_RATE)
    fine = np.clip(back-soft, -9., 9.)
    material = base+light[..., None]*np.array([1.06, 1., .89])+fine*.6

    belt_u = unit(joints[2, 0]-joints[0, 0])
    rail_u = unit(joints[2, 2]-joints[0, 2])
    below_belt = cross2(belt_u, position-a)
    above_rail = cross2(position-c, rail_u)
    trim = np.clip((below_belt-.55)/1.4, 0., 1.)
    spray = np.clip((back[..., 1]-45.)/43., 0., 1.)
    opacity = trim*(1.-.93*spray)
    opacity *= np.clip((above_rail+2.1)/2.4, 0., 1.)

    # Ambient occlusion on the immediate aperture side of the bevel.
    shift = np.float32([[1., 0., 1.15*SAMPLE_RATE], [0., 1., .27*SAMPLE_RATE]])
    shadow = cv2.warpAffine(shell, shift, (w, h), flags=cv2.INTER_LINEAR)
    shadow = cv2.GaussianBlur(shadow, (0, 0), .72*SAMPLE_RATE)*(1.-shell)
    delta = ((material-back)*shell[..., None]-.19*back*shadow[..., None])*opacity[..., None]
    start = np.clip((f-69)/4., 0., 1.)
    strength = start*start*(3.-2.*start)
    blurred = cv2.GaussianBlur(np.float32(delta), (0, 0), .49*SAMPLE_RATE)
    difference = cv2.resize(blurred, (ex-ox, ey-oy), interpolation=cv2.INTER_AREA)
    patch[:] = np.clip(np.rint(patch+strength*difference), 0, 255).astype(np.uint8)
    return out
