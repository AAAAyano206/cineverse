"""A folded near-side door and glazing insert for the 010 shot, in camera pixels.

Only the existing belt and roof anchors have tracked depth. The local relief and
shattered glass are authored material coordinates, not measured crash mechanics.
"""
from __future__ import annotations

from functools import lru_cache

import cv2
import numpy as np

from cage008 import response
from fold077 import joints
from slide009 import COUNT, CUT, sample, smooth

F = np.float32
STEEL = F([1.06, 1., .89])
SKY = F([1.13, 1., .85])


def ramp(x):
    t = np.clip(x, 0., 1.)
    return t * t * (3. - 2. * t)


def interp(x, knots, values):
    return np.interp(x, knots, values).astype(F)


def state(f):
    plastic, elastic = response(min(f, 79))
    permanent = min(1., plastic / .8)
    grinding = .29 + .31 * smooth((f - 71) / 21.) + .40 * smooth(sample(f)['travel_m'] / 12.)
    return plastic + elastic, permanent, permanent * grinding


def gauge(f):
    """Scale of the door normal. During the initial roll it foreshortens."""
    return 1. + .17 * smooth((CUT - f) / 25.) if f <= CUT else sample(f)['scale']


@lru_cache(maxsize=1)
def material():
    """Piecewise planar paint folds and fixed irregular glass reflections.

    The impact ridge starts at the B post. Its two flanks slope to opposing
    sides of the door. A muted broad sky reflection and broken glints are
    derived from their normals. No strokes or screen-space per-frame noise.
    """
    scale, w, h = 4, 401, 257
    rng = np.random.default_rng(337)
    yy, xx = np.mgrid[:h, :w].astype(F)
    x, y = xx / scale, yy / scale - 40.
    knots = [
        (0, -40, 0), (100, -40, 0), (0, 24, 0), (100, 24, 0),
        (6, -25, 0), (25, -31, 0), (60, -32, 0), (87, -26, 0),
        (7, -5, 0), (17, -12, -.4), (25, -10, .6), (37, -11, 1.1),
        (45, -20, -.5), (60, -22, .8), (74, -17, -.4), (91, -13, 0),
        (11, 0, 0), (29, 0, -1.9), (40, -3, -2.7), (44, -8, -2.5),
        (50, -14, 1.65), (48, -5, .95), (47, 0, 1.75), (53, 0, -2.4),
        (57, -7, -1.9), (64, -12, -.55), (66, -7, .9), (71, 0, 1.3),
        (75, -5, -1.1), (87, 0, 0), (96, -1, 0), (45, 12, 0),
    ]
    sub = cv2.Subdiv2D((0, 0, w, h))
    heights = {}
    for a, b, z in knots:
        at = (a * scale, (b + 40) * scale)
        sub.insert(at)
        heights[at] = z
    surface = np.zeros_like(x)
    for tri in sub.getTriangleList().reshape(-1, 3, 2).astype(np.int32):
        if not all(tuple(p) in heights for p in tri):
            continue
        z = [heights[tuple(p)] for p in tri]
        a, b, c = np.linalg.solve(np.column_stack((tri, [1, 1, 1])), z)
        s = np.zeros_like(x, np.uint8)
        cv2.fillConvexPoly(s, tri, 1)
        j, i = np.nonzero(s)
        surface[j, i] = a * i + b * j + c
    z = cv2.GaussianBlur(surface, (0, 0), 2.8)
    dy, dx = np.gradient(z * scale)
    # Broad reflected skylight is interrupted at the fold, with a narrow
    # transition where the bent sheet faces the brighter, low sky.
    angle = .59 * dx - .85 * dy
    spec = np.exp(-((angle - .45) / .17) ** 2)
    shade = np.clip(23. * angle, -13., 10.) + spec * 31.
    shade *= ramp((y + 29.) / 14.) * ramp((1.5 - y) / 4.)
    def grain(rows, cols):
        return cv2.resize(rng.standard_normal((rows, cols)).astype(F),
                          (w, h), interpolation=cv2.INTER_CUBIC)
    coarse, fine = grain(18, 29), grain(93, 115)
    scratches = .75 * grain(143, 12) + .38 * grain(173, 55) + .38 * fine
    # Broken panes carry mismatched slivers of reflected sky around an open
    # centre. Increase fragment density at the pressure point.
    facets = np.zeros_like(x)
    glass = cv2.Subdiv2D((0, 0, w, h))
    for _ in range(310):
        u = rng.uniform(0., 100.)
        v = rng.uniform(-2., 22.)
        glass.insert((u * scale, (v + 40.) * scale))
    for tri in glass.getTriangleList().reshape(-1, 3, 2):
        value = float(np.clip(rng.normal(0., .43), -1., 1.))
        cv2.fillConvexPoly(facets, np.rint(tri).astype(np.int32), value)
    return np.dstack((shade, coarse, scratches, facets)).astype(F)


def field(f):
    """Return a pixel footprint and the inverse coordinates of the folded skin."""
    nodes = joints(f).astype(F)
    (xa, ya), (xb, yb), (xc, yc) = nodes[:, 0]
    g = gauge(f)
    left, right = int(xa) - 2, int(xc) + 3
    top = int(ya - 39. * g) - 2
    bottom = int(nodes[:, 1, 1].max() + 7)
    region = np.s_[top:bottom, left:right]
    # Sample at four positions per camera pixel. The optical pass independently
    # integrates coverage and the folded replacement, preserving the source outside it.
    j, i = np.mgrid[0:(bottom-top)*2, 0:(right-left)*2].astype(F)
    x, y = left + .5 * i - .25, top + .5 * j - .25
    u = interp(x, [xa, xb, xc], [0., 50., 100.])
    belt = interp(u, [0., 50., 100.], [ya, yb, yc])
    v = (y - belt) / g
    # The window rail is inside the spray-softened silhouette. Protect the
    # lower two pixels even at the thinnest point of the first impact.
    rx, ry = nodes[:, 1].T
    depth = (ry - interp(rx, [xa, xb, xc], [ya, yb, yc])) / g
    h = interp(x, rx, depth)
    h = np.maximum(2.5, h - 1.4)
    h *= interp(u, [0, 15, 31, 72, 90, 100], [.18, .54, .96, .97, .55, .22])
    load, _, _ = state(f)
    strike = interp(u, [0, 12, 24, 33, 42, 47, 53, 63, 72, 82, 94, 100],
                    [0, 0, 1.25, 2., 6.1, 9.7, 8.6, 3.7, 5.1, 1.8, 0, 0])
    dip = load * strike
    # The sill stays pinned. Above the bright trim the dent compresses the
    # original paint. Below it the torn opening exposes crumpled glazing.
    q = (v + dip) / (h + dip)
    door = (v + dip) * 32. / (32. - dip)
    shift = np.where(q >= 0., q * h, door) - v
    shift *= ramp((v + 32.) / 4.)
    inside = ramp((u - 7.) / 12.) * ramp((94. - u) / 13.)
    support = inside * ramp((v + 32.) / 7.) * ramp((h - v) / 2.2)
    return region, x, y, u, v, q, door, shift, support


def apply(b, f):
    """Independent BGR uint8 result. The input is 010 at 1344 × 768, 24 fps."""
    out = b.copy()
    if not 70 <= f < COUNT:
        return out
    if b.shape != (768, 1344, 3) or b.dtype != np.uint8:
        raise ValueError('damage337 requires 010 BGR uint8 pixels')
    reg, x, y, u, v, q, door, shift, support = field(f)
    load, broken, wear = state(f)
    g = gauge(f)
    mat_y = np.where(q > 0., 18. * q, door)
    shader = cv2.remap(material(), u * 4., (mat_y + 40.) * 4.,
                       cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    slope, grain, scores, shard = cv2.split(shader)
    # A folded B post transmits a shear to the remnants of the panes. It is
    # continuous at the belt and fixed at the contact rail.
    knee = np.clip(1. - np.abs(q - .42) / .48, 0., 1.) * load
    post = u + 8.5 * knee - 3. * q
    shear = knee * g * 5.1 * ramp((u - 15.) / 29.) * ramp((90. - u) / 32.)
    base = cv2.remap(b, x, y, cv2.INTER_LINEAR).astype(F)
    moved = cv2.remap(b, x + shear, y + shift * g, cv2.INTER_LINEAR).astype(F)
    coat = ramp((u - 10.) / 24.) * ramp((91. - u) / 23.)
    moved += (load * coat * slope * (1. + .12 * grain))[..., None] * SKY
    # Near the brace, remove most of the transmission. Jagged remnants
    # refract a few glints, increasing toward the crushed forward pane.
    pane = ramp((q - .035) / .18) * ramp((1. - q) / .2)
    opening = ramp((u - 14.) / 17.) * ramp((89. - u) / 11.)
    chip = ramp((shard + grain * .13 + .09) * 1.85)
    void = ramp((.92 - ((u - 60.) / 22.) ** 2 - ((q - .45) / .34) ** 2
                 + .29 * grain) * 1.5)
    glass = moved * (.36 + .43 * chip)[..., None]
    glass += (chip * (14. + 47. * np.maximum(shard, 0.) ** 2))[..., None] * SKY
    glass += (F([17., 12., 8.]) - glass) * (.84 * void)[..., None]
    pillar = ramp((4.4 - abs(post - 50.)) / 2.4)
    glass += (F([21., 15., 10.]) - glass) * pillar[..., None] * .93
    # Grind on the lower rail exposes a broken band of rough metal. Width,
    # wet colour and reflectance vary with the same fixed material noise.
    edge = q - .63 + .065 * grain + .07 * np.abs(post - 49.) / 23.
    facing = np.exp(-((edge + .035) / .17) ** 2)
    scuff = ramp((scores + .52 + .34 * grain) * .88)
    polish = np.clip(facing * (20. + 68. * scuff) * wear, 0., 92.)
    glass += polish[..., None] * STEEL
    moved += (glass - moved) * (pane * opening * broken)[..., None]
    # Preserve bright, low-chroma mist in the foreground. Filter premultiplied
    # colour and coverage together. Filtering the difference instead would
    # put the old high-frequency, straight trim back across the open window.
    water = ramp((base[:, :, 1] - 35.) / 26.) * ramp((18. - np.ptp(base, axis=2)) / 12.)
    water *= ramp((v - .8) / 4.)
    changed = ramp((abs(shift) + abs(shear)) / .65 + broken * pane * opening
                   + load * coat * ramp(abs(slope) * .5))
    alpha = support * (1. - water) * changed
    covered = np.dstack((moved * alpha[..., None], alpha))
    covered = cv2.GaussianBlur(covered, (0, 0), .94)
    patch = b[reg]
    native = cv2.resize(covered, patch.shape[1::-1], interpolation=cv2.INTER_AREA)
    result = patch * (1. - native[..., 3:]) + native[..., :3]
    out[reg] = np.clip(np.rint(result), 0., 255.).astype(np.uint8)
    return out
