"""Blue-car roof scrape and wake for shot 340, sampled in the tracking camera.

Positions are relative to the supplied contact. Local road tangents and the
vertical are estimates in 339 source pixels/metre, not a calibrated 3D camera.
No prior call or frame-index noise is needed to reconstruct a shutter sample.
"""

from functools import lru_cache

import cv2
import numpy as np


_STOP = 84 / 24
_G = 9.81


def _distance(t):
    """Signed metres from F0 including constant-speed preroll."""
    u = np.minimum(t, _STOP)
    return 14 * (u - .5 * np.maximum(u, 0)**2 / _STOP)


@lru_cache(maxsize=3)
def _events(kind):
    """Seeded birth times, local source, forward/lateral/lift, drag and optics."""
    rate, seed = {'chip': (232, 34001), 'drop': (19500, 34002),
                  'mist': (11200, 34003)}[kind]
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-.5, _STOP, int(rate * (_STOP + .5))))
    speed = np.clip(1 - t / _STOP, 0, 1)
    keep = rng.random(t.size) < speed**(1.55 if kind == 'chip' else 1.22)
    t, speed = t[keep], speed[keep]
    n = t.size
    rand = lambda: rng.random(n)
    noise = lambda: rng.standard_normal(n)
    if kind == 'chip':
        # A few adjacent ridges on the roof rasp against the pavement.
        x = 13 * noise() + (rand() < .14) * 77
        y = 10 - .22 * x + 4 * noise()
        forward = 14 * speed * (.13 + .80 * rand())
        side = (.25 + 1.68 * noise()) * speed
        lift = (.10 + .87 * rand()**1.6) * np.sqrt(speed)
        drag = 3 + 6 * rand()
        life = .042 + .077 * rand()
        gain = (.48 + .87 * rand()) * speed**.73
        exposure = .0056 * (.68 + .45 * rand())
    else:
        # Water escapes both the near rail and the full width of the rear edge.
        far = rand() < .54
        x = np.where(far, -200 - 346 * rand(), -67 + 58 * noise())
        y = np.where(far, 55 + .30 * x, 13 - .09 * x) + 9 * noise()
        forward = 14 * speed * (.09 + .76 * rand())
        side = (.06 + 1.36 * noise()) * speed
        lift = (.36 + 3.66 * rand()**1.42 + far * .44) * np.sqrt(speed)
        drag = 4 + 8 * rand()
        life = np.minimum(2 * lift / _G, .17 + .295 * rand())
        if kind == 'mist':
            drag *= 1.65
            lift *= .8
            life = np.minimum(life, 2 * lift / _G)
            gain = (7 + 22 * rand()) * speed**.55
            exposure = np.zeros(n)
        else:
            gain = (16 + 139 * rand()**2.6) * speed**.56
            # Reflective droplets flash for only a fraction of the shutter.
            exposure = .0006 + .0016 * rand()
    return np.array([t, x, y, forward, side, lift, drag, life, gain, exposure])


def _visible(kind, t):
    events = _events(kind)
    a, b = events[0].searchsorted([t - .5, t])
    subset = events[:, a:b]
    return subset[:, t - subset[0] < subset[7]]


def _position(p, age, origin, scale, chip=False):
    birth, x, y, forward, side, vz, drag = p[:7]
    ride = -np.expm1(-drag * age) / drag
    lag = _distance(birth + age) - _distance(birth) - forward * ride
    h = vz * age - .5 * _G * age**2
    if chip:
        # One low rebound, then extinguish on the wet surface.
        dt = np.maximum(0, age - 2 * vz / _G)
        h = np.where(dt > 0, .26 * vz * dt - .5 * _G * dt**2, h)
    height = 325 * scale * np.maximum(h, 0)
    return (origin[0] + scale * (x - 250 * lag + 238 * side * ride),
            origin[1] + scale * (y + 122 * lag + 74 * side * ride) - height,
            height)


def _mist(t, origin, scale, shape):
    p = _visible('mist', t)
    age = t - p[0]
    x, y, _ = _position(p, age, origin, scale)
    # Bilinear splats in two diffusion bands, then combine optical depths.
    h, w = shape
    m, n = (h + 3) // 4, (w + 3) // 4
    x, y = (x + .5) * (n / w) - .5, (y + .5) * (m / h) - .5
    i, j = np.floor(x).astype(int), np.floor(y).astype(int)
    dx, dy = x - i, y - j
    spread = np.clip(age * 6, 0, 1)
    weight = p[8] * (scale / 4)**2 * (1 - age / p[7]) * np.minimum(age * 24, 1)
    out = np.zeros((m, n), np.float32)
    for fraction, sigma in ((1 - spread, 1.7), (spread, 4.1)):
        band = np.zeros_like(out)
        for u, v, amount in ((i, j, (1-dx)*(1-dy)), (i+1, j, dx*(1-dy)),
                             (i, j+1, (1-dx)*dy), (i+1, j+1, dx*dy)):
            ok = (u >= 0) & (u < n) & (v >= 0) & (v < m)
            np.add.at(band, (v[ok], u[ok]), (weight * fraction * amount)[ok])
        out += cv2.GaussianBlur(band, (0, 0), sigma)
    return cv2.resize(-np.expm1(-out), (w, h))


def _streaks(kind, t, origin, scale, shape):
    is_hot = kind == 'chip'
    p = _visible(kind, t)
    age = t - p[0]
    start = np.maximum(age - p[9], 0)
    x, y, z = _position(p, age, origin, scale, is_hot)
    u, v, q = _position(p, start, origin, scale, is_hot)
    gain = p[8] * (1 - age / p[7])**.69 * np.minimum(age / p[9], 1)
    h, w = shape
    ok = (x > -24) & (x < w+24) & (y > -24) & (y < h+24)
    lines = np.rint(np.array([u, v, x, y, v+2*q+2, y+2*z+2])[:, ok].T * 16).astype(int)
    canvas = np.zeros(shape + (3,) if is_hot else shape, np.uint8)
    if not is_hot:
        for (a, b, c, d, _, _), light in zip(lines.tolist(), gain[ok].tolist()):
            cv2.line(canvas, (a, b), (c, d), light, 1, cv2.LINE_AA, 4)
        return canvas
    if not len(lines):
        return canvas
    lo, hi = lines[:, [0, 2]], lines[:, [1, 3, 4, 5]]
    a0, a1 = max(0, lo.min()//16 - 8), min(w, lo.max()//16 + 9)
    b0, b1 = max(0, hi.min()//16 - 20), min(h, hi.max()//16 + 21)
    if a1 <= a0 or b1 <= b0:
        return canvas
    patch = canvas[b0:b1, a0:a1]
    lines -= np.array([a0, b0, a0, b0, b0, b0]) * 16
    reflection = np.zeros_like(patch)
    for (a, b, c, d, e, f), light in zip(lines.tolist(), gain[ok].tolist()):
        tint = (max(0, 178*(light-.44)), 166*light, 240*light**.76)
        cv2.line(patch, (a, b), (c, d), tint, 1, cv2.LINE_AA, 4)
        cv2.line(reflection, (a, e), (c, f), tint, 1, cv2.LINE_AA, 4)
    glow = cv2.GaussianBlur(patch, (0, 0), 1.35)
    wet = cv2.GaussianBlur(reflection, (7, 31), 1.1, sigmaY=5.8)
    patch[:] = cv2.addWeighted(cv2.addWeighted(patch, 1., glow, .74, 0), 1., wet, .66, 0)
    return canvas


def apply(b, f, contact, scale, mask):
    """Composite in-place on a uint8 BGR plate with a full-frame 0..1 car alpha."""
    if f >= 84:
        return b
    t = f / 24
    cx, cy = contact
    left, top = max(0, int(cx - 1240 * scale)), max(0, int(cy - 615 * scale))
    right = min(b.shape[1], int(cx + 280 * scale))
    bottom = min(b.shape[0], int(cy + 570 * scale))
    if right <= left or bottom <= top:
        return b
    roi = b[top:bottom, left:right]
    origin, shape = (cx - left, cy - top), roi.shape[:2]
    view = 1. - mask[top:bottom, left:right].reshape(shape).astype(np.float32, copy=False)
    # Final few centimetres of travel release negligible spray.
    view *= min(1., (84 - f) / 8)
    haze = _mist(t, origin, scale, shape)
    drops = _streaks('drop', t, origin, scale, shape)
    hot = _streaks('chip', t, origin, scale, shape)
    veil = np.minimum(haze + drops * np.float32(1 / 214), .86) * view
    for k, sky in enumerate((224, 219, 214)):
        channel = roi[:, :, k].astype(np.float32)
        channel += (sky - channel) * veil + hot[:, :, k] * view
        roi[:, :, k] = np.minimum(channel + .5, 255).astype(np.uint8)
    return b
