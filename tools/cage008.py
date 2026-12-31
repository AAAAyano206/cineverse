"""Three-dimensional, displacement-controlled cabin proxy for the Rainline plate.

Local x runs from rear to front, y from the revealed side to the far side,
z from the belt to the roof. Dimensions in an assumed metre scale describe
the proxy only. No crash force, certification or car dimensions are inferred.
"""
from functools import lru_cache
import numpy as np

# Image-based track cues. Keep the observed spray onset independent of force.
STROKE = (0., .045, .16, .34, .70, .96, 1., .91, .83, .825, .82)
# C, B and A pillars. Two links with a persistent hinge on each side.
BELT = np.array([[0., 0., 0.], [1.065, 0., 0.], [2.12, 0., 0.]])
RAIL = np.array([[.415, .116, .488], [1.055, .143, .545], [1.675, .123, .497]])
WIDTH = 1.61
HINGES = np.array([.55, .53, .49])
# Hinge planes are fixed in the material. They rotate with the vehicle.
BEND = np.array([[.731, -.447, -.516], [-1., 0., -.018], [.655, .619, .433]])
# Off-centre contact on the visible longitudinal rail, strongest near the front.
STROKES = np.array([[.172, .267, .282], [.089, .133, .153]])


def norm(p):
    return np.linalg.norm(p, axis=-1)


def unit(p):
    return p / norm(p)[..., None]


def response(frame):
    """One-way return map with a small elastic recovery along the limiting stop."""
    p = e = 0.
    for i in range(69, frame+1):
        d = STROKE[min(i-69, len(STROKE)-1)]
        p = max(p, (d-.14)/1.075)
        e = max(0., d-p)
    return p, e


def frame_nodes(scale):
    """Two side frames and three shared shallow roof bows. Return unique joints."""
    side = []
    for k in range(2):
        base = BELT.copy()
        roof = RAIL.copy()
        roof[:, 2] -= scale*STROKES[k]
        roof[:, 0] += np.array([.014, -.044, -.063])*scale
        roof[:, 1] += np.array([.014, .009, .011])*scale
        # Project each two-link knee into the intersection of the two spheres.
        # Both segment lengths survive the stroke, including during unloading.
        chord = roof-base
        axis = unit(chord)
        d = norm(chord)
        span = norm(RAIL-BELT)
        a, b = span*HINGES, span*(1.-HINGES)
        if np.any(d > a+b+1.e-10) or np.any(d < abs(a-b)-1.e-10):
            raise ValueError('Unreachable joint')
        along = (a*a-b*b+d*d)/(2*d)
        off = np.sqrt(np.maximum(0., a*a-along*along)) if scale else np.zeros_like(d)
        normal = unit(BEND - (axis*BEND).sum(axis=1)[:,None]*axis)
        knee = base+axis*along[:,None]+off[:,None]*normal
        part = np.stack((base,knee,roof),axis=1)
        if k:
            part[:,:,1] = WIDTH-part[:,:,1]
        side.append(part)
    sides = np.array(side)
    l,r = sides[:,:,2]
    crown = (l+r)*.5
    crown[:,2] += np.array([.046,.058,.047]) - scale*np.array([.015,.047,.061])
    return sides, crown


REST, REST_CROWN = frame_nodes(0.)
LENGTHS = norm(np.diff(REST,axis=2))


@lru_cache(maxsize=64)
def pose(frame):
    permanent, elastic = response(frame)
    scale = permanent+elastic
    sides, crown = frame_nodes(scale)
    err = np.max(abs(norm(np.diff(sides,axis=2))-LENGTHS))
    if err > 1e-9 or np.min(sides[:,:,2,2]) < .18 or np.any(np.diff(sides[:,:,:,0],axis=1) <= 0):
        raise ValueError('Collapsed topology')
    # The wet track constrains roof motion. The body descends. Calibrated
    # here only in image pixels for this particular camera move.
    dy = scale*(14.5-.38*np.clip((frame-79)/16,0.,1.))
    return sides, crown, float(dy), dict(
        frame=frame, permanent=round(permanent,8), recoverable=round(elastic,8),
        drop_px=round(float(dy),4),
        longest_link_error=float(err),
        rail_heights=sides[0,:,2,2].round(6).tolist(),
        far_heights=sides[1,:,2,2].round(6).tolist(),
        knee_xyz=sides[0,:,1].round(6).tolist(),
        crown_xyz=crown.round(6).tolist(),
        aperture_heights=((sides[0,1:,2,2]+sides[0,:-1,2,2])/2).round(6).tolist())
