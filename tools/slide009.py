"""One 24 Hz shot, ground and camera clocks. Units on the plate are nominal."""
from math import exp, sin, cos, radians

FPS, CUT, STOP, COUNT = 24, 95, 186, 216
D = STOP-CUT
V = 55.5  # reference-pixel displacement per frame, before perspective
METRES_PER_UNIT = 17.0/(V*FPS)  # assumed entry speed, not a calibrated scene
A, B = 437., 268.
SLOPE = .0525


def smooth(x):
    u = min(1., max(0., x))
    return u*u*(3.-2.*u)


def sample(f):
    """Decelerate to zero and hold the contact in road coordinates.

    The view first lags, then catches the tumbling car. Lateral slip decays
    faster than forward speed. Integrate the distance analytically to avoid
    reverse motion on the final frame. Ground coordinates are independent
    of screen position. The long shutter closes as the vehicle comes to rest.
    """
    t = min(D, max(0., f-CUT))
    v = 1.-t/D
    travel = V*t*(1.-.5*t/D)
    side = -68.*(1.-exp(-t/18.)*(1.-t/D)**.45) if t < D else -68.
    pan = smooth((t-2.)/(D-2.))
    dolly = smooth((t-7.)/(D-7.))
    x = A - 16.*(1.-exp(-t/8.)) + 240.*pan
    y = B - 15.*(1.-exp(-t/11.)) + 170.*pan
    z = 1. - .052*(1.-exp(-t/7.)) + .285*dolly
    # The car is rotating toward camera at the cut. Wet slide and yaw
    # decay as the roof drags. Small damped suspension motion on the shell.
    yaw = radians(10.8*(1.-exp(-t/9.))-6.8*smooth((t-12.)/76.))
    pitch = radians(.85*(1.-exp(-t/14.))-.5*dolly)
    roll = radians(.75*sin(t*.27)*exp(-t/23.)*v)
    return dict(frame=f,elapsed=(f-CUT)/FPS,forward=travel,side=side,
                speed_mps=17.*v,travel_m=travel*METRES_PER_UNIT,
                x=x,y=y,scale=z,yaw=yaw,pitch=pitch,roll=roll)
