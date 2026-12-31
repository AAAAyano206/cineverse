"""Deterministically sample an original four-door sedan in body coordinates.

X points forward, Y points to the left, and Z points up. Units are metres,
including the tangent and normal standard deviations used for the splats.
"""

import numpy as np


PAINT = (0.075, 0.225, 0.385)
RUBBER = (0.058, 0.060, 0.065)
SHADOW = (0.074, 0.087, 0.101)
GLASS = (0.084, 0.136, 0.171)
CHROME = (0.48, 0.52, 0.55)
ALLOY = (0.40, 0.44, 0.47)
FLOOR = (0.22, 0.235, 0.25)
AXLES = (-1.40, 1.39)
HUB_Z = -0.393
WELL = 0.382
TAU = 2.0 * np.pi


def _curve(x, xs, ys):
    """Shape-preserving cubic interpolation for the styling ordinates."""
    xs, ys = np.asarray(xs), np.asarray(ys)
    d = np.diff(ys) / np.diff(xs)
    m = np.zeros_like(ys, dtype=float)
    m[0], m[-1] = d[0], d[-1]
    np.divide(2 * d[:-1] * d[1:], d[:-1] + d[1:], out=m[1:-1], where=d[:-1] * d[1:] > 0)
    i = np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2)
    h = xs[i + 1] - xs[i]
    t = np.clip((x - xs[i]) / h, 0, 1)
    return ((2*t**3 - 3*t**2 + 1)*ys[i] + (t**3 - 2*t**2 + t)*h*m[i]
            + (-2*t**3 + 3*t**2)*ys[i+1] + (t**3-t**2)*h*m[i+1])


def _xyz(x, y, z):
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


def _unit(vector):
    return vector / np.maximum(np.linalg.norm(vector, axis=-1, keepdims=True), 1e-12)


class _Sampler:
    def __init__(self):
        self.chunks = []

    def patch(self, shape, nu, nv, color, part, roughness, outward, mask=None):
        u, v = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing='ij')
        points = shape(u, v)
        du, dv = np.gradient(points, axis=(0, 1))
        normal = _unit(np.cross(du, dv))
        expected = outward(points) if callable(outward) else np.asarray(outward)
        normal *= np.where(np.sum(normal * expected, axis=-1, keepdims=True) < 0, -1, 1)
        a = 0.74 * du
        b = 0.74 * dv
        c = 0.0011 * normal
        cov = (a[..., :, None] * a[..., None, :] + b[..., :, None] * b[..., None, :]
               + c[..., :, None] * c[..., None, :] + np.eye(3)*0.00030**2)
        rgb = color(u, v, points) if callable(color) else color
        rgb = np.broadcast_to(rgb, points.shape)
        selected = np.ones(u.shape, dtype=bool) if mask is None else mask(u, v, points)
        selected &= np.linalg.norm(normal, axis=-1) > .95
        count = int(selected.sum())
        self.chunks.append((points[selected], cov[selected], rgb[selected], normal[selected],
                            np.full(count, part, dtype=np.uint8), np.full(count, roughness)))

    def tube(self, path, radius, nu, nv, color, part, roughness, ring=None):
        def shape(u, v):
            center = path(u)
            tangent = _unit(path(u + .0001) - path(u - .0001))
            ref = np.array((0., 0., 1.)) if ring is None else np.asarray(ring)
            a = _unit(np.cross(tangent, ref))
            b = np.cross(tangent, a)
            return center + radius * (np.cos(TAU*v)[..., None]*a + np.sin(TAU*v)[..., None]*b)
        self.patch(shape, nu, nv, color, part, roughness,
                   lambda p: p - path(np.broadcast_to(np.linspace(0, 1, nu)[:, None], p.shape[:-1])))

    def box(self, center, size, color, part=1, roughness=.66, spacing=.027):
        center, size = np.asarray(center), np.asarray(size)
        for axis in range(3):
            a, b = [i for i in range(3) if i != axis]
            for sign in (-1, 1):
                def shape(u, v):
                    p = np.broadcast_to(center, (*u.shape, 3)).copy()
                    p[..., axis] += sign*size[axis]/2
                    p[..., a] += (u-.5)*size[a]
                    p[..., b] += (v-.5)*size[b]
                    return p
                n = np.eye(3)[axis]*sign
                self.patch(shape, 2+int(size[a]/spacing), 2+int(size[b]/spacing), color, part, roughness, n)

    def result(self):
        return {key: np.concatenate(chunks).astype(dtype) for key, dtype, chunks in zip(
            ('xyz', 'cov', 'rgb', 'normal', 'part', 'roughness'),
            (np.float32, np.float32, np.float32, np.float32, np.uint8, np.float32), zip(*self.chunks))}


BODY_X = [-2.29, -2.20, -1.92, -1.41, -.91, .0, .91, 1.39, 1.90, 2.20, 2.29]


def _width(x):
    return _curve(x, BODY_X, [.747, .837, .907, .935, .911, .89, .903, .932, .887, .824, .741])


def _belt(x):
    return _curve(x, BODY_X, [.192, .233, .254, .237, .229, .224, .207, .202, .163, .105, .078])


def _bottom(x):
    return _curve(x, BODY_X, [-.355, -.400, -.457, -.478, -.497, -.515, -.505, -.477, -.450, -.394, -.343])


def _side(x, v, sign, offset=0):
    z = _bottom(x) + (_belt(x) - _bottom(x))*v
    profile = _curve(v, [0, .12, .29, .52, .70, .867, 1], [.892, .951, .981, .997, .991, 1, .942])
    for axle in AXLES:
        r = np.sqrt((x-axle)**2+(z-HUB_Z)**2)
        profile += .019 * np.exp(-((r-WELL-.023)/.041)**2)
    return _xyz(x, sign*(_width(x)*profile+offset), z)


def _opening(u, v, p):
    x, z = p[..., 0], p[..., 2]
    return np.logical_and.reduce([(x-a)**2+(z-HUB_Z)**2 >= WELL**2 for a in AXLES])


def _face(y, z, sign, offset=0):
    return _xyz(sign*(2.29 + (.056 if sign > 0 else .039)*(1-(y/.8)**2)
                      * np.clip(np.sin(np.pi*(z+.40)/.68), 0, 1) + offset), y, z)


def _paint(u, v, p):
    delta = .003*(np.sin(49*p[...,0]+27*p[...,1]) + np.cos(43*p[...,2]-37*p[...,0]))
    return np.asarray(PAINT) + delta[..., None]


def _body(s):
    for sign in (-1, 1):
        s.patch(lambda u,v: _side(4.58*u-2.29,v,sign), 273, 47, _paint, 4, .28, (0,sign,0), _opening)
        s.patch(lambda u,v: _side(4.58*u-2.29,np.full_like(u,.93)+.008*(v-.5),sign,.002),
                234, 3, (.12,.29,.43), 4, .25, (0,sign,0), _opening)
        for axle in AXLES:
            def arch(u,v):
                angle = np.pi*(-.105+1.21*u)
                x, z = axle+WELL*np.cos(angle), HUB_Z+WELL*np.sin(angle)
                body_v = (z-_bottom(x))/(_belt(x)-_bottom(x))
                outer = np.abs(_side(x,body_v,sign)[...,1])
                return _xyz(x,sign*((1-v)*(outer-.006)+v*.586),z)
            def normal(p):
                return _xyz(axle-p[...,0],0,HUB_Z-p[...,2])
            def valid(u,v,p):
                return p[...,2] >= _bottom(p[...,0])
            s.patch(arch, 88, 19, SHADOW, 5, .87, normal, valid)
            def liner(u,v):
                angle = np.pi*(-.105+1.21*u)
                r = .084 + (WELL-.084)*v
                x, z = axle+r*np.cos(angle), HUB_Z+r*np.sin(angle)
                return _xyz(x,sign*(.585-.012*(1-v)**2),z)
            s.patch(liner, 85, 24, (.10,.112,.126), 5, .86, (0,sign,0), valid)
            def painted_lip(u,v):
                angle = np.pi*(-.105+1.21*u)
                r = WELL + .014*v
                x,z = axle+r*np.cos(angle), HUB_Z+r*np.sin(angle)
                w = (z-_bottom(x))/(_belt(x)-_bottom(x))
                y = np.abs(_side(x,w,sign)[...,1])
                return _xyz(x,sign*(y-.008*(1-v)**2+.001),z)
            s.patch(painted_lip, 103, 3, PAINT, 4, .28, (0,sign,0),valid)

    def top(u, v):
        x = 4.58*u-2.29
        y = (2*v-1)*_width(x)*.942
        z = _belt(x)+(.073-.025*np.abs(x)/2.29)*(1-(2*v-1)**4)
        return _xyz(x,y,z)
    def deck_mask(u,v,p):
        x,y = p[...,0],p[...,1]
        return ((x < -1.55) | (x > 1.24) | (np.abs(y) > _cabin_base(x)))
    s.patch(top, 261, 101, _paint, 4, .27, (0,0,1), deck_mask)
    for sign in (-1,1):
        x = sign*2.29
        def bumper(u,v):
            z = _bottom(x)+(_belt(x)-_bottom(x))*v
            ys = _width(x)*_curve(v,[0,.12,.29,.52,.7,.867,1],[.892,.951,.981,.997,.991,1,.942])
            return _face(ys*(2*u-1),z,sign)
        s.patch(bumper, 93, 32, _paint, 4, .29, (sign,0,0))
        def end_round(u,v):
            y = (2*u-1)*.942*_width(x)
            z0 = _belt(x)
            z1 = z0+(.073-.025)*(1-(2*u-1)**4)
            z = z0+(z1-z0)*v
            return _xyz(x+(1-v)*(_face(y,z,sign)[...,0]-x),y,z)
        s.patch(end_round, 90, 9, PAINT, 4, .28, (sign,0,.4))


def _cabin_base(x):
    return _curve(x,[-1.55,-1.33,-.85,-.35,.35,.80,1.24],[.40,.667,.782,.797,.794,.73,.48])


def _cabin_edge(x):
    return _curve(x,[-1.55,-1.4,-1.1,-.79,-.47,.08,.48,.75,1.01,1.24],
                  [.282,.344,.484,.615,.687,.708,.675,.568,.424,.261])


def _cabin_width(x):
    return _curve(x,[-1.55,-1.31,-.76,-.24,.50,.85,1.24],[.40,.60,.626,.631,.61,.582,.48])


def _cabin_side(x,v,sign,offset=0):
    base = _cabin_base(x)
    z0 = _belt(x)+(.073-.025*np.abs(x)/2.29)*(1-(base/(_width(x)*.942))**4)
    z = z0+(_cabin_edge(x)-z0)*v
    y = base+(_cabin_width(x)-base)*v + .008*np.sin(np.pi*v)
    return _xyz(x,sign*(y+offset),z)


def _cabin(s):
    def roof(u,v):
        x = 2.79*u-1.55
        crown = _curve(x,[-1.55,-1.34,-.86,-.40,.12,.52,.82,1.24],[0,.023,.043,.051,.052,.046,.035,0])
        return _xyz(x,(2*v-1)*_cabin_width(x),_cabin_edge(x)+crown*(1-(2*v-1)**2))
    def front_glass(u,v,p):
        return (p[...,0] > .531+.105*np.abs(2*v-1)**3) & (p[...,0] < 1.225) & (np.abs(2*v-1) < .945)
    def rear_glass(u,v,p):
        return (p[...,0] < -.842-.097*np.abs(2*v-1)**3) & (p[...,0] > -1.512) & (np.abs(2*v-1) < .923)
    def glass(u,v,p):
        tone = np.asarray(GLASS) + .027*np.maximum(0,1-2*np.abs(v-.40))[...,None]
        return tone
    def roof_paint(u,v,p):
        return ~(front_glass(u,v,p) | rear_glass(u,v,p))
    for region in (front_glass,rear_glass):
        s.patch(roof, 181, 79, glass, 3, .15, (0,0,1), region)
    s.patch(roof, 181, 79, _paint, 4, .27, (0,0,1), roof_paint)
    for sign in (-1,1):
        def side(u,v):
            return _cabin_side(2.79*u-1.55,v,sign)
        def side_windows(u,v,p):
            x = p[...,0]
            rear = (x > -1.251+.29*(v-.3)) & (x < -.265-.035*v)
            front = (x > -.218-.035*v) & (x < .977-.333*v)
            return (v > .114) & (v < .91) & (rear | front)
        def pillar(u,v,p):
            return (v > .099) & (v < .925) & (np.abs(p[...,0]+.25+.035*v) < .049) & ~side_windows(u,v,p)
        def paint(u,v,p):
            return ~(side_windows(u,v,p)|pillar(u,v,p))
        for color, part, rough, mask in ((glass,3,.17,side_windows),(SHADOW,5,.38,pillar),(_paint,4,.28,paint)):
            s.patch(side, 166, 36, color, part, rough, (0,sign,0), mask)
        s.patch(lambda u,v: _cabin_side(-1.27+2.27*u,.103+.016*v,sign,.003),
                135, 3, CHROME, 5, .30, (0,sign,0))
        s.patch(lambda u,v: _cabin_side(-1.278+2.21*u,.917+.017*v,sign,.005),
                135, 4, (.24,.29,.32), 5, .38, (0,sign,0))
        s.patch(lambda u,v: _cabin_side(-.220-.035*u-.054*v,.107+.81*u,sign,.006),
                35, 7, (.040,.059,.074), 5, .55, (0,sign,0))
    for x, direction in ((-1.55,-1),(1.24,1)):
        def base_cap(u,v):
            y = (2*u-1)*_cabin_base(x)
            z = _belt(x)+(.073-.025*np.abs(x)/2.29)*(1-(y/(_width(x)*.942))**4)
            return _xyz(x,y,z+(_cabin_edge(x)-z)*v)
        s.patch(base_cap, 60, 4, SHADOW, 5, .48, (direction,0,0))


def _exterior_details(s):
    for sign in (-1,1):
        for x in (-1.00,-.16,.90):
            def door_gap(u,v):
                xpos = x+.032*np.sin(np.pi*u)+(.071 if x < -.5 else -.045)*(1-u)**2
                return _side(xpos+.007*(v-.5),.132+.861*u,sign,.0035)
            s.patch(door_gap, 46, 3, (.035,.088,.14), 5, .63, (0,sign,0), _opening)
        s.patch(lambda u,v: _side(-1.01+1.89*u,.139+.009*v,sign,.0025),
                136, 3, (.04,.09,.135), 5, .63, (0,sign,0), _opening)
        for x in (-.854,-.011):
            s.patch(lambda u,v: _side(x+.15*u,.839+.028*v,sign,.006),
                    16, 5, (.035,.080,.13), 5, .42, (0,sign,0))
            s.tube(lambda u: _side(x+.018+.117*u,.851+0*u,sign,.014), .008, 14, 12,
                   (.135,.27,.38), 4, .28)
        s.tube(lambda u: _xyz(.690+.020*u,sign*(.739+.206*u),.285+.029*u),
               .023, 20, 14, SHADOW, 5, .55)
        def mirror(u,v):
            theta, phi = TAU*u, np.pi*np.clip(v,.004,.996)
            return _xyz(.734+.101*np.cos(theta)*np.sin(phi),
                        sign*(.946+.103*np.sin(theta)*np.sin(phi)), .327+.043*np.cos(phi))
        s.patch(mirror, 51, 18, PAINT, 4, .25,
                lambda p:p-np.array([.734,sign*.946,.327]))
        s.patch(lambda u,v: _xyz(.646-.009*np.sin(np.pi*u)*np.sin(np.pi*v),
                                  sign*(.947+.148*(u-.5)),.326+.049*(v-.5)),
                21, 9, (.24,.29,.34), 5, .13, (-1,0,0),
                lambda u,v,p: (2*u-1)**4+(2*v-1)**4 < .98)

    for sign in (-1,1):
        for lateral in (-1,1):
            def light(u,v):
                y=lateral*(.413+.297*u)
                z= (.009+.038*u if sign>0 else .089+.024*u) + (.054-.022*u)*v
                return _face(y,z,sign,.004)
            def glass_color(u,v,p):
                if sign > 0:
                    return np.broadcast_to((.19,.28,.34),p.shape)
                return np.broadcast_to((.48,.043,.055),p.shape)
            mask = lambda u,v,p: (np.abs(2*u-1)**6 + np.abs(2*v-1)**6) < 1.47
            s.patch(light, 36, 11, glass_color, 6, .23, (sign,0,0), mask)
            s.patch(lambda u,v: light(u,.64+.23*v)+np.array([sign*.0045,0,0]),
                    34, 5, (.88,.95,.99) if sign>0 else (.86,.079,.094), 6, .29, (sign,0,0))
            s.patch(lambda u,v: light(.12+.52*u,.19+.24*v)+np.array([sign*.0037,0,0]),
                    18, 4, (.43,.55,.64) if sign>0 else (.38,.025,.032), 6, .25, (sign,0,0))
            def corner(u,v):
                x = sign*(2.095+.195*u)
                v = (.78+.031*u if sign>0 else .802+.04*u) + .071*v
                return _side(x,v,lateral,.004)
            s.patch(corner, 26, 8, (.36,.45,.53) if sign>0 else (.59,.052,.074),
                    6,.27,(0,lateral,0), lambda u,v,p: np.abs(2*u-1)**8+np.abs(2*v-1)**8 < 1.28)
        for which in (0,1):
            if which == 1 and sign < 0:
                continue
            def intake(u,v):
                z = (-.252+.105*v if which == 0 else -.087+.111*v)
                y = (2*u-1)*((.605+.032*v) if which == 0 else (.305+.09*v))
                return _face(y,z,sign,.003)
            rounded = lambda u,v,p: np.abs(2*u-1)**8+np.abs(2*v-1)**6 < 1.1
            s.patch(intake, 81, 14, (.041,.048,.058), 5, .74, (sign,0,0),rounded)
            for h in (.09,.27,.48,.68,.88):
                s.patch(lambda u,v: intake(.032+.936*u,h+.032*v)+np.array([sign*.005,0,0]),
                        64, 3, (.15,.17,.19) if which == 0 else (.26,.30,.33), 5, .39, (sign,0,0))
        s.patch(lambda u,v: _face(.227*(2*u-1),-.127+.062*v,sign,.008),
                25, 7, (.21,.24,.25), 5,.49,(sign,0,0))
    s.patch(lambda u,v: _face(.027*(2*u-1),.056+.018*v,1,.006),
            11, 5, CHROME, 5,.33,(1,0,0), lambda u,v,p: (2*u-1)**2+(2*v-1)**2 < 1.05)


def _wheel(s, axle, sign):
    def wheel_xyz(r, angle, y):
        return _xyz(axle+r*np.sin(angle),sign*y,HUB_Z+r*np.cos(angle))
    def radial(p):
        return _xyz(p[...,0]-axle,0,p[...,2]-HUB_Z)
    def tire(u,v):
        theta = -.5*np.pi+np.pi*v
        r = .271+.067*np.cos(theta)
        y = .787+.133*np.sin(theta)
        return wheel_xyz(r,TAU*u,y)
    def tread(u,v,p):
        z = .015*(np.cos(TAU*(96*u+1.6*np.abs(v-.5))) < -.35)
        z += .014*((np.abs(v-.42)<.015)|(np.abs(v-.58)<.015))
        return np.asarray(RUBBER)+(.018*np.sin(np.pi*v)**4-z)[...,None]
    s.patch(tire, 172, 31, tread, 2,.89, radial)
    for out in (-1,1):
        yy = .787+out*.124
        def wall(u,v):
            r = .225+.071*v
            return wheel_xyz(r,TAU*u,yy+out*.013*np.sin(np.pi*v))
        s.patch(wall, 143, 11, RUBBER,2,.79,(0,sign*out,0))
        s.patch(lambda u,v: wheel_xyz(.286+.004*v,TAU*u,yy+out*.007),
                125,4,(.093,.094,.10),2,.67,(0,sign*out,0))
    def rim(u,v):
        theta=TAU*v
        return wheel_xyz(.226+.010*np.cos(theta),TAU*u,.900+.012*np.sin(theta))
    s.patch(rim, 132, 13, CHROME,2,.28,lambda p: p - wheel_xyz(.226,
            np.arctan2(p[...,0]-axle,p[...,2]-HUB_Z),.90))
    s.patch(lambda u,v: wheel_xyz(.221+0*v,TAU*u,.676+.220*v),
            125,18,(.20,.215,.23),2,.65,lambda p:-radial(p))
    def brake(u,v):
        return wheel_xyz(.057+.115*v,TAU*u,.805+0*v)
    def disc(u,v,p):
        return np.asarray((.24,.25,.26)) + (.021*np.cos(90*v))[...,None]
    s.patch(brake,118,15,disc,2,.65,(0,sign,0))
    s.box((axle+.144,sign*.827,HUB_Z+.060),(.069,.039,.115),(.48,.24,.083),2,.55,.011)
    s.patch(lambda u,v: wheel_xyz(.003+.071*v,TAU*u,.923-.008*v**3),
            79,9,(.31,.35,.38),2,.29,(0,sign,0))
    s.patch(lambda u,v: wheel_xyz(.002+.027*v,TAU*u,.926+0*v),
            43,7,(.093,.115,.135),2,.32,(0,sign,0))
    for j in range(10):
        angle = TAU*j/10
        def spoke(u,v):
            r=.051+.17*u
            theta=angle+.19*u**.85+(.122-.061*u)*(2*v-1)
            y=.909-.029*np.sin(np.pi*u)+.006*np.sin(np.pi*v)
            return wheel_xyz(r,theta,y)
        s.patch(spoke, 23, 8, ALLOY,2,.32,(0,sign,0))
        for edge in (0,1):
            s.patch(lambda u,v: spoke(u,edge)+_xyz(0,-sign*.018*v,0),23,4,
                    (.20,.22,.24),2,.54,(np.cos(angle),0,-np.sin(angle)))
    for j in range(5):
        angle = TAU*j/5
        center = wheel_xyz(.048,angle,.921)
        s.patch(lambda u,v: center+_xyz(.007*v*np.cos(TAU*u),sign*.004,.007*v*np.sin(TAU*u)),
                13,4,(.66,.65,.62),2,.3,(0,sign,0))


def _chassis(s):
    def under(u,v):
        x=4.58*u-2.29
        y=(2*v-1)*_width(x)*.893
        z=_bottom(x)+.032*(1-(2*v-1)**4)
        return _xyz(x,y,z)
    def under_mask(u,v,p):
        x,y = p[...,0],np.abs(p[...,1])
        keep = np.ones(u.shape,dtype=bool)
        for a in AXLES:
            keep &= ((x-a)**2+(p[...,2]-HUB_Z)**2>WELL**2)|(y<.592)
        return keep
    def under_color(u,v,p):
        x,y=p[...,0],p[...,1]
        rib = .047*np.exp(-((y-.26*np.sin(1.4*x))/.048)**2)
        base = .021*(np.sin(56*x+4*y)*np.sin(73*y-2*x))
        return np.asarray(FLOOR)+(base+rib)[...,None]
    s.patch(under, 231, 84, under_color,1,.80,(0,0,-1),under_mask)
    for direction in (-1,1):
        def lower_valance(u,v):
            x = direction*(2.10+.19*u)
            y = (2*v-1)*_width(x)*.892
            z = _bottom(x)+.009*(1-u)*(1-(2*v-1)**4)
            beyond = _face(y,z,direction)[...,0]-direction*2.29
            return _xyz(x+beyond*u**4,y,z)
        s.patch(lower_valance, 19,72,(.08,.109,.14),1,.69,(0,0,-1))
        for y in np.linspace(-.39,.39,7):
            def valance_rib(u,v):
                x = direction*(1.90+.315*u)
                return _xyz(x,y+.023*(2*v-1),_bottom(x)-.007*np.sin(np.pi*u)*np.sin(np.pi*v))
            s.patch(valance_rib, 20,6,(.155,.175,.191),1,.71,(0,0,-1))
    for lateral in (-1,1):
        s.box((0,lateral*.722,-.488),(1.77,.078,.034),(.13,.15,.16),spacing=.032)
        for direction in (-1,1):
            def bumper_support(u,v):
                x=direction*(1.785+.315*u)
                y=lateral*(.812*_width(x)+.047*(v-.5))
                return _xyz(x,y,_bottom(x)-.025*np.sin(np.pi*v))
            s.patch(bumper_support,21,8,(.125,.143,.155),1,.73,(0,0,-1))
        s.box((-.46,lateral*.48,-.51),(1.08,.272,.045),(.29,.30,.30),spacing=.031)
        s.box((-.91,lateral*.39,-.534),(.51,.235,.051),(.17,.20,.21),spacing=.024)
        s.tube(lambda u: _xyz(-2.12+3.17*u,lateral*(.285-.138*np.sin(np.pi*u)**2),
                              -.455-.115*np.sin(np.pi*u)**2-.066*u),
               .027,124,14,(.43,.405,.347),1,.57)
        s.tube(lambda u: _xyz(-2.27+.205*u,lateral*(.47-.175*u),-.345-.117*u),
               .037,24,19,(.39,.40,.40),1,.43)
        s.tube(lambda u: _xyz(-1.947+.46*u,lateral*.28,-.490+0*u),
               .077,31,26,(.35,.34,.30),1,.58)
        for axle in AXLES:
            for direction in (-1,1):
                s.tube(lambda u: _xyz(axle+direction*.242*(1-u),lateral*(.37+.40*u),-.438-.002*u),
                       .032,21,15,(.18,.205,.22),1,.68)
            s.tube(lambda u: _xyz(axle+.043*u,lateral*(.63+.134*u),-.469+.386*u),
                   .043,27,16,(.19,.21,.23),1,.61,ring=(1,0,0))
            def spring(u):
                return _xyz(axle+.054*np.cos(6*TAU*u),lateral*(.662+.063*u+.054*np.sin(6*TAU*u)),.31*u-.46)
            s.tube(spring,.009,151,8,(.28,.30,.35),1,.55)
    for x in (-1.41,-1.05,-.68,.69,1.40):
        s.box((x,0,-.493),(.096,1.30,.071),(.115,.141,.16),spacing=.027)
    s.box((.93,0,-.508),(.67,.70,.125),(.19,.22,.235),spacing=.031)
    s.box((-.015,0,-.505),(.884,.368,.064),(.34,.36,.36),spacing=.031)
    for x in np.linspace(-.44,.42,23):
        s.box((x,0,-.546),(.015,.361,.017),(.39,.41,.41),spacing=.033)
    for x in np.linspace(.68,1.19,10):
        s.box((x,0,-.580),(.026,.56,.029),(.25,.27,.28),spacing=.033)
    s.tube(lambda u: _xyz(-1.45+2.88*u,0,-.526+.047*np.sin(np.pi*u)),
           .041,91,18,(.29,.31,.33),1,.59)


def build():
    """Return geometry, Gaussians and surface materials for the full sedan."""
    s = _Sampler()
    _body(s)
    _cabin(s)
    _exterior_details(s)
    for axle in AXLES:
        for side in (-1,1):
            _wheel(s,axle,side)
    _chassis(s)
    return s.result()
