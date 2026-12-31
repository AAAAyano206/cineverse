"""Procedurally sample a transverse-engine sedan underbody in body space.

X points forward, Y left and Z up, in metres. Part 1 is body-fixed and
part 2 is the inner, rotating wheel geometry. The outer wheel faces are
supplied by the captured shell.
"""

import numpy as np

from asset011 import TAU, _curve, _Sampler, _unit, _xyz
from cloud011 import pack


UNDERCOAT = (.248, .235, .209)
COATED_STEEL = (.197, .186, .169)
DARK_PLASTIC = (.147, .143, .135)
CAST_ALLOY = (.373, .364, .332)
GALVANIZED = (.470, .457, .419)
PIPING = (.391, .352, .300)
FASTENER = (.373, .358, .318)
RUBBER = (.086, .085, .081)


def _ridge(x, center, width):
    return np.exp(-((x - center) / width) ** 2)


def _ends(x, lo, hi, fade=.055):
    return np.clip((x - lo) / fade, 0, 1) * np.clip((hi - x) / fade, 0, 1)


def _texture(base, *, weather=.52, brushed=0., recess=None, oxide=.0):
    """Road film, aggregate and oxidation, anchored in vehicle coordinates."""
    base = np.asarray(base)

    def color(u, v, p):
        x, y, z = np.moveaxis(p, -1, 0)
        grime = (
            .51 + .15 * np.sin(7.4*x + 11*y + 8*z + .8*np.sin(14.3*y-18*z))
            * np.sin(15*x - 8.7*y + np.cos(9.8*x+22*y))
            + .053 * np.sin(35*x + 19*y - 30*z) * np.cos(21*x - 26*y)
            + .036 * np.sin(91*x - 23*y + 31*z)
        )
        grit = np.sin(365*x + 230*y + 161*z) * np.cos(245*x - 368*y + 122*z)
        scratch = brushed * (
            .65 * np.sin(183*y + 39*z + 12*x) + .35 * np.cos(435*y + 202*z)
        )
        scuff = .016 * np.maximum(0, np.sin(58*x + 7*y) * np.sin(112*y + 23*z)) ** 9
        attenuation = 1 - weather * grime + .085 * grit
        if recess is not None:
            attenuation *= np.clip(recess(u, v, p), .18, 1.20)
        brown = oxide * np.clip((grime - .34) * 1.7, 0, 1)
        return np.clip(base * attenuation[..., None]
                       + (scratch + scuff)[..., None]
                       + brown[..., None] * np.array([.12, .044, -.024]), .021, .86)

    return color


def _profile_path(nodes):
    nodes = np.asarray(nodes, dtype=float)
    arc = np.r_[0, np.cumsum(np.linalg.norm(np.diff(nodes, axis=0), axis=1))]
    t = arc / arc[-1]

    def path(u):
        return _xyz(*(_curve(u, t, nodes[:, j]) for j in range(3)))

    return path, arc[-1]


def _hose(s, nodes, rad, material, *, rough=.70, pitch=.012, sides=12, ring=(0, 0, 1), part=1):
    path, length = _profile_path(nodes)
    # The 011 sampler differentiates at both ends, so give the endpoints
    # enough support even for short clips and fittings.
    s.tube(path, rad, max(4, int(length / pitch) + 2), sides, material, part, rough, ring)


def _plate(s, center, size, base, *, corner=.05, stamp=None, rough=.76, pitch=.014, part=1):
    """Closed pressed or cast slab with optional displacement of both skins."""
    cx, cy, cz = center
    sx, sy, sz = size
    corner = min(corner, .49*sx, .49*sy)
    nu, nv = max(4, int(sx/pitch) + 1), max(4, int(sy/pitch) + 1)

    def coords(u, v, w):
        x = sx*(u-.5)
        trim = np.maximum(0, np.abs(x) - sx/2 + corner)
        half = sy/2-corner + np.sqrt(np.maximum(0, corner**2-trim**2))
        y = (2*v-1)*half
        shape = 0 if stamp is None else stamp(x, y)
        return _xyz(cx+x, cy+y, cz+sz*(w-.5)+shape)

    s.patch(lambda u,v: coords(u,v,0), nu, nv, base, part, rough, (0,0,-1))
    s.patch(lambda u,v: coords(u,v,1), max(4,(nu+1)//2), max(4,(nv+1)//2),
            base, part, rough, (0,0,1))
    for edge in (0, 1):
        s.patch(lambda u,v: coords(u, edge, v), nu, 4, base, part, rough, (0, 2*edge-1, 0))
        s.patch(lambda u,v: coords(edge, u, v), nv, 4, base, part, rough, (2*edge-1, 0, 0))


def _bolt(s, x, y, z, radius=.011, levels=.007):
    """Stamped washer and hex head protruding below its mounting surface."""
    metal = _texture(FASTENER, weather=.43, oxide=.24)

    def face(u, v):
        theta = TAU*u
        hexagon = np.cos(np.pi/6) / np.cos(np.mod(theta, np.pi/3)-np.pi/6)
        r = radius * (v*hexagon + .042*(1-v))
        return _xyz(x+r*np.cos(theta), y+r*np.sin(theta), z-levels + 0*u)

    def hexwall(u, v):
        return face(u, 1) + _xyz(0, 0, levels*v)

    s.patch(hexwall, 16, 3, metal, 1, .51, lambda p: _xyz(p[...,0]-x, p[...,1]-y, 0))
    s.patch(face, 16, 4, metal, 1, .51, (0, 0, -1))
    s.patch(lambda u,v: _xyz(x+radius*(.89+.43*v)*np.cos(TAU*u),
                            y+radius*(.89+.43*v)*np.sin(TAU*u), z+.0015+0*u),
            18, 3, metal, 1, .70, (0, 0, -1))


def _floor(s, rear, front, track):
    xk = [-2.37, -2.21, rear, -.83, 0, .83, front, 2.19, 2.37]
    zk = [-.372, -.411, -.449, -.481, -.488, -.479, -.439, -.390, -.358]
    yk = [.604, .706, .821, .817, .793, .813, .816, .701, .608]

    def contours(x):
        opening = np.maximum(_ridge(x, rear, .29), _ridge(x, front, .285))
        width = _curve(x, xk, yk) - (.83 - (track-.191)) * opening
        return width, _curve(x, xk, zk)

    def floor(u, v):
        x = -2.37+4.74*u
        width, nominal = contours(x)
        y = (2*v-1)*width
        lobe = np.abs(y)
        tunnel = .155 * _ridge(y, -.065, .194) * _ends(x, -1.53, 1.11, .31)
        outer_lower = -.022 * (lobe/width)**4
        pan = _ends(x, -.98, .63)
        shoulder = .012 * np.sin(21*x + 8*lobe) * _ridge(lobe, .43, .22) * pan
        ripples = sum(-.012*_ridge(lobe, b, .029) * pan for b in (.31, .46, .59, .67))
        transverse = sum(-.007*_ridge(x, c, .026) for c in (-2.10, -1.96, -.92, -.55, .57, 1.95, 2.07))
        return _xyz(x, y, nominal + tunnel + outer_lower + shoulder + ripples + transverse)

    def shadows(u, v, p):
        x, y = p[..., 0], p[..., 1]
        return (.92 - .38*_ridge(y, -.065, .19)*_ends(x, -1.45, 1.28, .23)
                - .18 * _ridge(np.abs(y), .24, .055)
                - .29 * _ridge(x, rear, .18) - .22 * _ridge(x, front, .15)
                + .12 * _ridge(np.abs(y), .58, .19))

    s.patch(floor, 327, 118, _texture(UNDERCOAT, weather=.52, recess=shadows), 1, .91, (0, 0, -1))
    edge_material = _texture((.196,.190,.175), weather=.52)
    for side in (-1, 1):
        def hem(u, v):
            p = floor(u, 0 if side < 0 else 1)
            return p + _xyz(0, side*.007*np.sin(np.pi*v), .059*v+.009*v**2)

        s.patch(hem, 315, 6, edge_material, 1, .83, (0, side, 0))
        _plate(s, (0, side*.725, -.484), (1.91, .109, .046), edge_material, corner=.047,
               stamp=lambda x,y: -.010*(1-(y/.055)**2), pitch=.017)
        for x in np.linspace(-.82, .82, 16):
            _bolt(s, x, side*.763, -.501, .0072, .0038)
        for ax, end in ((rear, -1), (front, 1)):
            _plate(s, (ax+end*.55, side*.565, -.446), (.53,.15,.037),
                   edge_material, corner=.06, pitch=.017)

    for side in (-1, 1):
        def end_edge(u, v):
            p = floor(0 if side < 0 else 1, u)
            return p + _xyz(-side*.037*v**2, 0, .058*v)
        s.patch(end_edge, 105, 8, edge_material, 1, .79, (side, 0, 0))


def _shields(s):
    def emboss(x, y):
        spaced_dimples = np.sin(TAU*x/.052) * np.sin(TAU*y/.045)
        return .010*(2*y/.40)**4 - .004*np.maximum(0, spaced_dimples)**3 + .004*np.cos(47*x)
    shield = _texture(GALVANIZED, weather=.43, brushed=.021, oxide=.13,
                       recess=lambda u,v,p: .88 - .37*_ridge(p[...,1], -.07, .091))
    _plate(s, (.055, -.085, -.404), (1.78, .353, .014), shield, corner=.12,
           stamp=emboss, rough=.57, pitch=.010)
    _plate(s, (-1.84, -.299, -.391), (.61, .423, .018), shield, corner=.095,
           stamp=emboss, rough=.62, pitch=.013)
    for x, y, z in ((x,y,-.405) for x in (-.75,-.36,.18,.82) for y in (-.237,.071)):
        _bolt(s, x, y, z, .010, .006)
    for x in (-2.04, -1.67):
        for y in (-.47, -.138):
            _bolt(s, x, y, -.395, .009, .005)


def _tank_and_pans(s, rear, front):
    def tank_stamp(x, y):
        channels = _ridge(y, -.205, .028) + _ridge(y, .136, .032)
        bottom = .016*(2*x/.68)**4 + .011*(y/.48)**4
        return bottom + .013*channels + .024*_ridge(y, -.41, .12)
    tank = _texture((.188,.176,.152), weather=.48, recess=lambda u,v,p: .86 + .10*np.sin(7*p[...,0]+6*p[...,1]))
    _plate(s, (rear+.43, .274, -.443), (.68, .70, .124), tank,
           stamp=tank_stamp, corner=.111, rough=.90, pitch=.014)
    strap = _texture((.272,.243,.205), weather=.48, oxide=.28)
    for y in (.069,.410):
        _plate(s, (rear+.43, y, -.510), (.63,.035,.015), strap,
               corner=.015, stamp=lambda x, yy: .019*(x/.315)**6, pitch=.013)
        for x in (rear+.142, rear+.714):
            _bolt(s, x, y, -.504, .013, .012)
    _hose(s, [(rear+.22,.59,-.40), (rear+.14,.64,-.37), (rear+.02,.65,-.29),
              (rear-.20,.60,-.25)], .027, _texture(RUBBER, weather=.43), pitch=.012)

    cover = _texture(DARK_PLASTIC, weather=.60)
    def fin(x, y):
        ribs = _ridge(y, .19, .027) + _ridge(y, -.18, .025)
        return -.013*ribs*_ends(x, -.23, .235) - .009*np.cos(43*x)*_ridge(y, .0, .11)

    _plate(s, (2.043,-.002,-.405), (.588,1.22,.034), cover, stamp=fin, corner=.117, pitch=.019)
    for side in (-1, 1):
        _plate(s, (.325, side*.499, -.465), (1.07,.328,.033), cover, corner=.061,
               stamp=lambda x,y: -.013*_ridge(y, 0, .046)*_ends(x,-.48,.49) + .008*_ridge(x,-.32,.024),
               pitch=.018)
        for x in (-.147,.283,.759):
            _bolt(s, x, side*.623, -.485, .009, .005)
        for y in (.117,.328,.524):
            _bolt(s, 2.239, side*y, -.420, .009, .004)

    def fins(x, y):
        return -.010 * np.maximum(0, np.cos(TAU*y/.038))**3 * _ends(x, -.232, .196, .038)                + .010*(np.abs(y)/.26)**5 + .011*_ridge(x,-.219,.033)
    casing = _texture(CAST_ALLOY, weather=.51, brushed=.010, oxide=.09)
    _plate(s, (front+.045,.282,-.454), (.63,.531,.112), casing,
           corner=.084, stamp=fins, pitch=.012, rough=.68)
    _plate(s, (front-.023,-.292,-.422), (.506,.414,.112), casing,
           corner=.111, stamp=lambda x,y: -.018*np.cos(np.pi*x/.275)**2
                    * np.maximum(0, np.sin(91*y))**3, pitch=.013, rough=.66)
    _plate(s, (front-.122,.331,-.515), (.185,.219,.018), _texture(COATED_STEEL, weather=.57),
           corner=.028, pitch=.012)
    for x in np.linspace(front-.22, front+.29, 6):
        _bolt(s, x, .058, -.510, .011, .008)
        _bolt(s, x, .507, -.510, .011, .008)
    _bolt(s, front+.09, .232, -.518, .017, .011)
    for x in (front-.22, front+.045, front+.174):
        _bolt(s, x, -.438, -.481, .012, .009)


def _can(s, center, length, width, height, base, *, rough=.57):
    """Oval exhaust chamber, drawn ends and rolled longitudinal welds."""
    cx, cy, cz = center

    def body(u, v):
        x = cx+length*(u-.5)
        shoulder = .78+.22*np.clip(np.minimum(u, 1-u)/.09, 0, 1)**.55
        theta = TAU*v
        y = shoulder*width/2*np.sign(np.cos(theta))*np.abs(np.cos(theta))**.78
        z = shoulder*height/2*np.sign(np.sin(theta))*np.abs(np.sin(theta))**.84
        return _xyz(x, cy+y, cz+z)

    def outward(p):
        return _xyz(0, p[...,1]-cy, p[...,2]-cz)

    s.patch(body, max(24,int(length/.009)), 33, base, 1, rough, outward)
    lip = _texture((.417,.376,.315), weather=.55, oxide=.48)
    for at in (0, 1):
        def end_cap(u, v):
            edge = body(at, u)
            return _xyz(edge[...,0]+(2*at-1)*.007*(1-v*v),
                        cy+(edge[...,1]-cy)*(.021+.979*v),
                        cz+(edge[...,2]-cz)*(.021+.979*v))
        s.patch(end_cap, 40, 11, base, 1, rough, (2*at-1, 0, 0))
        s.patch(lambda u,v: body(at, u) + _xyz((1-2*at)*.009*v,
                    .003*np.cos(TAU*u)*np.sin(np.pi*v), .003*np.sin(TAU*u)*np.sin(np.pi*v)),
                45, 5, lip, 1, .63, outward)
    for v0 in (.054, .446):
        s.patch(lambda u,v: body(.022+.956*u, v0+.019*(v-.5)) + _xyz(0,0,-.003*np.sin(np.pi*v)),
                35, 4, lip, 1, .66, outward)


def _exhaust(s, rear, front):
    pipe = _texture(PIPING, weather=.44, brushed=.013, oxide=.36)
    cans = _texture((.470,.418,.340), weather=.51, brushed=.016, oxide=.25)
    cool_can = _texture((.472,.455,.408), weather=.43, brushed=.015, oxide=.28)
    _hose(s, [(front+.37,-.151,-.337),(front+.15,-.133,-.412), (front-.12,-.091,-.476),
              (front-.33,-.104,-.485),(.609,-.089,-.483),(.22,-.075,-.476),
              (-.16,-.090,-.478),(-.66,-.092,-.475),(-1.003,-.147,-.481),
              (rear+.05,-.343,-.487),(rear-.188,-.389,-.456),
              (-1.926,-.393,-.444),(-2.105,-.406,-.433),(-2.211,-.449,-.411)],
          .028, pipe, pitch=.009, sides=20)
    _can(s, (front-.448,-.094,-.483), .275,.165,.114, cans, rough=.60)
    _can(s, (-.229,-.092,-.482), .429,.177,.104, cool_can)
    _can(s, (-1.861,-.395,-.444), .497,.316,.129, cool_can)
    for x,y,z,rad in ((front-.26,-.10,-.486,.042), (.67,-.092,-.482,.035),
                      (-.457,-.091,-.474,.037),(-1.097,-.205,-.482,.034),
                      (-1.54,-.381,-.461,.038)):
        _hose(s, [(x-.010,y,z),(x+.010,y,z)], rad, cans, pitch=.005, sides=21)
    for x, y, z in ((.302,-.079,-.476),(-.65,-.091,-.474),(-1.64,-.41,-.441),(-2.086,-.406,-.434)):
        _hose(s, [(x,y-.026,z), (x-.021,y-.073,z+.018), (x+.003,y-.098,z+.070)], .009, pipe)
        _plate(s, (x,y-.100,z+.063), (.072,.049,.030), _texture(RUBBER, weather=.44),
               corner=.022, rough=.88, pitch=.012)
    dark = _texture((.107,.102,.088), weather=.45)
    for rad, material, length in ((.038, pipe, .147), (.031, dark, .068)):
        s.patch(lambda u,v: _xyz(-2.265+length*u, -.455+.079*u+rad*np.cos(TAU*v),
                                -.400-.023*u+rad*np.sin(TAU*v)),
                21, 26, material, 1, .68,
                lambda p: _xyz(0,p[...,1]+.455-.079*(p[...,0]+2.265)/length,
                               p[...,2]+.400+.023*(p[...,0]+2.265)/length))
    s.patch(lambda u,v: _xyz(-2.265+0*u, -.455+(.031+.007*v)*np.cos(TAU*u),
                            -.400+(.031+.007*v)*np.sin(TAU*u)),
            36, 5, pipe, 1, .63, (-1,0,0))
    s.patch(lambda u,v: _xyz(-2.206+0*u, -.389+.031*v*np.cos(TAU*u),
                            -.420+.031*v*np.sin(TAU*u)),
            30, 6, dark, 1, .95, (-1,0,0))


def _subframes(s, rear, front, hub, track):
    painted = _texture(COATED_STEEL, weather=.53, oxide=.22)
    bar = _texture((.214,.196,.167), weather=.54, oxide=.17)
    metal = _texture(CAST_ALLOY, weather=.52, oxide=.19)
    boot = _texture((.104,.101,.092), weather=.41)
    for ax, forward in ((rear, False), (front, True)):
        z = -.481 if forward else -.486
        leading_clearance = -.13 if forward else -.24
        trailing_clearance = -.10 if forward else -.39
        _plate(s, (ax+.206,0,z), (.15,1.15,.071), painted, corner=.071,
               stamp=lambda x,y: .025*(y/.57)**4-.009*_ridge(y,.39,.047)
                        +.052*_ridge(y,leading_clearance,.074), pitch=.015)
        _plate(s, (ax-.242,0,z+.016), (.125,1.12,.065), painted, corner=.050,
               stamp=lambda x,y: .018*(y/.56)**4+.041*_ridge(y,trailing_clearance,.065), pitch=.015)
        for side in (-1, 1):
            _plate(s, (ax-.007, side*.483, z-.004), (.626,.119,.070), painted,
                   corner=.045, stamp=lambda x,y: .013*(2*x/.626)**4, pitch=.012)
            for x in (ax-.256,ax+.221):
                _bolt(s, x, side*.474, z-.042, .019, .011)
            _hose(s, [(ax+.22, side*.432, z), (ax+.159, side*.573,z+.007),
                      (ax+.057, side*(track-.066),hub-.041)], .027 if forward else .024,
                  metal, pitch=.010, sides=14)
            _hose(s, [(ax-.20, side*.483, z+.011), (ax-.132, side*.597,z+.009),
                      (ax+.067, side*(track-.070),hub-.053)], .027 if forward else .020,
                  painted, pitch=.010, sides=13)
            _hose(s, [(ax-.171, side*.519, z+.049), (ax-.231, side*.624,z+.060),
                      (ax-.048, side*(track-.100),hub+.034)], .013, bar, pitch=.011)
            _hose(s, [(ax+.068,side*(track-.174),hub-.074),
                      (ax+.062,side*(track-.075),hub-.029),
                      (ax+.012,side*(track-.077),hub+.065)], .041, metal, pitch=.012, sides=16)
            _hose(s, [(ax-.063, side*(track-.17),hub-.067),
                      (ax-.050, side*(track-.16),hub+.037),
                      (ax+.013,side*(track-.205),hub+.276)], .027, bar, ring=(1,0,0))
            _hose(s, [(ax-.071, side*(track-.178),hub+.024),
                      (ax-.034, side*(track-.181),hub+.150)], .041, boot, ring=(1,0,0))
            def spring(u):
                t = 5.85*TAU*u
                return _xyz(ax-.049+.052*np.cos(t)+.063*u,
                            side*(track-.187+.052*np.sin(t)-.071*u),
                            hub+.012+.247*u)
            s.tube(spring, .0087, 190, 10, painted, 1, .65, (0,0,1))
            bx = ax + (-.123 if forward else .155)
            _hose(s, [(bx,side*.39,z+.029),(bx,side*.49,z+.034),
                      (bx+.062,side*.563,z+.035),(bx+.127,side*(track-.102),hub+.015)],
                  .013, bar)
            _hose(s, [(ax+.091,side*.50,hub+.147),(ax+.140,side*.59,hub+.099),
                      (ax+.153,side*(track-.109),hub+.075)], .0052, boot, pitch=.009)
        if forward:
            for side in (-1,1):
                _hose(s, [(ax,side*.14,hub+.011),(ax+.002,side*.424,hub+.019),
                          (ax+.006,side*(track-.066),hub+.002)], .018, metal, pitch=.011, sides=15)
                for j in range(7):
                    a = track-.177 + j*.014
                    radius = .031+.004*np.sin(np.pi*j/6)
                    _hose(s, [(ax+.004,side*a,hub+.007),(ax+.005,side*(a+.010),hub+.007)],
                          radius, boot, pitch=.004, sides=17)
    for j in range(4):
        y = .527 + j*.018
        material = _texture((.302-.054*j,.279-.049*j,.219-.035*j), weather=.45)
        _hose(s, [(rear-.10,y-.102,-.436),(rear+.39,y-.038,-.478),
                  (-.62,y,-.511),(.47,y,-.512),(front-.31,y+.033,-.477),
                  (front+.04,y-.047,-.427),(front+.36,y-.093,-.406)],
              .0046 if j < 3 else .0075, material, pitch=.009, sides=8)
    for x in np.linspace(-.78,.86,9):
        _plate(s, (x,.552,-.493), (.028,.091,.017), painted, corner=.009, pitch=.013)
        _bolt(s, x, .591, -.502, .0065, .004)


def _wheel(s, ax, side, hub, radius, track, front):
    def wheel(r, theta, y):
        return _xyz(ax+r*np.cos(theta), side*y, hub+r*np.sin(theta))

    def radial(p):
        return _xyz(p[...,0]-ax, 0, p[...,2]-hub)

    liner_y = track-.192
    fade = lambda u,v,p: .62 + .28*_ridge(p[...,2], hub+.18, .15)
    lining = _texture((.115,.111,.103), weather=.49, recess=fade)

    def liner(u, v):
        theta = np.pi*(-.09+1.18*u)
        r = .151 + (radius+.055-.151)*v
        y = liner_y-.009*(1-v)**2+.010*np.sin(13*theta)*v**6
        return wheel(r, theta, y)

    s.patch(liner, 91, 20, lining, 1, .96, (0,side,0))
    def crown(u, v):
        theta = np.pi*(-.09+1.18*u)
        r = radius+.052-.012*v**4+.004*np.cos(13*theta)*v
        return wheel(r, theta, liner_y+(.254 if front else .248)*v)
    s.patch(crown, 99, 14, lining, 1, .93, lambda p: -radial(p))

    rim = radius*.624
    tire_color = _texture(RUBBER, weather=.34)
    def tread(u, v):
        theta = TAU*u
        centre = track-.008
        y = track-.111+.186*v
        shoulder = .037*np.clip((centre-y)/.103, 0, 1)**3
        lateral_groove = np.maximum(0,np.cos(TAU*(57*u + 1.64*np.abs(v-.57)))-.63)*.0046
        belt_groove = sum(.0038*_ridge(v,b,.020) for b in (.25,.459,.675,.905))
        return wheel(radius-shoulder-lateral_groove-belt_groove, theta, y)
    def tread_tone(u, v, p):
        texture = tire_color(u,v,p) + .019*(.52+.48*np.cos(TAU*(57*u+1.64*np.abs(v-.57))))[...,None]
        grooves = sum(_ridge(v,b,.018) for b in (.25,.459,.675,.905))
        return np.clip(texture-.016*grooves[...,None], .02, .2)
    s.patch(tread, 169, 25, tread_tone, 2, .89, radial)

    def sidewall(u, v):
        radial_distance = rim + (radius-.038-rim)*v
        return wheel(radial_distance, TAU*u, track-.109-.019*np.sin(np.pi*v)**.8)
    s.patch(sidewall, 127, 16, tire_color, 2, .86, (0,-side,0))
    for ring in (.19,.56,.78):
        s.patch(lambda u,v: sidewall(u,ring+.017*(v-.5))+_xyz(0,-side*.002*np.sin(np.pi*v),0),
                122, 4, _texture((.102,.098,.089),weather=.44), 2, .86, (0,-side,0))

    rim_material = _texture((.28,.268,.237), weather=.55, brushed=.013, oxide=.15)
    lip_material = _texture((.380,.363,.320), weather=.46, brushed=.016, oxide=.12)
    def barrel(u, v):
        profile = rim*(.980+.029*v+.060*_ridge(v,.054,.069))
        return wheel(profile, TAU*u, track-.111+.176*v)
    s.patch(barrel, 130, 16, rim_material, 2, .61, lambda p: -radial(p))
    s.patch(lambda u,v: wheel(rim*(.922+.119*v),TAU*u,track-.114+.004*(2*v-1)**2),
            121, 7, lip_material, 2, .58, (0,-side,0))

    disc_radius = radius*(.475 if front else .416)
    disc = _texture((.464,.430,.376), weather=.49, oxide=.18)
    def rotor_color(u, v, p):
        streaks = .043*np.sin(109*v)+.022*np.sin(271*v)
        return np.clip(disc(u,v,p)+streaks[...,None], .06, .73)
    for position in (.013,.034):
        s.patch(lambda u,v: wheel(disc_radius*(.357+.643*v),TAU*u,track-position),
                105, 17, rotor_color, 2, .61, (0,side if position < .020 else -side,0))
    edge = _texture((.207,.166,.116), weather=.41, oxide=.25,
                    recess=lambda u,v,p: .56+.37*(np.cos(TAU*28*u) > -.15))
    s.patch(lambda u,v: wheel(disc_radius,TAU*u,track-.034+.021*v),
            106, 4, edge, 2, .79, radial)
    hub_material = _texture((.281,.245,.197), weather=.55, oxide=.23)
    s.patch(lambda u,v: wheel(.002+.066*v,TAU*u,track-.043+.008*v*v),
            74, 10, hub_material, 2, .70, (0,-side,0))
    s.patch(lambda u,v: wheel(.033,TAU*u,track-.075+.035*v),
            56, 6, hub_material, 2, .75, radial)
    s.patch(lambda u,v: wheel(.001+.033*v,TAU*u,track-.076+0*v),
            56, 6, hub_material, 2, .72, (0,-side,0))

    caliper = _texture((.221,.196,.161), weather=.47, oxide=.31)
    _plate(s, (ax+disc_radius*.777,side*(track-.018),hub+.055), (.084,.078,.107),
           caliper, corner=.029, rough=.69, pitch=.009,
           stamp=lambda x,y: -.007*np.cos(x*85)*np.cos(y*93))
    _hose(s, [(ax+.144,side*(track-.066),hub+.078),(ax+.139,side*(track-.052),hub+.104),
              (ax+.098,side*(track-.052),hub+.112)], .0058, lip_material, pitch=.006)


def build(layout):
    """Return contiguous float64 XYZ, covariance, normal, RGB, roughness, part."""
    rear, front = map(float, layout['axles'])
    hub, radius, track = (float(layout[k]) for k in ('hub_z', 'radius', 'half_track'))
    s = _Sampler()
    _floor(s, rear, front, track)
    _shields(s)
    _tank_and_pans(s, rear, front)
    _exhaust(s, rear, front)
    _subframes(s, rear, front, hub, track)
    for ax in (rear, front):
        for side in (-1, 1):
            _wheel(s, ax, side, hub, radius, track, ax == front)
    return pack(s.result())
