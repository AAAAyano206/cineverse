"""Body-fixed material finish for the existing generic front-drive underbody."""

import numpy as np

import chassis014 as chassis
from asset011 import _Sampler


def _source_groups(layout):
    """Recover material families from the original emitters and their order."""
    rear, front = layout['axles']
    hub, radius, track = (layout[k] for k in ('hub_z', 'radius', 'half_track'))
    sampler = _Sampler()
    groups = {}

    def collect(name, emit, *args):
        first = len(sampler.chunks)
        emit(sampler, *args)
        groups.setdefault(name, []).extend(sampler.chunks[first:])

    collect('floor', chassis._floor, rear, front, track)
    collect('shield', chassis._shields)
    collect('pans', chassis._tank_and_pans, rear, front)
    collect('exhaust', chassis._exhaust, rear, front)
    collect('frame', chassis._subframes, rear, front, hub, track)
    for ax in (rear, front):
        for side in (-1, 1):
            collect('arches', chassis._wheel, ax, side, hub, radius, track, ax == front)

    for name, chunks in groups.items():
        # Discard the rotating pieces from the arch emitter, as well as all covariance.
        fixed = [np.column_stack((xyz, normal, rgb, roughness))[part == 1]
                 for xyz, _, rgb, normal, part, roughness in chunks if len(part) and part[0] == 1]
        yield name, np.concatenate(fixed).astype(np.float32).astype(float)


def _ridge(v, width):
    return np.exp(-(v / width)**2)


def _mix(a, b, weight):
    return a + weight[:, None] * (b - a)


def _finish(name, samples, layout):
    x, y, z = samples[:, :3].T
    nx, ny, nz = samples[:, 3:6].T
    rgb, rough = samples[:, 6:9].copy(), samples[:, 9].copy()
    rear, front = layout['axles']
    abs_y = abs(y)

    # The wider marks follow spray from each wheel toward the rear. The high
    # frequencies have low contrast at the existing splat spacing (~1 cm).
    spray = np.zeros_like(x)
    for ax, side, strength in ((front, -1, .91), (front, 1, .76),
                               (rear, -1, .67), (rear, 1, .80)):
        travel = ax - x
        spread = .687 - .18*np.clip(travel, 0, 1)
        weight = _ridge(travel - .33, .53) * _ridge(y - side*spread, .112 + .14*np.clip(travel, 0, 1))
        spray = np.maximum(spray, strength*weight)
    patch = .5 + .27*np.sin(8.7*x + 21*y + 10*z)*np.cos(18*x - 11*y + np.sin(16*y + 6*z))
    patch += .17*np.sin(4.2*x - 9*y + 17*z + np.cos(11*x + 6*y))
    grain = np.sin(61*x - 169*y + 37*z) * np.cos(109*x + 54*y - 145*z)
    brush = .67*np.sin(11*x + 213*y + 148*z + .7*np.sin(31*y)) + .33*np.sin(349*y - 271*z + 7*x)
    dust = np.array((.252, .227, .189))
    oxide = np.array((.305, .190, .112))
    fastener = np.isclose(rough, .51)

    if name == 'floor':
        pan = np.isclose(rough, .91)
        middle = _ridge(x + .09, 1.05)
        recess = .45*_ridge(abs_y - .244, .035)*middle + .35*_ridge(abs_y - .698, .046)
        for seam in (-2.10, -1.96, -.92, -.55, .57, 1.95, 2.07):
            recess += .13*_ridge(x - seam, .019)*(1 - .7*_ridge(y, .19))
        recess += .24*_ridge(y + .065, .117)*middle
        rgb = _mix(rgb, dust, np.clip(.05 + .26*spray + .19*patch, 0, .58))
        rgb *= (1 - np.clip(recess, 0, 1) * np.where(pan, .39, .22))[:, None]
        rub = _ridge(abs_y - .46, .022) + .55*_ridge(abs_y - .59, .016)
        rgb += (.024*pan*middle*rub*(.33 + .67*patch) + .008*grain)[:, None]
        rough += .027*spray - .049*pan*rub*middle

    elif name == 'shield':
        rear_shield = x < -1.4
        local_x = x - np.where(rear_shield, -1.84, .055)
        local_y = y - np.where(rear_shield, -.299, -.085)
        x_edge = abs(local_x) / np.where(rear_shield, .305, .890)
        y_edge = abs(local_y) / np.where(rear_shield, .212, .177)
        flange = np.clip((np.maximum(x_edge, y_edge) - .70) / .3, 0, 1)
        lee = _ridge(local_y + np.where(rear_shield, .083, -.010), .057)
        emboss = np.clip((1 - abs(nz))*2.2, 0, 1)
        metal = np.array((.444, .453, .448)) + (.109*(patch - .5) + .013*brush + .006*grain)[:, None]
        grime = .10 + .43*flange*(.39 + .61*patch) + .25*lee*(.58 + .42*patch) + .09*emboss
        face = ~fastener & ~np.isclose(rough, .70)
        rgb[face] = _mix(metal, dust*.83, grime)[face]
        rough[face] = (.42 + .32*grime + .044*emboss)[face]

    elif name == 'pans':
        alloy = np.isclose(rough, .66) | np.isclose(rough, .68)
        tank = np.isclose(rough, .90)
        tank_bands = _ridge(y - .069, .036) + _ridge(y - .410, .038)
        flange = _ridge(abs_y - .625, .038) + _ridge(abs(x - .325) - .51, .042)
        rgb = _mix(rgb, dust, .12 + .27*spray + .17*patch)
        rgb *= (1 - .20*(tank*tank_bands + .42*flange))[:, None]
        alloy_color = np.array((.391, .390, .366)) + (.08*(patch - .5) + .009*grain)[:, None]
        recess = np.clip((.85 - abs(nz))*.91, 0, 1)
        pool = .21 + .22*patch + .21*recess
        rgb[alloy] = _mix(alloy_color, dust*.75, pool)[alloy]
        rough[alloy] = (.60 + .19*pool)[alloy]

    elif name == 'exhaust':
        # Heat tint and rust gather at the hot front chamber and at welded lips.
        front_heat = _ridge(x - (front - .28), .62)
        joints = np.zeros_like(x)
        for junction in (front - .26, front - .448 - .138, .67, -.443, -.014,
                         -1.097, -1.54, -1.61, -2.107, -2.24):
            joints = np.maximum(joints, _ridge(x - junction, .025 + .018*front_heat))
        seam = np.isclose(rough, .63) | np.isclose(rough, .66)
        chamber = np.isclose(rough, .57) | np.isclose(rough, .60)
        metal = (rough < .80) & (rgb.max(axis=1) > .118)
        streak = np.sin(51*y + 67*z + 4*x + np.sin(27*x + 6*z))*np.cos(13*x - 32*y + 18*z)
        cold = np.array((.395, .398, .383)) + (.116*(patch - .5) + .024*streak + .010*brush + .004*grain)[:, None]
        cold -= (.033*~chamber + .047*np.clip(nz, 0, 1))[:, None]
        heat = np.array((.013, -.034, -.074))
        heat_tint = .79*front_heat*(.62 + .38*patch) + .18*joints
        cold += heat_tint[:, None] * heat
        corrosion = np.clip((.065 + .38*joints + .30*seam)*(.40 + .60*patch), 0, .53)
        film = .17*patch + .22*_ridge(x + 1.90, .31)*(.42 + .58*streak**2)
        rgb[metal] = _mix(_mix(cold, dust*.84, film), oxide*.87, corrosion)[metal]
        rough[metal] = (.39 + .34*corrosion + .13*film + .11*front_heat + .059*~chamber)[metal]
        rubber = np.isclose(rough, .88)
        rgb[rubber] = _mix(rgb, dust*.74, (.10 + .16*patch))[rubber]

    elif name == 'frame':
        # Painted pressings retain a darker finish. Road film collects at the
        # pressed edges and hardware while raised casting faces stay distinct.
        edge = np.sqrt(np.maximum(0, 1 - nz*nz))
        around_axle = np.minimum(abs(x - rear), abs(x - front))
        mount = _ridge(around_axle - .21, .047)*_ridge(abs_y - .475, .052)
        stain = np.clip(.12 + .26*spray + .19*patch + .18*edge, 0, .65)
        rgb = _mix(rgb, dust*.90, stain)
        rgb = _mix(rgb, oxide, (.26*mount + .092*edge)*patch)
        rgb *= (1 - .19*mount)[:, None]
        rgb += (.008*grain + .037*_ridge(z + .512, .019)*(1 - edge)*patch)[:, None]
        rough += .049*patch - .069*_ridge(z + .509, .022)*(1 - edge)

    else:  # Fixed arch liners, calipers and hose ends.
        liner = rough > .9
        ax = np.where(x > 0, front, rear)
        rim = np.hypot(x - ax, z - layout['hub_z'])
        shoulder = _ridge(rim - layout['radius'] - .031, .043)
        road_film = .09 + .14*spray + .20*shoulder*(.49 + .51*patch)
        rgb[liner] = _mix(rgb, dust*.68, road_film)[liner]
        rgb[liner] += (.0045*grain)[liner, None]
        rgb[~liner] = _mix(rgb, oxide, (.06 + .11*patch))[~liner]
        rough[~liner] += .049*patch[~liner]

    # The hex faces are exposed, while the gaps at the washers trap dirt.
    rgb[fastener] = _mix(rgb, np.array((.447, .437, .400)), (.37 + .14*patch))[fastener]
    rough[fastener] = (.41 + .13*patch + .08*abs(nx) + .04*abs(ny))[fastener]
    return np.column_stack((np.clip(rgb, .021, .82), np.clip(rough, .28, .98)))


def apply(field):
    """Replace RGB and roughness of fixed proxy samples in an installed Field."""
    samples = field.r.p
    ids = np.flatnonzero(samples[:, 19] == 1)
    original = field.extra[field.extra[:, 19] == 1, 15:19]
    groups = dict(_source_groups(field.layout))
    expected = np.concatenate([group[:, 6:10] for group in groups.values()])
    if len(ids) != len(expected) or not np.array_equal(original, expected):
        raise ValueError('unexpected fixed underbody sample order or material')
    result = np.concatenate([_finish(name, group, field.layout) for name, group in groups.items()])
    samples[ids, 15:19] = result
    return dict(fixed_samples=len(ids), changed_samples=int(np.any(result != original, axis=1).sum()),
                groups={name: len(group) for name, group in groups.items()},
                color_mean_abs=float(abs(result[:, :3] - original[:, :3]).mean()),
                roughness_mean_abs=float(abs(result[:, 3] - original[:, 3]).mean()))
