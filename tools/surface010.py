"""Material response on the photographed, visible half of the wreck."""

from copy import copy
from math import cos, sin

import cv2
import numpy as np

import body009
from slide009 import A, B, CUT, smooth


def sky(world):
    """Fraction of bright overcast sky visible between trees along the road."""
    world = np.asarray(world, dtype=np.float32)
    canopy = (.62 * np.sin(.018 * world + .8)
              + .25 * np.sin(.037 * world - .7)
              + .19 * np.sin(.061 * world + 1.6)
              + .12 * np.sin(.104 * world - .4))
    gap = np.clip(.52 + canopy * .66, 0., 1.)
    return gap * gap * (3. - 2. * gap)


def _mask(image, points, feather):
    # Landmarks live in the F95 plate coordinates used by the shell.
    return body009.cutout(image, 90, 245, points, feather)


def _radial(x, y, cx, cy, rx, ry, lean):
    return np.hypot((x - cx - lean * (y - cy)) / rx, (y - cy) / ry)


class Shell(body009.Shell):
    def __init__(self, plate):
        super().__init__(plate)
        x, y = self.x + A, self.y + B
        metal = _mask(self.image, [(313,149), (356,141), (404,142), (440,142),
                                   (480,158), (516,173), (526,185), (563,201),
                                   (561,214), (508,221), (467,225), (433,207),
                                   (393,193), (344,178), (320,168)], 4.)
        glass = _mask(self.image, [(314,203), (333,217), (366,234), (397,246),
                                   (410,261), (385,257), (352,241), (323,222)], 2.6)
        side = _mask(self.image, [(316,163), (337,160), (386,180), (410,197),
                                  (417,241), (398,257), (355,248), (319,226),
                                  (290,207), (287,175)], 8.)

        tires = np.zeros_like(self.z)
        hubs = np.zeros_like(self.z)
        for cx, cy, rx, ry, lean in ((309., 164., 7.7, 18.9, .11),
                                      (423., 216., 11.5, 22.4, .20)):
            radius = _radial(x, y, cx, cy, rx, ry, lean)
            ring = np.clip((1.88 - radius) * 3., 0., 1.) * np.clip((radius - 1.) * 5., 0., 1.)
            tires = np.maximum(tires, ring)
            hubs = np.maximum(hubs, np.clip((1.23 - radius) * 6., 0., 1.))
        for cx, cy, rx, ry in ((424., 142., 20., 19.), (540., 188., 26., 24.)):
            tires = np.maximum(tires, np.clip((1.02 - _radial(x, y, cx, cy, rx, ry, .15)) * 5., 0., 1.))

        # Preserve the lamps, plate, grille trim, and the rotating wheel image.
        protected = hubs
        for points in (
            [(510,238), (550,229), (554,244), (514,251)],
            [(455,232), (475,226), (486,230), (477,243), (455,247)],
            [(446,254), (501,248), (505,261), (493,274), (447,276)],
            [(502,253), (549,240), (563,245), (562,262), (507,274), (499,265)],
            [(562,243), (583,233), (586,253), (565,260)],
            [(570,215), (583,209), (587,225), (573,231)],
        ):
            protected = np.maximum(protected, _mask(self.image, points, 1.4))

        visible = np.clip((self.alpha - .22) * 2.2, 0., 1.) * (1. - protected)
        exposed = visible * (1. - tires)
        self.metal = metal * exposed
        self.glass = glass * exposed * (1. - metal)
        self.paint = (1. - glass) * (1. - metal) * exposed * (.57 + .43 * side)
        self.rubber = tires * visible
        self.protected = protected
        self.side = side
        near_floor = np.clip((y - (211. + .32 * (x - 318.))) / 35., 0., 1.)
        recess = np.clip((62. - self.z) / 125., 0., 1.) * metal
        self.occlusion = np.clip(near_floor * (.36 + .58 * side) + recess * .45, 0., 1.)

        depth = cv2.GaussianBlur(self.z, (0, 0), 5.1)
        dz_y, dz_x = np.gradient(depth)
        self.normal_x = -dz_x * .73
        self.normal_y = -dz_y * .65
        self.normal_z = 1. / np.sqrt(1. + self.normal_x**2 + self.normal_y**2)
        self.normal_x *= self.normal_z
        self.normal_y *= self.normal_z
        self.linear = (self.image / 255.)**2.2

    def _illuminate(self, m, strength):
        yaw, roll = m['yaw'], m['roll']
        nx = self.normal_x * cos(yaw) - self.normal_z * sin(yaw)
        nz = self.normal_x * sin(yaw) + self.normal_z * cos(yaw)
        ny = self.normal_y - m['pitch'] * nz
        nx, ny = nx * cos(roll) - ny * sin(roll), ny * cos(roll) + nx * sin(roll)
        reflect_x, reflect_up = 2. * nx * nz, -2. * ny * nz
        world = m['forward'] + self.x + 94. * reflect_x
        gap = sky(world)
        # Rough surfaces integrate a broader strip of sky than a clear coat.
        broad_gap = .43 * gap + .285 * (sky(world - 55.) + sky(world + 55.))
        light = np.clip(-.36 * nx - .76 * ny + .55 * nz, 0., 1.)
        horizon = np.clip(.43 + .7 * reflect_up - .17 * reflect_x, 0., 1.)
        fresnel = .42 + .58 * (1. - np.clip(nz, 0., 1.))**2
        shadow = self.occlusion
        bounce = 1. - shadow * .60

        # Radiance contributions in linear RGB. The photographed texture
        # still supplies scratches, folds and the fixed grain of each material.
        a = self.paint * bounce * fresnel * (.0018 + .037 * horizon * gap)
        a += self.glass * bounce * fresnel * (.001 + .025 * horizon * gap)
        b = self.metal * bounce * (.001 + .008 * light * broad_gap)
        b += self.rubber * (.0006 + .0019 * light * broad_gap)
        trees = (self.paint + self.glass) * bounce * (.0015 + .0022 * (1. - gap)) * horizon
        shade = self.paint * (.17 * light - .09 * shadow - .09 * (1. - gap))
        shade += self.glass * (-.12 + .09 * gap - .12 * shadow)
        shade += self.metal * (.11 * light - .15 * shadow + .13 * broad_gap - .04)
        shade += self.rubber * (.06 * light - .11 * shadow)
        delta = self.linear * shade[..., None]
        delta += a[..., None] * np.array([.90, .89, .84], np.float32)
        delta += b[..., None] * np.array([.80, .85, .85], np.float32)
        delta += trees[..., None] * np.array([.59, .71, .57], np.float32)
        return 255. * np.power(np.clip(self.linear + strength * delta, 0., 1.), 1. / 2.2)

    def project(self, m):
        strength = smooth((m['frame'] - CUT) / 19.)
        if not strength:
            return super().project(m)
        # Use the same projection, edge alignment and pre-projection wheel
        # exposure as 009 while supplying a frame-local material image.
        frame = copy(self)
        frame.image = self._illuminate(m, strength)
        frame.crisp = self.crisp * (1. - strength * (1. - self.protected[..., None]))
        frame.panel = self.panel * (1. - strength)
        frame.edge = self.edge * (1. - .19 * strength * self.side)
        return body009.Shell.project(frame, m)
