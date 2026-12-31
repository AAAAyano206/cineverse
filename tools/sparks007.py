"""Contact sparks for the 24 fps, 1344 × 768 rain shot.

The contact and silhouettes are image measurements. The road axes and time
constants are estimates for compositing in this shot.
"""

from dataclasses import dataclass

import cv2
import numpy as np


_TRACK = np.array(
    [
        (69, 557, 360), (70, 531, 351), (71, 506, 347), (72, 484, 337),
        (73, 475, 329), (74, 471, 324), (75, 465, 317), (76, 457, 312),
        (77, 451, 310), (78, 445, 306), (79, 441, 305), (80, 434, 300),
        (82, 425, 294), (84, 418, 290), (87, 411, 283), (90, 405, 276),
        (95, 396, 271),
    ], dtype=np.float64,
)

# Image-plane lower edges of the overturned car. Samples run from rear to nose.
_BLUE_EDGE = {
    70: [(285, 255), (318, 292), (383, 318), (462, 340), (531, 349), (600, 350), (660, 326), (698, 245)],
    73: [(278, 229), (310, 270), (363, 293), (423, 315), (474, 328), (566, 328), (628, 311), (683, 228)],
    76: [(278, 213), (309, 254), (361, 277), (420, 301), (457, 311), (543, 314), (614, 297), (666, 221)],
    80: [(280, 206), (310, 247), (355, 271), (403, 294), (434, 299), (521, 305), (592, 295), (645, 218)],
    84: [(282, 196), (307, 236), (349, 262), (393, 283), (418, 289), (499, 300), (584, 288), (625, 215)],
    90: [(283, 185), (303, 226), (342, 253), (380, 269), (405, 275), (466, 292), (547, 281), (605, 217)],
    95: [(293, 186), (307, 224), (340, 246), (377, 265), (396, 270), (454, 280), (543, 271), (592, 211)],
}

# Ground lines move left by about 74 px per frame during the slide.
# The approximate projected basis uses longitudinal, lateral and upward axes.
_FPS = 24.0
_CAMERA_VELOCITY = np.array((-74.0, -4.4)) * _FPS
_ROAD_TO_IMAGE = np.array(((78.0, -3.0, 0.0), (4.7, 44.0, -70.0)))
_SHUTTER = 0.014

# Counts and flash gain for each contact pulse starting with the first bright scrape.
_PULSES = {
    71: (2, 0.008), 72: (4, 0.017), 73: (41, 0.21), 74: (24, 0.116),
    75: (10, 0.052), 76: (6, 0.030), 77: (13, 0.065), 78: (6, 0.028),
    80: (7, 0.043), 82: (5, 0.037), 83: (3, 0.015), 85: (6, 0.037),
    87: (3, 0.024), 90: (2, 0.012), 92: (2, 0.009),
}

_DISPLAY_TO_LINEAR = (np.arange(256, dtype=np.float32) / 255.0) ** 2.2


@dataclass(frozen=True)
class _Spark:
    birth: float
    xy: np.ndarray
    velocity: np.ndarray
    drag: float
    restitution: float
    lifetime: float
    intensity: float
    width: float
    reflector: float


def origin(f: float) -> tuple[float, float] | None:
    """Return the estimated source pixel for the original image at frame f."""
    if f < _TRACK[0, 0] or f > _TRACK[-1, 0]:
        return None
    return tuple(float(np.interp(f, _TRACK[:, 0], _TRACK[:, axis])) for axis in (1, 2))


def _emit() -> tuple[_Spark, ...]:
    rng = np.random.default_rng(20261231007)
    sparks = []
    for frame, (count, gain) in _PULSES.items():
        for index in range(count):
            birth_frame = frame + rng.uniform(-0.24, 0.53)
            if frame == 73:
                birth_frame -= 0.25
            xy = np.asarray(origin(birth_frame)) + rng.normal((0.0, 0.9), (3.6, 1.15))
            # Particles retain a varying portion of the source's forward motion.
            # Nearside ejection crosses the ground toward the camera.
            energetic = rng.random() < 0.38
            if energetic:
                velocity = np.array((
                    rng.uniform(16.0, 25.7),
                    rng.normal(5.2, 3.4),
                    rng.uniform(0.75, 4.3),
                ))
            else:
                velocity = np.array((
                    rng.uniform(5.5, 23.5),
                    rng.normal(2.35, 1.85),
                    rng.uniform(0.19, 2.0),
                ))
            if frame > 78:
                velocity[1:] *= 0.77
            freshness = min(1.0, (gain / 0.075) ** 0.56)
            if frame == 73:
                # Fine hot fragments scatter sideways from the first contact.
                # Spread the compact hot core without lengthening the streaks.
                freshness *= 0.77
                if index % 3 == 0:
                    velocity[0] = 18.0 + velocity[0] * 0.34
                    velocity[1] = 7.0 + abs(velocity[1]) * 1.45
                    velocity[2] *= 0.76
            sparks.append(
                _Spark(
                    birth_frame / _FPS, xy, velocity, float(rng.uniform(2.6, 9.5)),
                    float(rng.uniform(0.20, 0.45)),
                    float(rng.uniform(0.066, 0.176) * (0.61 + 0.39 * freshness)),
                    float(rng.uniform(0.31, 1.62) * freshness),
                    float(rng.uniform(0.35, 0.69)), float(rng.uniform(0.65, 1.35)),
                )
            )
    return tuple(sparks)


_SPARKS = _emit()


def _trajectory(spark: _Spark, age: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return projected positions and road heights for continuous shutter samples."""
    gravity = 9.81
    vertical_velocity = spark.velocity[2]
    drag_integral = -np.expm1(-spark.drag * age) / spark.drag
    along_road = drag_integral[:, None] * spark.velocity[:2]
    drift = age[:, None] * _CAMERA_VELOCITY
    height = vertical_velocity * age - 0.5 * gravity * age**2
    first_contact = 2.0 * vertical_velocity / gravity
    bounced_for = np.maximum(0.0, age - first_contact)
    bounce_speed = vertical_velocity * spark.restitution
    height = np.where(
        age > first_contact,
        np.maximum(0.0, bounce_speed * bounced_for - 0.5 * gravity * bounced_for**2),
        height,
    )
    # Road tangential speed also decreases at the first bounce.
    along_road -= (
        0.37 * (-np.expm1(-spark.drag * bounced_for) / spark.drag)[:, None]
        * spark.velocity[:2] * np.exp(-spark.drag * first_contact)
    )
    position = (
        spark.xy + drift + along_road @ _ROAD_TO_IMAGE[:, :2].T
        + height[:, None] * _ROAD_TO_IMAGE[:, 2]
    )
    return position, height


def _splat(
    target: np.ndarray, points: np.ndarray, energy: np.ndarray, width: float
) -> None:
    """Accumulate small point spread functions at fractional pixels."""
    base = np.floor(points).astype(np.int32)
    for dy in range(-2, 3):
        for dx in range(-2, 3):
            x = base[:, 0] + dx
            y = base[:, 1] + dy
            visible = (x >= 0) & (x < target.shape[1]) & (y >= 0) & (y < target.shape[0])
            offset_squared = (x - points[:, 0]) ** 2 + (y - points[:, 1]) ** 2
            weight = np.exp(-0.5 * offset_squared / width**2)
            np.add.at(target, (y[visible], x[visible]), (energy * weight[:, None])[visible])


def _blue_visibility(
    f: int, shift: np.ndarray, x: np.ndarray, y: np.ndarray
) -> np.ndarray:
    keys = tuple(_BLUE_EDGE)
    edges = np.asarray(tuple(_BLUE_EDGE.values()))
    edge = np.array(
        [[np.interp(f, keys, col) for col in vertex.T] for vertex in edges.transpose(1, 0, 2)]
    )
    edge += shift
    bound = np.interp(x, edge[:, 0], edge[:, 1], left=-1000, right=-1000)
    return np.clip((y - bound + 0.9) * 0.42, 0.0, 1.0)


def apply(
    frame_bgr_uint8: np.ndarray, f: int, contact: tuple[float, float] | None = None
) -> np.ndarray:
    """Composite a frame in BGR. Supply the new contact pixel after a local warp."""
    tracked_contact = origin(f)
    if tracked_contact is None or f < 71:
        return frame_bgr_uint8

    focus = np.asarray(tracked_contact if contact is None else contact, dtype=float)
    shift = focus - tracked_contact
    height, width = frame_bgr_uint8.shape[:2]
    left = min(width, max(0, int(focus[0]) - 350))
    right = min(width, max(0, int(focus[0]) + 260))
    top = min(height, max(0, int(focus[1]) - 115))
    bottom = min(height, max(0, int(focus[1]) + 148))
    if left >= right or top >= bottom:
        return frame_bgr_uint8

    shape = (bottom - top, right - left, 3)
    cores = np.zeros(shape, np.float32)
    reflections = np.zeros_like(cores)
    inset = shift - (left, top)
    cutoff = f / _FPS + _SHUTTER / 2

    for spark in _SPARKS:
        end = min(cutoff - spark.birth, spark.lifetime)
        start = max(0.0, cutoff - _SHUTTER - spark.birth)
        if end <= start:
            continue
        ends, _ = _trajectory(spark, np.array((start, end)))
        distance = np.linalg.norm(ends[1] - ends[0])
        samples = max(2, int(np.ceil(distance / 0.78)))
        ages = np.linspace(start, end, samples)
        positions, elevations = _trajectory(spark, ages)
        phase = ages / spark.lifetime
        # Hot fragments cool toward orange along the visible shutter path.
        heat = (1.0 - phase) ** 1.85
        color = np.stack((0.029 + 0.64 * heat, 0.19 + 0.70 * heat, np.ones_like(heat)), axis=1)
        weight = spark.intensity * heat * min(1.0, (end - start) / _SHUTTER + 0.27)
        weight *= 0.24 + 0.76 * np.linspace(0.0, 1.0, samples) ** 1.45
        weight *= 0.92 + 0.08 * np.cos(124.0 * ages + spark.xy[0])
        _splat(cores, positions + inset, weight[:, None] * color, spark.width)

        road_positions = positions.copy()
        road_positions[:, 0] += 1.6 * np.sin(0.12 * positions[:, 1] + spark.xy[1])
        road_positions[:, 1] += 3.0 + elevations * 98.0
        roughness = 0.45 + 0.55 * np.sin(
            road_positions[:, 1] * 0.67 - road_positions[:, 0] * 0.15
        ) ** 2
        bounced_light = 0.23 * spark.reflector * roughness * weight * np.exp(-3.0 * elevations)
        _splat(reflections, road_positions + inset, bounced_light[:, None] * color, 0.97)

    pulse = _PULSES.get(f, (0, 0.0))[1]
    if pulse == 0 and not np.any(cores):
        return frame_bgr_uint8

    x = np.arange(left, right, dtype=np.float32)[None, :]
    y = np.arange(top, bottom, dtype=np.float32)[:, None]
    clear = _blue_visibility(f, shift, x, y)
    # The silver car lies beyond the blue car and across the road line. This
    # conservative far-side mask also limits ejection into the opposite lane.
    far_lane = 210.0 + 0.066 * (x - 475.0) - 3.2 * (f - 73)
    clear *= np.clip((y - far_lane - 7.0) / 7.0, 0.0, 1.0)
    cores *= clear[:, :, None]
    reflections *= clear[:, :, None]

    narrow_glow = cv2.GaussianBlur(cores, (0, 0), 2.0) * 0.61
    broad_glow = cv2.GaussianBlur(cores, (0, 0), 5.7) * 0.44
    road_glow = cv2.GaussianBlur(reflections, (0, 0), 2.3, sigmaY=3.6)

    dx = x - focus[0]
    dy = y - focus[1]
    dirt_pattern = 0.68 + 0.32 * np.sin(0.39 * dx - 0.92 * dy) ** 2
    contact_light = np.exp(-0.5 * ((dx + 2.0) / 7.6) ** 2 - 0.5 * (dy / 2.6) ** 2)
    lit_water = np.exp(-0.5 * ((dx + 4.6) / 26.0) ** 2 - 0.5 * ((dy - 5.0) / 7.6) ** 2)
    puddle = np.exp(-0.5 * ((dx + 6.5) / 14.0) ** 2 - 0.5 * ((dy - 15.5) / 11.5) ** 2)
    spill = pulse * (0.79 * contact_light + 0.24 * lit_water + 0.33 * puddle * dirt_pattern)

    patch = frame_bgr_uint8[top:bottom, left:right]
    road_texture = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY) / 255.0
    road_texture = (0.38 + 0.62 * np.clip(road_texture * 3.0, 0.0, 1.0))[:, :, None]
    warm = np.array((0.055, 0.38, 1.0), dtype=np.float32)
    emission = cores + narrow_glow + broad_glow + (0.23 * reflections + 0.77 * road_glow) * road_texture
    emission += spill[:, :, None] * warm
    emission *= clear[:, :, None]

    linear = _DISPLAY_TO_LINEAR[patch]
    composed = np.round(np.minimum(linear + emission, 1.0) ** (1.0 / 2.2) * 255.0)
    output = frame_bgr_uint8.copy()
    output[top:bottom, left:right] = composed.astype(np.uint8)
    return output
