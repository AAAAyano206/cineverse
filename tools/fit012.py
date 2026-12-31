"""Round 012 Camry layout from two near-orthographic side views.

The scan units use the length normalization documented in research/011/scan.md.
No held-out image or 011 proxy wheel position enters the fit.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cloud011 import camera


ROOT = Path(__file__).resolve().parents[1]
LAYOUT = ROOT / ".local/b16/layout"
SCAN = ROOT / ".local/011/camry.ply"
SIZE = (1728, 1104)
DISTANCE = 120.0
PIXELS_PER_METER = 325.0
SIDES = (1, -1)

# Pixel-center coordinate of each center cap or hub, read from the side renders.
# Order: rear +Y, front +Y, rear -Y, front -Y.
HUB_PIXELS = ((1282, 710), (394, 702), (448, 700), (1335, 694))
# Median scan Y in an 8 px neighborhood of each label on the adjacent side.
# Recompute from the pinned PLY with --verify-source.
HUB_DEPTHS = (0.814907189118, 0.842221707073, -0.874566140481, -0.831350756767)
# Read the outer rubber edge on the top, left and right rays of the -Y tires.
# The underside has floaters and the +Y rubber is dark beside the fender gap.
TIRE_RADIUS_PIXELS = ((106.5, 110.5, 104.5), (108.5, 108.5, 108.5))
FACE_TO_TIRE_CENTER = 0.095
HUB_Z = -0.39


def side_camera(side):
    cam = camera(90 * side, 0, size=SIZE)
    cam[:3] = (0, side * DISTANCE, 0)
    cam[3:12] = (-side, 0, 0, 0, 0, -1, 0, -side, 0)
    cam[12] = PIXELS_PER_METER * DISTANCE
    return cam


def side_depths(xyz):
    """Read local scan surface depth rather than the dominant splat ID.

    A large splat can dominate several pixels despite being centered well
    outside the hub patch. This matters on the uncovered front steel wheel.
    """
    depths = []
    for index, side in enumerate(SIDES):
        cam = side_camera(side)
        view = (xyz - cam[:3]) @ cam[3:12].reshape(3, 3).T
        pixels = cam[12] * view[:, :2] / view[:, 2, None] + cam[13:15]
        for hub_pixel in HUB_PIXELS[2 * index:2 * index + 2]:
            nearby = np.linalg.norm(pixels - hub_pixel, axis=1) < 8
            candidates = xyz[nearby & (side * xyz[:, 1] > 0.65), 1]
            if not len(candidates):
                raise ValueError(f"No nearby scan samples at {hub_pixel}")
            depths.append(float(np.median(candidates)))
    return depths


def fit():
    """Return measured exterior hubs and a symmetric proxy frame in scan coordinates.

    R rotates local column vectors to scan space. The axle coordinates,
    half_track and hub_z use the fitted local frame. Hubs retain independent
    observations and are never snapped to the symmetric proxy positions.
    """
    sides = np.repeat(SIDES, 2)
    depths = np.asarray(HUB_DEPTHS)
    rays = np.asarray(HUB_PIXELS) - side_camera(1)[13:15]
    pixel_to_meter = (DISTANCE - sides * depths) / (DISTANCE * PIXELS_PER_METER)
    hubs = np.column_stack((-sides * rays[:, 0] * pixel_to_meter,
                            depths, -rays[:, 1] * pixel_to_meter))
    plus, minus = hubs.reshape(2, 2, 3)
    rear, front = (plus + minus) / 2
    forward = front - rear
    forward /= np.linalg.norm(forward)
    lateral = (plus - minus).mean(axis=0)
    up = np.cross(forward, lateral)
    up /= np.linalg.norm(up)
    left = np.cross(up, forward)
    rotation = np.column_stack((forward, left, up))
    origin = (rear + front) / 2 - HUB_Z * up
    axles = (np.vstack((rear, front)) - origin) @ forward
    half_track = float(lateral @ left / 2 - FACE_TO_TIRE_CENTER)
    radius = float(np.median(np.asarray(TIRE_RADIUS_PIXELS) * pixel_to_meter[2:, None]))
    return dict(hubs=hubs.tolist(), radius=radius, origin=origin.tolist(),
                R=rotation.tolist(), axles=axles.tolist(), half_track=half_track,
                hub_z=HUB_Z)


def render_sides(folder):
    """Reproduce the two development side images with the hub labels."""
    import cv2
    from scan011 import Capture

    capture = Capture(folder, SCAN)
    for index, side in enumerate(SIDES):
        rgba, _ = capture.draw(np.eye(3), np.zeros(3), side_camera(side), SIZE)
        rgb = rgba[:, :, :3] + 0.25 * (1 - rgba[:, :, 3:])
        bgr = np.ascontiguousarray((rgb[:, :, ::-1].clip(0, 1) * 255).astype(np.uint8))
        for hub_pixel in HUB_PIXELS[2 * index:2 * index + 2]:
            cv2.drawMarker(bgr, hub_pixel, (0, 150, 255), cv2.MARKER_CROSS, 17, 1)
        if not cv2.imwrite(str(folder / f"annotated_side{side:+d}.png"), bgr):
            raise OSError(f"Could not write side {side:+d} image to {folder}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=LAYOUT / "layout.json")
    parser.add_argument("--verify-source", action="store_true")
    parser.add_argument("--render-sides", action="store_true")
    args = parser.parse_args()
    if args.verify_source:
        from scan011 import load

        cloud, _, _ = load(SCAN)
        np.testing.assert_allclose(side_depths(cloud[:, :3]), HUB_DEPTHS, atol=1e-9, rtol=0)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.render_sides:
        render_sides(args.output.parent)
    args.output.write_text(json.dumps(fit(), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
