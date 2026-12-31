"""Image-only belt trim diagnostics for Cineverse rounds 006 and 007B."""

import argparse
import json
from itertools import product
from pathlib import Path

import cv2
import numpy as np


# Original raster pixels, image x toward the front, y toward the road.
# Rear belt, rear roof shoulder, B at belt and roof, front belt, front roof shoulder.
LANDMARKS = {
    73: ((374, 275), (390, 290), (435, 288), (460, 310), (494, 302), (476, 317)),
    76: ((356, 259), (375, 284), (417, 273), (438, 302), (468, 285), (450, 306)),
    80: ((341, 244), (355, 270), (395, 259), (404, 292), (445, 272), (417, 293)),
    85: ((331, 219), (344, 254), (379, 238), (388, 272), (422, 254), (398, 274)),
    90: ((329, 218), (338, 245), (371, 236), (381, 265), (405, 249), (387, 268)),
    95: ((325, 206), (336, 230), (362, 225), (367, 254), (392, 240), (376, 258)),
}
OLD_CHORDS = {
    73: ((375, 284), (492, 308)),
    76: ((355, 266), (466, 291)),
    80: ((338, 250), (442, 281)),
    85: ((325, 227), (415, 259)),
    90: ((325, 225), (400, 255)),
    95: ((319, 215), (386, 246)),
}
U = np.linspace(0, 1, 129, dtype=np.float32)
NORMAL_PX = np.arange(-12, 12.25, 0.25, dtype=np.float32)
CORE = (U >= 0.20) & (U <= 0.80)


def read(path, frame):
    raster = cv2.imread(str(path / f"{frame:02}.jpg"))
    if raster is None:
        raise FileNotFoundError(path / f"{frame:02}.jpg")
    return raster


def coord_system(chord):
    rear, front = np.asarray(chord, dtype=np.float32)
    direction = front - rear
    normal = np.array([-direction[1], direction[0]]) / np.linalg.norm(direction)
    centers = rear + U[:, None] * direction
    return centers, normal


def ridge_peaks(profile):
    # Local luma prominence relative to offsets 2 px to either side of a thin ridge.
    local = profile[8:-8] - (profile[:-16] + profile[16:]) / 2
    local[0] = local[-1] = 0
    peaks = np.flatnonzero((local[1:-1] > local[:-2]) & (local[1:-1] >= local[2:])) + 1
    peaks = sorted(peaks, key=lambda peak: local[peak], reverse=True)
    if not peaks or local[peaks[0]] < 2.5:
        return np.nan, np.nan
    strongest = peaks[0]
    for peak in peaks[1:]:
        if local[peak] >= max(2.5, local[strongest] * 0.40) and abs(peak - strongest) >= 12:
            return NORMAL_PX[strongest + 8], NORMAL_PX[peak + 8]
    return NORMAL_PX[strongest + 8], np.nan


def analyze(luma, chord):
    centers, normal = coord_system(chord)
    coordinates = centers[None, :, :] + NORMAL_PX[:, None, None] * normal
    stripe = cv2.remap(
        luma,
        coordinates[:, :, 0].copy(),
        coordinates[:, :, 1].copy(),
        cv2.INTER_LINEAR,
    )
    stripe = cv2.GaussianBlur(stripe, (0, 0), sigmaX=1.0, sigmaY=2.0)
    primary, secondary = np.array([ridge_peaks(profile) for profile in stripe.T]).T
    return stripe, centers, normal, primary, secondary


def stats(primary, secondary, chord):
    primary_core, secondary_core = primary[CORE], secondary[CORE]
    dual = np.isfinite(secondary_core)
    indices = np.flatnonzero(dual)
    runs = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    longest = max(runs, key=len)
    separation = np.abs(primary_core[dual] - secondary_core[dual])
    chord_px = np.linalg.norm(np.subtract(*chord))
    return {
        "primary_coverage": round(float(np.mean(np.isfinite(primary_core))), 3),
        "primary_abs_offset_p90_px": round(float(np.nanpercentile(np.abs(primary_core), 90)), 2)
        if np.any(np.isfinite(primary_core))
        else None,
        "two_ridge_coverage": round(float(np.mean(dual)), 3),
        "two_ridge_median_separation_px": round(float(np.median(separation)), 2)
        if len(separation)
        else None,
        "longest_two_ridge_run_px": round(float(len(longest) * chord_px / (len(U) - 1)), 2),
        "longest_two_ridge_run_u": [round(float(U[CORE][i]), 3) for i in (longest[0], longest[-1])]
        if len(longest)
        else None,
    }


def sensitivity(luma, chord):
    coverages = []
    for dx_rear, dy_rear, dx_front, dy_front in product((-2, 0, 2), repeat=4):
        rear, front = chord
        moved = (
            (rear[0] + dx_rear, rear[1] + dy_rear),
            (front[0] + dx_front, front[1] + dy_front),
        )
        _, _, _, _, secondary = analyze(luma, moved)
        coverages.append(float(np.mean(np.isfinite(secondary[CORE]))))
    return [round(min(coverages), 3), round(max(coverages), 3)]


def frame_overlay(image, centers, normal, primary, secondary, landmarks=None):
    x, y = np.floor(centers.min(axis=0)).astype(int) - (19, 22)
    x_end, y_end = np.ceil(centers.max(axis=0)).astype(int) + (23, 56)
    offset = np.array([x, y])
    crop = image[y:y_end, x:x_end]
    canvas = cv2.resize(crop, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR)
    for center in (centers[0], centers[-1]):
        point = tuple(np.rint((center - offset) * 4).astype(int))
        cv2.circle(canvas, point, 5, (200, 180, 35), 1, cv2.LINE_AA)
    if landmarks is not None:
        for number, mark in enumerate(landmarks, 1):
            point = tuple((np.asarray(mark) - offset) * 4)
            cv2.putText(
                canvas, str(number), (point[0] + 5, point[1] + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (90, 240, 65), 1, cv2.LINE_AA,
            )
            cv2.circle(canvas, point, 4, (90, 240, 65), 1, cv2.LINE_AA)
    for ridge, color in ((primary, (230, 255, 40)), (secondary, (240, 80, 245))):
        for index in np.flatnonzero(np.isfinite(ridge) & CORE)[::3]:
            position = centers[index] + ridge[index] * normal
            point = tuple(np.rint((position - offset) * 4).astype(int))
            cv2.circle(canvas, point, 1, color, -1, cv2.LINE_AA)
    return canvas


def ribbon_image(stripe, primary, secondary):
    stripe = np.rint(np.clip(stripe / 160, 0, 1) ** 0.7 * 255).astype(np.uint8)
    canvas = cv2.cvtColor(stripe, cv2.COLOR_GRAY2BGR)
    canvas = cv2.resize(canvas, None, fx=4, fy=2, interpolation=cv2.INTER_NEAREST)
    for ridge, color in ((primary, (230, 255, 40)), (secondary, (240, 80, 245))):
        for index in np.flatnonzero(np.isfinite(ridge) & CORE)[::3]:
            point = (index * 4, round(float(ridge[index] - NORMAL_PX[0]) * 8))
            cv2.circle(canvas, point, 1, color, -1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(".local/007/frames"), help="006 JPEGs")
    parser.add_argument("--old", type=Path, default=Path(".local/007/printB"), help="007B JPEGs")
    parser.add_argument("--out", type=Path, default=Path(".local/008/optic"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for frame, points in LANDMARKS.items():
        source_chord = (points[0], points[4])
        record = {"source_landmarks": points, "source_chord": source_chord, "old_chord": OLD_CHORDS[frame]}
        for label, path, chord, landmarks in (
            ("source", args.source, source_chord, points),
            ("old", args.old, OLD_CHORDS[frame], None),
        ):
            image = read(path, frame)
            luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
            stripe, centers, normal, primary, secondary = analyze(luma, chord)
            record[label] = stats(primary, secondary, chord)
            record[label]["two_ridge_coverage_anchor_sensitivity"] = sensitivity(luma, chord)
            cv2.imwrite(
                str(args.out / f"overlay-{label}-{frame:02}.png"),
                frame_overlay(image, centers, normal, primary, secondary, landmarks),
            )
            cv2.imwrite(
                str(args.out / f"ribbon-{label}-{frame:02}.png"),
                ribbon_image(stripe, primary, secondary),
            )
        result[frame] = record
    (args.out / "measurements.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
