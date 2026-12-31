#!/usr/bin/env python3
"""Independent image-coordinate measurements for Cineverse 009."""

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


FPS = 24
FRAME_SIZE = (1344, 768)
STOP_START, STOP_END = 186, 215
STOP_LIMIT = 2.0


@dataclass(frozen=True)
class Patch:
    x: float
    y: float
    half_width: int
    half_height: int

    @property
    def center(self):
        return np.array((self.x, self.y), dtype=float)

    def extract(self, frame, center=None):
        if center is None:
            center = self.center
        size = (2 * self.half_width + 1, 2 * self.half_height + 1)
        return cv2.getRectSubPix(frame, size, tuple(map(float, center)))

    def inside(self, center=None):
        if center is None:
            center = self.center
        x, y = center
        return (
            self.half_width <= x < FRAME_SIZE[0] - self.half_width
            and self.half_height <= y < FRAME_SIZE[1] - self.half_height
        )


@dataclass(frozen=True)
class Match:
    center: np.ndarray
    correlation: float
    margin: float


def peak_offset(before, middle, after):
    curvature = before - 2 * middle + after
    if curvature >= -1e-6:
        return 0.0
    return float(np.clip((before - after) / (2 * curvature), -0.5, 0.5))


def match_patch(frame, template, expected, radius):
    height, width = template.shape
    half_width, half_height = width // 2, height // 2
    x, y = map(round, expected)
    rx, ry = radius
    left = max(0, x - rx - half_width)
    top = max(0, y - ry - half_height)
    right = min(frame.shape[1], x + rx + half_width + 1)
    bottom = min(frame.shape[0], y + ry + half_height + 1)
    if right - left < width or bottom - top < height or np.std(template) < 5:
        return None

    scores = cv2.matchTemplate(frame[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED)
    _, correlation, _, (mx, my) = cv2.minMaxLoc(scores)
    dx, dy = 0.0, 0.0
    if 0 < mx < scores.shape[1] - 1:
        dx = peak_offset(scores[my, mx - 1], correlation, scores[my, mx + 1])
    if 0 < my < scores.shape[0] - 1:
        dy = peak_offset(scores[my - 1, mx], correlation, scores[my + 1, mx])
    scores[max(0, my - 5):my + 6, max(0, mx - 7):mx + 8] = -1
    center = np.array((left + half_width + mx + dx, top + half_height + my + dy))
    return Match(center, float(correlation), float(correlation - scores.max()))


def frame_at(directory, number, digits):
    path = directory / f"{number:0{digits}d}.jpg"
    if not path.is_file():
        raise ValueError(f"missing frame {path}")
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != FRAME_SIZE[::-1]:
        raise ValueError(f"frame must decode at {FRAME_SIZE[0]}×{FRAME_SIZE[1]}: {path}")
    return frame


def gray(frame):
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def rounded(values):
    return np.round(values, 3).tolist()


ORIGINAL = {
    "near_white_right_end": (Patch(668, 325, 25, 10), -65, 85),
    "near_white_left_end": (Patch(449, 315, 27, 10), -65, 85),
    "foreground_white_left_end": (Patch(338, 463, 27, 10), -78, 85),
    "foreground_white_right_end": (Patch(638, 486, 27, 10), -78, 88),
    "blue_license_plate": (Patch(536, 248, 28, 23), -2, 85),
    "blue_near_headlamp": (Patch(474, 260, 24, 17), -2, 85),
    "blue_near_front_wheel": (Patch(419, 224, 25, 36), -2, 85),
    "blue_near_rear_wheel": (Patch(309, 158, 16, 27), -2, 85),
    "blue_underbody": (Patch(394, 166, 28, 15), -2, 85),
    "silver_front_wheel": (Patch(903, 177, 27, 27), 12, 85),
    "silver_rear_lamp": (Patch(659, 145, 21, 12), 12, 85),
    "silver_roof_corner": (Patch(845, 109, 25, 17), 12, 85),
    "silver_front_lamp": (Patch(944, 148, 15, 14), 12, 85),
}


def measure_original(directory):
    frames = {index: frame_at(directory, index, 2) for index in range(85, 96)}
    grayscale = {index: gray(frame) for index, frame in frames.items()}
    tracks = {}
    for name, (patch, initial_dx, start) in ORIGINAL.items():
        template = patch.extract(grayscale[95])
        center = patch.center
        trajectory = {95: {"center": rounded(center), "correlation": 1.0}}
        for index in range(94, start - 1, -1):
            match = match_patch(grayscale[index], template, center - (initial_dx, 0), (19, 14))
            if match is None:
                raise ValueError(f"lost {name} at F{index}")
            center = match.center
            trajectory[index] = {
                "center": rounded(center),
                "correlation": round(match.correlation, 3),
            }
        track = {"frames": dict(sorted(trajectory.items()))}
        for start_index in (start, 90, 94):
            first = np.array(trajectory[start_index]["center"])
            track[f"F{start_index}-95_px_per_frame"] = rounded((patch.center - first) / (95 - start_index))
        tracks[name] = track

    columns = (50, 200, 650, 800, 1000, 1250)
    yellow = {}
    for index, frame in frames.items():
        crop = frame[190:340, columns].astype(np.int16)
        yellow[index] = list(map(int, np.argmax(crop[:, :, 2] - crop[:, :, 0], axis=0) + 190))
    return {
        "fps": FPS,
        "frame_size": FRAME_SIZE,
        "axes": "x right, y down; all displacements in source pixels",
        "template_tracks": tracks,
        "yellow_line": {
            "fixed_columns_x": columns,
            "y_per_frame": yellow,
            "F85-95_y_px_per_frame": rounded((np.array(yellow[95]) - yellow[85]) / 10),
            "horizontal_motion": "unobservable along the solid stripe",
        },
    }


def yellow_level(frame, slope):
    columns = np.arange(35, FRAME_SIZE[0] - 30, 47)
    samples = frame[175:650, columns].astype(np.int16)
    contrast = samples[:, :, 2] - samples[:, :, 0]
    contrast[(samples[:, :, 1] < 115) | (samples[:, :, 2] < 135)] = 0
    peaks = np.argmax(contrast, axis=0)
    usable = contrast[peaks, np.arange(len(columns))] >= 65
    if usable.sum() < 6:
        return None
    return float(np.median(peaks[usable] + 175 - slope * columns[usable]))


def road_motion(previous_bgr, previous_gray, current_gray, car_center, offset, slope, prior, yellow_gap):
    x, y = car_center
    road_y = y + offset
    tolerance = 28
    if yellow_gap is not None:
        level = yellow_level(previous_bgr, slope)
        if level is None:
            return None, []
        road_y = level + slope * x + yellow_gap
        tolerance = 15
    x1, x2 = max(0, int(x - 695)), min(FRAME_SIZE[0], int(x + 696))
    vertical_extent = tolerance + abs(slope) * max(x - x1, x2 - x) + 1
    y1 = max(0, int(road_y - vertical_extent))
    y2 = min(FRAME_SIZE[1], int(road_y + vertical_extent + 1))
    if x1 >= x2 or y1 >= y2:
        return None, []
    row, col = np.ogrid[y1:y2, x1:x2]
    crop = previous_bgr[y1:y2, x1:x2].astype(np.int16)
    neutral = np.abs(crop[:, :, 2] - crop[:, :, 0]) <= 35
    in_band = np.abs(row - (road_y + slope * (col - x))) <= tolerance
    region = previous_gray[y1:y2, x1:x2]
    interest = (neutral & in_band & (region >= 105)).astype(np.uint8)
    interest = cv2.dilate(interest, np.ones((5, 7), dtype=np.uint8)) & in_band.astype(np.uint8)
    points = cv2.goodFeaturesToTrack(region, 24, 0.015, 17, mask=interest)
    if points is None:
        return None, []

    matches = []
    for point in points[:, 0, :]:
        start = point.astype(float) + (x1, y1)
        patch = Patch(*start, 20, 12)
        if not patch.inside():
            continue
        template = patch.extract(previous_gray)
        target = match_patch(current_gray, template, start + prior, (37, 16))
        if target is None or target.correlation < 0.84 or target.margin < 0.05:
            continue
        back = match_patch(previous_gray, patch.extract(current_gray, target.center), start, (12, 10))
        if back is None or back.correlation < 0.74 or np.linalg.norm(back.center - start) > 1.6:
            continue
        matches.append((start, target.center - start, target.correlation, target.margin))

    if not matches:
        return None, []
    starts = np.array([item[0] for item in matches])
    deltas = np.array([item[1] for item in matches])
    distances = np.linalg.norm(deltas[:, None, :] - deltas[None, :, :], axis=2)
    agreeing = distances <= 4.0
    best = np.argmax(agreeing.sum(axis=1) - 0.0001 * np.abs(starts[:, 0] - x))
    chosen = agreeing[best]
    count = int(chosen.sum())
    # A road dash can have a single visible end during a crossing. Require
    # stronger image evidence when that end supplies the only match.
    if count == 1 and (
        len(matches) > 1 or matches[best][2] < 0.92 or matches[best][3] < 0.08
        or np.linalg.norm(deltas[best] - prior) > 14
    ):
        return None, []
    if count >= 2 and count * 2 < len(matches):
        return None, []
    return np.median(deltas[chosen], axis=0), rounded(starts[chosen])


def motion_bins(steps, start, end, slope):
    moving_end = min(end, STOP_START - 1)
    intervals = [(left, min(left + 17, moving_end)) for left in range(start + 1, moving_end + 1, 18)]
    if end >= STOP_START:
        intervals.append((max(start + 1, STOP_START), end))
    road_axis = np.array((1, slope)) / np.hypot(1, slope)
    bins = []
    for left, right in intervals:
        displacements = [np.array(step["relative"]) for step in steps if left <= step["frame"] <= right and step["relative"] is not None]
        array = np.array(displacements)
        signed = array @ road_axis if displacements else np.array([])
        bins.append({
            "destination_frames": [left, right],
            "matched_intervals": len(displacements),
            "total_intervals": right - left + 1,
            "missing_destination_frames": [step["frame"] for step in steps if left <= step["frame"] <= right and step["relative"] is None],
            "median_signed_px_per_frame": round(float(np.median(signed)), 3) if displacements else None,
            "negative_intervals_below_minus_2px": int((signed < -2).sum()),
        })
    return bins


def measure_motion(directory, start, end, patches, road_offset, road_slope, road_yellow_gap=None):
    previous_bgr = frame_at(directory, start, 3)
    previous_gray = gray(previous_bgr)
    centers = np.array([patch.center for patch in patches])
    car_prior = np.zeros(2)
    road_prior = np.array((-52.0, 0.0))
    steps = []
    for index in range(start + 1, end + 1):
        current_bgr = frame_at(directory, index, 3)
        current_gray = gray(current_bgr)
        road_step, road_matches = road_motion(
            previous_bgr, previous_gray, current_gray, np.median(centers, axis=0),
            road_offset, road_slope, road_prior, road_yellow_gap,
        )
        if road_step is not None:
            road_prior = road_step

        car_matches = []
        for patch, center in zip(patches, centers):
            if not patch.inside(center):
                car_matches.append(None)
                continue
            template = patch.extract(previous_gray, center)
            match = match_patch(current_gray, template, center + car_prior, (48, 26))
            if match is None or match.correlation < 0.76 or match.margin < 0.045:
                car_matches.append(None)
                continue
            back = match_patch(previous_gray, patch.extract(current_gray, match.center), center, (10, 10))
            if back is None or back.correlation < 0.76 or np.linalg.norm(back.center - center) > 1.4:
                car_matches.append(None)
                continue
            car_matches.append(match.center - center)

        accepted = [d for d in car_matches if d is not None]
        car_step = None
        if len(accepted) >= 2:
            median = np.median(accepted, axis=0)
            aligned = [d for d in accepted if np.linalg.norm(d - median) <= 4.0]
            if len(aligned) >= 2:
                car_step = np.median(aligned, axis=0)
                car_prior = car_step
        centers += np.array([car_prior if d is None or np.linalg.norm(d - car_prior) > 5 else d for d in car_matches])
        relative = car_step - road_step if car_step is not None and road_step is not None else None
        steps.append({
            "frame": index,
            "car_matches": len(accepted),
            "road_matches": len(road_matches),
            "road_previous_frame_centers": road_matches,
            "centers": rounded(centers),
            "car": rounded(car_step) if car_step is not None else None,
            "road": rounded(road_step) if road_step is not None else None,
            "relative": rounded(relative) if relative is not None else None,
        })
        previous_bgr, previous_gray = current_bgr, current_gray

    return {
        "description": "Adjacent-frame car patches and nearby white road-marking patches matched independently with forward/backward consistency",
        "initial_car_patches": [vars(patch) for patch in patches],
        "road_offset_y": road_offset,
        "road_yellow_gap": road_yellow_gap,
        "road_slope_y_over_x": road_slope,
        "frames": steps,
        "bins": motion_bins(steps, start, end, road_slope),
    }


def diameter(trajectory):
    return float(np.linalg.norm(trajectory[:, None, :] - trajectory[None, :, :], axis=2).max())


def measure_seam(directory):
    grayscale = {index: gray(frame_at(directory, index, 3)) for index in range(91, 105)}
    silver = {
        "rear_lamp": (ORIGINAL["silver_rear_lamp"][0], -12, 16),
        "front_wheel": (ORIGINAL["silver_front_wheel"][0], -12, 16),
    }
    tracks = {}
    for name, (patch, backward_dx, forward_dx) in silver.items():
        template = patch.extract(grayscale[95])
        positions = {95: patch.center}
        correlations = {95: 1.0}
        for indices, prior in ((range(94, 91, -1), backward_dx), (range(96, 104), forward_dx)):
            center = patch.center
            for index in indices:
                match = match_patch(grayscale[index], template, center + (prior, 0), (18, 16))
                if match is None:
                    raise ValueError(f"lost silver-car {name} near the seam at F{index}")
                center = match.center
                positions[index] = center
                correlations[index] = match.correlation
        tracks[name] = {
            "reference_patch": vars(patch),
            "frames": {
                index: {"delta": rounded(positions[index] - positions[index - 1]), "correlation": round(correlations[index], 3)}
                for index in range(93, 104)
            },
        }
    return {
        "silver_car_fixed_source_frame": 95,
        "silver_car_px_per_frame": tracks,
        "mean_adjacent_absolute_luma_difference": {
            index: round(cv2.mean(cv2.absdiff(grayscale[index], grayscale[index - 1]))[0], 3)
            for index in range(92, 105)
        },
    }


def stop_track(grayscale, start, end, patch, radius):
    template = patch.extract(grayscale[start])
    center = patch.center
    prior = np.zeros(2)
    points = [center]
    quality = [{"correlation": 1.0, "peak_margin": None}]
    for index in range(start + 1, end + 1):
        match = match_patch(grayscale[index], template, center + prior, radius)
        if match is None:
            quality.append(None)
            points.append(None)
            continue
        prior = match.center - center
        center = match.center
        quality.append({"correlation": round(match.correlation, 3), "peak_margin": round(match.margin, 3)})
        points.append(center)
    valid = all(item is not None and item["correlation"] >= 0.74 and item["peak_margin"] >= 0.055 for item in quality[1:])
    return points, quality, valid


def measure_stop(directory, start, end, car_patches, road_patches, radius):
    grayscale = {index: gray(frame_at(directory, index, 3)) for index in range(start, end + 1)}
    data = {"car": [], "road": []}
    trajectories = {"car": [], "road": []}
    for name, patches in (("car", car_patches), ("road", road_patches)):
        for patch_number, patch in enumerate(patches, 1):
            if not patch.inside():
                raise ValueError(f"{name} stop template exceeds frame: {patch}")
            points, quality, valid = stop_track(grayscale, start, end, patch, radius)
            data[name].append({
                "template": vars(patch),
                "tracked_reliably": valid,
                "frame_centers": [rounded(p) if p is not None else None for p in points],
                "quality": quality,
            })
            if valid:
                trajectories[name].append((patch_number, np.array(points) - patch.center))

    comparisons = []
    maximum = None
    for car_number, car in trajectories["car"]:
        for road_number, road in trajectories["road"]:
            relative = car - road
            drift = diameter(relative)
            maximum = drift if maximum is None else max(maximum, drift)
            comparisons.append({
                "car_patch_number": car_number,
                "road_patch_number": road_number,
                "maximum_pairwise_px": round(drift, 3),
                "end_minus_start_px": rounded(relative[-1] - relative[0]),
            })
    enough_tracks = min(len(trajectories["car"]), len(trajectories["road"])) >= 2
    enough_time = end - start >= FPS
    result = "inconclusive"
    if enough_tracks and enough_time:
        result = "within_limit" if maximum <= STOP_LIMIT else "exceeds_limit"
    grayscale_hashes = {hashlib.sha256(frame).hexdigest() for frame in grayscale.values()}
    adjacent_luma_difference = [cv2.mean(cv2.absdiff(grayscale[index], grayscale[index - 1]))[0] for index in range(start + 1, end + 1)]
    return {
        "description": "Each frame compared to the same initial car and independent nearby road patches. Maximum pairwise separation over every car-minus-road trajectory, including intermediate frames",
        "start_frame": start,
        "end_frame": end,
        "elapsed_seconds": round((end - start) / FPS, 3),
        "limit_px": STOP_LIMIT,
        "status": result,
        "worst_pairwise_px": round(maximum, 3) if maximum is not None else None,
        "distinct_decoded_grayscale_frames": len(grayscale_hashes),
        "mean_adjacent_frame_absolute_luma_difference_range": rounded([min(adjacent_luma_difference), max(adjacent_luma_difference)]),
        "comparisons": comparisons,
        "tracks": data,
    }


def parse_patch(value):
    try:
        x, y, half_width, half_height = map(int, value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("expected x,y,half_width,half_height") from error
    patch = Patch(x, y, half_width, half_height)
    if min(half_width, half_height) < 4 or not patch.inside():
        raise argparse.ArgumentTypeError("patch must fit inside the source frame and have both half sizes at least 4")
    return patch


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=Path, required=True, help="directory containing native JPEG frames")
    parser.add_argument("--output", type=Path, required=True, help="write the JSON measurement here")
    parser.add_argument("--original", action="store_true", help="measure 008R source frames 85.jpg to 95.jpg")
    parser.add_argument("--motion-start", type=int, default=95)
    parser.add_argument("--motion-end", type=int, default=215)
    parser.add_argument("--motion-car", type=parse_patch, action="append", help="initial motion patch, repeat for distinct car features")
    parser.add_argument("--road-offset", type=float, default=68)
    parser.add_argument("--road-slope", type=float, default=0.05)
    parser.add_argument("--road-yellow-gap", type=float, help="center the white-marking search this far below the detected yellow stripe; negative searches above")
    parser.add_argument("--stop-start", type=int, default=STOP_START)
    parser.add_argument("--stop-end", type=int, default=STOP_END)
    parser.add_argument("--stop-car", type=parse_patch, action="append", help="stop reference patch on car, repeat for distinct features")
    parser.add_argument("--stop-road", type=parse_patch, action="append", help="stop reference patch on a nearby physical road mark, repeat")
    parser.add_argument("--stop-search", type=int, default=48, help="max per-frame search radius in source pixels")
    parser.add_argument("--stop-only", action="store_true")
    parser.add_argument("--seam-check", action="store_true", help="track the silver car around the seam and measure luma differences")
    args = parser.parse_args()

    try:
        if args.original:
            result = measure_original(args.frames)
            indices, digits = range(85, 96), 2
        else:
            result = {"fps": FPS, "frame_size": FRAME_SIZE, "source": str(args.frames), "arguments": sys.argv[1:]}
            inputs = set()
            if not args.stop_only:
                patches = args.motion_car or [ORIGINAL[name][0] for name in ("blue_license_plate", "blue_near_headlamp", "blue_near_front_wheel")]
                if not 0 <= args.motion_start < args.motion_end <= STOP_END or len(patches) < 2:
                    raise ValueError("motion needs a nonempty interval and at least two distinct car patches")
                result["motion"] = measure_motion(args.frames, args.motion_start, args.motion_end, patches, args.road_offset, args.road_slope, args.road_yellow_gap)
                inputs.update(range(args.motion_start, args.motion_end + 1))
            if args.stop_only or args.stop_car or args.stop_road:
                if len(args.stop_car or []) < 2 or len(args.stop_road or []) < 2:
                    raise ValueError("stop needs at least two separate car and two nearby road patches")
                if not STOP_START <= args.stop_start < args.stop_end <= STOP_END or args.stop_search < 8:
                    raise ValueError("stop frames must lie in F186–215 and search radius must be at least 8 pixels")
                radius = (args.stop_search, args.stop_search // 2)
                result["stop"] = measure_stop(args.frames, args.stop_start, args.stop_end, args.stop_car, args.stop_road, radius)
                inputs.update(range(args.stop_start, args.stop_end + 1))
            if args.seam_check:
                result["seam_checks"] = measure_seam(args.frames)
                inputs.update(range(91, 105))
            indices, digits = sorted(inputs), 3
        digest = hashlib.sha256()
        for index in indices:
            name = f"{index:0{digits}d}.jpg"
            digest.update(name.encode("ascii"))
            digest.update(hashlib.sha256((args.frames / name).read_bytes()).digest())
        result["source_fingerprint"] = {
            "algorithm": "sha256 of each sorted basename concatenated with its binary sha256 digest",
            "first_frame": indices[0],
            "last_frame": indices[-1],
            "file_count": len(indices),
            "hash": digest.hexdigest(),
        }
    except ValueError as error:
        parser.error(str(error))

    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
