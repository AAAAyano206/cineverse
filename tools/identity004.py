"""Verify the archived media and the recorded six-direction audit."""

import argparse
import gzip
import hashlib
import json
import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORDS = ROOT / "research/004/d"
DIRECTIONS = ("front", "rear", "left", "right", "top", "bottom")
COCKPIT = ("driver", "seat", "wheel", "console", "driver_seat_wheel_console", "handedness")


def read_json(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def verify_sources(cache, sources):
    resolved_cache = cache.resolve()
    paths = {}
    for name, item in sources.items():
        path = (resolved_cache / item["cache"]).resolve()
        if not path.is_relative_to(resolved_cache):
            raise ValueError(f"{name}: cache entry is outside the evidence directory")
        if not path.is_file() or path.stat().st_size != item["bytes"]:
            raise ValueError(f"{name}: evidence is missing or has a different length")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != item["sha256"]:
            raise ValueError(f"{name}: SHA-256 differs")
        paths[name] = path
    return paths


def frame_hashes(path):
    command = [
        "ffmpeg", "-v", "error", "-xerror", "-threads", "1", "-filter_threads", "1",
        "-i", str(path), "-map", "0:v:0", "-an", "-pix_fmt", "bgr24",
        "-c:v", "rawvideo", "-threads", "1", "-fps_mode", "passthrough",
        "-f", "framehash", "-hash", "sha256", "-",
    ]
    output = subprocess.check_output(command, text=True)
    time_base = Fraction(re.search(r"^#tb 0: (\S+)$", output, re.M)[1])
    size = re.search(r"^#dimensions 0: (\d+)x(\d+)$", output, re.M)
    rows = [line.split(",") for line in output.splitlines() if not line.startswith("#")]
    return (
        tuple(map(int, size.groups())),
        [(int(row[2]) * time_base, row[-1].strip()) for row in rows],
    )


def verify_stills(paths, sources):
    receipt = read_json(paths["r115-run"])["views"]
    still_ids = [f"r115-{index:02d}" for index in range(1, 7)]
    if [row["i"] for row in receipt] != list(range(1, 7)):
        raise ValueError("R115: unexpected still order")
    expected = [sources[still]["sha256"] for still in still_ids]
    if [row["output"] for row in receipt] != expected or len(set(expected)) != 6:
        raise ValueError("R115: stills differ from the production receipt")
    still_sizes = [frame_hashes(paths[still])[0] for still in still_ids]
    if still_sizes != [(1536, 1024)] * 6:
        raise ValueError("R115: unexpected still dimensions")
    return {"still_receipts_matching": 6, "width": 1536, "height": 1024}


def verify_video(path, width, height):
    size, frames = frame_hashes(path)
    expected_pts = [Fraction(index, 120) for index in range(480)]
    if size != (width, height) or [row[0] for row in frames] != expected_pts:
        raise ValueError(f"{path.name}: unexpected dimensions or presentation schedule")
    actual = [row[1] for row in frames]
    if len(set(actual)) != 480:
        raise ValueError(f"{path.name}: repeated decoded frames")
    return actual


def verify_ba46(paths, sources):
    receipt = read_json(paths["ba46-manifest"])[0]
    if receipt["sha256"] != sources["ba46-orbit"]["sha256"]:
        raise ValueError("BA46: orbit bytes differ from the capture receipt")
    decoded = verify_video(paths["ba46-orbit"], 960, 720)
    historical = read_json(paths["ba46-frames"])
    if [row["i"] for row in historical] != list(range(480)):
        raise ValueError("BA46: frame receipt is out of order")
    if decoded != [row["decoded_bgr_sha256"] for row in historical]:
        raise ValueError("BA46: decoded BGR bytes differ from the frame receipt")
    capture = read_json(paths["ba46-capture"])
    count = read_json(paths["ba46-capture-evidence"])["indexed_paired_rgb_poses"]
    if count != 214 or len(capture) != count or any(len(row) != 4 for row in capture.values()):
        raise ValueError("BA46: capture index is incomplete")
    crane = read_json(paths["ba46-crane-render"])
    if crane["key"] != "ba46" or crane["target"] != "crane" or crane["proxy"] <= 0:
        raise ValueError("BA46: high-angle proxy provenance differs")
    return {
        "decoded_bgr_receipts_matching": 480,
        "capture_groups": count,
        "indexed_files": count * 4,
        "crane_proxy_count_per_instance": crane["proxy"],
    }


def orbit_coverage():
    # The orbit uses capture coordinates. parts.py rotates their X/Z axes
    # into the measured body axes before labeling left and front.
    heading = math.degrees(0.1368 - math.atan2(0.13637, 0.99066))
    azimuth = [index * 360 / 480 + heading for index in range(480)]
    elevation = math.degrees(math.atan(0.242))
    result = {}
    for name, axis in zip(("front", "left", "rear", "right"), (0, 90, 180, 270), strict=True):
        differences = [abs((angle - axis + 180) % 360 - 180) for angle in azimuth]
        index = min(range(480), key=differences.__getitem__)
        result[name] = {"closest_frame": index, "azimuth_offset_deg": round(differences[index], 6)}
    result["top"] = {"axis_offset_deg": round(90 - elevation, 3), "frames_within_30_deg": 0}
    result["bottom"] = {"axis_offset_deg": round(90 + elevation, 3), "frames_within_30_deg": 0}
    result["elevation_deg"] = round(elevation, 3)
    return result


def assess(asset, records, sources):
    """Require visual witnesses instead of promoting camera labels or proxies."""
    failures = []
    used = set()
    for direction in DIRECTIONS:
        row = records["directions"].get(direction, {"state": "missing"})
        source = sources.get(row.get("source"), {})
        witness = row.get("source"), row.get("locator")
        if row["state"] != "readable":
            failures.append(f"{direction}:{row['state']}")
        elif source.get("asset") != asset or row.get("locator") is None:
            failures.append(f"{direction}:unbound")
        elif source.get("kind") != "pixels" or row.get("face") != direction:
            failures.append(f"{direction}:unconfirmed")
        elif witness in used:
            failures.append(f"{direction}:duplicate")
        else:
            used.add(witness)

    for anchor in COCKPIT:
        row = records["cockpit"].get(anchor, {"state": "missing"})
        source = sources.get(row.get("source"), {})
        if row["state"] != "readable":
            failures.append(f"{anchor}:{row['state']}")
        elif source.get("asset") != asset or source.get("kind") != "pixels" or row.get("locator") is None:
            failures.append(f"{anchor}:unbound")
        elif anchor == "handedness" and row.get("side") not in ("left", "right"):
            failures.append("handedness:unknown")

    continuity = records["continuity"]
    if continuity["state"] != "sampled-readable":
        failures.append(f"continuity:{continuity['state']}")
    elif not continuity.get("orientation") or any(
        row["visible_end"] != row["expected"] for row in continuity["orientation"]
    ):
        failures.append("continuity:end-mismatch")
    return {"admitted": not failures, "first_blocker": failures[0] if failures else None, "blockers": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / ".local/004/d")
    args = parser.parse_args()
    catalog = read_json(RECORDS / "sources.json")
    sources = catalog["files"]
    records = read_json(RECORDS / "observations.json")
    paths = verify_sources(args.cache, sources)
    r115 = verify_stills(paths, sources)
    if sources["r115-03"]["sha256"] not in paths["r115-p26-engine"].read_text(encoding="utf-8"):
        raise ValueError("R115: the fixed-side clip points to a different inherited still")
    if sources["r115-p26"]["sha256"] not in paths["r115-recheck"].read_text(encoding="utf-8"):
        raise ValueError("R115: the fixed-side presentation does not match the review receipt")
    verify_video(paths["r115-p26"], 1280, 720)
    r115["p26_unique_frames"] = 480
    ba46 = verify_ba46(paths, sources)
    coverage = orbit_coverage()
    for direction in DIRECTIONS[:4]:
        if records["BA46"]["directions"][direction]["locator"] != coverage[direction]["closest_frame"]:
            raise ValueError(f"BA46: {direction} review frame is not the frozen closest frame")
    print(json.dumps({
        "revision": catalog["revision"],
        "verified_files": len(paths),
        "verified_bytes": sum(item["bytes"] for item in sources.values()),
        "R115": r115 | assess("R115", records["R115"], sources),
        "BA46": ba46 | assess("BA46", records["BA46"], sources),
        "BA46_orbit_camera_only": coverage,
    }, indent=2))


if __name__ == "__main__":
    main()
