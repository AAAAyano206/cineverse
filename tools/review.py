"""Build local-only synchronized review media from the frozen four-second exports."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np

from audit import FIVE, FUSION, COUPLED, file_hash, media

RECEIPT = Path(__file__).resolve().parents[1] / "research/001/media.json"
SELECTION = ("union", "c2", "d2", "e2")
WINDOW = (55, 56, 57, 60, 62, 74, 95)


def tile(image, label, width, crop=False):
    height, original_width = image.shape[:2]
    if crop:
        image = image[int(height * .05):int(height * .80),
                      int(original_width * .14):int(original_width * .80)]
    height = round(width * image.shape[0] / image.shape[1])
    resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
    if not crop:
        # Preserve the full frame and aspect ratio. Fit both source formats in a 16:9 cell.
        target = round(width * 9 / 16)
        if height > target:
            fitted = round(width * target / height)
            resized = cv2.resize(image, (fitted, target), interpolation=cv2.INTER_AREA)
            margin = (width - fitted) // 2
            resized = cv2.copyMakeBorder(resized, 0, 0, margin, width - fitted - margin, 0)
    else:
        resized = cv2.copyMakeBorder(resized, 0, round(width * .66) - height, 0, 0, 0)
    band = np.full((30, width, 3), (35, 27, 20), dtype=np.uint8)
    cv2.putText(band, label, (10, 21), cv2.FONT_HERSHEY_SIMPLEX, .56, (240, 227, 198), 1, cv2.LINE_AA)
    return np.vstack((band, resized))


def write_movie(path, inputs):
    args = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
        "-s", "1408x852", "-r", "24", "-i", "-", "-an", "-c:v", "libx264",
        "-threads", "3", "-crf", "15", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path),
    ]
    with ExitStack() as stack:
        videos = {}
        for name in SELECTION:
            video = cv2.VideoCapture(str(inputs[name]))
            stack.callback(video.release)
            videos[name] = video
        process = stack.enter_context(subprocess.Popen(args, stdin=subprocess.PIPE))
        with process.stdin:
            for i in range(96):
                cells = []
                for name, video in videos.items():
                    ok, frame = video.read()
                    if not ok:
                        raise ValueError(f"short clip at {name} F{i}")
                    cells.append(tile(frame, f"{name.upper()}   F{i:02d}    {i / 24:.3f} s", 704))
                grid = np.vstack((np.hstack(cells[:2]), np.hstack(cells[2:])))
                process.stdin.write(grid.tobytes())
        if process.wait():
            raise RuntimeError("comparison encoding failed")


def build(root, output):
    audit = json.loads(RECEIPT.read_text())
    output.mkdir(exist_ok=True, parents=True)
    clips = {"union": FUSION / "union.mp4", "street": FIVE / "street.mp4"}
    for route in "cde":
        for seed in range(1, 4):
            name = f"{route}{seed}"
            clips[name] = FIVE / name / "normal.mp4"
    rows, endpoints = [], []
    for name, relative in clips.items():
        expected = (audit["guides"][relative.name] if name in ("union", "street")
                    else audit["pairs"][name]["normal"])
        if file_hash(root / relative) != expected["sha256"]:
            raise ValueError(f"input changed: {relative}")
        video = cv2.VideoCapture(str(root / relative))
        cells, dense = [], []
        try:
            for i in range(96):
                ok, frame = video.read()
                if not ok:
                    raise ValueError(f"short clip at {name} F{i}")
                label = f"{name.upper()}   F{i:02d}"
                if name == "union" and i in (0, 95):
                    endpoints.append(tile(frame, label, 704))
                if i in WINDOW:
                    cells.append(tile(frame, label, 272, crop=True))
                if 55 <= i <= 74:
                    dense.append(tile(frame, label, 360, crop=True))
        finally:
            video.release()
        rows.append(np.hstack(cells))
        sheet = np.vstack([np.hstack(dense[j:j + 5]) for j in range(0, 20, 5)])
        save(output / f"{name}.jpg", sheet)
    save(output / "window.jpg", np.vstack(rows))
    normal = output / "comparison.mp4"
    slow = output / "comparison-slow.mp4"
    write_movie(normal, {name: root / clips[name] for name in SELECTION})
    subprocess.run([
        "ffmpeg", "-loglevel", "error", "-nostdin", "-y", "-i", str(normal),
        "-c:v", "copy", "-bsf:v", "setts=pts=PTS*5:dts=DTS*5:duration=DURATION*5",
        "-movflags", "+faststart", str(slow),
    ], check=True)
    a, pts, packets, pixels = media(normal, count=96, fps=24, size=(1408, 852), compare=True)
    b, times, data, frames = media(slow, count=96, fps=Fraction(24, 5), size=(1408, 852), compare=True)
    if not (a.get("media_contract") and b.get("media_contract") and packets == data
            and pixels == frames and times == [5 * t for t in pts]):
        raise ValueError("review clocks or content differ")
    stills = []
    for name in ("hero", "landing"):
        path = root / COUPLED / "inputs" / f"{name}.png"
        if file_hash(path) != audit["input_hashes"][path.name]["observed_sha256"]:
            raise ValueError(f"input changed: {name}")
        stills.append(tile(cv2.imread(str(path)), name.upper(), 704))
    save(output / "endpoints.jpg", np.vstack((np.hstack(stills), np.hstack(endpoints))))


def save(path, frame):
    if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise OSError(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path(".local/review"))
    args = parser.parse_args()
    build(args.root, args.output)
