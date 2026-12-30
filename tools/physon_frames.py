"""Offline, frame-indexed contact sheets for the two pinned 5024 clips. No network or submission."""
import argparse
from fractions import Fraction
from pathlib import Path
import json
import hashlib
import subprocess
import cv2
import numpy as np
from audit import media, probe, file_hash

SOURCES = {
    "physon5024_white_input_ref.mp4": ("f21d0a14cd63ac68167b42be3b793f88e94fa277dca1755e95cd5fb2b7c6057a", 144),
    "h3_5024_white_w2_plain.mp4": ("c1610848ea1e348d10db731bae5da70f5ba7c0a125c93b2e95cb3a30acd38acb", 158)
}


def extract(src, dest, label):
    digest, count = SOURCES[src.name]
    if file_hash(src) != digest:
        raise ValueError("clip changed")
    data = probe(src, "-select_streams", "v:0", "-show_streams", "-show_frames", "-show_entries",
                 "stream=width,height,time_base:frame=pts")
    stream, = data["streams"]
    tb = Fraction(stream["time_base"])
    times = [tb*int(f["pts"]) for f in data["frames"]]
    if times != [Fraction(i, 24) for i in range(count)]:
        raise ValueError("media clock changed")
    cap = cv2.VideoCapture(str(src))
    seen, copies = set(), {}
    try:
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("decoder")
            seen.add(hashlib.sha256(frame.tobytes()).digest())
            if i <= 72 or i in (84, 96, 108, 120, 132, 143, count-1):
                copies[i] = frame
    finally:
        cap.release()
    def sheet(indices, name, zoom):
        cells = []
        for i in indices:
            im = copies[i]
            h, w = im.shape[:2]
            if zoom:
                im = im[round(.24*h):round(.71*h), round(.16*w):round(.92*w)]
            scale = min(530/im.shape[1], 228/im.shape[0])
            small = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            pane = np.full((260, 540, 3), (38, 28, 16), np.uint8)
            x = (540-small.shape[1])//2
            pane[27:27+small.shape[0], x:x+small.shape[1]] = small
            cv2.putText(pane, f"{label}    F{i:03d}    {i/24:.3f} s", (9, 19),
                        cv2.FONT_HERSHEY_SIMPLEX, .54, (247, 222, 197), 1, cv2.LINE_AA)
            cells.append(pane)
        while len(cells)%3:
            cells.append(np.zeros_like(cells[0]))
        mosaic = np.vstack([np.hstack(cells[i:i+3]) for i in range(0,len(cells),3)])
        if not cv2.imwrite(str(dest/f"{label}_{name}.jpg"), mosaic, [cv2.IMWRITE_JPEG_QUALITY, 96]):
            raise OSError("write failed")
    sheet(sorted(set([0,12,24,36,48,60,72,84,96,108,120,132,143,count-1])), "overview", False)
    for start, end in ((0,18),(18,36),(36,54),(54,73)):
        sheet(range(start,end),f"{start:02d}",True)
    return dict(sha256=digest, frames=count, fps=24, last_pts=str(times[-1]),
                unique_decoded=len(seen), width=stream["width"], height=stream["height"])


def compare(base, dest):
    """A local diagnostic of the shared six seconds. Preserve the sources and their clocks."""
    normal, slow = dest/"physon-5024.mp4", dest/"physon-5024-slow.mp4"
    left, right = [str(base/name) for name in SOURCES]
    common = ["ffmpeg", "-nostdin", "-loglevel", "error", "-n"]
    subprocess.run(common + [
        "-threads", "1", "-i", left, "-threads", "1", "-i", right, "-filter_complex_threads", "1",
        "-filter_complex", "[0:v]scale=896:504,pad=896:512:0:4,setsar=1[l];[1:v]scale=896:512,setsar=1[r];"
        "[l][r]hstack=inputs=2:shortest=1[out]", "-map", "[out]", "-frames:v", "144", "-an",
        "-c:v", "libx264", "-threads", "2", "-pix_fmt", "yuv420p", "-crf", "15",
        "-movflags", "+faststart", str(normal)], check=True)
    subprocess.run(common + ["-i", str(normal), "-map", "0:v", "-an", "-c:v", "copy", "-bsf:v",
        "setts=pts=5*PTS:dts=5*DTS:duration=5*DURATION", "-movflags", "+faststart", str(slow)], check=True)
    a, b = [media(f, count=144, fps=r, size=(1792,512), compare=True)
            for f, r in ((normal,24),(slow,Fraction(24,5)))]
    if not (a[0]["media_contract"] and b[0]["media_contract"] and a[2:] == b[2:]
            and b[1] == [5*t for t in a[1]]):
        raise ValueError("diagnostic timing or frame mismatch")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--labels", nargs=2, required=True)
    p.add_argument("--comparison", action="store_true", help="make the unblinded local diagnostics too")
    a = p.parse_args()
    if not all(v.isalnum() for v in a.labels) or len(set(a.labels)) != 2:
        p.error("two distinct anonymous alphanumeric identifiers required")
    a.out.mkdir(exist_ok=False, parents=True)
    base = a.repo/"docs/assets/physon_graph_unified"
    result = {v:extract(base/name, a.out, v) for v,name in zip(a.labels,SOURCES)}
    if a.comparison:
        compare(base, a.out)
    print(json.dumps(result,indent=2))
