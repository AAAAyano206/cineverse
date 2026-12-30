"""Check the left panel's nominal viewing direction. Positive does not prove visibility."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import runpy

from door_tracking import load
from kinematics import COUPLED, FUSION, SHA, recorded_view, require

TABLE = Path(__file__).resolve().parents[1] / "research/001d/facing.csv"
TABLE_SHA = "afa58e841048407923ce22ec34bcb7a648cb201de43cd7b5dd381072c7bc1548"
HEADER = ["token", "node", "P", "ray_m", "local_y_m", "world_cos"]


def rebuild(root):
    import numpy as np
    from door_source import basis
    motion = FUSION + "solver/shear10001/motion.npz"
    for name in (motion, FUSION+"memory.json", COUPLED+"code/camera.py", COUPLED+"inputs/camera.npz"):
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == SHA[name], name)
    with np.load(root / motion, allow_pickle=False) as data:
        state = data["teacher"].astype(float)
    with np.load(root / COUPLED / "inputs/camera.npz", allow_pickle=False) as inputs:
        track = inputs["path"]
    camera = runpy.run_path(str(root / COUPLED / "code/camera.py"))["project"]
    events = json.loads((root / FUSION / "memory.json").read_text())["events"]
    door = {(e["token"], e["node"]): e for e in events if e["kind"] == "door"}
    result = []
    for w in load():
        t = w["token"]
        for p, *data in w["rows"]:
            s = state[p]
            eye, _, k = camera(p, track)
            view = recorded_view(p, track, eye)
            rot = basis(s[3:6])
            center = s[:3] + [0., 0., .56]
            camera_local = np.linalg.solve(rot, eye-center)
            normal = np.cross(rot[:, 2], rot[:, 0])
            for part, target in zip(w["door"], data[4:], strict=True):
                n = part["node"]
                event = door[t, n]
                point = np.array(event["panel_point_m"]) - [0., 0., .56]
                point[1] -= event["frozen_m"] * (1. if n == 1 else .65)
                world = center + rot @ point
                q = k @ (view[:3, :3] @ world + view[:3, 3])
                xy = q[:2] / q[2] * [42/1536, 24/864] - .5
                require(q[2] > 0 and math.dist(target, xy) < 1e-7, "projection")
                ray = eye-world
                length = np.linalg.norm(ray)
                cosine = float(normal @ (ray/length))
                local_y = camera_local[1]-point[1]
                require(abs(cosine - local_y/length) < 1e-7 and
                        abs(float((-normal) @ (ray/length)) + local_y/length) < 1e-7, "sign")
                result.append([str(t), str(n), str(p), f"{length:.10f}", f"{local_y:.10f}", f"{cosine:.10f}"])
    return result


def read_facing():
    raw = TABLE.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == TABLE_SHA, "frozen facing table changed")
    header, *rows = csv.reader(raw.decode("ascii").splitlines())
    require(header == HEADER, "header")
    return rows


def audit(rows, verbose=True):
    expected = [(w["token"], d["node"], r[0]) for w in load() for r in w["rows"] for d in w["door"]]
    require(len(rows) == len(expected) == 235, "incomplete")
    groups = defaultdict(list)
    for row, key in zip(rows, expected, strict=True):
        require(tuple(map(int, row[:3])) == key, "token/node/P mismatch")
        length, delta, cosine = map(float, row[3:])
        require(math.isfinite(length) and length > 0 and -1 <= cosine <= 1 and
                abs(delta/length-cosine) < 1e-7, "ray or sign mismatch")
        groups[key[0]].append((key[1], key[2], cosine))
    blocked = []
    for token, entries in groups.items():
        cosines = [c for _, _, c in entries]
        if min(cosines) <= .1:
            blocked.append(token)
        if not verbose:
            continue
        print(f"T{token}: {min(cosines):.6f} to {max(cosines):.6f}, n={len(entries)}")
        for label, pred in (("nonpositive", lambda v: v <= 0), ("sensitive", lambda v: abs(v) <= .1)):
            hits = [(n, p) for n, p, c in entries if pred(c)]
            print(label, len(hits), "guide", sum(p % 5 == 0 for n, p in hits),
                  "between", sum(p % 5 != 0 for n, p in hits),
                  {n: [p for node, p in hits if node == n] for n in sorted({n for n, _ in hits})})
    if verbose:
        print("hold", blocked)
    return blocked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="authorized snapshot research directory")
    parser.add_argument("--export", type=Path, help="new CSV path, requires --source")
    parser.add_argument("--require-facing", action="store_true")
    args = parser.parse_args()
    if args.export and not args.source:
        parser.error("--export requires --source")
    if args.export:
        rows = rebuild(args.source)
        held = audit(rows)
        with args.export.open("x", newline="") as stream:
            csv.writer(stream, lineterminator="\n").writerows([HEADER, *rows])
    else:
        rows = read_facing()
        held = audit(rows)
        if args.source:
            require(rows == rebuild(args.source), "source mismatch")
    return int(args.require_facing and bool(held))


if __name__ == "__main__":
    raise SystemExit(main())
