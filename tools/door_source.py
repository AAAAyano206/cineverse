"""Rebuild the small projected tracks for 001b from authorized local inputs."""
import argparse
import hashlib
import itertools
import json
import math
import runpy
from pathlib import Path

import numpy as np

from kinematics import COUPLED, FUSION, SHA, recorded_view, require

PUBLIC = Path(__file__).resolve().parents[1] / "research/001b/tracks.json"
IDENTITY = "57d49fb91996e79482c4fe8368361959aa9e19aba5d9abd589c2f31e62b1ed3d"
FIELD = "b8ba464216e334da445ecce01b71ed243d4b316a56cb378f684ca2120a31a9d9"


def basis(angles):
    yaw, pitch, roll = angles
    forward = np.array([math.cos(yaw)*math.cos(pitch), math.sin(yaw)*math.cos(pitch), math.sin(pitch)])
    side = np.array([-math.sin(yaw), math.cos(yaw), 0.])
    left = side*math.cos(roll) + np.cross(forward, side)*math.sin(roll)
    return np.column_stack((forward, left, np.cross(forward, left)))


def rebuild(root, field):
    archive = FUSION + "solver/shear10001/motion.npz"
    for name in [archive, FUSION+"memory.json", COUPLED+"code/camera.py", COUPLED+"inputs/camera.npz"]:
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == SHA[name], name)
    require(hashlib.sha256((root / FUSION / "identity.py").read_bytes()).hexdigest() == IDENTITY, "identity")
    require(hashlib.sha256(field.read_bytes()).hexdigest() == FIELD, "field")
    memory = json.loads((root / FUSION / "memory.json").read_text())
    require(memory["trajectory"] == SHA[archive] and memory["delay"] == 0, "clock")
    with np.load(root / archive, allow_pickle=False) as motion:
        state = motion["teacher"].astype(float)
    with np.load(root / COUPLED / "inputs/camera.npz", allow_pickle=False) as cameras:
        path = cameras["path"]
    # Only the pinned camera formula runs. The field and selection code are never executed.
    camera = runpy.run_path(str(root / COUPLED / "code/camera.py"))["project"]
    door = [e for e in memory["events"] if e["kind"] == "door"]
    require(len(door) == 14, "door count")
    boxes = np.array(list(itertools.product((-2.20, 2.20), (-.93, .93), (-.60, .90))))
    offset = np.array([0., 0., .56])
    windows = []
    for token in sorted({e["token"] for e in door}):
        events = [e for e in memory["events"] if e["token"] == token]
        a, b = events[0]["window"]
        require(all(e["window"] == [a, b] and e["kind"] in ("door", "roof") for e in events), "window")
        parts = sorted([e for e in events if e["kind"] == "door"], key=lambda e: e["node"])
        centers = [{"node": e["node"], "xy": e["xy"], "weight": e["weight"]} for e in parts]
        roof = [[*e["xy"], e["weight"]] for e in events if e["kind"] == "roof"]
        rows = []
        for p in range(5*a, 5*b):
            eye, _, lens = camera(p, path)
            view = recorded_view(p, path, eye)
            s = state[p]

            def project(world):
                q = (world @ view[:3, :3].T + view[:3, 3]) @ lens.T
                require(np.all(q[..., 2] > 0), "behind camera")
                return q[..., :2] / q[..., 2:] * [42/1536, 24/864] - .5

            other = project(boxes @ basis(s[13:16]).T + s[10:13] + offset)
            xy = []
            for e in parts:
                require(e["sample_frame"] == 5*a and e["phase"] == "frozen" and
                        abs(e["frozen_m"] - s[20]) < 1e-8, "door state")
                point = np.array(e["panel_point_m"]) - offset
                point[1] -= e["frozen_m"] * (1. if e["node"] == 1 else .65)
                cell = project(s[:3] + offset + basis(s[3:6]) @ point)
                if p == e["sample_frame"]:
                    require(math.dist(cell, e["xy"]) < 1e-7, "original anchor")
                xy.append(cell.tolist())
            rows.append([p, *other.min(axis=0), *other.max(axis=0), *xy])
        windows.append(dict(token=token, window=[a, b], door=centers, roof=roof, rows=rows))
    return windows


def rounded(data):
    # 1e-8 cells is much finer than the gap to any rounding or kernel threshold here.
    return json.loads(json.dumps(data, allow_nan=False), parse_float=lambda v: round(float(v), 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="archive research directory")
    parser.add_argument("--field", type=Path, help="separately stored worker/field.py")
    parser.add_argument("--export", type=Path, help="create a separate, new JSON file")
    args = parser.parse_args()
    tracks = rounded(rebuild(args.source, args.field or args.source / COUPLED / "worker/field.py"))
    if args.export:
        with args.export.open("x", encoding="utf-8") as stream:
            stream.write("[\n" + ",\n".join(json.dumps(w, allow_nan=False) for w in tracks) + "\n]\n")
    else:
        require(tracks == json.loads(PUBLIC.read_text()), "track mismatch")
        print("14 个门点、银车包围盒和同窗顶框与公开表一致")


if __name__ == "__main__":
    main()
