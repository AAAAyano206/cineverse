"""003. Geometry-only test. No inference. Needs the authorized 001 archive and both pinned schemas."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from door_source import basis
from kinematics import SHA, FUSION, require

HERE = Path(__file__).resolve().parents[1]/"research/003"


def roundtrip(local, poses, ref_x):
    local = local.astype(float)
    local -= local.mean(0)
    require(np.linalg.matrix_rank(local) == 3, "degenerate template")
    angles, centers, endpoints = [], [], []
    for row in poses:
        rotation = basis(row[3:])
        offset = np.array([-ref_x, 0, .56])
        nodes = (row[:3] + offset + local @ rotation.T).astype("f4").astype(float)
        center = nodes.mean(0)
        u, _, vt = np.linalg.svd(local.T @ (nodes - center))
        rot = vt.T @ u.T
        require(np.linalg.det(rot) > 0 and rot[:, 0] @ rotation[:, 0] > 0, "reflection or swapped ends")
        error = np.degrees(np.arccos(np.clip((np.trace(rot.T @ rotation)-1)/2, -1, 1)))
        angles.append(float(error))
        centers.append(float(np.linalg.norm(center-offset-row[:3])))
        endpoints.extend(float(np.linalg.norm(center-offset-row[:3]+d*(rot[:,0]-rotation[:,0]))) for d in (-2, 2))
    require(max(centers+endpoints) <= .001 and max(angles) <= .1, "rigid pose transfer")
    return dict(poses=len(poses), max_center_m=max(centers), max_axis_angle_deg=max(angles),
                max_virtual_end_m=max(endpoints))


def geometry(repo, motion):
    manifest = json.loads((HERE/"inputs.json").read_text())
    for name in ("graph_unified_schema.py", "physon_unified_sim.py"):
        key = "tools/physon_impact/"+name
        require(hashlib.sha256((repo/key).read_bytes()).hexdigest() == manifest["files"][key], name)
    sys.path.insert(0, str(repo/"tools/physon_impact"))
    from graph_unified_schema import make_static_layout, ch_local_centered
    from physon_unified_sim import BODY_LOCAL

    digest = hashlib.sha256(motion.read_bytes()).hexdigest()
    require(digest == SHA[FUSION+"solver/shear10001/motion.npz"], "motion")
    with np.load(motion, allow_pickle=False) as src:
        state = src["teacher"].astype(float)
        cap, total = (src[k][:, 0].astype(float) for k in ("cap", "surface"))
    poses = np.stack([state[::12, :6], state[::12, 10:16]], 1).reshape(-1, 6)
    require(poses.shape == (80, 6), "alignment")
    result = dict(motion_sha256=digest, P=list(range(0,480,12)))
    for k, template in [("vehicle", BODY_LOCAL), ("graph", ch_local_centered(make_static_layout(3968)))]:
        result[k] = roundtrip(template, poses, poses[0,0])
    # Keep the 12 original samples in order, including the last incomplete prediction interval.
    elastic = total-cap
    door = state[:,20]
    original = np.column_stack((door, cap, elastic))
    require(original.shape == (480, 33) and np.isfinite(original).all(), "damage shape")
    require(np.min(np.diff(cap, axis=0)) >= 0 and np.min(elastic) >= 0, "damage semantics")
    packed = original.reshape(40, 12, 33).copy()
    restored = packed.reshape(480, 33)
    require(np.array_equal(restored, original), "sidecar")
    result["source_only"] = dict(roof_nodes=16, samples=480, door_end_mm=door[-1]*1000,
        cap_max_mm=cap.max()*1000, total_max_mm=total.max()*1000, elastic_max_mm=elastic.max()*1000,
        max_reconstruction_m=np.abs(restored[:,1:17]+restored[:,17:]-total).max(),
        preserved_sha256=hashlib.sha256(restored.astype("<f8").tobytes()).hexdigest())
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--motion", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(geometry(args.repo.resolve(), args.motion), indent=2, allow_nan=False))
