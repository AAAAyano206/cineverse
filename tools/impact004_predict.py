"""Seal 004-A u_main and constant-velocity predictions without running the reference."""

import argparse
from itertools import product
from pathlib import Path
import platform
import sys
import time

from impact004_common import (
    BUMPER_HALF, BUMPER_OFFSETS, CHASSIS_HALF, DESIGN_SHA, HALF_WIDTH, OVERLAP_M,
    PARTS, PREDICTION_HZ, RADIUS, REPLAY, SPEEDS, WHEEL_OFFSETS, WINDOW_S,
    case_runs, check_design, np, origins, read_json, sha, write_json,
)
from physon_vehicle import (
    IMPACT, MANIFEST, SOURCES, UPSTREAM_COMMIT, WEIGHT, WEIGHT_SHA,
    build_scene, load_checkpoint, rollout, torch, verified_bytes,
)

BOX_AXES = np.eye(3)
ANGLES = np.arange(32) * np.pi / 16
WHEEL_RING = RADIUS * np.column_stack((np.cos(ANGLES), np.zeros_like(ANGLES), np.sin(ANGLES)))
WHEEL_VERTICES = np.concatenate((WHEEL_RING + [0., -HALF_WIDTH, 0.],
                                 WHEEL_RING + [0., HALF_WIDTH, 0.]))
# Only half the directions are needed because the sign of a separating axis is arbitrary.
WHEEL_EDGE = np.diff(WHEEL_RING[:17], axis=0)
WHEEL_END_AXES = (WHEEL_RING[:16] + WHEEL_RING[1:17]) / 2
LOCAL_AXES = {
    "box": (BOX_AXES, BOX_AXES),
    "wheel": (np.vstack((BOX_AXES[1], WHEEL_END_AXES)), np.vstack((BOX_AXES[1], WHEEL_EDGE))),
}
SIGNS = np.array(list(product((-1., 1.), repeat=3)))
LOCAL_VERTICES = (SIGNS * CHASSIS_HALF, *([SIGNS * BUMPER_HALF] * 8), *([WHEEL_VERTICES] * 4))
PART_SHAPES = ("box",) * 9 + ("wheel",) * 4


def part_centers(position, local, scene):
    points = position.reshape(len(position), 2, -1, 3).astype(np.float64)
    body = points[:, :, :48]
    body_local = local[:48]
    centered = body - body.mean(axis=2, keepdims=True)
    covariance = (body_local - body_local.mean(axis=0)).T @ centered
    u, _, vh = np.linalg.svd(covariance)
    rotation = vh.swapaxes(-1, -2) @ u.swapaxes(-1, -2)
    if np.any(np.linalg.det(rotation) <= 0):
        raise ValueError("reflected body basis")
    body_origin = body.mean(axis=2) - (rotation @ body_local.mean(axis=0)[:, None])[..., 0]
    wheels = position[:, scene["wheel_groups"]].reshape(len(position), 2, 4, 8, 3).mean(axis=3)
    centers = np.concatenate((body_origin[:, :, None], points[:, :, 48:56], wheels), axis=2)
    return centers, rotation


def signed_projection_gap(vertices_a, vertices_b, face_a, edges_a, face_b, edges_b):
    """Maximum SAT projection gap. Negative means the tested convex parts overlap."""
    cross_axes = np.cross(edges_a[:, None, :], edges_b[None, :, :]).reshape(-1, 3)
    axes = np.concatenate((face_a, face_b, cross_axes))
    norms = np.linalg.norm(axes, axis=1)
    keep = norms > 1e-10
    axes = axes[keep] / norms[keep, None]
    a, b = vertices_a @ axes.T, vertices_b @ axes.T
    return float(np.maximum(b.min(axis=0) - a.max(axis=0), a.min(axis=0) - b.max(axis=0)).max())


def contact_frame(centers, rotation):
    volumes, axes, bounds = [], [], []
    for car in range(2):
        basis = rotation[car].T
        parts = [vertices @ basis + center for vertices, center in zip(LOCAL_VERTICES, centers[car])]
        volumes.append(parts)
        axes.append({name: (faces @ basis, edges @ basis) for name, (faces, edges) in LOCAL_AXES.items()})
        bounds.append((np.array([part.min(axis=0) for part in parts]), np.array([part.max(axis=0) for part in parts])))
    (a_lo, a_hi), (b_lo, b_hi) = bounds
    broad_overlap = ((a_hi[:, None, :] >= b_lo[None, :, :]) &
                     (b_hi[None, :, :] >= a_lo[:, None, :])).all(axis=2)
    pairs, max_overlap = [], 0.
    for a, b in np.argwhere(broad_overlap):
        gap = signed_projection_gap(volumes[0][a], volumes[1][b],
                                    *axes[0][PART_SHAPES[a]], *axes[1][PART_SHAPES[b]])
        max_overlap = max(max_overlap, -gap)
        if gap <= -OVERLAP_M:
            pairs.append((PARTS[a], PARTS[b]))
    return pairs, max_overlap


def geometry_track(position, local, scene, offset):
    centers, rotations = part_centers(position, local, scene)
    expected = origins(offset)[:, None, :] + np.array(((0., 0., 0.), *BUMPER_OFFSETS, *WHEEL_OFFSETS))
    if not np.allclose(centers[0], expected, rtol=0., atol=3e-6):
        raise ValueError("prediction P0 body or contact parts differ from the fixed initial geometry")
    if not np.allclose(rotations[0], np.eye(3), rtol=0., atol=1e-6):
        raise ValueError("prediction P0 attitude is not the fixed initial attitude")

    rows, first_index = [], None
    for i, (poses, rotation) in enumerate(zip(centers, rotations)):
        pairs, overlap = contact_frame(poses, rotation)
        if first_index is None and pairs:
            first_index = i
        rows.append({
            "native_sample": i, "t_s": i / PREDICTION_HZ, "chassis_xyz_m": poses[:, 0].tolist(),
            "part_pair_count": len(pairs), "first_pair": pairs[0] if pairs else None,
            "max_axis_overlap_m": overlap,
        })
    if rows[0]["part_pair_count"]:
        raise ValueError("cross-car overlap at P0")
    return {
        "contact": first_index is not None,
        "first_t_s": first_index / PREDICTION_HZ if first_index is not None else None,
        "first_pair": rows[first_index]["first_pair"] if first_index is not None else None,
        "track": rows,
    }


def predictor(repo):
    manifest = read_json(MANIFEST)
    if manifest["revision"] != UPSTREAM_COMMIT or manifest["files"][WEIGHT.as_posix()] != WEIGHT_SHA:
        raise ValueError("003 manifest changed")
    for path in SOURCES:
        verified_bytes(repo / path, manifest["files"][path.as_posix()], path.name)
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(repo / IMPACT))
    from physon_unified_sim import TEMPLATE
    from unified_physon_data import make_unified_features
    from unified_physon_model import UnifiedPhysonWorldModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = load_checkpoint(repo)
    cfg = checkpoint["config"]
    if cfg["dt"] != 1 / PREDICTION_HZ:
        raise ValueError("checkpoint native sample rate differs from the frozen design")
    kwargs = ("h", "hidden", "node_dim", "feat_dim", "oracle_dim", "n_obj", "local_bound", "dt",
              "ostate_dim", "ctrl_dim", "n_total", "use_ctrl")
    model = UnifiedPhysonWorldModel(
        **{key: cfg[key] for key in kwargs}, wheel_groups=checkpoint["wg"].tolist()).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if (not np.array_equal(checkpoint["wg"], TEMPLATE["wheel_groups"])
            or not np.array_equal(model.wg.numpy(), TEMPLATE["wheel_groups"])):
        raise ValueError("checkpoint wheel groups differ from template")
    scene, _ = build_scene(TEMPLATE, checkpoint, cfg)
    local = TEMPLATE["P_loc"]
    if (not np.allclose(local[48:56], BUMPER_OFFSETS, atol=1e-9, rtol=0)
            or not np.allclose(local[56:].reshape(4, 8, 3).mean(axis=1), WHEEL_OFFSETS, atol=1e-9, rtol=0)):
        raise ValueError("frozen collider offsets differ from template nodes")
    return model, make_unified_features, scene, cfg, local


def run(directory, repo):
    check_design()
    model, features, scene, cfg, local = predictor(repo)
    speeds, headings = np.array(SPEEDS), np.array([[1., 0., 0.], [1., 0., 0.]])
    n_samples = PREDICTION_HZ * WINDOW_S + 1
    cases, started, cpu_started = {}, time.monotonic(), time.process_time()
    for name, offset in case_runs(directory, "model"):
        p0 = (origins(offset)[:, None, :] + local[None, :, :]).reshape(-1, 3)
        scene["z_body0_mean"] = p0.astype(np.float32)[np.stack(scene["body_idx"]), 2].mean(axis=1)
        receipt, states = rollout(model, features, scene, cfg, p0, speeds, headings, RADIUS, None)
        if not receipt["finite"] or receipt["native_samples_including_p0"] != n_samples:
            raise ValueError(f"{name} has an invalid or incomplete prediction")
        times = np.arange(n_samples) / PREDICTION_HZ
        velocity = (speeds[:, None] * headings)[scene["car_ids"]]
        cv = p0 + times[:, None, None] * velocity
        umain = geometry_track(states["positions"], local, scene, offset)
        cv_track = geometry_track(cv, local, scene, offset)
        umain.update({
            "broken_count_by_sample": states["broken"].sum(axis=1).tolist(),
            "max_damage_by_sample": states["damage"].max(axis=1).tolist(),
            "rollout": receipt,
        })
        cases[name] = {"offset_m": offset, "u_main": umain, "constant_velocity": cv_track}
    replay_same = cases[REPLAY[0]] == cases["A05_replay"]
    report = {
        "design_sha256": DESIGN_SHA, "prediction_hz": PREDICTION_HZ,
        "upstream_revision": UPSTREAM_COMMIT, "checkpoint_sha256": WEIGHT_SHA,
        "resources": {"runs": len(cases), "threads": 1, "cpu_s": time.process_time() - cpu_started,
                      "wall_s": time.monotonic() - started, "python": platform.python_version(),
                      "numpy": np.__version__, "torch": torch.__version__},
        "a05_replay_exact": replay_same, "cases": cases,
    }
    if not replay_same:
        raise ValueError("A05 prediction replay changed")
    predictions = directory / "predictions.json"
    write_json(predictions, report)
    write_json(directory / "prediction_seal.json", {
        "design_sha256": DESIGN_SHA, "prediction_sha256": sha(predictions),
        "sealed_unix_ns": time.time_ns(), "cases": list(cases),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    run(args.run_dir, args.repo.resolve())
