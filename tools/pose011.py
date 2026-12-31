"""Recover rigid poses from the pinned Cineverse 003 blue-car nodes for 011."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / ".local/011/pose"
NATIVE_SAMPLE_COUNT = 41
SWEEP_STEP_DEG = 3
POSITION_LIMIT_M = 0.001
ANGLE_LIMIT_DEG = 0.1


def rigid_fit(local, world):
    """Find the proper rotation and center with world = local @ R.T + center."""
    local, world = (np.asarray(points, dtype=np.float64) for points in (local, world))
    if (local.shape != world.shape or local.ndim != 2 or local.shape[1] != 3
            or len(local) < 3 or not np.isfinite(local).all() or not np.isfinite(world).all()):
        raise ValueError("Rigid fit requires matching finite Nx3 point sets")
    origin, centroid = local.mean(axis=0), world.mean(axis=0)
    u, singular, vt = np.linalg.svd((local - origin).T @ (world - centroid))
    if singular[1] <= singular[0] * len(local) * np.finfo(np.float64).eps:
        raise ValueError("Rigid fit needs noncollinear correspondences")
    handedness = -1.0 if np.linalg.det(vt.T @ u.T) < 0 else 1.0
    rotation = (vt.T * [1.0, 1.0, handedness]) @ u.T
    center = centroid - rotation @ origin
    errors = np.linalg.norm(local @ rotation.T + center - world, axis=1)
    return center, rotation, errors


def roll_matrix(degrees):
    cosine, sine = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    return np.array([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]])


def angle_error_deg(actual, expected):
    relative = actual @ expected.T
    skew = relative - relative.T
    sine = np.linalg.norm([skew[2, 1], skew[0, 2], skew[1, 0]]) / 2
    cosine = (np.trace(relative) - 1) / 2
    return float(np.rad2deg(np.arctan2(sine, cosine)))


def pose_row(center, rotation):
    return {"center": center.tolist(), "R": rotation.tolist()}


def max_point_error(local, target, center, rotation):
    return float(np.linalg.norm(local @ rotation.T + center - target, axis=1).max())


def sweep_poses(p0, center0, rotation0):
    """Rotate the observed P0 shape about the original local X axis, then normalize."""
    p0_offset = p0 - center0
    normalized_p0 = p0_offset @ rotation0
    synthetic_cov = np.array([[0.10, 0.015, 0.012], [0.015, 0.06, 0.006], [0.012, 0.006, 0.02]])
    normal = np.array([1.0, 2.0, -2.0]) / 3.0
    metrics = {
        "max_position_error_m": 0., "max_center_error_m": 0., "max_angle_error_deg": 0.,
        "max_covariance_abs_error_m2": 0., "max_normal_error": 0.,
    }
    sweep = []
    for degrees in range(0, 361, SWEEP_STEP_DEG):
        expected = roll_matrix(degrees)
        axis_roll_in_world = rotation0 @ expected @ rotation0.T
        target = (p0_offset @ axis_roll_in_world.T) @ rotation0
        center, rotation, _ = rigid_fit(normalized_p0, target)
        # The renderer's controlled center is fixed exactly at the normalized origin.
        errors = {
            "max_position_error_m": max_point_error(normalized_p0, target, np.zeros(3), rotation),
            "max_center_error_m": np.linalg.norm(center),
            "max_angle_error_deg": angle_error_deg(rotation, expected),
            "max_covariance_abs_error_m2": np.abs(rotation @ synthetic_cov @ rotation.T
                                                        - expected @ synthetic_cov @ expected.T).max(),
            "max_normal_error": np.linalg.norm(rotation @ normal - expected @ normal),
        }
        for key, value in errors.items():
            metrics[key] = max(metrics[key], float(value))
        sweep.append(pose_row(np.zeros(3), rotation))

    expected = roll_matrix(45)
    fitted = np.array(sweep[45 // SWEEP_STEP_DEG]["R"])
    wrong_angle = angle_error_deg(fitted.T, expected)
    target = normalized_p0 @ expected.T
    wrong_center_distance = max_point_error(normalized_p0, target, np.array([0.01, 0., 0.]), fitted)
    metrics["controls"] = {
        "transpose_at_45_angle_error_deg": wrong_angle,
        "transposed_rotation_detected": wrong_angle > ANGLE_LIMIT_DEG,
        "shifted_center_at_45_error_m": float(wrong_center_distance),
        "shifted_center_detected": bool(wrong_center_distance > POSITION_LIMIT_M),
    }
    return sweep, metrics


def baseline_setup(repo):
    # Import torch and the pinned upstream code only for a physical rollout.
    if __package__:
        from . import physon_vehicle as probe
    else:
        import physon_vehicle as probe

    revision = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    manifest = json.loads(probe.MANIFEST.read_text(encoding="utf-8"))
    if revision != probe.UPSTREAM_COMMIT or manifest["revision"] != revision:
        raise ValueError("The upstream checkout or 003 manifest does not match the pinned revision")
    if manifest["files"][probe.WEIGHT.as_posix()] != probe.WEIGHT_SHA:
        raise ValueError("The 003 manifest does not match the pinned checkpoint")
    for path in probe.SOURCES:
        probe.verified_bytes(repo / path, manifest["files"][path.as_posix()], path.name)

    sys.path.insert(0, str(repo / probe.IMPACT))
    from physon_unified_sim import BODY_LOCAL, TEMPLATE, WHEEL_R
    from unified_physon_data import make_unified_features
    from unified_physon_model import UnifiedPhysonWorldModel

    probe.torch.set_num_threads(1)
    probe.torch.set_num_interop_threads(1)
    probe.torch.use_deterministic_algorithms(True)
    checkpoint = probe.load_checkpoint(repo)
    cfg = checkpoint["config"]
    model = UnifiedPhysonWorldModel(
        **{key: cfg[key] for key in ("h", "hidden", "node_dim", "feat_dim", "oracle_dim", "n_obj",
                                   "local_bound", "dt", "ostate_dim", "ctrl_dim", "n_total", "use_ctrl")},
        wheel_groups=checkpoint["wg"].tolist(),
    ).eval()
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    if (not np.array_equal(checkpoint["wg"], TEMPLATE["wheel_groups"])
            or not np.array_equal(model.wg.numpy(), TEMPLATE["wheel_groups"])):
        raise ValueError("Checkpoint model wheel indices differ from the template")

    scene, _ = probe.build_scene(TEMPLATE, checkpoint, cfg)
    local = TEMPLATE["P_loc"] - BODY_LOCAL.mean(axis=0)
    indices = scene["body_idx"][0]
    p0 = probe.source_pose(None)
    prior = json.loads((ROOT / "research/003/vehicle.json").read_text(encoding="utf-8"))
    if probe.array_sha(union30_p0=p0) != prior["union30_p0_numeric_sha256"]:
        raise ValueError("The frozen numeric P0 differs from the archived 003 baseline")
    positions, centers, rotations = probe.project_pose(p0, local)
    yaw = p0[:, 3]
    directions = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=1)
    scene["z_body0_mean"] = positions.astype(np.float32)[np.stack(scene["body_idx"]), 2].mean(axis=1)
    return (
        probe, (model, make_unified_features, scene, cfg, positions, np.array([25., 28.]), directions, WHEEL_R, None),
        indices, local[indices], centers[0], rotations[0], cfg["dt"], prior["runs"]["baseline"],
    )


def run_baseline(probe, arguments, prior, attempt):
    if attempt not in (1, 2):
        raise ValueError("011 permits two local CPU trajectories")
    path = OUTPUT / f"attempt-{attempt}.json"
    details = {
        "attempt": attempt, "duration_s": 4.0, "device": "cpu", "status": "reserved",
        "reserved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    # Exclusive creation charges the attempt before rollout and prevents an accidental rerun.
    with path.open("x", encoding="utf-8") as reservation:
        reservation.write(json_text(details))
    started, cpu_started = time.monotonic(), time.process_time()
    try:
        receipt, arrays = probe.rollout(*arguments)
        details["receipt"] = receipt
        if not (receipt["finite"] and receipt["native_samples_including_p0"] == NATIVE_SAMPLE_COUNT
                and receipt["elapsed_simulation_s"] == 4.0):
            raise ValueError("The 003 baseline did not produce 41 finite states over 4 seconds")
        if any(receipt[key] != prior[key] for key in ("input_sha256", "state_sha256")):
            raise ValueError("The 003 baseline diverged from the archived input or state hash")
        details["status"] = "matched_003"
        return details, arrays
    except BaseException as error:
        details.update(status="failed", error_type=type(error).__name__)
        raise
    finally:
        details.update(wall_s=time.monotonic() - started, cpu_s=time.process_time() - cpu_started)
        path.write_text(json_text(details), encoding="utf-8")


def json_text(data):
    return json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=ROOT / ".local/physon003/repo")
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if (OUTPUT / "attempt-1.json").exists() or (OUTPUT / "attempt-2.json").exists():
        parser.error("An 011 physical attempt is already registered. Inspect the reserved receipts.")

    probe, arguments, indices, local, source_center, source_rotation, dt, prior = baseline_setup(args.repo.resolve())
    receipts = []
    receipt, arrays = run_baseline(probe, arguments, prior, 1)
    receipts.append(receipt)
    blue_body = arrays["positions"][:, indices].astype(np.float64)
    fitted = [rigid_fit(local, sample) for sample in blue_body]
    center0, rotation0, _ = fitted[0]
    p0_center_error = float(np.linalg.norm(center0 - source_center))
    p0_angle_error = angle_error_deg(rotation0, source_rotation)
    if p0_center_error > POSITION_LIMIT_M or p0_angle_error > ANGLE_LIMIT_DEG:
        raise ValueError("The fitted P0 does not agree with the 003 start pose")
    sweep, checks = sweep_poses(blue_body[0], center0, rotation0)
    checks.update(native_p0_center_error_m=p0_center_error, native_p0_angle_error_deg=p0_angle_error)
    if (max(checks["max_position_error_m"], checks["max_center_error_m"]) > POSITION_LIMIT_M
            or checks["max_angle_error_deg"] > ANGLE_LIMIT_DEG
            or not all(checks["controls"][key] for key in ("transposed_rotation_detected", "shifted_center_detected"))):
        raise ValueError("The controlled sweep failed a locked numerical gate")

    replay_receipt, replay = run_baseline(probe, arguments, prior, 2)
    receipts.append(replay_receipt)
    errors = np.stack([result[2] for result in fitted])
    max_index, _ = np.unravel_index(errors.argmax(), errors.shape)
    report = {
        "native": [pose_row(center, rotation) for center, rotation, _ in fitted],
        "sweep": sweep,
        "coordinates": "Right-handed X forward, Y left, Z up. Point world = R @ point asset-local + center. Metres.",
        "native_dt_s": dt, "native_initial_s": 0.0, "sweep_step_deg": SWEEP_STEP_DEG,
        "native_blue_body_nodes": len(indices), "upstream_commit": probe.UPSTREAM_COMMIT,
        "archived_baseline_state_sha256": prior["state_sha256"], "local_cpu_attempts": receipts,
        "replay_max_node_distance_m": float(np.linalg.norm(arrays["positions"] - replay["positions"], axis=-1).max()),
        "native_nonrigidity": {
            "max_m": float(errors.max()), "rms_m": float(np.sqrt(np.mean(errors**2))),
            "max_sample": int(max_index), "max_time_s": round(max_index * dt, 9),
            "max_m_by_sample": errors.max(axis=1).tolist(), "rms_m_by_sample": np.sqrt(np.mean(errors**2, axis=1)).tolist(),
        },
        "native_max_angle_from_p0_deg": max(angle_error_deg(rotation, rotation0) for _, rotation, _ in fitted),
        "controlled_sweep_numeric_checks": checks,
        "thresholds": {"max_position_m": POSITION_LIMIT_M, "max_angle_deg": ANGLE_LIMIT_DEG},
    }
    temporary = OUTPUT / "poses.json.part"
    temporary.write_text(json_text(report), encoding="utf-8")
    temporary.replace(OUTPUT / "poses.json")
    print(f"{OUTPUT.relative_to(ROOT) / 'poses.json'}: {len(fitted)} native and {len(sweep)} sweep poses")


if __name__ == "__main__":
    main()
