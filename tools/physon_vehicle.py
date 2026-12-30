"""Reproduce the Cineverse 003 Physon vehicle CPU probe with the fixed checkpoint."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import sys
import time

UPSTREAM_COMMIT = "ef44183ec20b8a75449df8f5a7600a48d667257a"
WEIGHT = Path("weights/physon_pure_v2/u_main.pt")
WEIGHT_SHA = "e973bc77859f87a8d3695268c3a48450912577a0f7e3a97bed7d02d8884fc8d7"
MOTION_SHA = "b482863b2b8404f0cf2e26c2597ff09ca3624e80060a702e5346cc66dc5b50cf"
MANIFEST = Path(__file__).resolve().parents[1] / "research/003/inputs.json"
IMPACT = Path("tools/physon_impact")
SOURCES = (
    IMPACT / "unified_physon_model.py", IMPACT / "unified_physon_data.py",
    IMPACT / "full_state_model.py", IMPACT / "full_state_data.py", IMPACT / "physon_unified_sim.py",
    Path("tools/physon_amd/v3/v3_model.py"),
)

# Authorized Union30 P0 measurement, with optional verification against the source archive.
# XYZ before the center offset, then yaw, nose-up pitch and roll, in radians.
P0 = (
    (23.93157196044922, -3.4270060062408447, -0.0029084293637424707,
     0.016217391937971115, 0.0016464352374896407, 0.005021712742745876),
    (20.634248733520508, -1.0838635454222405e-19, -0.002746761776506901,
     2.4486980821380395e-20, 0.0017000598600134254, 3.2177648945739555e-21),
)
DURATION_S = 4.0
POSITION_TOLERANCE_M = 1e-5
MU = 0.8
ROLLING_FRICTION = 0.02

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np
import torch


def verified_bytes(path, expected, label):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {label}")
    return data


def load_checkpoint(repo):
    data = verified_bytes(repo / WEIGHT, WEIGHT_SHA, WEIGHT.name)
    # These are the only non-default globals needed by the pinned int64 topology arrays.
    numpy_globals = [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype("int64"))]
    with torch.serialization.safe_globals(numpy_globals):
        return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def array_sha(**values):
    """Hash sorted names, little-endian dtypes and shapes, then C-order data."""
    digest = hashlib.sha256()
    for name, value in sorted(values.items()):
        array = np.asarray(value)
        array = array.astype(array.dtype.newbyteorder("<"), copy=False)
        digest.update(json.dumps([name, array.dtype.str, array.shape]).encode("ascii") + b"\n")
        digest.update(array.tobytes(order="C"))
    return digest.hexdigest()


def source_pose(motion):
    pose = np.array(P0, dtype=np.float64)
    if motion is not None:
        data = verified_bytes(motion, MOTION_SHA, "Union30 motion")
        with np.load(io.BytesIO(data), allow_pickle=False) as archive:
            row = archive["teacher"][0]
        if not np.array_equal(pose, np.stack((row[:6], row[10:16]))):
            raise ValueError("Union30 P0 differs from the frozen probe input")
    return pose


def project_pose(pose, local):
    center = pose[:, :3].copy()
    center[:, 0] -= center[0, 0]
    center[:, 2] += 0.56
    yaw, pitch, roll = pose[:, 3:].T
    front = np.stack((np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)), axis=1)
    flat_left = np.stack((-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)), axis=1)
    left = flat_left*np.cos(roll[:, None]) + np.cross(front, flat_left)*np.sin(roll[:, None])
    rotation = np.stack((front, left, np.cross(front, left)), axis=2)
    nodes = local @ rotation.transpose(0, 2, 1) + center[:, None]
    return nodes.reshape(-1, 3), center, rotation


def build_scene(template, checkpoint, cfg):
    native_edges = list(zip(template["src"], template["dst"]))
    model_edges = list(zip(checkpoint["ls"], checkpoint["ld"]))
    native_index = {edge: i for i, edge in enumerate(native_edges)}
    if (len(native_index) != len(native_edges) or len(set(model_edges)) != len(model_edges)
            or native_index.keys() != set(model_edges)):
        raise ValueError("Checkpoint and vehicle template have different graph edges")
    # Equal-length bumper connections can be emitted in a different order by NumPy.
    # Use the checkpoint's exact edge order for both features and inference.
    edge_order = np.array([native_index[edge] for edge in model_edges])
    s = {key: template[key][edge_order] for key in ("src", "dst", "rest", "ltype", "b_crit", "b_stiff")}
    s.update({key: template[key] for key in ("car_ids", "part_ids", "node_wg", "wheel_groups")})
    s.update({
        "N": len(s["car_ids"]), "L": len(s["src"]), "dt": cfg["dt"],
        "mu_road": MU, "rf": ROLLING_FRICTION, "ctrl_all": np.zeros((1, 2, 5), np.float32),
        "axle_damping": np.zeros(2, np.float32), "is_breakable": s["ltype"] == 1,
        "bond_car": s["car_ids"][s["src"]],
    })
    s["body_idx"] = [np.flatnonzero((s["car_ids"] == i) & (s["part_ids"] == "car_body")) for i in (0, 1)]
    s["node_mass"] = np.select(
        [s["part_ids"] == "car_body", s["part_ids"] == "bumper"],
        [(1300.0 + 4 * 5.0) / len(s["body_idx"][0]), 12.0], default=25.0 / 8.0,
    ).astype(np.float32)
    return s, int(np.count_nonzero(edge_order != np.arange(len(edge_order))))


def rollout(model, features, s, cfg, positions, speeds, directions, wheel_radius, broken_key):
    dt, horizon, vel_span = cfg["dt"], cfg["h"], cfg["vel_span"]
    steps = round(DURATION_S / dt)
    node_v = (speeds[:, None] * directions)[s["car_ids"]]
    history = (positions[None] + (np.arange(-vel_span, 1)*dt)[:, None, None] * node_v).astype(np.float32)
    omega = np.repeat(speeds / wheel_radius, 4).astype(np.float32)
    broken = np.zeros(s["L"], dtype=bool)
    if broken_key is not None:
        broken[broken_key] = True
    damage = broken.astype(np.float32)
    inputs = array_sha(
        history=history, wheel_omega=omega, broken=broken, damage=damage,
        control=s["ctrl_all"], node_mass=s["node_mass"], axle_damping=s["axle_damping"],
        road=(s["mu_road"], s["rf"]), dt=dt, horizon=horizon, vel_span=vel_span,
        break_threshold=cfg["break_thr"], use_ctrl=cfg["use_ctrl"],
        src=s["src"], dst=s["dst"], rest=s["rest"], b_crit=s["b_crit"], b_stiff=s["b_stiff"],
        car_ids=s["car_ids"], ltype=s["ltype"], wheel_groups=s["wheel_groups"],
    )
    src, dst, cars = [torch.from_numpy(s[key].astype(np.int64)) for key in ("src", "dst", "car_ids")]
    pos_seq = list(history)
    broken_seq, damage_seq, omega_seq = [broken], [damage], [omega]
    finite, forwards = True, 0
    first_velocity = None
    breakable = s["is_breakable"]
    with torch.inference_mode():
        for start in range(0, steps, horizon):
            hist = np.stack((pos_seq[-1 - vel_span], pos_seq[-1]))
            fe = features(s, hist, broken_seq[-1], damage_seq[-1], omega_seq[-1], start, horizon, vel_span)
            if not all(np.isfinite(value).all() for value in fe.values()):
                finite = False
                break
            if first_velocity is None:
                first_velocity = fe["vel_centers"].tolist()
            t = {key: torch.from_numpy(value[None]) for key, value in fe.items()}
            out = model(t["nx"], t["ex"], t["exo"], src, dst, cars, t["cur_centers"],
                        t["vel_centers"], t["ang_vel"], t["R_cur"], t["ostate"], t["ctrl"])
            forwards += 1
            if not all(bool(torch.isfinite(value).all()) for value in out):
                finite = False
                break
            pos, _, _, omega, hazard, damage = (value[0].numpy() for value in out)
            p_break = 1.0 - np.cumprod(1.0 - torch.sigmoid(torch.from_numpy(hazard)).numpy(), axis=1)
            for k in range(min(horizon, steps - start)):
                broken = broken_seq[-1] | ((p_break[:, k] > cfg["break_thr"]) & breakable)
                broken_seq.append(broken)
                damage_seq.append(np.where(broken, 1.0, np.maximum(damage_seq[-1], damage)) * breakable)
                omega_seq.append(omega[:, k] * 60.0)
                pos_seq.append(pos[k])

    arrays = {
        "positions": np.stack(pos_seq[vel_span:]), "broken": np.stack(broken_seq),
        "damage": np.stack(damage_seq), "wheel_omega": np.stack(omega_seq),
    }
    receipt = {
        "input_sha256": inputs, "state_sha256": array_sha(**arrays), "forward_calls": forwards,
        "native_samples_including_p0": len(broken_seq), "elapsed_simulation_s": round((len(broken_seq)-1)*dt, 9),
        "finite": finite and all(np.isfinite(value).all() for value in arrays.values()),
        "feature_initial_velocity_m_per_s": first_velocity,
        "breakable_keys_set_p0": int(broken_seq[0].sum()), "breakable_keys_set_end": int(broken_seq[-1].sum()),
        "broken_to_unbroken_transitions": int((arrays["broken"][:-1] & ~arrays["broken"][1:]).sum()),
        "nonbreakable_keys_set": int(arrays["broken"][:, ~breakable].any(axis=0).sum()),
    }
    return receipt, arrays


def describe(s, local_body, baseline, kabsch, dt):
    positions = baseline["positions"].astype(np.float64)
    body = positions[:, np.stack(s["body_idx"])]
    centers = body.mean(axis=2)
    centered = body - centers[:, :, None]
    rotation = np.array([[kabsch(local_body, points)[0] for points in frame] for frame in centered])
    fitting_error = np.linalg.norm(centered - local_body @ rotation.swapaxes(-1, -2), axis=-1)
    ring = positions[:, s["wheel_groups"]]
    radius = np.linalg.norm(ring - ring.mean(axis=2, keepdims=True), axis=-1)
    front = rotation[:, :, :, 0]
    yaw = np.arctan2(front[:, :, 1], front[:, :, 0])
    pitch = np.arctan2(front[:, :, 2], np.hypot(front[:, :, 0], front[:, :, 1]))
    roll = np.arctan2(rotation[:, :, 2, 1], rotation[:, :, 2, 2])
    pose = np.concatenate((centers, np.stack((yaw, pitch, roll), axis=2)), axis=2)
    car_ring_min_z = ring[..., 2].reshape(len(ring), 2, -1).min(axis=2)
    return {
        "pose_columns": ["x_m", "y_m", "z_m", "yaw_rad", "pitch_rad", "roll_rad"],
        "native_pose_first_s": 0.0, "native_pose_step_s": dt,
        "blue_A_and_silver_B_pose_by_sample": pose.round(9).tolist(),
        "max_rigid_body_fit_error_m_by_car": fitting_error.max(axis=(0, 2)).tolist(),
        "max_wheel_ring_radius_drift_m": float(np.max(np.abs(radius - radius[0]))),
        "body_center_min_z_m_by_car": centers[..., 2].min(axis=0).tolist(),
        "body_center_max_z_m_by_car": centers[..., 2].max(axis=0).tolist(),
        "wheel_ring_min_z_m_by_car": car_ring_min_z.min(axis=0).tolist(),
        "first_below_z0_wheel_ring_s_by_car": [
            next((round(i*dt, 9) for i, z in enumerate(track) if z < 0.0), None) for track in car_ring_min_z.T
        ],
        "max_abs_roll_deg_by_car": np.degrees(np.max(np.abs(roll), axis=0)).tolist(),
        "max_abs_pitch_deg_by_car": np.degrees(np.max(np.abs(pitch), axis=0)).tolist(),
        "max_abs_yaw_change_deg_by_car": np.degrees(np.max(np.abs(np.unwrap(yaw, axis=0) - yaw[0]), axis=0)).tolist(),
    }, centers, rotation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="local copy of the pinned upstream repository")
    parser.add_argument("--motion", type=Path, help="optionally verify the frozen P0 extraction from the authorized archive")
    args = parser.parse_args()
    repo = args.repo.resolve()
    sys.dont_write_bytecode = True
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest["revision"] != UPSTREAM_COMMIT or manifest["files"][WEIGHT.as_posix()] != WEIGHT_SHA:
        raise ValueError("003 manifest differs from the frozen commit or vehicle checkpoint")
    source_sha = {path.as_posix(): manifest["files"][path.as_posix()] for path in SOURCES}
    for name, digest in source_sha.items():
        path = Path(name)
        verified_bytes(repo / path, digest, path.name)
    sys.path.insert(0, str(repo / IMPACT))
    from full_state_data import kabsch_rotvec
    from physon_unified_sim import BODY_LOCAL, TEMPLATE, WHEEL_R
    from unified_physon_data import make_unified_features
    from unified_physon_model import UnifiedPhysonWorldModel

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    checkpoint = load_checkpoint(repo)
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

    s, reordered_edges = build_scene(TEMPLATE, checkpoint, cfg)
    local = TEMPLATE["P_loc"] - BODY_LOCAL.mean(axis=0)
    local_body = BODY_LOCAL - BODY_LOCAL.mean(axis=0)
    raw_pose = source_pose(args.motion)
    positions, source_centers, source_rotation = project_pose(raw_pose, local)
    yaw = raw_pose[:, 3]
    # Velocity stays in the road plane and follows each car's initial yaw.
    directions = np.stack((np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)), axis=1)
    s["z_body0_mean"] = positions.astype(np.float32)[np.stack(s["body_idx"]), 2].mean(axis=1)
    first_breakable = int(np.flatnonzero(s["is_breakable"])[0])
    cases = {
        "baseline": ([25.0, 28.0], None), "identical_replay": ([25.0, 28.0], None),
        "blue_speed_plus_1_m_per_s": ([26.0, 28.0], None), "single_prebroken_blue_key": ([25.0, 28.0], first_breakable),
    }
    receipts, states = {}, {}
    started, cpu_started = time.monotonic(), time.process_time()
    for name, (speeds, broken_key) in cases.items():
        receipts[name], states[name] = rollout(
            model, make_unified_features, s, cfg, positions, np.array(speeds), directions, WHEEL_R, broken_key,
        )
    wall_s, cpu_s = time.monotonic() - started, time.process_time() - cpu_started

    baseline = states["baseline"]
    replay = states["identical_replay"]
    speed = states["blue_speed_plus_1_m_per_s"]
    prebroken = states["single_prebroken_blue_key"]
    n = min(len(baseline["positions"]), len(replay["positions"]))
    replay_delta = float(np.linalg.norm(baseline["positions"][:n] - replay["positions"][:n], axis=-1).max())
    description, centers, rotation = describe(s, local_body, baseline, kabsch_rotvec, cfg["dt"])
    n = min(len(centers), len(speed["positions"]))
    speed_centers = speed["positions"][:n, np.stack(s["body_idx"])].astype(np.float64).mean(axis=2)
    speed_delta = np.linalg.norm(centers[:n] - speed_centers, axis=-1)
    relative_rot = source_rotation.transpose(0, 2, 1) @ rotation[0]
    angle_error = np.degrees(np.arccos(np.clip((np.trace(relative_rot, axis1=1, axis2=2) - 1)*0.5, -1, 1)))
    position_error = np.linalg.norm(centers[0] - source_centers, axis=-1)
    completed = all(r["finite"] and r["elapsed_simulation_s"] == DURATION_S for r in receipts.values())
    same_broken = np.array_equal(baseline["broken"], replay["broken"])
    monotonic = all(r["broken_to_unbroken_transitions"] == r["nonbreakable_keys_set"] == 0 for r in receipts.values())
    prebroken_retained = bool(prebroken["broken"][:, first_breakable].all())
    report = {
        "upstream_commit": UPSTREAM_COMMIT, "checkpoint": WEIGHT.name, "checkpoint_sha256": WEIGHT_SHA,
        "union30_p0_archive_sha256": MOTION_SHA, "union30_p0_archive_verified_in_this_run": args.motion is not None,
        "union30_p0_numeric_sha256": array_sha(union30_p0=raw_pose),
        "upstream_source_sha256": source_sha,
        "architecture": {key: cfg[key] for key in ("h", "dt", "vel_span", "break_thr", "use_ctrl", "n_total", "n_params")},
        "resources": {
            "device": "cpu", "intra_op_threads": torch.get_num_threads(), "inter_op_threads": torch.get_num_interop_threads(),
            "python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
            "rollouts_this_invocation": len(cases), "forward_calls": sum(r["forward_calls"] for r in receipts.values()),
            "rollout_wall_s": round(wall_s, 6), "rollout_cpu_s": round(cpu_s, 6),
        },
        "setup": {
            "initial_history_s": [round(i * cfg["dt"], 9) for i in range(-cfg["vel_span"], 1)],
            "initial_history": "Synthetic linear node translation with P0 orientation and wheel ring phase fixed.",
            "initial_speed_m_per_s_by_car": [25.0, 28.0], "initial_angular_speed_rad_per_s_by_car": [0.0, 0.0],
            "initial_wheel_spin_rad_per_s_by_car": [25.0 / WHEEL_R, 28.0 / WHEEL_R],
            "coordinate_convention": "Union30 world XYZ, translated in X only so blue P0 x=0. Body +X front, +Y left, +Z up. Positive pitch lifts the nose.",
            "center_convention": "The template body-reference centroid is anchored to each Union30 P0 center after adding 0.56 m to the archived Z coordinate.",
            "road_friction_coefficient": MU, "rolling_friction_coefficient": ROLLING_FRICTION,
            "wheel_radius_m": WHEEL_R, "chassis_mass_kg_by_car": [1300.0, 1300.0],
            "total_node_mass_kg_by_car": [float(s["node_mass"][s["car_ids"] == i].sum()) for i in (0, 1)],
            "axle_damping_feature_zero": True, "steer_brake_throttle_and_trip_channels_zero": True,
            "nodes_per_car": int(s["N"] // 2), "links": int(s["L"]), "breakable_links": int(s["is_breakable"].sum()),
            "template_edge_rows_reordered_to_checkpoint": reordered_edges,
            "synthetic_prebroken_link_index": first_breakable,
        },
        "runs": receipts,
        "checks": {
            "all_complete_and_finite": completed, "replay_max_node_distance_m": replay_delta,
            "replay_tolerance_m": POSITION_TOLERANCE_M, "replay_broken_arrays_equal": same_broken,
            "replay_state_sha256_equal": receipts["baseline"]["state_sha256"] == receipts["identical_replay"]["state_sha256"],
            "no_recovered_or_nonbreakable_keys_set": monotonic, "prebroken_link_stays_broken": prebroken_retained,
            "blue_plus_1_first_native_sample_center_delta_m_by_car": speed_delta[1].tolist() if n > 1 else None,
            "blue_plus_1_max_center_delta_m_by_car": speed_delta.max(axis=0).tolist(),
            "speed_control_detected": bool(speed_delta[:, 0].max() > POSITION_TOLERANCE_M),
            "p0_center_roundtrip_error_m_by_car": position_error.tolist(),
            "p0_rotation_roundtrip_error_deg_by_car": angle_error.tolist(),
            "p0_geometry_roundtrip_pass": bool(np.all(position_error <= 0.001) and np.all(angle_error <= 0.1)),
        },
        "baseline_geometry": description,
        "limits": [
            "The inputs use P0 pose only. Initial speeds, linear history, template material and road parameters are synthetic. No future Union30 states are provided to the model.",
            "Inference advances full 12-step windows at a native 0.1 s per sample. Only the first 4 of 12 samples of the last window enter the four-second record. There is no interpolated sampling or physics-engine call.",
            "Broken-state irreversibility follows the rollout union rule. The prebroken-link control tests state propagation, and cannot validate damage timing or event detection.",
            "Both cars use the same native vehicle template. The model has no explicit curb, door or roof deformation, per-contact load, clearance, occlusion or camera channel. P0 fit measures template mapping only.",
            "The pose trace is an interface stress test. Displacements and wheel-ring heights are model outputs. They cannot establish event accuracy against Union30 or a real vehicle.",
        ],
    }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
