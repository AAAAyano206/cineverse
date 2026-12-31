"""Independently audit round 006's local binary telemetry without running the solver."""

import argparse
import hashlib
import json
import os
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np


WINDOWS, FPS, REFINEMENT = 480, 120, 128
K, TRAVEL = 500495.5313304466, .032
FLOOR = -1e-6
CLOCK_TOL, GEOMETRY_TOL = 1e-10, 1e-10
ROOT = Path(__file__).resolve().parents[1]
ABI = "6f912e473313ee7f369618abb9a4448be5bbb02a9a624e408e791e94fc99bcc5"
COMMAND = "faae15c6a0c58e0b2431e91e34d03e58a42176c824832efa2273f2af49d55f64"
PROXY = "c2025a69bb44d73cca548079771547c42e14f7bb3befce41f041922feb589b23"
HISTORICAL = "b482863b2b8404f0cf2e26c2597ff09ca3624e80060a702e5346cc66dc5b50cf"
CONTROL_RECORD = "b3f9f4ea1d4cc50756be538ba7edc45ba37479fb2203c6d363e704dcb111ab5c"
C_KERNEL = "020ffe5dbcb28aa9e4f6e1e72c9cc63b25e22be08b01dfc73225e0d876710c6c"
SHAPES = dict(teacher=(480, 28), mounts=(480, 4, 3), mounts_b=(480, 4, 3), loads=(480, 20),
              duty=(480, 3), duty_b=(480, 3), roof=(480, 2, 16, 16), cap=(480, 2, 16),
              surface=(480, 2, 16), watch=(480, 12))
CASES = {"C4800": 4800, "C9600": 9600, "C4800r": 4800}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def read_case(root, label, hz, layered=False):
    directory = root / label
    receipt = json.loads((directory / "receipt.json").read_text())
    path = directory / "motion.npz"
    expected = dict(case=label, hz=hz, cmd=COMMAND, abi=ABI, proxy_base=PROXY, motion=digest(path))
    if any(receipt.get(k) != value for k, value in expected.items()):
        raise ValueError(f"{label}: receipt or input fingerprint")
    data = arrays(path)
    shapes = SHAPES | (dict(layer=(480, 2, 16, 12), guard=(480, 13)) if layered else {})
    if data.keys() != shapes.keys() or any(
            value.shape != shapes[k] or value.dtype != np.float64 or not np.isfinite(value).all()
            for k, value in data.items()):
        raise ValueError(f"{label}: telemetry layout, precision, or finiteness")
    return data, receipt


def frame_geometry(teacher, nodes, deformation):
    pose = teacher[:, :20].reshape(WINDOWS, 2, 10)
    pitch, roll = pose[..., 4], pose[..., 5]
    vertical = np.stack((np.sin(pitch), np.cos(pitch) * np.sin(roll),
                         np.cos(roll) * np.cos(pitch)), axis=-1)
    upright = vertical[..., 2]
    base_height = pose[..., 2, None] + .56 + vertical @ nodes.T
    height = base_height - upright[..., None] * deformation
    tilt = np.rad2deg(np.arccos(np.clip(upright, -1., 1.)))
    return height, tilt, upright, pose[:, 0, :2]


def first(mask):
    return int(np.argmax(mask)) if np.any(mask) else None


def suffix(mask):
    return int(np.flatnonzero(~mask)[-1]) + 1 if np.any(~mask) else 0


def spans(indices):
    if indices.size == 0:
        return []
    blocks = np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
    return [[int(block[0]), int(block[-1])] for block in blocks]


def minimum(array):
    index = np.unravel_index(array.argmin(), array.shape)
    return [float(array[index] * 1000), *map(int, index)]


def rebound(end, unloaded):
    frame, site = np.unravel_index(end.argmax(), end.shape)
    later = np.flatnonzero(unloaded[frame + 1:, site]) + frame + 1
    selected = int(later[end[later, site].argmin()]) if later.size else None
    return dict(peak_end_window_P=int(frame), site=int(site), peak_mm=float(end[frame, site] * 1000),
                unloaded_end_window_P=selected, drop_mm=float((end[frame, site] - end[selected, site]) * 1000)
                if selected is not None else None)


def clock_ok(times, frequency):
    valid = times != 0
    shape = (-1,) + (1,) * (times.ndim - 1)
    start = (np.arange(WINDOWS) / FPS).reshape(shape)
    nearest = np.rint(times * frequency) / frequency
    return (np.all((times > start + CLOCK_TOL) | ~valid)
            and np.all(times <= start + 1 / FPS + CLOCK_TOL)
            and np.max(np.abs(nearest - times)) <= CLOCK_TOL)


def window_clock(data, hz, check):
    watch, duty = data["watch"], data["duty"]
    count, minimum_gap, occurrence, bad, duration = watch[:, :5].T
    nominal = hz // FPS
    extra = count - nominal
    check("microstep_counts", np.all((extra >= 0) & (extra <= nominal * (REFINEMENT - 1)))
          and np.all(extra % ((hz // 1200) * (REFINEMENT - 1)) == 0))
    check("outer_step_contact_counts", np.all((duty[:, 0] >= 0) & (duty[:, 0] <= nominal))
          and np.all(duty[:, 0] == np.floor(duty[:, 0])))
    check("minimum_clock", np.all(occurrence > 0) and clock_ok(occurrence, hz * REFINEMENT))
    check("outer_minimum_clock", clock_ok(np.where(extra == 0, occurrence, 0), hz))
    check("step_clearance_counts", np.all((bad >= 0) & (bad <= count) & (bad == np.floor(bad)))
          and np.array_equal(bad > 0, minimum_gap < FLOOR)
          and np.all(duration >= bad / (hz * REFINEMENT) - CLOCK_TOL)
          and np.all(duration <= bad / hz + CLOCK_TOL)
          and np.allclose(duration[extra == 0], bad[extra == 0] / hz, rtol=0, atol=CLOCK_TOL))


def summarize(data, nodes, hz, yield_force):
    errors = []

    def check(name, condition):
        if not condition:
            errors.append(name)

    roof, duty, watch, loads = (data[k] for k in ("roof", "duty", "watch", "loads"))
    cap, outer = data["cap"], data["surface"]
    layer = data["layer"] if "layer" in data else np.zeros((480, 2, 16, 12))
    p, q, e = roof[..., 3], roof[..., 4], layer[..., 0]
    check("p_q_e", np.array_equal(p + q + e, roof[..., 5]))
    check("p_frame_clock", np.array_equal(cap, roof[..., 2]) and np.array_equal(cap[1:], p[:-1]))
    check("outer_frame_clock", not outer[0].any() and np.array_equal(outer[1:], roof[:-1, ..., 5]))
    heights, tilt, upright, xy = frame_geometry(data["teacher"], nodes, outer)
    frame_min = heights[:, 0].min(axis=-1)
    check("outer_final_step_bound", np.all(watch[:-1, 1] <= frame_min[1:] + GEOMETRY_TOL))
    window_clock(data, hz, check)
    site_impulses = roof[..., 1]
    car_impulses = np.stack((duty[:, 1], data["duty_b"][:, 1]), axis=-1)
    check("point_impulse_sum", np.allclose(site_impulses.sum(axis=-1), car_impulses, rtol=0, atol=1e-9))
    check("point_force_bounds", np.all(roof[..., 6] <= roof[..., 0])
          and np.all(roof[..., 6] >= 0) and np.all(roof[..., 14] >= 0))
    check("roof_event_merge", np.array_equal(duty[:, 0] > 0, duty[:, 1] > 0)
          and np.array_equal(duty[:, 0] > 0, loads[:, 1] > 0))
    check("point_peak_bounds", np.all(loads[:, 1] >= roof[:, 0, :, 0].max(axis=-1) - 1e-9)
          and np.all(loads[:, 1] <= roof[:, 0, :, 0].sum(axis=-1) + 1e-9))
    check("point_last_force_budget", np.all(loads[:, 1] >= roof[:, 0, :, 6].sum(axis=-1) - 1e-9))
    sites = np.arange(16)
    attachment = 1. + .18 * np.isin(sites % 4, [0, 3]) + .12 * np.isin(sites // 4, [0, 3])
    plastic_work = (p - cap) * (.25 * yield_force * attachment + .5 * 42500. * (p + cap))
    check("structural_plastic_work", np.allclose(plastic_work, roof[..., 15], rtol=0, atol=1e-10))
    starts = [first(signal > 0) for signal in (duty[:, 2], loads[:, 0], duty[:, 0])]
    start = suffix((duty[:, 0] == hz // FPS) & (tilt[:, 0] >= 175.))
    chords = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    unload = site_impulses[:, 0] == 0
    recovery = rebound(q[:, 0], unload)
    stats = dict(first_events_P=starts, frame_outer_min_mm_at=minimum(heights[:, 0]),
                 frame_outer_bad=int(np.count_nonzero(frame_min < FLOOR)),
                 step_outer_min_mm=float(watch[:, 1].min() * 1000),
                 step_outer_min_s=float(watch[watch[:, 1].argmin(), 2]),
                 step_outer_bad=int(watch[:, 3].sum()), step_outer_bad_s=float(watch[:, 4].sum()),
                 observations=int(watch[:, 0].sum()), outer_iterations=int(watch[:, 5].max()),
                 outer_update=float(watch[:, 6].max()), peak_N=float(loads[:, 1].max()),
                 peak_P=int(loads[:, 1].argmax()), impulse_Ns=float(duty[:, 1].sum()),
                 first_impulse_Ns=float(duty[starts[2], 1]) if starts[2] is not None else None,
                 full_contact_suffix_P=suffix(duty[:, 0] == hz // FPS), stable_suffix_P=start,
                 stable_slide_m=float(chords[start:].sum()), P340_slide_m=float(chords[340:].sum()),
                 tilt_below_175_after_P340=spans(np.flatnonzero(tilt[340:, 0] < 175.) + 340),
                 min_tilt_after_P340_deg=float(tilt[340:, 0].min()),
                 silver_max_tilt_deg=float(tilt[:, 1].max()),
                 silver_max_roll_deg=float(np.abs(np.rad2deg(data["teacher"][:, 15])).max()),
                 silver_loaded=bool(data["duty_b"][:, 0].any()), q_rebound=recovery,
                 door_final_mm=float(data["teacher"][-1, 20] * 1000),
                 max_p_mm=float(p[:, 0].max() * 1000), plastic_work_J=float(plastic_work[:, 0].sum()),
                 q_min_mm=float(q.min() * 1000), p_backsteps=int(np.count_nonzero(p < cap)),
                 unsupported_p_steps=int(watch[-1, 9]),
                 unsupported_p_windows=int(np.count_nonzero((p > cap) & (site_impulses <= 0))))
    if "layer" in data:
        verify_layer(data, layer, nodes, hz, upright, check, stats)
    stats["telemetry_errors"] = errors
    return stats


def verify_layer(data, layer, nodes, hz, upright, check, stats):
    guard, roof, watch = (data[k] for k in ("guard", "roof", "watch"))
    e, lo, hi, energy, work, pos, neg, stops, first_t, last_t, peak_t, travel = np.moveaxis(layer, -1, 0)
    loaded = roof[..., 1] > 0
    start_e = np.concatenate([np.zeros((1, 2, 16)), e[:-1]])
    expected_energy = .5 * K * e ** 2
    window_delta = np.diff(expected_energy, axis=0, prepend=0.)
    tolerance = K * guard[:, 9, None, None] * travel + 1e-8
    check("layer_range", np.all((lo >= 0) & (lo <= e) & (e <= hi) & (hi <= TRAVEL)))
    check("layer_energy", np.allclose(energy, expected_energy, rtol=0, atol=1e-9))
    check("layer_total_variation", np.all(travel >= np.maximum(abs(e - start_e), hi - lo) - 1e-12))
    check("layer_work_split", np.all((pos >= 0) & (neg <= 0))
          and np.allclose(work, pos + neg, rtol=0, atol=1e-9))
    discretization_bound = .5 * K * travel ** 2 / watch[:, 0, None, None]
    check("layer_work_right_endpoint", np.all(work >= window_delta + discretization_bound - tolerance)
          and np.all(pos - neg <= roof[..., 0] * travel + 1e-8))
    check("layer_work_axis_force", np.all(K * hi <= roof[..., 0] + K * guard[:, 9, None, None] + 1e-8))
    check("layer_contact_clock", all(clock_ok(t, hz) and np.array_equal(t > 0, loaded)
                                    for t in (first_t, last_t, peak_t))
          and np.all((first_t <= peak_t) & (peak_t <= last_t)))
    active_step_count = np.rint(roof[..., 14] * hz)
    duration_span = np.rint((last_t - first_t) * hz) + loaded
    check("layer_contact_duration", np.allclose(roof[..., 14] * hz, active_step_count, rtol=0, atol=1e-9)
          and np.array_equal(active_step_count > 0, loaded) and np.all(active_step_count <= duration_span)
          and np.all(stops >= 0) and np.all(stops <= active_step_count)
          and np.all(stops == np.floor(stops)) and np.array_equal(stops > 0, hi == TRAVEL))
    check("layer_unloaded_state", np.all(e[roof[..., 6] == 0] == 0) and np.all(hi[~loaded] == 0)
          and np.all(work[~loaded] == 0))
    # At the last outer step of a window, the exported next pose is independent of the layer logger.
    last_projection = np.maximum(0., -upright[1:, :, None])
    end_e = np.clip(last_projection * roof[:-1, ..., 6] / K, 0., TRAVEL)
    end_constitutive = float(np.max(np.abs(end_e - e[:-1])))
    check("layer_constitutive_frame_end", np.all(np.abs(end_e[:, 0] - e[:-1, 0])
          <= guard[:-1, 9, None] + GEOMETRY_TOL))
    all_energy = expected_energy[:, 0].sum(axis=-1)
    peak_bound = .5 * K * hi[:, 0] ** 2
    check("layer_simultaneous_energy_bounds", np.all(guard[:, 5] >= all_energy - 1e-9)
          and np.all(guard[:, 5] >= peak_bound.max(axis=-1) - 1e-9)
          and np.all(guard[:, 5] <= peak_bound.sum(axis=-1) + 1e-9))

    bottom_height, _, _, _ = frame_geometry(data["teacher"], nodes, data["surface"] - start_e + TRAVEL)
    downward = upright[:, 0] < 0
    relevant = np.flatnonzero(downward[1:]) + 1
    blue_bottom = bottom_height[:, 0].min(axis=-1)
    check("bottom_final_step_bound", np.all(guard[relevant - 1, 0] > 0)
          and np.all(guard[relevant - 1, 1] <= blue_bottom[relevant] + GEOMETRY_TOL))
    count, bottom, bottom_t, bad, duration = guard[:, :5].T
    check("bottom_guard_counts", np.all((count >= 0) & (count <= watch[:, 0]) & (count == np.floor(count)))
          and np.all((bad >= 0) & (bad <= count) & (bad == np.floor(bad)))
          and np.array_equal(bad > 0, bottom < FLOOR) and np.all(bottom[count == 0] == 0)
          and np.all(duration >= bad / (hz * REFINEMENT) - CLOCK_TOL)
          and np.all(duration <= bad / hz + CLOCK_TOL)
          and np.allclose(duration[watch[:, 0] == hz // FPS], bad[watch[:, 0] == hz // FPS] / hz,
                          rtol=0, atol=CLOCK_TOL))
    check("bottom_guard_clock", clock_ok(bottom_t, hz * REFINEMENT) and np.array_equal(bottom_t > 0, count > 0)
          and clock_ok(np.where(watch[:, 0] == hz // FPS, bottom_t, 0), hz))
    total_peak_t = guard[:, 11]
    check("total_force_peak_clock", clock_ok(total_peak_t, hz)
          and np.array_equal(total_peak_t > 0, data["loads"][:, 1] > 0)
          and np.all(np.any((total_peak_t[:, None] >= first_t[:, 0] - CLOCK_TOL)
                            & (total_peak_t[:, None] <= last_t[:, 0] + CLOCK_TOL), axis=-1)))
    check("energy_peak_clock", clock_ok(guard[:, 6], hz) and np.array_equal(guard[:, 6] > 0, guard[:, 5] > 0))
    check("inner_guard", np.all(guard[:, 7:13] >= 0) and np.all(guard[:, 7] == np.floor(guard[:, 7]))
          and np.all(guard[:, 12] == np.floor(guard[:, 12])))

    lowest = np.argmin(np.where(count > 0, bottom, np.inf))
    peak_energy = guard[:, 5].argmax()
    stats.update(layer_e_mm=float(hi[:, 0].max() * 1000), layer_rebound=rebound(e[:, 0], ~loaded[:, 0]),
                 layer_bottomout_point_steps=int(stops.sum()), layer_terminal_J=float(all_energy[-1]),
                 layer_peak_J=float(guard[peak_energy, 5]), layer_peak_s=float(guard[peak_energy, 6]),
                 layer_net_work_J=float(work[:, 0].sum()), layer_positive_work_J=float(pos[:, 0].sum()),
                 layer_negative_work_J=float(neg[:, 0].sum()),
                 layer_work_minus_storage_J=float(work[:, 0].sum() - all_energy[-1]),
                 layer_min_frame_bottom_mm=float(blue_bottom[downward].min() * 1000) if downward.any() else None,
                 layer_frame_bottom_bad=int(np.count_nonzero(blue_bottom[downward] < FLOOR)),
                 layer_min_step_bottom_mm=float(bottom[lowest] * 1000) if count.any() else None,
                 layer_min_step_bottom_s=float(bottom_t[lowest]) if count.any() else None,
                 layer_step_bottom_bad=int(bad.sum()), layer_step_bottom_bad_s=float(duration.sum()),
                 layer_downward_steps=int(count.sum()), inner_iterations=int(guard[:, 7].max()),
                 inner_update_m=float(guard[:, 8].max()), inner_constitutive_m=float(guard[:, 9].max()),
                 last_step_constitutive_m=end_constitutive, loaded_outer_abs_m=float(guard[:, 10].max()),
                 infeasible_point_steps=int(guard[:, 12].sum()), peak_step_s=float(guard[stats["peak_P"], 11]),
                 first_roof_load_s=float(first_t[:, 0][loaded[:, 0]].min()) if loaded[:, 0].any() else None)


def compare(case, control, stats, baseline):
    a, b = stats["first_events_P"], baseline["first_events_P"]
    first_top = min(p for p in (a[2], b[2]) if p is not None)
    frames = slice(first_top + 1)
    completed = slice(first_top)
    same = np.array_equal(case["teacher"][frames, :25], control["teacher"][frames, :25])
    same &= all(np.array_equal(case[key][frames], control[key][frames])
                for key in ("mounts", "mounts_b", "cap", "surface"))
    same &= all(np.array_equal(case[key][completed], control[key][completed])
                for key in ("loads", "duty", "duty_b", "roof"))
    same &= np.array_equal(np.delete(case["watch"][completed], [5, 6], axis=1),
                           np.delete(control["watch"][completed], [5, 6], axis=1))
    door = np.array_equal(case["teacher"][:, 20], control["teacher"][:, 20])
    peak = stats["peak_N"] / baseline["peak_N"] if baseline["peak_N"] > 0 else None
    loss = baseline["stable_slide_m"] - stats["stable_slide_m"]
    stats.update(common_prefix_through_P=first_top, common_prefix=bool(same), door_equal=bool(door),
                 peak_ratio=peak, stable_slide_loss_m=loss,
                 P340_slide_delta_m=stats["P340_slide_m"] - baseline["P340_slide_m"])
    gates = dict(control_discriminating=baseline["step_outer_bad"] > 0 and b[2] is not None,
                 telemetry=not stats["telemetry_errors"], common_prefix=same, door_equal=door,
                 first_events=a[:2] == b[:2] and None not in (a[2], b[2]) and abs(a[2] - b[2]) <= 1,
                 silver_upright=stats["silver_max_tilt_deg"] < 90 and not stats["silver_loaded"],
                 plastic_and_q=stats["max_p_mm"] > 0 and stats["p_backsteps"] == 0 and stats["q_min_mm"] >= 0
                 and stats["unsupported_p_steps"] == 0 and stats["unsupported_p_windows"] == 0
                 and (stats["q_rebound"]["drop_mm"] or 0) >= 1,
                 outer_clearance=stats["frame_outer_bad"] == stats["step_outer_bad"] == 0,
                 layer_clearance=stats["layer_frame_bottom_bad"] == stats["layer_step_bottom_bad"] == 0,
                 outer_convergence=stats["outer_update"] < 1e-9 and stats["outer_iterations"] < 48,
                 inner_convergence=stats["infeasible_point_steps"] == 0 and stats["inner_update_m"] < 1e-11,
                 local_contact=max(stats["inner_constitutive_m"], stats["loaded_outer_abs_m"]) <= 1e-6,
                 peak=peak is not None and peak <= 1.15, slide=loss <= .10)
    stats["failed_checks"] = [name for name, passed in gates.items() if not passed]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=ROOT / ".local/006/runs")
    parser.add_argument("--controls", type=Path, default=ROOT / ".local/005/runs")
    parser.add_argument("--driver", type=Path, default=ROOT / ".local/005/driver/native")
    parser.add_argument("--historical", type=Path,
                        default=ROOT / ".local/snapshot/research/2026-12-30-fusion/solver/shear10001/motion.npz")
    args = parser.parse_args()
    abi_path, cmd_path = args.driver / "static-abi.npz", args.driver / "cmd-0.38726.npz"
    if digest(abi_path) != ABI or digest(cmd_path) != COMMAND or digest(args.historical) != HISTORICAL:
        raise ValueError("fixed input fingerprint")
    abi = arrays(abi_path)
    nodes, yield_force = abi["nodes"], abi["par"][6]
    initial_pose = arrays(cmd_path)["init"].reshape(2, 10)[:, :6]
    controls_record = ROOT / "research/005/runs.json"
    if digest(controls_record) != CONTROL_RECORD:
        raise ValueError("archived controls fingerprint")
    archived = {row["case"]: row for row in json.loads(controls_record.read_text())["attempts"]}
    controls, control_stats, candidates, receipts = {}, {}, {}, {}
    for hz in sorted(set(CASES.values())):
        for method in ("S", "H", "I"):
            label = f"{method}{hz}"
            controls[label], receipt = read_case(args.controls, label, hz)
            if any(receipt[k] != archived[label][k] for k in ("motion", "kernel")):
                raise ValueError(f"{label}: archived control receipt")
            control_stats[label] = summarize(controls[label], nodes, hz, yield_force)
            if control_stats[label]["telemetry_errors"]:
                raise ValueError(f"{label}: {control_stats[label]['telemetry_errors']}")

    for label, hz in CASES.items():
        run, receipts[label] = read_case(args.runs, label, hz, layered=True)
        expected = dict(method="C", kernel=C_KERNEL, parent_kernel=archived[f"I{hz}"]["kernel"],
                        control_motion=archived[f"S{hz}"]["motion"], stiffness_N_m=K, limit_m=TRAVEL)
        if any(receipts[label].get(k) != value for k, value in expected.items()):
            raise ValueError(f"{label}: method, control, or configuration fingerprint")
        if not np.allclose(run["teacher"][0, :20].reshape(2, 10)[:, :6], initial_pose, rtol=0, atol=1e-14):
            raise ValueError(f"{label}: initial pose versus native input")
        stats = candidates[label] = summarize(run, nodes, hz, yield_force)
        compare(run, controls[f"S{hz}"], stats, control_stats[f"S{hz}"])

    historical = arrays(args.historical)
    heights, tilt, _, xy = frame_geometry(historical["teacher"].astype(np.float64), nodes, historical["surface"])
    old_start = suffix((historical["duty"][:, 0] == 40) & (tilt[:, 0] >= 175.))
    old_chords = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    old_stats = dict(first_roof_P=first(historical["duty"][:, 0] > 0), stable_suffix_P=old_start,
                     stable_slide_m=float(old_chords[old_start:].sum()), P340_slide_m=float(old_chords[340:].sum()),
                     frame_outer_min_mm_at=minimum(heights[:, 0]))
    repeated = receipts["C4800"]["motion"] == receipts["C4800r"]["motion"]
    if not repeated:
        candidates["C4800"]["failed_checks"].append("repeat_bytes")
    ledger = [json.loads(line) for line in (args.runs / "attempts.jsonl").read_text().splitlines()]
    if not 3 <= len(ledger) <= 5:
        raise ValueError("solver allocation statements")
    for receipt in receipts.values():
        index = receipt["attempt"] - 1
        keys = ("case", "hz", "kernel", "control_motion", "attempt")
        if not 0 <= index < len(ledger) or any(ledger[index].get(k) != receipt.get(k) for k in keys):
            raise ValueError("solver receipt without matching allocation")
    control_fields = ("first_events_P", "step_outer_min_mm", "step_outer_bad", "peak_N", "stable_suffix_P",
                      "stable_slide_m", "P340_slide_m")
    controls_summary = {case: {key: stats[key] for key in control_fields} for case, stats in control_stats.items()}
    if repeated:
        candidates["C4800r"] = {"matches": "C4800"}
    print(json.dumps(dict(candidates=candidates, control=controls_summary, historical=old_stats, repeat_bytes=repeated,
                          solver_attempts=len(ledger), solver_cpu_s=sum(row["cpu_s"] for row in receipts.values())),
                     ensure_ascii=False, allow_nan=False, separators=(",", ":")))


if __name__ == "__main__":
    main()
