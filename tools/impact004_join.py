"""Verify the two completed 004-A phases and export sanitized comparison results."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean

from impact004_common import (
    CASES, DESIGN_SHA, LOADED_N, PREDICTION_HZ, REFERENCE_HZ, TIMING_TOLERANCE_S, WINDOW_S,
    check_design, read_json, sha, write_json,
)

METHODS = ("u_main", "constant_velocity")


def check_event(case, hz):
    time_s = case["first_t_s"]
    if (case["contact"] != (time_s is not None)
            or case["contact"] != (case["first_pair"] is not None)):
        raise ValueError("inconsistent contact flag, time or part identity")
    if time_s is not None and (not 0 < time_s <= WINDOW_S or abs(hz * time_s - round(hz * time_s)) > 1e-8):
        raise ValueError("first contact off the frozen clock")


def compare(prediction, reference):
    check_event(prediction, PREDICTION_HZ)
    check_event(reference, REFERENCE_HZ)
    label = {
        (True, True): "TP", (True, False): "FP",
        (False, True): "FN", (False, False): "TN",
    }[prediction["contact"], reference["contact"]]
    error = prediction["first_t_s"] - reference["first_t_s"] if label == "TP" else None
    return label, error


def pair_name(case):
    pair = case["first_pair"]
    return f"A:{pair[0]} B:{pair[1]}" if pair else None


def method_metrics(rows, method):
    counts = Counter(row[f"{method}_class"] for row in rows)
    absolute = [abs(row[f"{method}_timing_error_s"]) for row in rows if row[f"{method}_class"] == "TP"]
    return {
        "tp": counts["TP"], "tn": counts["TN"], "fp": counts["FP"], "fn": counts["FN"],
        "correct": counts["TP"] + counts["TN"],
        "mean_abs_first_contact_error_s": mean(absolute) if absolute else None,
        "max_abs_first_contact_error_s": max(absolute, default=None),
        "true_positive_timing_within_tolerance": sum(error <= TIMING_TOLERANCE_S + 1e-12 for error in absolute),
    }


def utc(unix_ns):
    seconds, nanos = divmod(unix_ns, 10**9)
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S") + f".{nanos:09}Z"


def join(directory):
    check_design()
    prediction_path, reference_path = directory / "predictions.json", directory / "reference.json"
    seal = read_json(directory / "prediction_seal.json")
    prediction, reference = read_json(prediction_path), read_json(reference_path)
    if (sha(prediction_path) != seal["prediction_sha256"] or seal != reference["prediction_seal"]
            or seal["design_sha256"] != DESIGN_SHA or prediction["design_sha256"] != DESIGN_SHA
            or reference["design_sha256"] != DESIGN_SHA
            or seal["sealed_unix_ns"] >= reference["started_unix_ns"]):
        raise ValueError("004-A seal integrity or execution order failed")
    if prediction["prediction_hz"] != PREDICTION_HZ or reference["reference_hz"] != REFERENCE_HZ:
        raise ValueError("phase clock changed")
    names = [*(name for name, _ in CASES), "A05_replay"]
    if (seal["cases"] != names or list(prediction["cases"]) != names or list(reference["cases"]) != names
            or not prediction["a05_replay_exact"] or not reference["a05_replay_exact"]
            or prediction["cases"]["A05"] != prediction["cases"]["A05_replay"]
            or reference["cases"]["A05"] != reference["cases"]["A05_replay"]):
        raise ValueError("case scan or A05 replay incomplete")
    for stage, artifact in (("model", prediction), ("reference", reference)):
        if artifact["resources"]["runs"] != len(names):
            raise ValueError(f"{stage} resource count does not match case count")
    for name in names:
        for method in METHODS:
            track = prediction["cases"][name][method]["track"]
            if [row["native_sample"] for row in track] != list(range(WINDOW_S * PREDICTION_HZ + 1)):
                raise ValueError("native tracks do not cover the frozen window")
        track = reference["cases"][name]["track"]
        if [row["substep"] for row in track] != list(range(WINDOW_S * REFERENCE_HZ + 1)):
            raise ValueError("reference tracks do not cover the frozen window")

    rows = []
    for name, offset in CASES:
        forecast = prediction["cases"][name]
        observed = reference["cases"][name]
        if forecast["offset_m"] != offset or observed["offset_m"] != offset:
            raise ValueError("lateral offsets changed")
        first = observed["first_loaded_contact"]
        if bool(first) != observed["contact"] or (first and first["normal_n"] <= LOADED_N):
            raise ValueError("invalid first loaded contact")
        row = {
            "case": name, "offset_m": offset, "reference_contact": observed["contact"],
            "reference_first_s": observed["first_t_s"], "reference_first_pair": pair_name(observed),
            "reference_first_normal_n": first["normal_n"] if first else None,
            "reference_first_step": first["substep"] if first else None,
        }
        for method in METHODS:
            guess = forecast[method]
            label, error = compare(guess, observed)
            row.update({
                f"{method}_contact": guess["contact"], f"{method}_first_s": guess["first_t_s"],
                f"{method}_class": label, f"{method}_timing_error_s": error,
                f"{method}_first_pair": pair_name(guess),
            })
        broken_count = forecast["u_main"]["broken_count_by_sample"]
        row["u_main_first_broken_s"] = next((i / PREDICTION_HZ for i, count in enumerate(broken_count) if count), None)
        row["u_main_broken_keys_at_end"] = broken_count[-1]
        rows.append(row)

    metrics = {method: method_metrics(rows, method) for method in METHODS}
    common = [row for row in rows if all(row[f"{method}_class"] == "TP" for method in METHODS)]
    shared_mae = {
        method: mean(abs(row[f"{method}_timing_error_s"]) for row in common) if common else None
        for method in METHODS
    }
    positive = sum(row["reference_contact"] for row in rows)
    model, cv = (metrics[method] for method in METHODS)
    better = model["correct"] > cv["correct"] or bool(common and shared_mae["u_main"] < shared_mae["constant_velocity"] - 1e-12)
    gates = {
        "reference_has_both_classes": 0 < positive < len(rows),
        "u_main_zero_misclassifications": model["correct"] == len(rows),
        "u_main_all_true_positives_within_tolerance": 0 < model["tp"] == model["true_positive_timing_within_tolerance"],
        "better_than_constant_velocity": better,
    }

    attempts = {}
    for stage in ("model", "reference"):
        path = directory / f"{stage}_attempts.jsonl"
        events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        if events != [{"stage": stage, "case": name} for name in names]:
            raise ValueError(f"{stage} attempt journal does not match the completed scan")
        attempts[stage] = len(events)

    return rows, {
        "design_sha256": DESIGN_SHA, "prediction_sha256": seal["prediction_sha256"],
        "reference_sha256": sha(reference_path),
        "prediction_sealed_at_utc": utc(seal["sealed_unix_ns"]),
        "reference_started_at_utc": utc(reference["started_unix_ns"]),
        "reference_engine": reference["engine"] + " " + reference["engine_version"],
        "upstream_revision": prediction["upstream_revision"],
        "checkpoint_sha256": prediction["checkpoint_sha256"],
        "reference_cases_positive": positive, "reference_cases_negative": len(rows) - positive,
        "window_s": WINDOW_S, "prediction_hz": PREDICTION_HZ, "reference_hz": REFERENCE_HZ,
        "timing_tolerance_s": TIMING_TOLERANCE_S, "metrics": metrics,
        "model_forward_calls": sum(case["u_main"]["rollout"]["forward_calls"] for case in prediction["cases"].values()),
        "shared_true_positive_cases": [row["case"] for row in common],
        "shared_true_positive_mae_s": shared_mae, "gates": gates, "local_gate_pass": all(gates.values()),
        "replay": {"case": "A05", "predictions_exact": True, "reference_exact": True},
        "attempts": attempts, "resources": {"model": prediction["resources"], "reference": reference["resources"]},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows, report = join(args.run_dir)
    with (args.out / "cases.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.out / "report.json", report)
