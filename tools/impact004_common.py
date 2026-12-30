"""Frozen inputs and artifact format for the 004-A contact discrimination scan."""

import hashlib
import json
import os
from pathlib import Path

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

DESIGN = Path(__file__).resolve().parents[1] / "research/004/a/design.md"
DESIGN_SHA = "c7c5958a74a5de55df87794ee731c0899101e14d202bf44409681775cfbbd6f6"
CASES = tuple(zip((f"A{i:02d}" for i in range(1, 10)),
                  (0.20, 0.80, 1.27, 1.53, 1.72, 1.78, 1.83, 1.96, 2.25)))
REPLAY = CASES[4]
SPEEDS = (25.0, 15.0)
WINDOW_S = 4
PREDICTION_HZ = 10
REFERENCE_HZ = 240
OVERLAP_M = .002
LOADED_N = 1.0
TIMING_TOLERANCE_S = .10
PARTS = (
    "chassis", *(f"bumper_{i}" for i in range(1, 9)),
    "wheel_front_left", "wheel_front_right", "wheel_rear_left", "wheel_rear_right",
)
CHASSIS_HALF = (2.0, .60, .28)
BUMPER_HALF = (.14, .10, .12)
BUMPER_OFFSETS = tuple((-2.18, float(y), .02) for y in np.linspace(-.75, .75, 8))
WHEEL_OFFSETS = ((1.30, .78, -.25), (1.30, -.78, -.25),
                 (-1.30, .78, -.25), (-1.30, -.78, -.25))
RADIUS, HALF_WIDTH = .33, .12


def origins(offset):
    return np.array([[-12., 0., .58], [0., offset, .58]])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_design():
    if sha(DESIGN) != DESIGN_SHA:
        raise ValueError("frozen design hash mismatch")


def write_json(path, data):
    with path.open("x", encoding="utf-8") as result:
        json.dump(data, result, ensure_ascii=False, allow_nan=False, indent=2)
        result.write("\n")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def event(path, stage, case):
    # Append before dispatch so a failing or interrupted run also consumes its slot.
    with path.open("a", encoding="utf-8") as receipt:
        receipt.write(json.dumps({"stage": stage, "case": case}) + "\n")


def case_runs(directory, stage):
    journal = directory / f"{stage}_attempts.jsonl"
    if journal.exists():
        raise FileExistsError(f"{stage} already attempted in this run directory")
    for name, offset in (*CASES, ("A05_replay", REPLAY[1])):
        event(journal, stage, name)
        yield name, offset
