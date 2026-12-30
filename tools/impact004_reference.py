"""Run the sealed 004-A cases in an independent MuJoCo constrained rigid-body world."""

import argparse
from pathlib import Path
import platform
import time
from xml.etree import ElementTree as ET

from impact004_common import (
    BUMPER_HALF, BUMPER_OFFSETS, CHASSIS_HALF, DESIGN_SHA, HALF_WIDTH, LOADED_N, PARTS,
    RADIUS, REFERENCE_HZ, REPLAY, SPEEDS, WHEEL_OFFSETS, WINDOW_S, case_runs, check_design,
    np, origins, read_json, write_json,
)
import mujoco


def xyz(values):
    return " ".join(map(str, values))


def mjcf(offset):
    root = ET.Element("mujoco", model="004-A")
    ET.SubElement(root, "compiler", usethread="false")
    option = ET.SubElement(root, "option", timestep=str(1 / REFERENCE_HZ), gravity="0 0 -9.81",
                           solver="Newton", iterations="50", integrator="Euler")
    ET.SubElement(option, "flag", autoreset="disable", island="disable")
    world = ET.SubElement(root, "worldbody")
    ET.SubElement(world, "geom", name="road", type="plane", size="300 300 1", friction="0.8 0.005 0.02",
                  condim="6", contype="4", conaffinity="3", priority="0")
    for car, origin in enumerate(origins(offset)):
        label = ("A", "B")[car]
        mask = {"contype": str(car + 1), "conaffinity": str(6 - car)}
        body = ET.SubElement(world, "body", name=label, pos=xyz(origin))
        ET.SubElement(body, "freejoint", name=f"{label}_free")
        ET.SubElement(body, "geom", name=f"{label}_chassis", type="box", size=xyz(CHASSIS_HALF), mass="1320",
                      friction="0.05 0.005 0", condim="3", priority="1", **mask)
        for part, pos in zip(PARTS[1:9], BUMPER_OFFSETS):
            ET.SubElement(body, "geom", name=f"{label}_{part}", type="box", pos=xyz(pos), size=xyz(BUMPER_HALF),
                          mass="12", friction="0.8 0.005 0.03", condim="3", priority="1", **mask)
        for part, pos in zip(PARTS[9:], WHEEL_OFFSETS):
            wheel = ET.SubElement(body, "body", pos=xyz(pos))
            name = f"{label}_{part}"
            ET.SubElement(wheel, "joint", name=f"{name}_spin", type="hinge", axis="0 1 0")
            ET.SubElement(wheel, "geom", name=name, type="cylinder", size=xyz((RADIUS, HALF_WIDTH)),
                          quat="0.7071067811865476 -0.7071067811865476 0 0",
                          mass="25", friction="0.8 0.005 0.02", condim="6", priority="1", **mask)
    return ET.tostring(root, encoding="unicode")


def car_pairs(model):
    pairs = {}
    for i in range(model.ngeom):
        name = model.geom(i).name
        if name.startswith(("A_", "B_")):
            pairs[i] = name[0], name[2:]
    return pairs


def cross_parts(owners, contact):
    a, b = owners.get(contact.geom1), owners.get(contact.geom2)
    if a is None or b is None or a[0] == b[0]:
        return None
    return (a[1], b[1]) if a[0] == "A" else (b[1], a[1])


def initialise(offset):
    model = mujoco.MjModel.from_xml_string(mjcf(offset))
    data = mujoco.MjData(model)
    expected = np.array(((0., 0., 0.), *BUMPER_OFFSETS, *WHEEL_OFFSETS))
    for label, speed in zip(("A", "B"), SPEEDS):
        free = model.joint(f"{label}_free")
        data.qvel[int(free.dofadr[0])] = speed
        for name in PARTS[9:]:
            hinge = model.joint(f"{label}_{name}_spin")
            data.qvel[int(hinge.dofadr[0])] = speed / RADIUS
    mujoco.mj_forward(model, data)

    owners = car_pairs(model)
    if len(owners) != 2 * len(PARTS):
        raise ValueError("compiled model omitted a contact part")
    for label, origin, speed in zip(("A", "B"), origins(offset), SPEEDS):
        free = model.joint(f"{label}_free")
        idx_q, idx_v = int(free.qposadr[0]), int(free.dofadr[0])
        if (not np.array_equal(data.qpos[idx_q:idx_q + 7], [*origin, 1, 0, 0, 0])
                or not np.array_equal(data.qvel[idx_v:idx_v + 6], [speed, 0, 0, 0, 0, 0])
                or not np.isclose(model.body_subtreemass[model.body(label).id], 1516)):
            raise ValueError("reference initial chassis state differs from frozen design")
        for i, name in enumerate(PARTS):
            geom = model.geom(f"{label}_{name}")
            if not np.allclose(data.geom_xpos[geom.id], origin + expected[i], atol=1e-12, rtol=0):
                raise ValueError("reference initial contact geometry differs from frozen design")
            if i >= 9:
                hinge = model.joint(f"{label}_{name}_spin")
                ih_q, ih_v = int(hinge.qposadr[0]), int(hinge.dofadr[0])
                rotation = data.geom_xmat[geom.id].reshape(3, 3)
                if (data.qpos[ih_q] != 0 or data.qvel[ih_v] != speed / RADIUS
                        or not np.allclose(rotation[:, 2], [0, 1, 0], atol=1e-12, rtol=0)
                        or not np.array_equal(geom.size[:2], [RADIUS, HALF_WIDTH])):
                    raise ValueError("reference initial wheel state differs from frozen design")
            elif not np.array_equal(geom.size, CHASSIS_HALF if i == 0 else BUMPER_HALF):
                raise ValueError("reference initial box dimensions differ from frozen design")

    if any(cross_parts(owners, contact) is not None for contact in data.contact):
        raise ValueError("reference has cross-car geometric contact at P0")
    return model, data, owners


def integrate(offset):
    model, data, owners = initialise(offset)
    body_qpos = [int(model.joint(f"{label}_free").qposadr[0]) for label in ("A", "B")]
    local_force = np.zeros(6)
    track = [{
        "substep": 0, "t_s": 0., "chassis_xyz_m": origins(offset).tolist(),
        "cross_contact_count": 0, "loaded_contact_count": 0, "max_normal_n": 0.,
        "sum_normal_n": 0., "max_force_pair": None,
    }]
    first = None
    for substep in range(1, WINDOW_S * REFERENCE_HZ + 1):
        mujoco.mj_step(model, data)
        t_s = substep / REFERENCE_HZ
        if (abs(data.time - t_s) > 1e-10 or not np.isfinite(data.qpos).all()
                or not np.isfinite(data.qvel).all() or not np.isfinite(data.qacc).all()
                or any(warning.number for warning in data.warning)):
            raise ValueError(f"invalid solver step {substep}")

        loads = []
        for index, contact in enumerate(data.contact):
            pair = cross_parts(owners, contact)
            if pair is not None:
                mujoco.mj_contactForce(model, data, index, local_force)
                if not np.isfinite(local_force).all():
                    raise ValueError(f"nonfinite contact load at {substep}")
                loads.append((float(local_force[0]), pair, float(contact.dist),
                              contact.pos.tolist(), contact.frame[:3].tolist()))

        loaded = sum(sample[0] > LOADED_N for sample in loads)
        max_load = max(loads, default=(0., None, None, None, None), key=lambda sample: sample[0])
        row = {
            "substep": substep, "t_s": t_s,
            "chassis_xyz_m": [data.qpos[i:i + 3].tolist() for i in body_qpos],
            "cross_contact_count": len(loads), "loaded_contact_count": loaded,
            "max_normal_n": max_load[0], "sum_normal_n": sum(sample[0] for sample in loads),
            "max_force_pair": max_load[1],
        }
        if first is None and loaded:
            first = {"step_end_s": t_s, "step_start_s": (substep - 1) / REFERENCE_HZ,
                     "substep": substep, "normal_n": max_load[0], "part_pair": max_load[1],
                     "solver_contact_distance_m": max_load[2], "world_point_m": max_load[3],
                     "solver_frame_axis_world": max_load[4]}
        track.append(row)

    return {
        "contact": first is not None, "first_t_s": first["step_end_s"] if first else None,
        "first_pair": first["part_pair"] if first else None,
        "first_loaded_contact": first, "track": track,
    }


def run(directory):
    check_design()
    if mujoco.__version__ != "3.6.0":
        raise ValueError("reference engine version differs from the frozen design")
    seal = read_json(directory / "prediction_seal.json")
    started_ns = time.time_ns()
    if (seal["design_sha256"] != DESIGN_SHA or len(bytes.fromhex(seal["prediction_sha256"])) != 32
            or started_ns <= seal["sealed_unix_ns"]):
        raise ValueError("a valid earlier prediction seal is required")

    started, cpu_started = time.monotonic(), time.process_time()
    cases = {name: {"offset_m": offset, **integrate(offset)}
             for name, offset in case_runs(directory, "reference")}
    replay_same = cases[REPLAY[0]] == cases["A05_replay"]
    if not replay_same:
        raise ValueError("A05 reference replay changed")
    write_json(directory / "reference.json", {
        "design_sha256": DESIGN_SHA, "prediction_seal": seal, "started_unix_ns": started_ns,
        "reference_hz": REFERENCE_HZ, "engine": "MuJoCo", "engine_version": mujoco.__version__,
        "resources": {"runs": len(cases), "threads": 1, "cpu_s": time.process_time() - cpu_started,
                      "wall_s": time.monotonic() - started, "python": platform.python_version(),
                      "numpy": np.__version__},
        "a05_replay_exact": replay_same, "cases": cases,
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    args = parser.parse_args()
    run(args.run_dir)
