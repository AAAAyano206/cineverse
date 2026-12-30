"""Cineverse 003. Six offline CPU probes of the pinned Physon graph checkpoint."""
import argparse
import io
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
import torch
from door_source import basis
from kinematics import require
from physon_audit import check_initial_keys
from physon_vehicle import source_pose

HERE = Path(__file__).resolve().parents[1]/"research/003"
WEIGHT = "weights/physon_graph_unified/physon_graph_unified_v1.pt"


def load(repo):
    manifest = json.loads((HERE/"inputs.json").read_text())
    src = repo/"tools/physon_impact"
    for name, digest in manifest["files"].items():
        if name.endswith(".py"):
            require(hashlib.sha256((repo/name).read_bytes()).hexdigest() == digest, name)
    raw = (repo/WEIGHT).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == manifest["files"][WEIGHT], WEIGHT)
    sys.path.insert(0, str(src))
    import graph_unified_schema as schema
    from graph_unified_model import PhysonGraphWorldModel
    from graph_rollout import rollout_pure_model
    from run_pure_physon_rollout import load_scene_for_inference

    ck = torch.load(io.BytesIO(raw), weights_only=True, map_location="cpu")
    keys = "h hidden nx_dim ex_dim ostate_dim n_obj dt_step".split()
    model = PhysonGraphWorldModel(**{k: ck["config"][k] for k in keys})
    model.load_state_dict(ck["state_dict"], strict=True)
    require(ck["config"]["dt_step"] == schema.DT_STEP == .1, "graph clock")
    return schema, model.eval(), load_scene_for_inference, rollout_pure_model


def initial(schema, layout):
    pose = source_pose(None)
    pose[:, 0] -= pose[0, 0]
    pose[:, 2] += .56
    params = dict(k_bump=67500., b_crit_bump=.16, k_anc=180000., b_crit_anc=.4,
                  k_chain=45000., b_crit_chain=.23, mu_road=.84)
    for row, c, speed in zip(pose, "ab", (25., 28.)):
        params.update({c+"x0": row[0], c+"y0": row[1], c+"yaw": np.degrees(row[3]), c+"v0": speed})
    p, v = schema.initial_solid_positions(layout, params)
    for j, row in enumerate(pose):
        for start, local in [(36*j, schema.ch_local_centered(layout)), (72+12*j, layout["bump_local"])]:
            p[start:start+len(local)] = row[:3] + local @ basis(row[3:]).T
    # Synthetic, unsettled water. These parameters do not reproduce Union30 terrain.
    p[316:] = np.indices((62, 16, 4)).reshape(3, -1).T*.7 + [-1.65, 2.35, -2.85]
    mass = np.repeat([1500/36, 11., 30., 10000., 343.], [72, 24, 110, 110, 3968])
    return dict(P0=p, V0=v, params_json=json.dumps(params), node_mass=mass.astype("f4"),
                water_surface_z0=-1.07, n_water=3968)


def compare(a, b):
    x, y = a[0].astype(float), b[0].astype(float)
    delta = np.linalg.norm(x-y, axis=2)
    body = np.linalg.norm((x-y)[:, :36].mean(1), axis=1)
    return dict(max_node_m=float(delta.max()), first_A_m=float(body[1]), max_A_m=float(body.max()),
                final_A_m=float(body[-1]), bond_bit_differences=int((a[1] != b[1]).sum()))


def prebroken_control(repo):
    """One extra ablation. Change only one known bumper bit on the original rest geometry."""
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    schema, model, loader, run = load(repo)
    layout = schema.make_static_layout(3968)
    init = initial(schema, layout)
    check_initial_keys(init)
    mask = np.zeros(layout["L_s"], dtype=bool)
    mask[0] = True
    require(layout["b_cat"][0] == 0, "bumper topology")
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"explicit.npz"
        np.savez(path, **init)
        s, has_gt = loader(path, duration=4.)
    require(not has_gt and all(np.array_equal(s[k], init[k]) for k in ("P0","V0")), "initial readback")
    # The lower-level rollout reads B0 at t=0. Keep the placeholder's first row in sync.
    s["B0"] = mask.copy()
    s["B"][0] = mask
    pos, broken, info = run(model, s, torch.device("cpu"), t_start=0, n_frames_out=41,
                            break_thr=.6, advance=4)
    require(pos.shape == (41,4284,3) and np.isfinite(pos).all() and broken.shape == (41,335)
            and np.array_equal(broken[0],mask) and broken[:,0].all()
            and not (broken[:-1] & ~broken[1:]).any() and (pos[:,206:316] == init["P0"][206:316]).all(),
            "prebroken propagation")
    return dict(forwards=info["n_model_calls"], frames=len(pos), bit=0, category="bumper",
                preserved_samples=int(broken[:,0].sum()), broken_end=int(broken[-1].sum()),
                final_A_m=pos[-1,:36].astype(float).mean(0).tolist())


def probe(repo):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    schema, model, loader, run = load(repo)
    layout = schema.make_static_layout(3968)
    n, m = layout["N"], layout["L_s"]
    require((n, m) == (4284, 335), "topology")
    init = initial(schema, layout)
    p, v = init["P0"], init["V0"]
    lengths, stiffness, critical = schema.bond_structural_params(layout, p, json.loads(init["params_json"]))
    # Both keys are present here. Only the trajectory-format controls have P and B.
    archive = dict(init, P=p + np.arange(41, dtype="f4")[:, None, None]*.1*v,
                   B=np.zeros((41, m), bool), bL0=lengths, bk=stiffness, bbcrit=critical)
    varied = dict(archive, P=archive["P"].copy())
    varied["P"][2, :36, 0] += .2
    speed = dict(init, V0=v.copy())
    speed["V0"][:36, 0] += 1.
    cases = {}
    with tempfile.TemporaryDirectory() as tmp:
        def scene(name, payload, has_archive=False):
            path = Path(tmp)/(name+".npz")
            np.savez(path, **payload)
            s, flag = loader(path, duration=4.)
            require(flag == has_archive and np.array_equal(s["P0"], p), name)
            return s
        for name in ("start", "replay", "placeholder"):
            cases[name] = scene(name, init)
        cases["placeholder"]["P"][2, :36, 0] += .2
        cases["speed"] = scene("speed", speed)
        cases["archive"] = scene("archive", archive, True)
        cases["archive_changed"] = scene("archive_changed", varied, True)
        # Loader defaults to an intact state even if a B0 key is supplied alone.
        damaged = np.zeros(m, bool)
        damaged[0] = True
        readback = scene("load_only", dict(init, B0=damaged))
        restored_bits = int(readback["B0"].sum())
    outcomes, summary = {}, {}
    for name, s in cases.items():
        print("CPU", name, file=sys.stderr, flush=True)
        result = run(model, s, torch.device("cpu"), t_start=0, n_frames_out=41, break_thr=.6, advance=4)
        pos, broken, info = result
        outcomes[name] = result
        valid = (pos.shape == (41,n,3) and broken.shape == (41,m) and np.isfinite(pos).all()
                 and not (broken[:-1] & ~broken[1:]).any() and (pos[:,206:316] == p[206:316]).all()
                 and np.array_equal(pos[0], p) and np.array_equal(broken[0], s["B0"]))
        require(valid, name)
        summary[name] = dict(frames=len(pos), forwards=info["n_model_calls"], checks=True,
                             final_broken=int(broken[-1].sum()), A_vx=float(s["V0"][:36,0].astype(float).mean()))
    comparisons = {k: compare(outcomes["start"], outcomes[k]) for k in ("replay","placeholder","speed")}
    comparisons["archive_change"] = compare(outcomes["archive"], outcomes["archive_changed"])
    for k in ("replay", "placeholder"):
        require(comparisons[k]["max_node_m"] <= 1e-5 and not comparisons[k]["bond_bit_differences"], k)
    require(comparisons["speed"]["first_A_m"] > 1e-5, "positive control")
    return dict(revision=json.loads((HERE/"inputs.json").read_text())["revision"],
                torch=str(torch.__version__), numpy=np.__version__, device="cpu", dt_s=.1,
                nodes=n, bonds=m, bonds_by_category=np.bincount(layout["b_cat"]).tolist(),
                initial_only_B0_load=dict(requested=1, restored=restored_bits), runs=summary,
                comparison=comparisons, start_AB_centers_m=np.stack(
                    [outcomes["start"][0][:, j:j+36].astype(float).mean(1) for j in (0,36)],1).round(6).tolist())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--prebroken", action="store_true", help="run only the separate one-bit control")
    args = ap.parse_args()
    experiment = prebroken_control if args.prebroken else probe
    print(json.dumps(experiment(args.repo.resolve()), indent=2, allow_nan=False))
