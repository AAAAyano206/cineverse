"""003. Recompute the two published tables and the 120 -> 10 Hz contact transfer."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from kinematics import require

HERE = Path(__file__).resolve().parents[1]/"research/003"
LOADS = ("side_N", "curb_N", "roof_N")
MOTION = "b41feae14e2fbcf10b2f234b78c40eaef0c51a7c4318c571b9f56353e80e1c31"
FACING = "afa58e841048407923ce22ec34bcb7a648cb201de43cd7b5dd381072c7bc1548"
SEAL = "724d7c9816210e443f2d9c432f1ba4b986e991690267648ad4ee4595598f7634"
MANIFEST = "e674e422ef9d9b2250c0f34026c95b8da5cb25f82a616cef7f03b919c3887ef4"


def check_initial_keys(fields):
    """Reject ambiguous or trajectory-shaped inputs before the upstream loader can choose a path."""
    expected = {"P0", "V0", "params_json", "node_mass", "water_surface_z0", "n_water"}
    require(set(fields) == expected, "explicit initial state required, pass prebroken mask separately")


def read(path, digest):
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f"changed input {path.name}")
    return raw.decode("utf-8")


def score(items):
    bins = {k: [] for k in ("TP", "FP", "FN", "TN")}
    for name, model, truth in items:
        require(type(model) is bool and type(truth) is bool, "missing event flag")
        bins[("TP" if truth else "FP") if model else ("FN" if truth else "TN")].append(name)
    return dict(counts={k: len(ids) for k, ids in bins.items()}, false_positive=bins["FP"], false_negative=bins["FN"])


def tables(repo):
    manifest = json.loads(read(HERE/"inputs.json", MANIFEST))
    def data(name):
        return json.loads(read(repo/name, manifest["files"][name]))
    v = data("results/physon_pure_v2/single_main_groups_eval.json")
    graph = data("docs/assets/physon_graph_unified/test_metrics.json")
    pit = v["detail"]["pit_roll_zs_test"]
    other = data("results/physon_pure_v2/u_main_canon_groups_eval.json")["detail"]["pit_roll_zs_test"]
    canon = {x["scene"]: x for x in other}
    require(len(other) == len(canon) == 24 and canon.keys() == {r["scene"] for r in pit}, "same 24 PIT IDs")
    rows, base = graph["rows_model"], graph["rows_base"]
    require(len(pit) == len({x["scene"] for x in pit}) == 24 and all(x["finite"] for x in pit), "PIT pairing")
    def errors(series):
        d = {r["scene_idx"]: r["carAB_series_rmse"] for r in series}
        require(len(d) == len(series) == 32, "graph pairing")
        return d
    rmse, naive = errors(rows), errors(base)
    require(rmse.keys() == naive.keys(), "baseline scenes")
    angles = [(r["scene"],r["rollB_max_model_deg"],r["rollB_max_gt_deg"]) for r in pit]
    vehicle = dict(n=len(pit), prefix_s=v["config"]["dt"]*v["config"]["t_start"],
        roll45=score((i,m>=45,t>=45) for i,m,t in angles),
        mean_roll_deg=[mean(x) for x in list(zip(*angles))[1:]],
        roll_mae_deg=mean(abs(m-t) for _,m,t in angles),
        mean_node_rmse_m=mean(r["pos_rmse_m"] for r in pit),
        mean_final_node_rmse_m=mean(r["end_pos_rmse_m"] for r in pit),
        mean_final_break_fraction_abs_error=[mean(abs(r[f"brk{c}_model_frac"]-r[f"brk{c}_gt_frac"]) for r in pit)
                                            for c in "AB"])
    differences = [abs(m-canon[i]["rollB_max_model_deg"]) for i,m,_ in angles]
    require(all(canon[i]["rollB_max_gt_deg"] == t for i,_,t in angles), "different PIT references")
    vehicle["canon_crosscheck"] = dict(same_ids=len(canon), changed_angles=sum(d>0 for d in differences),
        max_difference_deg=max(differences),
        changed_classes=sum((m>=45) != (canon[i]["rollB_max_model_deg"]>=45) for i,m,_ in angles))
    f1 = [r["bond_break_F1_end"] for r in rows]
    g = dict(n=len(rows), mean_rmse_m=mean(rmse.values()), median_rmse_m=median(rmse.values()),
        mean_naive_rmse_m=mean(naive.values()), wins=sum(rmse[i] < naive[i] for i in rmse),
        losses=[i for i in rmse if rmse[i] > naive[i]], best_scene=min(rmse,key=rmse.get),
        best_rmse_m=min(rmse.values()), mean_final_bond_f1=mean(f1), range_final_bond_f1=[min(f1),max(f1)])
    for k in ("B_in_water","A_onroad","collision_happened"):
        truth = k + ("_gt" if k=="collision_happened" else "_gt_ev")
        g[k] = score((r["scene_idx"], r[k+"_model"], r[truth]) for r in rows)
    return dict(revision=manifest["revision"], vehicle=vehicle, graph=g)


def measure(pairs):
    positive = [(p,n) for p,n in pairs if n>0]
    peak = max(positive, key=lambda x: x[1]) if positive else (None,None)
    return dict(positive_count=len(positive), first_P=positive[0][0] if positive else None,
                peak_P=peak[0], peak_N=peak[1])


def signals():
    rows = list(csv.DictReader(read(HERE.parent/"001/motion.csv", MOTION).splitlines()))
    require([int(x["P"]) for x in rows] == list(range(480)), "original clock")
    return {k: [float(x[k]) for x in rows] for k in LOADS}


def pack(source):
    """Keep every load record with its source sample. No predictions enter this structure."""
    require(all(k in source and len(source[k]) == 480 for k in LOADS), "missing channel or sample")
    return [{k: [[i, source[k][i]] for i in range(p,p+12)] for k in LOADS} for p in range(0,480,12)]


def verify_packed(bins, original):
    require(len(bins) == 40, "missing interval")
    for j, bucket in enumerate(bins):
        for k in LOADS:
            require(k in bucket and bucket[k] == [[i, original[k][i]] for i in range(12*j,12*j+12)],
                    f"missing or changed {k} in interval {j}")


def transfer():
    src = signals()
    bins = pack(src)
    verify_packed(bins, src)
    events = {}
    for k, values in src.items():
        full, sampled = measure(enumerate(values)), measure(list(enumerate(values))[::12])
        kept = measure(x for b in bins for x in b[k])
        require(full == kept, k)
        events[k] = dict(source=full, stride12=sampled, sidecar=kept,
                         active_bins=[j for j,b in enumerate(bins) if any(n>0 for _,n in b[k])])
    require([v["source"]["first_P"] for v in events.values()] == [109,182,339], "load onset")
    facing = list(csv.DictReader(read(HERE.parent/"001d/facing.csv", FACING).splitlines()))
    require(len(facing) == 235, "door sample count")
    def risk(rows):
        c = [(int(x["token"]),float(x["world_cos"])) for x in rows]
        return dict(samples=len(c), grazing=sum(abs(v)<=.1 for _,v in c), back=sum(v<=0 for _,v in c),
                    union=sum(v<=.1 for _,v in c), T20_grazing=sum(t==20 and abs(v)<=.1 for t,v in c))
    return dict(events=events, door=dict(source=risk(facing),stride12=risk(x for x in facing if int(x["P"])%12==0)))


def verify():
    def report(name):
        return json.loads((HERE/(name+".json")).read_text())
    read(HERE/"sealed.md", SEAL)
    read(HERE/"media.json", "249a0c1e1c4e55dc7bcc03ef24fce7f321ec304f3cb4c966ed56f8a8ba85d8cc")
    manifest = json.loads(read(HERE/"inputs.json", MANIFEST))
    g, v, geom = (report(k) for k in ("graph","vehicle","geometry"))
    require(g["revision"] == v["upstream_commit"] == report("scores")["revision"] == manifest["revision"], "revision")
    require(transfer() == report("transfer"), "time transfer")
    require(len(g["runs"]) == 6 and all(r["frames"] == 41 and r["checks"] for r in g["runs"].values()), "graph")
    for k in ("replay", "placeholder"):
        delta = g["comparison"][k]
        require(delta["max_node_m"] <= 1e-5 and delta["bond_bit_differences"] == 0, k)
    require(g["comparison"]["speed"]["first_A_m"] > 1e-5 and
            g["comparison"]["archive_change"]["first_A_m"] > 1e-5, "sensitivity")
    require(g["initial_only_B0_load"] == dict(requested=1,restored=0), "damage load changed")
    control = report("prebroken")
    require(control["bit"] == 0 and control["category"] == "bumper" and
            control["preserved_samples"] == control["frames"] == 41, "explicit prebroken control")
    checks = v["checks"]
    require(len(v["runs"]) == 4 and all(r["native_samples_including_p0"] == 41 for r in v["runs"].values())
            and checks["replay_max_node_distance_m"] <= 1e-5 and all(checks[k] for k in (
                "all_complete_and_finite", "replay_broken_arrays_equal", "replay_state_sha256_equal",
                "no_recovered_or_nonbreakable_keys_set", "prebroken_link_stays_broken",
                "speed_control_detected", "p0_geometry_roundtrip_pass")), "vehicle")
    for k in ("vehicle","graph"):
        m = geom[k]
        require(m["poses"] == 80 and max(m["max_center_m"],m["max_virtual_end_m"]) <= .001 and
                m["max_axis_angle_deg"] <= .1, k)
    require(geom["P"] == list(range(0,480,12)), "paired clock")
    require(len(v["baseline_geometry"]["blue_A_and_silver_B_pose_by_sample"]) ==
            len(g["start_AB_centers_m"]) == 41, "native trajectories")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, help="also verify published per-scene scores against the upstream JSONs")
    ap.add_argument("--emit", choices=("transfer","scores"))
    args = ap.parse_args()
    if args.emit == "scores" and args.repo is None:
        ap.error("--emit scores needs --repo")
    if args.emit:
        print(json.dumps(transfer() if args.emit=="transfer" else tables(args.repo), indent=2, allow_nan=False))
    else:
        verify()
        if args.repo:
            require(tables(args.repo) == json.loads((HERE/"scores.json").read_text()), "upstream counts")
        print("003 记录与抽样复核通过。仅供离线对照，四秒联合验收仍未通过。")
