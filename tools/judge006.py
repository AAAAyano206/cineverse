"""Re-score the limited series layer. Public mode uses only the published tables."""
import argparse
import csv
import io
import json
import math
from pathlib import Path

import judge005 as old
from kinematics import require
from roof004 import node_gaps, LIMIT

BASE = old.BASE.parent / "006"
CASES = ("C4800", "C9600")
K, L = 500495.5313304466, .032
FIELDS = old.FIELDS + ("layer7_start_mm layer_max_mm layer_peak_J layer_work_J "
                       "bottom_steps bottom_min_mm bottom_below infeasible "
                       "inner_change_m constitutive_error_m loaded_gap_m peak_s").split()


def read(path):
    return json.loads(path.read_bytes())


def controls():
    data = read(old.BASE / "runs.json")
    values = old.report((old.BASE / "samples.csv").read_bytes(), data)
    require(values == read(old.BASE / "results.json"), "005 results")
    return values, {r["case"]: r for r in data["attempts"]}


def inspect(z, ref, points):
    """Reconstruct the backing separately and test structural rebound without skin travel."""
    import numpy as np
    r, a, g = z["roof"], z["layer"], z["guard"]
    require(a.shape == (480,2,16,12) and g.shape == (480,13) and
            all(np.isfinite(x).all() for x in z.values()), "layout or nonfinite")
    require(np.array_equal(r[...,3]+r[...,4]+a[...,0], r[...,5])
            and np.array_equal(z["surface"][1:], r[:-1,...,5])
            and not z["surface"][0].any(), "skin and structure clock")
    require((a[...,1] <= a[...,0]).all() and (a[...,0] <= a[...,2]).all()
            and np.allclose(.5*K*a[...,0]**2, a[...,3], atol=1e-10, rtol=0)
            and np.allclose(a[...,4], a[...,5]+a[...,6], atol=1e-9, rtol=0), "spring record")
    # Only the structural part goes through the 005 same-site unloading test.
    structure = {k:z[k] for k in ref}
    structure["roof"] = r.copy()
    structure["roof"][...,5] = r[...,3]+r[...,4]
    structure["surface"] = np.zeros_like(z["surface"])
    structure["surface"][1:] = structure["roof"][:-1,...,5]
    detail = old.checks(structure, ref)
    first = min(detail["events"][2], int(np.flatnonzero(ref["loads"][:,1]>0)[0]))
    detail["common_prefix"] &= (not a[:first].any() and
                               np.array_equal(z["surface"][:first+1],ref["surface"][:first+1]))
    bottom = []
    for p, x in enumerate(z["teacher"]):
        if math.cos(x[4])*math.cos(x[5]) < 0:
            d = structure["surface"][p,0]+L
            h = min(node_gaps(x[2],x[4],x[5],points,d))
            bottom.append(h)
            require(p and g[p-1,0] > 0 and g[p-1,1]*1000 <= h+1e-7, "backing clock")
    require(bottom, "no inverted sample")
    j = int(g[:,5].argmax())
    skin = a[:,0]
    i,site = map(int,np.unravel_index(skin[:,:,2].argmax(),(480,16)))
    detail.update(min_backing_frame_mm=min(bottom), min_e_mm=float(a[...,1].min()*1000),
                  max_e_mm=float(a[...,2].max()*1000), max_e_site=site, max_e_P=i,
                  stop_site_steps=int(skin[:,:,7].sum()), max_sweeps=int(g[:,7].max()),
                  energy_peak_s=float(g[j,6]), final_stored_J=float(skin[-1,:,3].sum()),
                  positive_J=float(skin[:,:,5].sum()), negative_J=float(skin[:,:,6].sum()),
                  sites=[])
    for n in range(16):
        contact = np.flatnonzero(r[:,0,n,1] > 0)
        s = skin[:,n]
        require(np.array_equal(contact,np.flatnonzero(s[:,8]>0)), "support timing")
        item = dict(site=n, peak_e_mm=float(s[:,2].max()*1000),
                    final_e_mm=float(s[-1,0]*1000), variation_mm=float(s[:,11].sum()*1000),
                    peak_kN=float(r[:,0,n,0].max()/1000), impulse_Ns=float(r[:,0,n,1].sum()),
                    work_J=float(s[:,4].sum()), stop_steps=int(s[:,7].sum()))
        if contact.size:
            item.update(first_s=float(s[contact[0],8]), last_s=float(s[contact[-1],9]),
                        peak_s=float(s[r[:,0,n,0].argmax(),10]))
        detail["sites"].append(item)
    return detail


def rows(tag, z, points):
    a = z["layer"][:,0]
    for p,row in enumerate(old.series(tag,z,points)):
        g = z["guard"][p]
        e = float(a[p-1,7,0]*1000) if p else 0.
        row[old.FIELDS.index("elastic7_mm")] -= e
        yield row+[e,float(a[p,:,2].max()*1000),float(g[5]),float(a[p,:,4].sum()),
                   int(g[0]),float(g[1]*1000),int(g[3]),int(g[12]),*map(float,g[8:12])]


def extract(runs, driver, previous):
    import numpy as np
    import solve006
    points = solve006.inputs(driver)[-1].copy()
    points[:,2] += .56
    _, old_records = controls()
    plan = [*CASES,"C4800r"]
    logs = [json.loads(v) for v in (runs/"attempts.jsonl").read_text().splitlines()]
    require([v["case"] for v in logs] == plan, "attempt log")
    def load(path, expected):
        data = path.read_bytes()
        require(old.sha(data) == expected, "motion digest")
        with np.load(io.BytesIO(data),allow_pickle=False) as f:
            return dict(f)
    record = dict(attempts=[], details={})
    buf = io.StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(FIELDS)
    for i,(tag,log) in enumerate(zip(plan,logs,strict=True)):
        rec = read(runs/tag/"receipt.json")
        hz = int(tag[1:].rstrip("r"))
        s = old_records["S"+str(hz)]
        require(all(rec[k]==v for k,v in log.items()) and rec["attempt"]==i+1
                and rec["hz"]==hz and rec["method"]=="C" and rec["kernel"]==solve006.KERNEL
                and rec["control_motion"]==s["motion"] and rec["parent_kernel"]==old_records["I"+str(hz)]["kernel"]
                and all(rec[k]==s[k] for k in ("cmd","abi","proxy_base"))
                and rec["stiffness_N_m"]==K and rec["limit_m"]==L, "input or reservation")
        z = load(runs/tag/"motion.npz",rec["motion"])
        record["attempts"].append(rec)
        if tag.endswith("r"):
            require(rec["motion"]==record["attempts"][0]["motion"], "replay")
            continue
        ref = load(previous/s["case"]/"motion.npz",s["motion"])
        record["details"][tag] = inspect(z,ref,points)
        writer.writerows(rows(tag,z,points))
    table = buf.getvalue().encode()
    record["table_sha256"] = old.sha(table)
    return table,record


def evaluate(tag, data, detail, baseline):
    summary = old.summarize(tag,data)
    veto = list(old.judge(summary,baseline,detail))
    require(baseline["steps_below"] > 0 and baseline["peak_kN"] > 0, "invalid control")
    for p,r in enumerate(data):
        require(0 <= r["bottom_below"] <= r["bottom_steps"] <= r["steps"]
                and (r["bottom_below"]>0)==(r["bottom_min_mm"]<LIMIT)
                and r["infeasible"] >= 0, "backing counters")
        if r["peak_kN"]:
            require(p/120 < r["peak_s"] <= (p+1)/120+1e-10, "peak time")
    def high(k):
        return max(r[k] for r in data)
    summary.update(min_backing_end_mm=min(r["bottom_min_mm"] for r in data if r["bottom_steps"]),
                   backing_steps=int(sum(r["bottom_steps"] for r in data)),
                   peak_stored_J=high("layer_peak_J"), layer_work_J=math.fsum(r["layer_work_J"] for r in data),
                   peak_s=data[summary["peak_P"]]["peak_s"], infeasible=int(sum(r["infeasible"] for r in data)),
                   max_inner_change_m=high("inner_change_m"), max_constitutive_error_m=high("constitutive_error_m"),
                   max_loaded_gap_m=high("loaded_gap_m"), peak_ratio=summary["peak_kN"]/baseline["peak_kN"],
                   stable_delta_m=summary["stable_m"]-baseline["stable_m"])
    require(abs(high("layer_max_mm")-detail["max_e_mm"])<1e-9 and
            abs(summary["layer_work_J"]-detail["positive_J"]-detail["negative_J"])<1e-7, "layer totals")
    if detail["min_backing_frame_mm"] < LIMIT or summary["min_backing_end_mm"] < LIMIT:
        veto.append("backing")
    if not 0 <= detail["min_e_mm"] <= detail["max_e_mm"] <= 1000*L:
        veto.append("travel_limit")
    if summary["infeasible"] or high("inner_change_m") >= 1e-11:
        veto.append("inner_solve")
    if max(high("constitutive_error_m"),high("loaded_gap_m")) > 1e-6:
        veto.append("contact_law")
    # Count complete load losses separately from tilt-only interruptions.
    active = range(340,480)
    summary.update(zero_load_after_340=old.spans(i for i in active if not data[i]["roof_ticks"]),
                   low_angle_after_340=old.spans(i for i in active if data[i]["tilt_deg"] < 175.),
                   max_after_340_gap_mm=max(data[i]["start_mm"] for i in active),
                   work_minus_stored_J=summary["layer_work_J"]-detail["final_stored_J"])
    summary["vetoes"] = veto
    return summary


def report(table,record):
    require(old.sha(table)==record["table_sha256"], "altered table")
    baseline, old_records = controls()
    attempts = record["attempts"]
    require([r["case"] for r in attempts]==[*CASES,"C4800r"] and
            attempts[0]["motion"]==attempts[-1]["motion"], "replay")
    for r in attempts:
        ref = old_records["S"+str(r["hz"])]
        require(r["control_motion"]==ref["motion"] and r["stiffness_N_m"]==K and r["limit_m"]==L,
                "control or layer")
    reader = csv.DictReader(io.StringIO(table.decode()))
    require(reader.fieldnames == FIELDS, "columns")
    allrows = [{k:(v if k=="case" else float(v)) for k,v in row.items()} for row in reader]
    require(len(allrows)==960, "row count")
    return {tag:evaluate(tag, allrows[i*480:(i+1)*480],record["details"][tag],baseline["S"+tag[1:]])
            for i,tag in enumerate(CASES)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("runs","driver","previous","export"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--require-pass",action="store_true")
    a = p.parse_args()
    if not (bool(a.runs)==bool(a.driver)==bool(a.previous)) or (a.export and not a.runs):
        p.error("raw mode requires --runs --driver --previous")
    if a.runs:
        table,record = extract(a.runs,a.driver,a.previous)
    else:
        table,record = (BASE/"samples.csv").read_bytes(),read(BASE/"runs.json")
    result = report(table,record)
    for name,content in (("samples.csv",table),("runs.json",old.encode(record)),("results.json",old.encode(result))):
        if a.export:
            with (a.export/name).open("xb") as f:
                f.write(content)
        else:
            require((BASE/name).read_bytes()==content,"mismatch "+name)
    for tag,r in result.items():
        print(tag, "%.8g mm, %.3f kN, %.4f m"%(r["min_end_mm"],r["peak_kN"],r["stable_m"]),r["vetoes"])
    if a.require_pass and any(r["vetoes"] for r in result.values()):
        raise SystemExit(1)


if __name__=="__main__":
    main()
