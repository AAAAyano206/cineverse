"""Report the S, H and I two-rate experiment. The default mode only needs public tables."""
import argparse
import csv
from collections import defaultdict
import hashlib
import io
import json
import math
from pathlib import Path

from kinematics import require
from roof004 import node_gaps, LIMIT

BASE=Path(__file__).resolve().parents[1]/"research/005"
PRIMARY=[m+str(hz) for hz in (4800,9600) for m in "SHI"]
FIELDS=("case P start_mm end_min_mm end_min_s steps steps_below seconds_below tilt_deg "
        "travel_m roof_ticks peak_kN impulse_Ns v_end_z door_mm set_mm elastic7_mm "
        "impulse7_Ns iterations error").split()


def encode(x):
    return (json.dumps(x,indent=2,allow_nan=False,ensure_ascii=False)+"\n").encode()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def spans(seq):
    result=[]
    for k in seq:
        if not result or result[-1][1]!=k:
            result.append([k,k])
        result[-1][1]+=1
    return result


def series(tag,z,points):
    import numpy as np
    x=z["teacher"]
    roll,pitch=x[:,5],x[:,4]
    tilt=np.degrees(np.arccos(np.clip(np.cos(roll)*np.cos(pitch),-1,1)))
    dist=np.r_[np.linalg.norm(np.diff(x[:,:2],axis=0),axis=1),0.]
    for p in range(480):
        w=z["watch"][p]
        a=z["cap"][p,0]
        total=z["surface"][p,0]
        # Reconstruct frame-start heights from Cartesian and angular state, not the contact logger.
        gap=min(node_gaps(x[p,2],pitch[p],roll[p],points,total))
        row=[tag,p,gap,w[1]*1000,w[2],int(w[0]),int(w[3]),w[4],tilt[p],dist[p],
             int(z["duty"][p,0]),z["loads"][p,1]/1000,z["duty"][p,1],z["loads"][p,8],
             x[p,20]*1000,a.max()*1000,(total[7]-a[7])*1000,z["roof"][p,0,7,1],int(w[5]),w[6]]
        yield [v if type(v) in (int,str) else float(v) for v in row]


def checks(z,ref):
    import numpy as np
    x,cap,total,roof,duty,watch=[z[k] for k in ("teacher","cap","surface","roof","duty","watch")]
    require(all(np.isfinite(v).all() for v in z.values()),"nonfinite")
    require(x.shape==(480,28) and x.dtype==np.float64 and roof.shape==(480,2,16,16)
            and watch.shape==(480,12),"layout")
    require(np.array_equal(cap,roof[...,2]) and np.array_equal(cap[1:],roof[:-1,...,3])
            and np.array_equal(total[1:],roof[:-1,...,5]) and not total[0].any(),"clocks")
    require(np.array_equal(roof[...,3]+roof[...,4],roof[...,5]),"plastic and elastic split")
    err=float(abs(roof[:,0,:,1].sum(axis=1)-duty[:,1]).max())
    require(err<1e-6,"impulse")
    phases=[int(np.flatnonzero(z["loads"][:,j]>0)[0]) for j in (3,0,1)]
    first=min(phases[2],int(np.flatnonzero(ref["loads"][:,1]>0)[0]))
    common=all(np.array_equal(z[k][:first],ref[k][:first]) for k in z if k!="watch")
    for k in ("teacher","mounts","mounts_b","cap","surface"):
        cols=25 if k=="teacher" else None
        common &= np.array_equal(z[k][first,:cols],ref[k][first,:cols])
    y=roof[:,0]
    no_unloaded=not ((y[:,:,3]>y[:,:,2]) & (y[:,:,1]<=0)).any() and watch[-1,9]==0
    q=total[:,0]-cap[:,0]
    i,j=(int(v) for v in np.unravel_index(q.argmax(),q.shape))
    unloaded=np.flatnonzero((np.arange(480)>i)&(y[:,j,1]==0))
    rebound=0. if not unloaded.size else 1000*(q[i,j]-q[unloaded,j].min())
    mechanical=watch[:,10]+watch[:,11]
    return dict(events=phases,common_prefix=bool(common),
                door_same=bool(np.array_equal(x[:,20],ref["teacher"][:,20]) and np.ptp(x[114:,20])==0),
                plastic_history=bool(no_unloaded and (roof[...,3]>=roof[...,2]).all()
                                     and cap[:,0].max()>0 and (roof[...,4]>=0).all()),
                max_elastic_P=i,site=j,elastic_peak_mm=float(1000*q[i,j]),unloaded_drop_mm=float(rebound),
                silver_max_roll_deg=float(abs(np.degrees(x[:,15])).max()),
                max_balance_residual_N=float(y[:,:,12].max()),impulse_discrepancy_Ns=err,
                plastic_work_J=float(y[:,:,15].sum()),chassis_roof_work_J=float(watch[-1,7]),
                dissipated_slip_J=float(watch[-1,8]),chassis_KE_PE_delta_from_P339_J=float(mechanical[-1]-mechanical[338]))


def extract(folder,driver):
    import numpy as np
    from solve005 import PLAN,BASE_HASH,KERNELS,COMMAND,ABI,inputs
    nodes=inputs(driver)[-1]
    sites=nodes.copy()
    sites[:,2]+=.56
    logs=[json.loads(line) for line in (folder/"attempts.jsonl").read_text().splitlines()]
    require([r["case"] for r in logs]==PLAN,"unexpected attempts or order")
    buf=io.StringIO()
    writer=csv.writer(buf,lineterminator="\n")
    writer.writerow(FIELDS)
    controls={}
    result=dict(attempts=[],details={})
    for tag,log in zip(PLAN,logs,strict=True):
        rec=json.loads((folder/tag/"receipt.json").read_bytes())
        require(all(rec[k]==v for k,v in log.items()),"reservation")
        hz=rec["hz"]
        require(rec["method"]==tag[0] and hz==int(tag[1:].rstrip("r")) and
                rec["proxy_base"]==BASE_HASH and rec["kernel"]==KERNELS[tag[0]]
                and rec["cmd"]==COMMAND and rec["abi"]==ABI,"method or inputs")
        raw=(folder/tag/"motion.npz").read_bytes()
        require(sha(raw)==rec["motion"],"archive changed")
        result["attempts"].append(rec)
        if tag.endswith("r"):
            require(raw==(folder/tag[:-1]/"motion.npz").read_bytes(),"replay")
            continue
        with np.load(io.BytesIO(raw),allow_pickle=False) as archive:
            z=dict(archive)
        if tag.startswith("S"):
            controls[hz]=z
        result["details"][tag]=checks(z,controls[hz])
        writer.writerows(series(tag,z,sites))
    table=buf.getvalue().encode()
    result["table_sha256"]=sha(table)
    return table,result


def summarize(tag,rows):
    hz=int(tag[1:])
    require(len(rows)==480 and all(r["case"]==tag and r["P"]==i for i,r in enumerate(rows)),"clock")
    for i,r in enumerate(rows):
        require(all(math.isfinite(v) for k,v in r.items() if k!="case"),"nonfinite")
        require(0<=r["steps_below"]<=r["steps"] and i/120<r["end_min_s"]<=(i+1)/120+1e-10
                and 0<=r["roof_ticks"]<=hz//120 and 0<=r["seconds_below"]<=1/120+1e-10,"step bounds")
        require((r["steps_below"]>0)==(r["end_min_mm"]<LIMIT),"bad step count")
        require((r["roof_ticks"]>0)==(r["impulse_Ns"]>0)==(r["peak_kN"]>0),"load")
        if i:
            require(rows[i-1]["end_min_mm"]<=r["start_mm"]+1e-7,"missed end sample")
            require(rows[i-1]["set_mm"]<=r["set_mm"] and rows[i-1]["door_mm"]<=r["door_mm"],"damage reset")
    def col(k):
        return [r[k] for r in rows]
    def atmax(k):
        return max(range(480),key=col(k).__getitem__)
    first=next(i for i,r in enumerate(rows) if r["roof_ticks"])
    first_full=1+max(i for i,r in enumerate(rows) if r["roof_ticks"]!=hz//120)
    start=1+max(i for i,r in enumerate(rows) if r["roof_ticks"]!=hz//120 or r["tilt_deg"]<175)
    tilt=col("tilt_deg")
    worst=min(range(first_full,480),key=tilt.__getitem__) if first_full<480 else None
    return dict(first_load=first,first_full_suffix=first_full,stable_suffix=start,
                travel_from_340_m=math.fsum(col("travel_m")[340:]),stable_m=math.fsum(col("travel_m")[start:]),
                tilt_below_175_after_full=spans(i for i in range(first_full,480) if tilt[i]<175),
                min_full_tilt_deg=tilt[worst] if worst is not None else None,min_full_tilt_P=worst,
                steps=int(sum(col("steps"))),steps_below=int(sum(col("steps_below"))),
                below_s=math.fsum(col("seconds_below")),min_end_mm=min(col("end_min_mm")),
                min_frame_mm=min(col("start_mm")),frames_below=sum(v<LIMIT for v in col("start_mm")),
                peak_kN=max(col("peak_kN")),peak_P=atmax("peak_kN"),max_set_mm=max(col("set_mm")),
                door_mm=rows[-1]["door_mm"],total_impulse_Ns=math.fsum(col("impulse_Ns")),
                impulse_339_351_Ns=math.fsum(col("impulse_Ns")[339:352]),
                max_iterations=int(max(col("iterations"))),max_velocity_diff=max(col("error")))


def judge(data,control,detail):
    require(detail["events"][2]==data["first_load"],"event clock")
    gates=dict(prefix=detail["common_prefix"],door=detail["door_same"],
               load=detail["events"][:2]==[109,182] and abs(data["first_load"]-control["first_load"])<=1,
               damage=detail["plastic_history"] and detail["unloaded_drop_mm"]>=1,
               silver_upright=detail["silver_max_roll_deg"]<90,
               solved=data["max_velocity_diff"]<1e-9,
               clearance=data["steps_below"]==0 and data["frames_below"]==0,
               peak=data["peak_kN"]<=control["peak_kN"]*1.15,
               slide=data["stable_m"]>=control["stable_m"]-.10)
    return {k:v for k,v in gates.items() if not v}


def report(table,record):
    require(sha(table)==record["table_sha256"],"altered table")
    samples=defaultdict(list)
    reader=csv.DictReader(io.StringIO(table.decode()))
    require(reader.fieldnames==FIELDS,"columns")
    for row in reader:
        samples[row["case"]].append({k:(v if k=="case" else float(v)) for k,v in row.items()})
    require(list(samples)==PRIMARY,"arms")
    info={tag:summarize(tag,samples[tag]) for tag in PRIMARY}
    for tag,value in info.items():
        control=info["S"+tag[1:]]
        require(control["steps_below"]>0,"non-discriminating control")
        value["vetoes"]=list(judge(value,control,record["details"][tag]))
    return info


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs",type=Path)
    p.add_argument("--driver",type=Path)
    p.add_argument("--export",type=Path)
    p.add_argument("--require-pass",action="store_true")
    a=p.parse_args()
    if bool(a.runs)!=bool(a.driver) or (a.export and not a.runs):
        p.error("use --runs and --driver together for raw replay")
    if a.runs:
        data,rec=extract(a.runs,a.driver)
    else:
        data=(BASE/"samples.csv").read_bytes()
        rec=json.loads((BASE/"runs.json").read_bytes())
    summary=report(data,rec)
    for name,contents in (("samples.csv",data),("runs.json",encode(rec)),("results.json",encode(summary))):
        if a.export:
            with (a.export/name).open("xb") as f:
                f.write(contents)
        else:
            require(contents==(BASE/name).read_bytes(),"changed report: "+name)
    for k,v in summary.items():
        print(k,"%.8g mm, %.3f kN, %.4f m"%(v["min_end_mm"],v["peak_kN"],v["stable_m"]),v["vetoes"])
    if a.require_pass and any(summary["I"+str(hz)]["vetoes"] for hz in (4800,9600)):
        raise SystemExit(1)


if __name__=="__main__":
    main()
