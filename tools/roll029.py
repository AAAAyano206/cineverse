"""Paired ramp and plasticity counterfactuals, including a finer integration."""
from batch017 import launch,require,write
import math
from motion029 import solve


def summary(t):
    v=t['frames'][-1]
    return dict(events=t['events'],hz=t['integration_hz'],diagnostics=t['diagnostics'],
                last=[v[k] for k in ('x','y','z','speed','roll','crush')],phase=v['phase'])


def test(n,out,scratch,scan):
    actual=solve()
    e=actual['events']
    require(len(actual['frames'])==168 and actual['integration_hz']==960,'clock')
    q=summary(actual)
    if n==29:
        write(out/'trajectory.json',actual)
        ref=summary(solve(trip=False))
        fine=summary(solve(substeps=80))
        dt=abs(e['roof_impact']-fine['events']['roof_impact'])
        dx=math.dist(q['last'][:3],fine['last'][:3])
        gate=(ref['diagnostics']['peak_roll_deg']<2 and all(
              s['phase']=='stopped' and s['events']['roll_90']<s['events']['roof_impact']<s['events']['stop']<=6.75
              and abs(s['last'][4]-math.pi)<.1 for s in (q,fine)) and dt<=.08 and dx<=1.)
        return dict(control=ref,nominal=q,finer=fine,time_gap=dt,end_gap=dx,gate=gate,
                    finding=f"无坡峰值 {ref['diagnostics']['peak_roll_deg']:.2f}°，有坡初次落顶 {e['roof_impact']:.3f} s，停止 {e['stop']:.3f} s。加倍步频后落顶差 {dt:.3f} s，末位置差 {dx:.3f} m。")
    require(n==30,'round')
    rigid=solve(crush=False)
    rows=actual['frames']
    depth=[v['crush'] for v in rows]
    flex=[v['roof_flex'] for v in rows]
    control=max(v['crush'] for v in rigid['frames'])
    onset=next((v['t'] for v in rows if v['crush']>1.e-8),None)
    dt=onset-e['roof_impact'] if onset is not None else None
    gate=(control==0 and dt is not None and 0<=dt<=1/24 and
          all(x<=y for x,y in zip(depth,depth[1:])) and .05<=depth[-1]<=.19
          and max(flex)>.002 and flex[-1]<max(flex))
    write(out/'compression.json',[dict(t=r['t'],load=r['roof_load'],elastic=r['roof_flex'],
           plastic=r['crush'],control=s['crush']) for r,s in zip(rows,rigid['frames'])])
    return dict(baseline=summary(rigid),control_max=control,nominal=q,onset=onset,delay=dt,
                permanent=depth[-1],peak_flex=max(flex),last_flex=flex[-1],gate=gate,
                finding=f"顶肩初触 {e['roof_impact']:.3f} s，永久量首见 {onset:.3f} s，时差 {dt:.3f} s。残余 {1000*depth[-1]:.1f} mm，瞬态峰值 {1000*max(flex):.1f} mm。")


if __name__=='__main__':
    launch(test,['roll029.py','motion029.py'],vehicle=False)
