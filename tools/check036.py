"""Recompute frozen numeric decisions and verify anonymous and public media without a PLY."""
import argparse
import hashlib
import json
import math
import subprocess
from audit import media
from trial012 import BASE,require,sha,read
from screen036 import PICKS

ROOT=BASE/'research'
SCAN='be79985176cc736a14228db9c367c30bffd133dde17b3ae50be4ef240c4a5b84'
REJECTED=[18,20,25,30]


def classify(n,m):
    if n==17:
        return m['weight']['hood']>.10 and m['weight']['empty_max']<=.001
    if n==18:
        return m['weight']['hood']>.10 and m['weight']['hood']>=.5*m['unmodified_order']['hood']
    if n==19:
        a,b=[m['effects'][k]['door'] for k in ['remove','cov']]
        return max(a,b)>max(5,2*min(a,b))
    if n==20:
        return max(m['mae'].values())<=3 and min(x['fraction'] for x in m['coverage'])>=.90
    if n in (21,22,23):
        rows=m['rows']
        require(len(rows)==(9 if n==23 else 3),'world-space orientation count')
        zero=rows[0]
        regions=min(r['floor']['fraction'] for r in rows if 'floor' in r)>=.9
        if n==23:
            return regions and max(r['protected']['mae'] for r in rows if not r['deg'])<3
        a,b=zero['wheel']
        return regions and max(zero['boxes'].values())<=3 and (n==21 or a>0 and b<=a*.5)
    if n in (24,25):
        a,b=m['before'],m['after']
        if n==24:
            return b['chroma99']<=a['chroma99']*.7 and abs(a['luma']-b['luma'])<=4 and max(m['boxes'].values())<=3
        return b['lap99']<=a['lap99']*.80 and b['deviation']>=.45*a['deviation'] and m['upright']<=8
    if n==26:
        return m['unchanged'] and len(m['rows'])==2 and all(r['range'][1]>r['range'][0] for r in m['rows'])
    if n==27:
        expected=[(k,d) for k,p in [('D',[0,90,120]),('E',[0,270,300]),('F',[0,90,120])] for d in p]
        require([(r['camera'],r['deg']) for r in m['rows']]==expected,'unexpected holdout list')
        return all((r['floor'][1]['marked']/r['floor'][1]['roi']>=.90 if r['deg']
                    else r['protected'][1]['mae']<3) for r in m['rows'])
    if n==28:
        require(len(m['steps'])==120 and m['peak']==list(map(max,zip(*m['steps']))),'time samples')
        return m['peak'][1]<=1.2*m['peak'][0] and m['seam']==[0,0]
    if n==29:
        a,b=m['nominal'],m['finer']
        require([a['hz'],b['hz']]==[960,1920],'integration step')
        return (m['control']['diagnostics']['peak_roll_deg']<2 and
                all(r['phase']=='stopped' and r['events']['roll_90']<r['events']['roof_impact']<
                r['events']['stop']<=6.75 and abs(r['last'][4]-math.pi)<.1 for r in [a,b]) and
                abs(a['events']['roof_impact']-b['events']['roof_impact'])<=.08 and
                math.dist(a['last'][:3],b['last'][:3])<=1)
    if n==30:
        t=read(ROOT/'030/compression.json')
        delay=next(v['t'] for v in t if v['plastic']>1.e-8)-m['nominal']['events']['roof_impact']
        require(math.isclose(delay,m['delay']),'plastic onset')
        return (0<=delay<=1/24 and m['control_max']==0 and .05<=m['permanent']<=.19 and
                m['peak_flex']>.002 and m['last_flex']<m['peak_flex']
                and all(u['plastic']<=v['plastic'] for u,v in zip(t,t[1:])))
    if n==31:
        return (abs(m['distance']-m['rolled'])<=.05 and max(max(r['error_m']) for r in m['samples'])<.001
                and m['omega'][1]>0 and 0<=m['end_ratio']<.05)
    if n==32:
        a,b=m['after_min']
        return a<0 and b>=max(.5*a,-.02) and max(abs(v[1]) for v in m['gaps'][-12:])<=.02
    if n==33:
        return len(m['rows'])==5 and all(r['corner_error']<.001 and r['sky_delta']==0 and r['road_delta']>2 for r in m['rows'])
    if n==34:
        return (len(m['rows'])==6 and all(r['anchor']<.1 and r['sky']==0 for r in m['rows'])
                and sum(r['px']>=300 for r in m['rows'])>=4)
    if n==35:
        t=read(ROOT/'029/trajectory.json')
        points=read(ROOT/'035/sources.json')
        require(len(t['frames'])==168 and sum(x['count'] for x in points)==m['emissions'],'contact count')
        return (0<=points[0]['time']-t['events']['roof_impact']<=1/24 and
                all(abs(x['gap'])<=.03 and t['frames'][x['i']]['roof_load']>0 and
                x['time']<t['events']['stop'] for x in points) and m['control']==m['invalid']==m['remaining']==0)
    require(n==36 and not m['film_accepted'],'joint gate')
    t=read(ROOT/'029/trajectory.json')
    require(m['events']==t['events'] and m['sound']['samples_per_channel']==336000,'audio clock')
    return (m['movie']['av_contract'] and m['drift']<.01 and
            max(abs(m['sound']['triggers_s'][k]-t['events'][k]) for k in ['side_contact','roof_impact'])<=1/24)


def check_marked(n):
    folder=ROOT/f'{n:03}'
    manifest=read(folder/'blind/manifest.json')
    key=read(folder/'key.json')
    if n==27:
        require(key==dict(X='16',Y='27') and len(manifest)==9,'paired assignment')
    else:
        require(list(key['frames'].values())==PICKS and key['sha256']==sha(folder/'runout.mp4'),'decoded still source')
    for k,v in manifest.items():
        require(sha(folder/'blind'/k)==(v['sha256'] if n==27 else v),'review '+k)


def playback(n,m,decode):
    folder=ROOT/f'{n:03}'
    normal,slow,frames,size=(('comparison.mp4','compare-quarter.mp4',120,[1728,704]) if n==28
                          else ('runout.mp4','runout-quarter.mp4',168,[1024,576]))
    reference=m['film' if n==28 else 'movie']
    repack=read(folder/'slow.json')
    require(repack['source']==sha(folder/normal)==reference['sha256'],'playback source')
    for name,rate,item in [(normal,24,reference),(slow,6,repack['quarter_speed'])]:
        require(sha(folder/name)==item['sha256'] and item['video_rate']==str(rate)
                and item['unique_decoded_frames']==item['frames']==frames and item['size']==size
                and item['duration_seconds']==str(frames//rate) and item['pts_zero_based_uniform'],'container '+name)
        for k in ['ordered_decoded_sha256','ordered_video_packets_sha256']:
            require(reference[k]==item[k],'different pictures in slow playback')
        if decode:
            actual=media(folder/name,count=frames,fps=rate,size=size,compare=True)[0]
            require(all(v==item[k] for k,v in actual.items()) and actual['status']=='decoded','decoder '+name)
    if decode and n==36:
        pcm=subprocess.check_output(['ffmpeg','-nostdin','-v','error','-xerror','-i',str(folder/normal),
                                    '-map','0:a:0','-f','s16le','-'])
        require(hashlib.sha256(pcm[:336000*4]).hexdigest()==reference['audio_pcm_sha256'],'sound')


def verify(decode=False):
    for k,h in read(ROOT/'036/evidence.json').items():
        require(sha(ROOT/k)==h,'archive '+k)
    attempts=[]
    failed=[]
    for n in range(17,37):
        key=f'{n:03}'
        folder=ROOT/key
        runs=read(folder/'runs.json')
        attempts+=runs
        good=[r for r in runs if r['status']=='complete']
        require(len(good)==2 and len(runs)<=3 and good[1]['slot']=='replay'
                and good[0]['inputs']==good[1]['inputs'] and good[0]['artifacts']==good[1]['artifacts'],'replay '+key)
        for k,h in good[0]['inputs'].items():
            require((SCAN if k=='camry.ply' else sha(BASE/k))==h,'input '+k)
        for k,h in good[0]['artifacts'].items():
            require(sha(folder/k)==h,'artifact '+key+' '+k)
        d=read(folder/'metrics.json')
        gate=classify(n,d)
        require(gate==d['gate'],'numeric '+key)
        if not gate:
            failed.append(n)
        if n in (27,36):
            check_marked(n)
        if n in (28,36):
            playback(n,d,decode)
    require(failed==REJECTED,'preserve local failures')
    return dict(rounds=20,numeric_failures=failed,attempts=len(attempts),
                execution_failures=sum(r['status']!='complete' for r in attempts),
                wall_s=round(sum(r['wall_s'] for r in attempts),4),
                peak_parent_mib=max(r['process_peak_mib'] for r in attempts),
                decoded=decode,joint_acceptance=False)


if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--decode',action='store_true')
    cli.add_argument('--require-pass',action='store_true')
    options=cli.parse_args()
    report=verify(options.decode)
    print(json.dumps(report))
    if options.require_pass and not report['joint_acceptance']:
        raise SystemExit(1)
