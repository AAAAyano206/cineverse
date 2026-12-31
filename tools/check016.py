"""Offline integrity, threshold and playback checks for the 012–016 archive."""
import argparse
import json
from math import isclose
from statistics import mean

from audit import media
from trial012 import BASE, read, sha, require

ROOT=BASE/'research'
SCAN='be79985176cc736a14228db9c367c30bffd133dde17b3ae50be4ef240c4a5b84'
FAILED='98922d2946b0b98eda893dc1f503232a0184d8345efd6c6a8931d2c81b12b1c6'
ANGLES=[0,45,90,120,150,180,270]
CAMS={'A':(57,12,ANGLES,[90,120]),'B':(139,6,[0,90,120,180],[90,120]),
      'C':(312,19,[0,270,300,180],[270,300])}


def fraction(v):
    f=v['marked']/v['roi']
    require(0<=f<=1 and isclose(v['fraction'],f),'coverage counts')
    return f


def loss(v):
    x,y=v['opaque']
    return 1-y/x


def classify(n,d):
    if n==12:
        e=d['error_px']
        h=d['layout']['hubs']
        gain=1-mean(e['fitted'])/mean(e['direct'])
        require(len(h)==4 and isclose(gain,d['relative_gain']) and not d['real_measurement'],'geometry')
        return (gain>=.4 and max(e['fitted'])<=12 and min(e['swap'])>12
                and .26<=d['layout']['radius']<=.39 and h[0][1]>h[2][1] and h[0][0]<h[1][0])
    if n in (13,14,15):
        rows=d['main']
        require([r['deg'] for r in rows]==ANGLES,'missing angle')
    if n==13:
        require([r['side'] for r in d['side']]==[1,-1],'flanks')
        for r in d['side']:
            a,b=r['before'],r['after']
            if (a['spill']<10 or 1-b['spill']/a['spill']<.85
                    or max(x-y for x,y in zip(a['core'],b['core']))>.03):
                return False
        return rows[0]['protected_mae']<=2 and loss(rows[0])<=.07
    if n==14:
        return rows[0]['protected_mae']<=2 and min(fraction(x) for x in rows[2:4])>=.9
    if n==15:
        sums=[sum(x['high'][i] for x in rows[1:6]) for i in range(2)]
        require(sums==d['high_total'] and sums[0]>0,'wheel contrast')
        return (1-sums[1]/sums[0]>=.6 and max(loss(x) for x in rows[1:6])<=.10
                and max(rows[0]['hub_mae'])<=18)
    require(n==16 and not d['measured_underside'] and not d['collision'],'scope')
    rows=d['views']
    expected=[(k,az,el,a) for k,(az,el,seq,_) in CAMS.items() for a in seq]
    require([(r['camera'],r['az'],r['el'],r['deg']) for r in rows]==expected,'held-out views')
    for r in rows:
        if r['deg'] in CAMS[r['camera']][3]:
            a,b=map(fraction,r['coverage'])
            if b<max(a,.9):
                return False
        if loss(r)>.03 or (r['deg']==0 and r['protected_mae']>2):
            return False
    return d['closure_max_abs']==[0,0,0]


def audit_movies(m,decode):
    folder=ROOT/'016'
    videos=dict(m['media'])
    slow=read(folder/'slow.json')
    videos['compare-quarter.mp4']=slow['quarter_speed']
    original=videos['compare.mp4']
    require(set(videos)=={'roll.mp4','compare.mp4','compare-quarter.mp4'},'movie set')
    require(slow['source']==original['sha256'],'slow source')
    for k in ('ordered_decoded_sha256','ordered_video_packets_sha256'):
        require(slow['quarter_speed'][k]==original[k],'changed video in slow mode')
    for name,item in videos.items():
        fps=6 if name=='compare-quarter.mp4' else 24
        size=[1280 if name=='roll.mp4' else 1728,704]
        require(sha(folder/name)==item['sha256'] and item['media_contract'] and item['size']==size
                and item['frames']==item['unique_decoded_frames']==120 and item['video_rate']==str(fps)
                and item['duration_seconds']==str(120//fps) and item['video_only'],'film '+name)
        if decode:
            actual=media(folder/name,count=120,fps=fps,size=size,compare=True)[0]
            require(actual=={k:v for k,v in item.items() if k!='raw_sha256'},'decoded '+name)


def audit_rows(n,runs):
    success=[r for r in runs if r['status']=='complete']
    require([r['slot'] for r in success]==['repair' if n==13 else 'candidate','replay'],'slots')
    require(len(runs)==(3 if n==13 else 2),'attempt count')
    for r in runs:
        require(r['round']==f'{n:03}' and r['inputs']['camry.ply']==SCAN,'capture')
        failure=n==13 and r['slot']=='candidate'
        require(r['status']==('failed' if failure else 'complete'),'receipt state')
        for key,h in r['inputs'].items():
            if key=='camry.ply':
                continue
            if failure and key=='tools/field013.py':
                require(h==FAILED,'archived failure c9d3e7a')
            else:
                require(sha(BASE/key)==h,'dependency '+key)
    for k in ('artifacts','inputs'):
        require(success[0][k]==success[1][k],'replay '+k)
    folder=ROOT/f'{n:03}'
    for k,h in success[0]['artifacts'].items():
        require(sha(folder/k)==h,'artifact '+k)


def verify(decode=False):
    pins=read(ROOT/'016/evidence.json')
    for name,h in pins.items():
        require(sha(ROOT/name)==h,'pinned '+name)
    gates=[]
    attempts=[]
    for n in range(12,17):
        folder=ROOT/f'{n:03}'
        runs=read(folder/'runs.json')
        attempts+=runs
        audit_rows(n,runs)
        d=read(folder/'metrics.json')
        gate=classify(n,d)
        require(gate==d.get('numeric_gate',d.get('pass_registration')),'published decision')
        gates.append(gate)
        if n>=14:
            b=read(folder/'blind.json')
            key=read(folder/'key.json')
            require(sorted(key)==sorted(b['columns']) and sorted(key.values())==
                    (['11','16'] if n==16 else [str(n-1),str(n)]),'assigned groups')
            require(len(b['frames'])==(15 if n==16 else 7),'plate count')
            for k,v in b['frames'].items():
                require(sha(folder/'blind'/k)==v['sha256'],'blind plate '+k)
    require(gates==[True,True,False,True,True],'preserve 014 failure')
    audit_movies(d,decode)
    return dict(rounds=[12,13,14,15,16],numeric=gates,attempts=len(attempts),failed_attempts=1,
                formal_wall_s=round(sum(r['wall_s'] for r in attempts),4),
                peak_parent_mib=max(r['process_peak_mib'] for r in attempts),decoded=decode,
                verified_plates=29,film_accepted=False)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--decode',action='store_true')
    parser.add_argument('--require-pass',action='store_true',help='also require joint film acceptance')
    args=parser.parse_args()
    result=verify(args.decode)
    print(json.dumps(result))
    if args.require_pass and not result['film_accepted']:
        raise SystemExit(1)
