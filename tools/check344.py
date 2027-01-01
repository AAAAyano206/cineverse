"""Verify local and public 343/344 evidence without invoking either renderer."""
import argparse,json,subprocess
from fractions import Fraction
from check340 import ROOT, RESEARCH, LOCAL, read, matches, require, decode, sealed

HELD={343:[50,60,70,73,78,82,90,98,119,144,166,196],344:[6,14,21,30,38,50,67,97]}
BASE={343:'3e3fbd0985e036fbd48076426940461a9eb06d6043606a3dbe816cb6c2d83524',
      344:'23900e83ba3bb56b5e5e28c27481cc998fed1db918d219a32fd9e182e9781c6b'}

def verify_clock(path,fps,count,width,height):
    data=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1','-show_streams',
        '-show_frames','-show_entries','frame=media_type,pts,duration','-of','json',str(path)]))
    stream=data['streams'][0]
    frames=[a for a in data['frames'] if a['media_type']=='video']
    tb=Fraction(stream['time_base'])
    require(len(frames)==count and all(int(r['pts'])*tb*fps==i and int(r['duration'])*tb*fps==1
        for i,r in enumerate(frames)),'presentation times')
    require((stream['width'],stream['height'])==(width,height) and stream['codec_name']=='h264'
        and stream['color_space']=='bt709' and stream['pix_fmt']=='yuv420p','format')
    if fps==36:
        a=data['streams'][1]
        require(a['channels']==2 and int(a['sample_rate'])==48000 and
            int(a['duration_ts'])*Fraction(a['time_base'])==Fraction(count,fps) and
            a['start_pts']==0 and a['codec_name']=='aac','stereo clock')
    else:require(len(data['streams'])==1,'comparison sound')
    subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(path),'-f','null','-'],check=True)

def verify(n,local):
    pub=RESEARCH/str(n)
    home=LOCAL/f'b{n}'
    report=read(pub/'results.json')
    jobs=report['jobs']
    data=read(pub/'measurement.json')
    pin=read(pub/'blind/pin.json')
    key=sealed(pub/'blind',pin)
    require([i for group in key.values() for i in group['frames']]==HELD[n],'holdout changed')
    require(all(sorted(g['columns'])==['baseline','first'] for g in key.values()),'blind key')
    matches(pub/'protocol.md',pin['ticket']['protocol'])
    require(pin['ticket']['after']==jobs['render']['sha256']!=data['sha256'],'initial blind subject')
    require(pin['ticket']['before']==BASE[n]==jobs['compare']['ticket']['before'] and
            jobs['compare']['ticket']['after']==data['sha256'],'paired inputs')
    matches(ROOT/'tools/screen343.py',jobs['compare']['ticket']['script'])
    movie=f'Cineverse-Rainline-{n}.mp4'
    pair=f'Rainline-{n-2}-vs-{n}.mp4'
    for name in ('repair','replay'):
        job=jobs[name]
        matches(pub/'measurement.json',job['done']['result' if n==343 else 'sha'])
        require(data['sha256']==job['sha256'],'identical print')
        ticket=job['ticket']
        inputs=ticket['recipe']['inputs'] if n==343 else ticket['deps']
        for fn,h in inputs.items():
            if fn!='audio':matches(ROOT/fn,h)
        if local:matches(home/name/movie,data['sha256'])
    require(report['held']['peak_integer_px']==0 and report['held']['checked']==(120 if n==343 else 96),
            'parked feature motion')
    if local:
        from rest341 import screen_hold
        require(report['held']==screen_hold(home/'repair'/movie,n-2),'decoded hold')
        matches(home/'render'/movie,pin['ticket']['after'])
        matches(home/'compare'/pair,jobs['compare']['done']['media']['sha256'])
        for item,h in pin['panels'].items():matches(home/'panel'/item,h)
    if n==343:
        rows=data['frames']
        require([r['f'] for r in rows]==list(range(216)) and data['samples_per_channel']==288000,'coverage')
        require(not any(r['parts'] for r in rows[:72]+rows[128:]) and rows[78]['parts']>2,'release interval')
        require(rows[80]['trail_px'][4]>rows[80]['trail_px'][3] and
                all(max(r['trail_px'])==0 for r in rows[186:]),'relative exposure')
        stat=[r for r in data['contact'] if r['f']>=186]
        require(len(stat)==30 and all(r['support']=='static' and max(map(abs,r['velocity']))<1e-4
            and abs(r['equilibrium_error'][0])<=.5 for r in stat),'static solution')
        require(max(r['max_unresolved_m'] for r in data['contact'])<1e-9,'penetration')
        if local:
            matches(LOCAL/'b341/repair/Cineverse-Rainline-341.mp4',BASE[343])
            matches(LOCAL/'b341/sound/final.wav',ticket['recipe']['sound'])
            verify_clock(home/'repair'/movie,36,216,1344,768)
            verify_clock(home/'compare'/pair,8,160,1536,480)
    else:
        matches(RESEARCH/'342/Cineverse-Rainline-342.mp4',BASE[344])
        rows=data['measured']
        require([r['f'] for r in rows]==list(range(108)) and len(data['parts'])==24,'coverage')
        require(all(obj['impacts'] for obj in data['parts']),'missing impact')
        require(all(x['sample']==round(x['step']*48000/720) for x in data['sound']['events']),'impact audio')
        require(all(min(r['depth_m'])>0 and max(r['depth_m'])<12 for r in rows),'camera depth')
        require(all(r['deck_near_span_px']>r['wall_filter_px']>r['tree_filter_px']>0 for r in rows[:84]),
                'motion profile')
        require(not any(r[k] for r in rows[84:] for k in
            ('shell_span_px','v_m_s','tree_filter_px','wall_filter_px','impact_water')),'still frame')
        matches(pub/movie,data['sha256'])
        matches(pub/pair,jobs['compare']['done']['media']['sha256'])
        require(decode(pub/movie)==data['decoded'],'decoded video digest')
        verify_clock(pub/movie,36,108,1280,720)
        verify_clock(pub/pair,8,108,1536,480)
        if local:matches(LOCAL/'b340/foley/final.wav',inputs['audio'])
    print(n,data['sha256'],'parked px',report['held']['peak_integer_px'])

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--local',action='store_true')
    args=cli.parse_args()
    for shot in (343,344):verify(shot,args.local)
    print(json.dumps(dict(local=args.local,film_accepted=False)))
