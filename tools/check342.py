"""Public checks for both contact prints. No generation and no network."""
import argparse
import subprocess
import json
from check340 import ROOT, RESEARCH, LOCAL, read, matches, require, decode

HELD={341:[54,65,71,75,79,83,89,96,109,137,199],342:[7,13,19,26,37,49,71,93]}


def verify(n,local):
    directory=RESEARCH/str(n)
    home=LOCAL/f'b{n}'
    result=read(directory/'results.json')
    jobs=result['jobs']
    data=read(directory/'measurement.json')
    panel=directory/'blind'
    pin=read(panel/'pin.json')
    matches(panel/'key.json',pin['key'])
    matches(panel/'sealed.md',(panel/'seal.sha256').read_text().split()[0])
    matches(directory/'protocol.md',pin['ticket']['protocol'])
    order=read(panel/'key.json')
    require([f for g in order.values() for f in g['frames']]==HELD[n],'withheld group')
    require(all(sorted(g['columns'])==['baseline','first'] for g in order.values()),'order')
    require(pin['ticket']['after']==jobs['render']['sha256']!=data['sha256'],'review subject')
    require(jobs['compare']['ticket']['after']==data['sha256'] and
            jobs['compare']['ticket']['before']==pin['ticket']['before'],'comparison sources')
    matches(ROOT/'tools/screen341.py',jobs['compare']['ticket']['script'])
    movie=f'Cineverse-Rainline-{n}.mp4'
    pair=f'Rainline-{337 if n==341 else 340}-vs-{n}.mp4'
    for task in ('repair','replay'):
        task_data=jobs[task]
        key='result' if n==341 else 'sha'
        matches(directory/'measurement.json',task_data['done'][key])
        require(task_data['sha256']==data['sha256'],'replay')
        ticket=task_data['ticket']
        inputs=ticket['recipe']['inputs'] if n==341 else ticket['deps']
        for name,sha in inputs.items():
            if name!='audio':matches(ROOT/name,sha)
        if local:matches(home/task/movie,data['sha256'])
    if local:
        from rest341 import screen_hold
        require(screen_hold(home/'repair'/movie,n)==result['held'],'hold tracking')
        matches(home/'render'/movie,pin['ticket']['after'])
        matches(home/'compare'/pair,jobs['compare']['done']['media']['sha256'])
        for name,h in pin['panels'].items():matches(home/'panel'/name,h)
    if n==341:
        rows=data['frames']
        require([r['f'] for r in rows]==list(range(216)) and data['samples_per_channel']==432000,'clock')
        require(not any(r['parts'] for r in rows[:72]+rows[128:]),'release interval')
        require(all(max(r['trail_px'])==0 for r in rows[186:]),'exposure at rest')
        require(max(r['parts'] for r in rows)>2 and rows[80]['trail_px'][3]<rows[80]['trail_px'][4],
                'relative exposure')
        require(max(r['max_unresolved_m'] for r in data['contact'])<1e-9,'penetration')
        require(not result['rest']['alternative_used_in_film'],'post-hoc static calculation')
        if local:
            matches(LOCAL/'b337/revision/Cineverse-Rainline-337.mp4',pin['ticket']['before'])
            matches(home/'sound/final.wav',jobs['sound']['done']['sha256'])
        print('341 static solver criterion:',result['rest']['original_pass'])
    else:
        matches(RESEARCH/'340/Cineverse-Rainline-340.mp4',pin['ticket']['before'])
        m=data['measured']
        require([r['f'] for r in m]==list(range(108)) and len(data['parts'])==24,'coverage')
        require(all(item['impacts'] for item in data['parts']),'contact')
        require(all(r['shell_span_px']==0 and r['v_m_s']==0 for r in m[84:]),'hold')
        matches(directory/movie,data['sha256'])
        require(decode(directory/movie)==data['decoded'],'decode')
        matches(directory/pair,jobs['compare']['done']['media']['sha256'])
        subprocess.run(['ffmpeg','-v','error','-xerror','-threads','1','-i',str(directory/pair),
                        '-f','null','-'],check=True)
    print(n,data['sha256'],'hold peak integer px',result['held']['peak_integer_px'])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--local',action='store_true')
    args=cli.parse_args()
    for shot in (341,342):verify(shot,args.local)
    print(json.dumps(dict(local=args.local,film_accepted=False)))
