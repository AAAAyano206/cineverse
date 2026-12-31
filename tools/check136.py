"""Independent archive checks. No private inputs, network or image libraries required."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'research/136'
M='Rainline-136-master.mp4'
P='Rainline-136.mp4'
Q='Rainline-136-quarter.mp4'

def read(path):
    return json.loads((R/path).read_bytes())

def digest(p):
    return sha256(p.read_bytes()).hexdigest()

def check(ok,message):
    if not ok:
        raise ValueError(message)

def numbers(items,start,stop):
    check(sorted(map(int,items))==list(range(start,stop+1)),f'coverage {start}-{stop}')

def qualify(obs):
    return obs['matched']>=114 and obs['reverse']==0 and obs['stop_px']<=2 and obs['road_max']<=1.5

def verify():
    h=read('history/result.json')
    numbers(h['assets'],37,46)
    numbers(h['tests'],47,56)
    check(h['mapping']==digest(R/'history/key.json'),'historical key mismatch')
    check(digest(R/'history/sealed.md')=='a79017116612f0c541b618f65bf36e0493057232e3d0927040601de72cd23206','history review')
    check(digest(R/'screen/sealed.md')=='bd6d14c34a774585dd1bd9d84509009578ccffc19350362f9a0ff96d30039a3b','screen review')
    manifest=read('screen/manifest.json')
    check(digest(R/'screen/key.json')==manifest['key'] and
          read('screen/key.json')['columns']==['136','010'],'screen key mismatch')
    check([f for group in manifest['order'] for f in group]==
          [40,58,66,72,83,91,95,99,123,147,173,194,207] and len(manifest['sha256'])==10,'visual selection')
    check(manifest['script']==digest(ROOT/'tools/blind136.py'),'sheet code')
    rec=read('recover/measurements.json')
    numbers(rec['rounds'],57,76)
    decision=read('recover/decision.json')
    check(not decision['adopted'] and rec['rounds']['076']['scene_frames_pass']==0 and
          decision['deterministic_sha256']==rec['deterministic_sha256'],'recovery rejection')
    for e in rec['executions']:
        t=e['ticket']
        check(t['source_hash']==manifest['source'] and t['script_hash']==digest(ROOT/'tools/recover057.py')
              and t['protocol_hash']==digest(R/'recover/protocol.md'),'recovery inputs')
    folded=read('fold/results.json')
    numbers(folded['measurements'],77,96)
    check(folded['replay_matches'] and folded['protocol_sha256']==digest(R/'fold/protocol.md') and
          sorted(k for k,r in folded['measurements'].items() if not r['pass'])==['090','091'],'fold rejection')
    check(all(digest(ROOT/'tools'/(s+'.py'))==v for s,v in folded['script_sha256'].items()),'fold code')
    ground=read('ground/result.json')
    numbers(ground['tests'],97,116)
    pre=read('screen/preflight/result.json')['taper']
    check(not ground['allowed'] and ground['tests']['115']['observed']==[2.] and
          pre['allowed'] and pre['tests']['115']['observed']==[0.],'edge rollback')
    times=[read('ground/error.json')['wall_s']]+[v['wall_s'] for v in rec['executions']+folded['attempts']]
    for group,roles in [('history',['trial','replay']),('ground',['done','replay']),
                         ('screen/preflight',['done','replay']),('screen',['done','replay']),
                         ('screen/final',['done'])]:
        for role in roles:
            x=read(f'{group}/{role}.json')
            times.append(x['wall_s'])
            check(x['result']==digest(R/group/'result.json'),'replay '+group)
            for key,value in x['inputs'].items():
                if '/' in key:
                    check(digest(ROOT/key)==value,'stale '+key)
                elif key.endswith('.py'):
                    check(digest(ROOT/'tools'/key)==value,'dependency '+key)
                elif key=='protocol.md':
                    check(digest(R/'screen/protocol.md')==value,'preflight')
                elif key=='Cineverse-Rainline-010.mp4':
                    check(value==manifest['source'],'input')
    trial=read('screen/result.json')
    final=read('screen/final/result.json')
    check(trial['prints'][M]==manifest['master'],'reviewed print')
    check(all(trial[k]==final[k] for k in ('areas','patches','recovery','yuv_input')),'content change')
    check([t[0] for t in final['areas']]==list(range(70,216)),'frame schedule')
    check(final['recovery']==[[f,0,0] for f in (58,66,72,83,91)],'blocked recovery')
    patches=final['patches']
    before,after=map(median,zip(*(p['contact'] for p in patches if 'contact' in p and p['f']>99)))
    check(after<=.9*before and max(p.get('lamp_jump',0) for p in patches)==22 and
          max(p.get('reverse_max',0) for p in patches)==1,'holdouts and failures')
    proof=read('screen/final/validation.json')
    check(proof['first_delta']==70 and proof['exact_yuv']==final['yuv_input'] and proof['clock_and_sound'],'actual delivery')
    for name in (M,P,Q):
        item=proof['assets'][name]
        movie=item.get('video',item)
        check(movie['sha256']==final['prints'][name] and movie['frames']==movie['unique_decoded_frames']==216 and
              movie['pts_zero_based_uniform'] and movie['duration_seconds']==('36' if name==Q else '9'),'timing')
        if name==Q:
            check(movie['ordered_decoded_sha256']==proof['assets'][P]['video']['ordered_decoded_sha256'],'slow mismatch')
            continue
        obs=proof[name]
        log='screen/final/'+name+'.json'
        check(digest(R/log)==obs['motion_sha256'],'motion hash')
        track=read(log)
        rows=track['motion']['frames']
        check(len(rows)==120 and [p['frame'] for p in rows if p['relative'] is None]==obs['missing'] and
              120-len(obs['missing'])==obs['matched'] and obs['stop_px']==track['stop']['worst_pairwise_px'],'motion')
        check(not qualify(obs),'missing observations must block release')
    compare=read('screen/final/compare.json')
    check(not compare['media_contract'] and compare['comparison_clock'] and compare['frames']==164,'comparison')
    ledger=read('index.json')
    numbers(ledger,37,136)
    check(ledger['135']['decision']==ledger['136']['decision']=='否决','visual veto')
    return dict(questions=len(ledger),held_out_shadow_error=[before,after],matched=[proof[k]['matched'] for k in (M,P)],
                timed_jobs=len(times),wall_s=round(sum(times),4),accepted_seconds=0,joint_acceptance=False)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('--require-pass',action='store_true')
    a=cli.parse_args()
    data=verify()
    print(json.dumps(data,ensure_ascii=False))
    raise SystemExit(int(a.require_pass and not data['joint_acceptance']))
