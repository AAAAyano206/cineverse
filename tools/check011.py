"""Verify 011 public evidence, optionally re-decode local prints and build the offline wipe."""
import argparse
from base64 import b64encode
import hashlib
import json
from pathlib import Path
import sys

from audit import file_hash, media
from check007 import check, read

BASE = Path(__file__).resolve().parents[1]/'research/011'
ANGLES = (0,45,90,120,150,180,270)
FILMS = {'native':(41,10,[1280,704]),'sweep':(120,24,[1728,704]),'scan':(120,24,[864,704])}


def verify(d):
    for name in ('protocol.md','scan.md','color-probe.md','poses.json','blind.json','sealed.md','color.json'):
        check(file_hash(BASE/name)==d['documents'][name],name)
    check(d['columns']==dict(M7='full',J2='limited') and not d['joint_acceptance'],'scope')
    check(d['documents']['sealed.md']=='1949c59cd4c3dff8658fe5803144600a973833674a93e6ac8eabed4256e1c983',
          'sealed judgement')
    blind = read(BASE/'blind.json')
    check(tuple(v['angle'] for v in blind['frames'].values())==ANGLES and
          blind['columns']==list(d['columns']),'blind views')
    p = read(BASE/'poses.json')
    prior = read(BASE.parent/'003/vehicle.json')['runs']['baseline']
    check(len(p['native'])==41 and len(p['sweep'])==121 and p['native_dt_s']==.1 and
          p['sweep_step_deg']==3 and p['replay_max_node_distance_m']==0,'sample times')
    check([i['attempt'] for i in p['local_cpu_attempts']]==[1,2],'physical budget')
    for a in p['local_cpu_attempts']:
        check(a['status']=='matched_003' and all(a['receipt'][k]==prior[k] for k in
              ('input_sha256','state_sha256','forward_calls','native_samples_including_p0')),'physics')
    t = p['controlled_sweep_numeric_checks']
    check(t['max_position_error_m']<=.001 and t['max_angle_error_deg']<=.1 and
          t['controls']['transposed_rotation_detected'] and t['controls']['shifted_center_detected'],
          'rigid controls')
    r = d['result']
    sig = hashlib.sha256(json.dumps(r,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    check([x['slot'] for x in d['attempts']]==['candidate','replay'],'print budget')
    inputs = d['attempts'][0]['inputs']
    for a in d['attempts']:
        check(a['inputs']==inputs and a['status']=='complete' and a['result_hash']==sig,'print replay')
    for name, key in [('poses.json','poses'),('protocol.md','protocol'),('scan.md','supplement')]:
        check(inputs[key]==d['documents'][name],key)
    for name, sig in {**inputs['scripts'],**d['tools']}.items():
        check(file_hash(Path(__file__).with_name(name))==sig,name)
    check(r['scan_points']==62029 and sum(x[0] for x in r['parts_total_kept'].values())==r['samples']
          and sum(x[1] for x in r['parts_total_kept'].values())==r['kept'],'population')
    for k in ('binding','scan_binding'):
        b = r[k]
        check(b['sweep']['max_reference_m']<=.001 and b['sweep']['max_reference_deg']<=.1
              and b['unrotated_position_error_m']>.001 and b['unrotated_covariance_error_m2']>1e-6,
              'pose and negative controls')
        for arm in ['native','sweep']:
            check(max(b[arm][q] for q in ['inverse_cov_m2','inverse_normal','inverse_xyz_m'])<1e-10,
                  'transform round trip')
    check(max([*r['closure_mae_8bit'],r['scan_closure_mae_8bit']])<=.1,'closure')
    for k,(count,fps,size) in FILMS.items():
        f = r[k]
        check(f['media_contract'] and f['frames']==f['unique_decoded_frames']==count and
              f['video_rate']==str(fps) and f['size']==size and f['video_only'],'clock')
    rows = r['measurements']
    check([q['deg'] for q in rows]==list(range(0,361,3)),'angles')
    for q in rows:
        check(not q['clipped_edge'] and 0<=q['wrong_part']<=q['common']<=q['opaque']
              and 0<=q['holes']<=q['opaque']-q['common'] and
              abs(q['hole_pct']-100*q['holes']/q['opaque'])<1e-10,'denominators')
    check(len(d['prints'])==3*len(ANGLES),'still count')
    c = read(BASE/'color.json')['views']
    check([q['deg'] for q in c]==[0,45,90,120,180] and
          all(q['rgb_matches_candidate'] and q['identical_alpha_and_winner'] for q in c),'SH control')
    return dict(g1_rigid_binding=True,open_gap_limit=all(rows[a//3]['hole_pct']<=1 for a in ANGLES[:6]),
                max_hole_pct=max(q['hole_pct'] for q in rows),
                dominant_part_change_pct_at_90=100*rows[30]['wrong_part']/rows[30]['common'],
                g3_surface_integrity=False,joint_acceptance=False)


def inspect(d, root, html):
    for slot in d['attempts']:
        folder = root/'screening'/slot['slot']
        expected = dict(slot,result=d['result'])
        del expected['result_hash']
        check(read(folder/'receipt.json')==expected,'local receipt')
        for k,(count,fps,size) in FILMS.items():
            rec = media(folder/(k+'.mp4'),count=count,fps=fps,size=size,compare=True)[0]
            check(dict(rec,raw_sha256=d['result'][k]['raw_sha256'])==d['result'][k],k)
        for name, sig in d['prints'].items():
            check(file_hash(folder/name)==sig,'print '+name)
    check(file_hash(root/'camry.ply')==d['attempts'][0]['inputs']['source_scan'],'capture')
    check(read(root/'key.json')==d['columns'] and
          file_hash(root/'verdict.md')==d['documents']['sealed.md'],'review')
    for k,v in read(BASE/'blind.json')['frames'].items():
        check(file_hash(root/'review'/k)==v['sha256'],'review '+k)
    for q in read(BASE/'color.json')['views']:
        check(file_hash(root/'color'/f"color-{q['deg']}.png")==q['sheet'],'color plate')
    if html:
        views = []
        for angle in ANGLES:
            item = d['result']['measurements'][angle//3].copy()
            for key, name in [('real','scan'),('base','full'),('top','limited')]:
                img = root/'screening'/'candidate'/f'{name}-{angle}.png'
                item[key] = 'data:image/png;base64,'+b64encode(img.read_bytes()).decode('ascii')
            views.append(item)
        template = Path(__file__).with_name('view011.html').read_text()
        check(template.count('/*ROWS*/null')==1,'placeholder')
        html.write_text(template.replace('/*ROWS*/null',json.dumps(views)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prints',type=Path)
    p.add_argument('--html',type=Path)
    p.add_argument('--require-pass',action='store_true')
    a = p.parse_args()
    if a.html and not a.prints:
        p.error('--html requires --prints')
    data = read(BASE/'screening.json')
    result = verify(data)
    if a.prints:
        inspect(data,a.prints,a.html)
        result['private_prints_verified'] = True
    print(json.dumps(result))
    return int(a.require_pass and not result['joint_acceptance'])


if __name__=='__main__':
    sys.exit(main())
