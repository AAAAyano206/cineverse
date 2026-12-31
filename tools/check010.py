"""Public checks, optional remeasurement and a private, offline frame wipe."""
import argparse
from base64 import b64encode
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

from check007 import read, file_hash, check, road
from check009 import measure

BASE = Path(__file__).resolve().parents[1]/'research/010'
FRAMES = (0,40,64,75,95,96,110,128,152,168,186,215)


def verify(record):
    old = read(BASE.parent/'009/screening.json')['attempts'][2]
    check(record['vehicle_improved'] is False and record['joint_acceptance'] is False
          and record['stills_only'] is True, 'scope')
    check(record['columns']=={'K4':'009C','D8':'010'} and record['scene_preference']=='D8', 'key')
    for name in ('protocol.md','blind.json','sealed.md','motion.json','appearance.json'):
        check(record['documents'][name]==file_hash(BASE/name),name)
    runs = record['attempts']
    check([r['reservation']['mode'] for r in runs]==['candidate','replay'], 'reservations')
    first, replay = runs
    for i, r in enumerate(runs,1):
        t = r['reservation']
        check(t['attempt']==i and t['audio_source']==old['video']['sha256']
              and t['source']==old['reservation']['source'], 'source')
        check(t['scripts']==first['reservation']['scripts'] and
              r['ordered_input_sha256']==first['ordered_input_sha256'] and
              r['video']==first['video'],'replay')
        check(r['audio_packet_clock_sha256']==old['audio_packet_clock_sha256'] and
              r['samples_per_channel']==432000,'sound')
    keys = ('size','frames','video_rate','duration_seconds','unique_decoded_frames',
            'first_pts_seconds','last_pts_seconds','pts_zero_based_uniform','video_only')
    check(all(first['video'][k]==old['video'][k] for k in keys) and
          first['video']['sha256']!=old['video']['sha256'], 'clock')
    for name,digest in first['reservation']['scripts'].items():
        check(file_hash(Path(__file__).with_name(name+'.py'))==digest,name)
    look = read(BASE/'appearance.json')
    paint = look['010']['paint']
    check(set(paint)==set(map(str,range(52,69))) and
          max(abs(p['residual_px']) for p in paint.values())<=1.5, 'paint')
    for version in ('009C','010'):
        check(list(look[version]['samples'])==list(map(str,FRAMES)), 'appearance coverage')
    m = read(BASE/'motion.json')
    check(m['options']==read(BASE.parent/'009/motion.json')['options'],'fixed tracker')
    speeds = measure(m)
    return dict(road_median_px_per_frame=speeds,stop_worst_px=m['stop']['worst_pairwise_px'],
                scene_preference='010',vehicle_improved=False,joint_acceptance=False)


def jpg(folder, f):
    return 'data:image/jpeg;base64,'+b64encode((folder/f'{f:03d}.jpg').read_bytes()).decode('ascii')


def appearance(folder):
    import cv2
    import numpy as np
    sheets = read(BASE/'blind.json')['sheets']
    windows = {i:rect for k in ('S7.jpg','S8.jpg','S9.jpg')
               for i,rect in zip(sheets[k]['frames'],sheets[k]['xywh'],strict=True)}
    def frame(f):
        bgr = cv2.imread(str(folder/f'{f:03d}.jpg'))
        return cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
    samples = {}
    for i,(x,y,w,h) in windows.items():
        gray = frame(i)
        patch = gray[y:y+h,x:x+w]
        check(patch.shape==(h,w),'crop')
        samples[str(i)] = dict(whole_black=int((gray==0).sum()),whole_white=int((gray==255).sum()),
            crop_mean=round(float(patch.mean()),3),
            crop_laplacian_sd=round(float(cv2.Laplacian(patch,cv2.CV_32F).std()),3))
    tail = [cv2.absdiff(frame(i),frame(i-1)) for i in range(187,216)]
    return dict(samples=samples,paint=road({i:jpg(folder,i) for i in range(52,69)}),
                seam_abs_luma=round(float(cv2.absdiff(frame(96),frame(95)).mean()),3),
                rest_med_percent_delta_ge_8=round(float(np.median([(a>=8).mean()*100 for a in tail])),4))


def viewer(old, new, out):
    centers = [(640,412,1.78),(674,400,1.82),(520,267,2.25),(458,221,2.54),
               (434,222,2.85),(434,222,2.85),(424,226,2.85),(487,255,2.85),
               (577,306,2.77),(633,354,2.68),(656,364,2.61),(656,364,2.61)]
    rows = [[i,*center,jpg(old,i),jpg(new,i)] for i,center in zip(FRAMES,centers,strict=True)]
    html = Path(__file__).with_name('view010.html').read_text()
    check(html.count('/*FRAMES*/null')==1,'viewer placeholder')
    with out.open('x',encoding='utf-8') as stream:
        stream.write(html.replace('/*FRAMES*/null',json.dumps(rows,separators=(',',':'))))


def inspect(record, original, directory, html):
    from finish009 import verify as verify_print
    check(file_hash(original)==record['attempts'][0]['reservation']['audio_source'],'baseline')
    target = directory/'Cineverse-Rainline-010.mp4'
    for i,path in enumerate((target,directory/'replay.mp4')):
        got = verify_print(path)
        check(all(record['attempts'][i][k]==v for k,v in got.items()),path.name)
    with TemporaryDirectory() as tmp:
        old,new = [Path(tmp)/k for k in ('009C','010')]
        look = read(BASE/'appearance.json')
        for folder,src in ((old,original),(new,target)):
            folder.mkdir()
            subprocess.run(['ffmpeg','-v','error','-xerror','-nostdin','-n','-threads','1','-i',src,
                            '-filter_threads','1','-vf',
                            'scale=in_color_matrix=bt709:out_color_matrix=bt601:out_range=pc,format=yuvj444p',
                            '-fps_mode','passthrough','-threads','1','-start_number','0','-q:v','1',
                            folder/'%03d.jpg'],check=True,timeout=60)
            check(appearance(folder)==look[folder.name],'remeasured appearance')
        expected = read(BASE/'motion.json')
        output = Path(tmp)/'motion.json'
        subprocess.run([sys.executable,'-B',Path(__file__).with_name('measure009.py'),
                        '--frames',new,'--output',output,*expected['options']],check=True,timeout=90)
        got = read(output)
        got['options'] = got.pop('arguments')[4:]
        del got['source']
        check(got==expected,'remeasured motion')
        if html:
            viewer(old,new,html)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--prints',nargs=2,type=Path,metavar=('ORIGINAL','DIRECTORY'))
    p.add_argument('--html',type=Path)
    p.add_argument('--require-pass',action='store_true')
    a = p.parse_args()
    if a.html and not a.prints:
        p.error('--html needs both original and revision')
    record = read(BASE/'screening.json')
    result = verify(record)
    if a.prints:
        inspect(record,*a.prints,a.html)
        result['private_prints_verified'] = True
    print(json.dumps(result))
    return int(a.require_pass and not result['joint_acceptance'])


if __name__=='__main__':
    sys.exit(main())
