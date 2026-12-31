"""Offline 24 fps continuation of the authorized 008R print. No service calls."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time
import wave

import finish007 as io
from audit import file_hash, media, probe
from kinematics import require
import cv2
import numpy as np
import joint009
from rain009 import Shot
from slide009 import sample, CUT, COUNT, STOP, FPS

ROOT = io.BASE
HOME = ROOT/'.local/009'
LEDGER = HOME/'reservations.jsonl'
ROLES = {'candidate':3,'replay':1,'detail':1}
SCRIPTS = ('finish007','finish009','cabin008','cage008','shell007','body009',
           'slide009','road009','rain009','joint009','foley009','foley006')
PREVIOUS = json.loads((ROOT/'research/008/screening.json').read_bytes())['attempts'][4]['video']
AUDIO = '6473fb5e682ce961cb89170746b7a7424afecf9aacd5ebd06525f974e455aa2d'
W,H = io.W,io.H


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def reserve(role, source, sound):
    HOME.mkdir(exist_ok=True, parents=True)
    info = dict(mode=role, source=file_hash(source), sound=file_hash(sound),
                scripts={key:file_hash(ROOT/'tools'/(key+'.py')) for key in SCRIPTS})
    require(info['sound']==AUDIO, 'unexpected Foley')
    with LEDGER.open('a+') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        prior = [json.loads(line) for line in f]
        require(sum(row['mode']==role for row in prior)<ROLES[role], 'budget')
        if role=='detail':
            sidecar = json.loads(source.with_suffix('.json').read_bytes())
            require(sidecar['video']['sha256']==info['source'] and
                    sidecar['reservation']['mode']=='candidate', 'wrong review media')
        else:
            require(info['source']==PREVIOUS['sha256'], 'expected 008R')
        if role=='replay':
            require(any(row['mode']=='candidate' and row['scripts']==info['scripts']
                        for row in prior), 'replay needs a matching candidate')
        info.update(attempt=len(prior)+1,utc=utc())
        print(json.dumps(info),file=f)
        f.flush()
        os.fsync(f.fileno())
    return info


def yuv(bgr):
    # Limited-range Rec. 709. Preserve the old film quantization on F00–95.
    matrix = np.float32([[.0722,.7152,.2126],[.5,-.385428,-.114572],[-.045847,-.454153,.5]])
    matrix *= np.float32([219/255,224/255,224/255])[:,None]
    offset = np.float32([16,128,128])[:,None]
    planes = cv2.split(cv2.transform(bgr,np.hstack([matrix,offset])))
    return planes[0].tobytes()+b''.join(cv2.resize(plane,(W//2,H//2),interpolation=cv2.INTER_AREA)
                                       .tobytes() for plane in planes[1:])


def sequence(source):
    with io.decode(source,'bgr24') as rgb, io.decode(source,'yuv420p') as old:
        for f in range(CUT+1):
            pixels = np.frombuffer(rgb.read(W*H*3),np.uint8).reshape(H,W,3)
            raw = old.read(W*H*3//2)
            total = 0
            if f>=70:
                edited = joint009.apply(pixels,f)
                delta = cv2.absdiff(edited,pixels)
                total = int(np.count_nonzero(delta.max(axis=2)))
                require(not delta[:155].any() and not delta[365:].any() and total<1200,'pillar extent')
                raw = io.remap_delta(raw,pixels,edited)
            yield f,raw,total
    shot = Shot(edited)
    for f in range(CUT+1,COUNT):
        yield f,yuv(shot.frame(f)),None


def detail_frames(source):
    """Original sample sequence around the join, then the final second of motion."""
    with io.decode(source,'yuv420p') as stream:
        for f in range(COUNT):
            buf = stream.read(W*H*3//2)
            if f>=68:
                yield f,buf,None


def verify(path,detail=False):
    fps,count = (12,148) if detail else (FPS,COUNT)
    video,clock,_,_ = media(path,compare=True)
    require(video['status']=='decoded' and video['unique_decoded_frames']==len(clock)==count
            and video['size']==[W,H] and video['video_only']==detail
            and all(t*fps==i for i,t in enumerate(clock)), 'clock or duplicate')
    streams = probe(path,'-show_streams')['streams']
    v = streams[0]
    require(v['color_space']==v['color_transfer']==v['color_primaries']=='bt709'
            and v['codec_name']=='h264' and v['pix_fmt']=='yuv420p',
            'video format')
    result = dict(video=video)
    if not detail:
        a = streams[1]
        require(a['sample_rate']=='48000' and a['channels']==2 and a['codec_name']=='aac'
                and all(s['start_pts']==0 and float(s['duration'])==9. for s in streams), 'audio clock')
        result.update(audio_packet_clock_sha256=io.audio(path), samples_per_channel=int(a['duration_ts']))
    subprocess.run(io.FF+['-i',str(path),'-f','null','-'],timeout=45,check=True)
    return result


def encode(role,src,sound,dst):
    detail = role=='detail'
    args = (['-an'] if detail else ['-i',str(sound),'-map','0:v:0','-map','1:a:0',
            '-c:a','aac','-b:a','256k'])
    command = io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p',
        '-video_size','1344x768','-framerate','12' if detail else '24','-i','pipe:0',*args,
        '-vf','setsar=1','-c:v','libx264','-threads','3','-preset','medium','-crf','13',
        '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
        '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
        '-fps_mode','passthrough','-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 009',
        '-movflags','+faststart',str(dst)]
    digest = hashlib.sha256()
    changes = []
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            for f,frame,modified in (detail_frames(src) if detail else sequence(src)):
                require(len(frame)==W*H*3//2, 'input length')
                if modified is not None:
                    changes.append(modified)
                digest.update(frame)
                proc.stdin.write(frame)
                if f in (69,95,96,126,156,186,215):
                    print('F',f,flush=True)
            proc.stdin.close()
            require(proc.wait(timeout=60)==0, 'encoder')
        finally:
            if proc.poll() is None:
                proc.terminate()
    return dict(ordered_input_sha256=digest.hexdigest(),pillar_pixels=changes,**verify(dst,detail))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=tuple(ROLES))
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--sound',type=Path,default=HOME/'foley/master.wav')
    a = p.parse_args()
    dst = a.output
    note = dst.with_suffix('.json')
    require(not dst.exists() and not note.exists() and dst.suffix=='.mp4','new files only')
    with wave.open(str(a.sound)) as wav:
        require((wav.getnframes(),wav.getframerate(),wav.getnchannels())==(432000,48000,2),'master')
    dst.parent.mkdir(exist_ok=True,parents=True)
    ticket = reserve(a.mode,a.source,a.sound)
    start = time.monotonic()
    result = encode(a.mode,a.source,a.sound,dst)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024.**(2 if sys.platform=='darwin' else 1))
    report = dict(reservation=ticket,finished=utc(),wall_s=round(time.monotonic()-start,4),
                  peak_parent_mib=round(peak,2),**result)
    with note.open('x') as log:
        print(json.dumps(report,indent=2,allow_nan=False),file=log)
    print(report['video']['sha256'],report['wall_s'])


if __name__=='__main__':
    main()
