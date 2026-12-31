"""Bounded local same-shot control, revision, reproduction and 4x detail review."""
import argparse
import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import time
import sys

import finish007 as io
from audit import file_hash, media
from kinematics import require
import cv2
import numpy as np
import cabin008
import cage008
import matte008
import shell007

ROOT = io.BASE
BUDGET = ROOT/'.local/008/reservations.jsonl'
LIMITS = dict(control=1, candidate=3, replay=1, detail=1)
W, H = io.W, io.H


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='seconds')


def reserve(mode, source, refs, native=False):
    BUDGET.parent.mkdir(exist_ok=True, parents=True)
    scripts = ('finish007', 'shell007', 'impact007', 'matte008', 'cage008', 'cabin008', 'finish008')
    hashes = {n:file_hash(ROOT/'tools'/(n+'.py')) for n in scripts}
    with BUDGET.open('a+') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        prior = [json.loads(row) for row in f]
        require(sum(r['mode']==mode for r in prior)<LIMITS[mode], 'round limit')
        record = dict(mode=mode, attempt=len(prior)+1, source=file_hash(source),
                      references=[file_hash(p) for p in refs], scripts=hashes, utc=now())
        if native:
            record['post_review'] = 'transmitted light only'
        f.write(json.dumps(record)+'\n')
        f.flush()
        os.fsync(f.fileno())
        return record


def width(image, f):
    """Preserve the established forward view. Return to native pixels by F52."""
    if f>=52:
        return image
    out, field = shell007.project(image, f)
    if f<=40:
        return out
    scale = np.float32(1.-shell007.ease(40,52,f))
    y,x = np.mgrid[:H,:W].astype(np.float32)
    return cv2.remap(image, x+field[:,:,0]*scale, y+field[:,:,1]*scale,
                     cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def process(image, f, treatment, native=False):
    src = width(image,f)
    note = dict(frame=f)
    if treatment and f>=69:
        _, _, dy, response = cage008.pose(f)
        note.update(response, **cabin008.aperture_stats(f))
        settled = matte008.lower(src,f,dy)
        output = cabin008.tint(src,settled,f,native=native)
        delta = cv2.absdiff(output,src)
        require(not delta[425:].any() and not delta[:50].any()
                and not delta[:,:210].any() and not delta[:,768:].any(), 'unbounded motion')
        note['modified_pixels'] = int(np.count_nonzero(delta.max(axis=2)))
    else:
        output = src
    return output,note


@contextlib.contextmanager
def writer(dst, detail, src):
    opts = (['-video_size','1536x832','-pixel_format','bgr24','-framerate','6'] if detail
            else ['-video_size','1344x768','-pixel_format','yuv420p','-framerate','24'])
    audio = ['-an'] if detail else ['-i',str(src),'-map','0:v:0','-map','1:a:0','-c:a','copy']
    vf = ('scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setsar=1' if detail else 'setsar=1')
    cmd = io.FF+['-n','-filter_threads','1','-f','rawvideo',*opts,'-i','pipe:0',*audio,
         '-vf',vf,'-c:v','libx264','-threads','2','-crf','11','-preset','slow',
         '-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-color_range','tv',
         '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
         '-fps_mode','passthrough','-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 008',
         '-movflags','+faststart',str(dst)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            yield proc.stdin
            proc.stdin.close()
            require(proc.wait(timeout=60)==0, 'encoder')
        finally:
            if proc.poll() is None:
                proc.terminate()


def encode(src,dst,treatment,native=False):
    rows = []
    if treatment:
        # Fill disoccluded strips only with evidence from this exact print.
        refs = {}
        with io.decode(src,'bgr24') as rgb:
            for f in range(96):
                buf = rgb.read(W*H*3)
                if f>=69:
                    refs[f] = np.frombuffer(buf,np.uint8).reshape(H,W,3)
        matte008.set_references(refs)
    with io.decode(src,'bgr24') as rgb, io.decode(src,'yuv420p') as yuv, writer(dst,False,src) as pipe:
        for f in range(96):
            image = np.frombuffer(rgb.read(W*H*3),np.uint8).reshape(H,W,3)
            buf = yuv.read(W*H*3//2)
            out,note = process(image,f,treatment,native)
            if out is not image:
                buf = io.remap_delta(buf,image,out)
            note['yuv_sha256'] = hashlib.sha256(buf).hexdigest()
            pipe.write(buf)
            rows.append(note)
    return dict(frames=rows, **io.verify(src,dst))


def diptych(src, dst, refs):
    """Unannotated pixels in two matching crops. Labels stay in the margins."""
    cuts = [json.loads(p.with_suffix('.json').read_bytes()) for p in refs]
    for p,cut,mode in zip(refs,cuts,('control','candidate'),strict=True):
        require(cut['video']['sha256']==file_hash(p) and cut['reservation']['mode']==mode,'detail input')
    with io.decode(refs[0],'bgr24') as a, io.decode(refs[1],'bgr24') as b, writer(dst,True,src) as pipe:
        for f in range(96):
            frames = [np.frombuffer(r.read(W*H*3),np.uint8).reshape(H,W,3) for r in (a,b)]
            if f<60:
                continue
            page = np.full((832,1536,3),[22,17,13],np.uint8)
            # One shared original camera track for the inspection crops.
            center = shell007.observed(cabin008.TRACK,max(69,f))[1]
            x,y = np.rint(center-[126,49]).astype(int)
            if f<69:
                x += (69-f)*4
                y -= (69-f)*3
            for j,image in enumerate(frames):
                start = j*768+4
                page[46:454,start:start+760] = cv2.resize(image[71:393,211:811],
                    (760,408),interpolation=cv2.INTER_LANCZOS4)
                page[465:795,start:start+760] = cv2.resize(image[y:y+110,x:x+253],
                    (760,330),interpolation=cv2.INTER_LANCZOS4)
                cv2.putText(page,('A    /    CONTROL','B    /    008')[j],(start+13,30),
                    cv2.FONT_HERSHEY_DUPLEX,.65,(210,221,234),1,cv2.LINE_AA)
            cv2.putText(page,'RAINLINE     /     0.25x     /     FRAME %02d      %05.3f s'%(f,f/24),
                        (16,820),cv2.FONT_HERSHEY_SIMPLEX,.53,(163,169,177),1,cv2.LINE_AA)
            pipe.write(page.tobytes())
    movie,clock,_,_ = media(dst,count=36,fps=6,size=(1536,832),compare=True)
    require(len(clock)==36 and movie['unique_decoded_frames']==36 and
            all(t*6==i for i,t in enumerate(clock)) and movie['video_only'], 'detail contract')
    return dict(video=movie,source_frames=[60,95],playback_factor=.25)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=tuple(LIMITS))
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--pair',nargs=2,type=Path,default=[])
    p.add_argument('--native', action='store_true', help='post-review surface ablation')
    a = p.parse_args()
    require(file_hash(a.source)==io.ARCHIVE['sha256'], 'expected 006')
    require(bool(a.pair)==(a.mode=='detail'), 'paired prints required only for detail')
    dst = a.output
    note = dst.with_suffix('.json')
    require(not dst.exists() and not note.exists() and dst.suffix=='.mp4','new output only')
    dst.parent.mkdir(exist_ok=True,parents=True)
    require(not a.native or a.mode=='candidate', 'correction must count as a candidate')
    ticket = reserve(a.mode,a.source,a.pair,a.native)
    start = time.monotonic()
    result = (diptych(a.source,dst,a.pair) if a.mode=='detail' else
              encode(a.source,dst,a.mode!='control',a.native))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform=='darwin':
        peak /= 1024.
    report = dict(reservation=ticket, finished=now(),wall_s=round(time.monotonic()-start,4),
                  peak_parent_mib=round(peak/1024.,2), **result)
    with note.open('x') as file:
        print(json.dumps(report,indent=2,allow_nan=False),file=file)
    print(a.mode,ticket['attempt'],report['video']['sha256'],report['wall_s'])


if __name__=='__main__':
    main()
