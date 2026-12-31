"""Offline four-second shot finishing and replay. Only authorized local media."""
import argparse
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

for name in ("VECLIB_MAXIMUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import cv2
import numpy as np
from audit import file_hash, media, probe
from kinematics import require
import impact007
import shell007
import sparks007

cv2.setNumThreads(1)
BASE = Path(__file__).resolve().parents[1]
H,W = 768,1344
ARCHIVE = json.loads((BASE/"research/006/screening.json").read_bytes())["final"]
BUDGET = BASE/".local/007/encodes.jsonl"
FF = ["ffmpeg","-nostdin","-v","error","-xerror","-threads","1"]


def audio(path):
    packets = probe(path,"-select_streams","a:0","-show_packets","-show_data_hash","sha256",
                    "-show_entries","packet=pts,duration,data_hash")["packets"]
    require(packets, "audio missing")
    return hashlib.sha256(json.dumps(packets,sort_keys=True).encode()).hexdigest()


def verify(src,dst):
    require(file_hash(src)==ARCHIVE["sha256"],"wrong print")
    data,clock,_,_ = media(dst,compare=True)
    require(data["status"]=="decoded" and data["unique_decoded_frames"]==96
            and len(clock)==96 and all(t*24==i for i,t in enumerate(clock)), "timing")
    v,a = probe(dst,"-show_streams")["streams"]
    require((v["width"],v["height"],v["sample_aspect_ratio"])==(W,H,"1:1") and
            v["color_space"]==v["color_transfer"]==v["color_primaries"]=="bt709"
            and a["sample_rate"]=="48000" and a["channels"]==2, "stream contract")
    require(all(float(s["duration"])==4 and s["start_pts"]==0 for s in (v,a))
            and audio(src)==audio(dst), "changed soundtrack")
    subprocess.run(FF+["-i",str(dst),"-f","null","-"],check=True,timeout=30)
    return dict(video=data,audio_packet_clock_sha256=audio(dst))


def remap_delta(buf,bgr,dst):
    """Apply the RGB delta to source limited-range 709 YUV, preserving unchanged pixels."""
    yuv = np.frombuffer(buf,dtype=np.uint8).copy()
    # BGR to scaled 709 luma, Cb and Cr differences.
    mat = np.float32([[.0722,.7152,.2126],[.5,-.385428,-.114572],[-.045847,-.454153,.5]])
    mat *= np.float32([219/255,224/255,224/255])[:,None]
    d = cv2.transform(cv2.subtract(dst,bgr,dtype=cv2.CV_32F),mat)
    area = H*W
    def adjust(start,size,change):
        part = yuv[start:start+size]
        part[:] = np.clip(part+np.rint(change.ravel()),0,255)
    adjust(0,area,d[:,:,0])
    for i in (1,2):
        adjust(area+(i-1)*area//4,area//4,cv2.resize(d[:,:,i],(W//2,H//2),interpolation=cv2.INTER_AREA))
    return yuv.tobytes()


def process(pixels,f):
    pre = impact007.patina(pixels.copy(),f)
    image,field = shell007.project(pre,f,impact007.settle)
    x1,y1 = np.gradient(field[:,:,0])
    x2,y2 = np.gradient(field[:,:,1])
    jac = (1+y1)*(1+x2)-x1*y2
    require(np.isfinite(jac).all() and jac.min()>0., "folded sampling map")
    point = sparks007.origin(f)
    if point:
        x,y = np.rint(point).astype(int)
        point = tuple(np.asarray(point)-field[y,x])
    revised = sparks007.apply(image,f,contact=point)
    diff = cv2.absdiff(revised,image).max(axis=2)
    require(f>70 or not diff.any(), "premature sparks")
    delta = cv2.absdiff(revised,pixels).max(axis=2)
    require(not delta[672:].any() and not delta[:,1136:].any(), "exterior change")
    stats = dict(frame=f,min_det=round(float(jac.min()),5),max_det=round(float(jac.max()),5),
                 changed=int(np.count_nonzero(delta)),spark_pixels_over_24=int((diff>24).sum()),
                 source_xy=[round(float(t),2) for t in point] if point else None,
                 **impact007.state(f))
    return revised,stats


@contextlib.contextmanager
def decode(src,pix):
    cmd = FF+["-filter_threads","1","-i",str(src),"-an","-pix_fmt",pix,"-threads","1","-f","rawvideo","-"]
    with subprocess.Popen(cmd,stdout=subprocess.PIPE) as p:
        try:
            yield p.stdout
            require(p.stdout.read(1)==b"" and p.wait(timeout=30)==0,"decoder")
        finally:
            if p.poll() is None:
                p.terminate()


def encode(src,dst):
    cmd = FF+["-n","-f","rawvideo","-pixel_format","yuv420p","-video_size","1344x768",
              "-framerate","24","-i","pipe:0","-i",str(src),"-map","0:v:0","-map","1:a:0",
              "-c:v","libx264","-threads","2","-preset","slow","-crf","12","-fps_mode","passthrough",
              "-color_range","tv","-colorspace","bt709","-color_trc","bt709","-color_primaries","bt709",
              "-x264-params","colorprim=bt709:transfer=bt709:colormatrix=bt709",
              "-vf","setsar=1","-c:a","copy","-map_metadata","-1","-metadata",
              "title=Cineverse | 雨线 · 007","-movflags","+faststart",str(dst)]
    rows = []
    with decode(src,"bgr24") as rgb,decode(src,"yuv420p") as yuv,subprocess.Popen(cmd,stdin=subprocess.PIPE) as p:
        try:
            for f in range(96):
                bgr = np.frombuffer(rgb.read(H*W*3),dtype=np.uint8).reshape(H,W,3)
                buf = yuv.read(H*W*3//2)
                out,log = process(bgr,f)
                p.stdin.write(remap_delta(buf,bgr,out))
                rows.append(log)
            p.stdin.close()
            require(p.wait(timeout=45)==0,"encoder")
        finally:
            if p.poll() is None:
                p.terminate()
    return rows


def reserve(mode):
    BUDGET.parent.mkdir(exist_ok=True,parents=True)
    with BUDGET.open("a+") as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0)
        prior = [json.loads(r) for r in f]
        require(sum(r["mode"]==mode for r in prior)<{"candidate":3,"replay":1}[mode],"encoding cap")
        run = dict(mode=mode,attempt=len(prior)+1,source=ARCHIVE["sha256"],
                   utc=time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime()),
                   scripts={p.name:file_hash(p) for p in
                            [Path(__file__),*(Path(m.__file__) for m in (shell007,impact007,sparks007))]})
        f.write(json.dumps(run)+"\n")
        f.flush()
        os.fsync(f.fileno())
        return run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--mode",choices=("candidate","replay","verify"),required=True)
    a = p.parse_args()
    require(file_hash(a.source)==ARCHIVE["sha256"],"expected original 006 print")
    if a.mode=="verify":
        print(json.dumps(verify(a.source,a.output),indent=2))
        return
    target = a.output.with_suffix(".json")
    require(not target.exists() and not a.output.exists(),"refusing to replace an existing print")
    a.output.parent.mkdir(parents=True,exist_ok=True)
    reservation = reserve(a.mode)
    start = time.monotonic()
    data = encode(a.source,a.output)
    elapsed = time.monotonic()-start
    result = verify(a.source,a.output)
    with target.open("x") as f:
        print(json.dumps(dict(reservation=reservation,encode_s=elapsed,frames=data,**result),
                         ensure_ascii=False,allow_nan=False,indent=2),file=f)
    print(reservation["attempt"],result["video"]["sha256"],round(elapsed,3),"s")


if __name__=="__main__":
    main()
