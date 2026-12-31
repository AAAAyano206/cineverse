"""Offline finishing for Rainline 010. A local reservation precedes every encode."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import finish009 as previous
from finish009 import io, utc, file_hash, verify, require, joint009, yuv
from optics010 import Shot, Lens
from slide009 import CUT, COUNT
import numpy as np

ROOT = io.BASE
HOME = ROOT/'.local/010'
BASELINE = json.loads((ROOT/'research/009/screening.json').read_bytes())['attempts'][2]
SCRIPTS = ('finish010','optics010','surface010','street010',*previous.SCRIPTS[:-2])


def reserve(mode, image, sound):
    HOME.mkdir(exist_ok=True,parents=True)
    scripts = {k:file_hash(ROOT/'tools'/(k+'.py')) for k in SCRIPTS}
    ticket = dict(mode=mode, scripts=scripts, source=file_hash(image), audio_source=file_hash(sound))
    require(ticket['source']==previous.PREVIOUS['sha256'] and
            ticket['audio_source']==BASELINE['video']['sha256'], 'inputs must be 008R and 009C')
    with (HOME/'reservations.jsonl').open('a+') as ledger:
        fcntl.flock(ledger,fcntl.LOCK_EX)
        ledger.seek(0)
        prior = [json.loads(s) for s in ledger]
        require(sum(t['mode']==mode for t in prior)<{'candidate':2,'replay':1}[mode], 'budget')
        same = any(t['scripts']==scripts and t['mode']=='candidate' for t in prior)
        require((mode=='replay')==same, 'replay only for matching code')
        ticket.update(attempt=len(prior)+1,utc=utc())
        print(json.dumps(ticket),file=ledger)
        ledger.flush()
        os.fsync(ledger.fileno())
    return ticket


def sequence(path):
    lens = Lens()
    with io.decode(path,'bgr24') as rgb, io.decode(path,'yuv420p') as old:
        for f in range(CUT+1):
            pixels = np.frombuffer(rgb.read(io.W*io.H*3),np.uint8).reshape(io.H,io.W,3)
            raw = old.read(io.W*io.H*3//2)
            if f==20:
                strip = pixels[:96].copy()
            plate = joint009.apply(pixels,f) if f>=70 else pixels
            yield io.remap_delta(raw,pixels,lens.apply(plate,f))
    shot = Shot(plate,strip)
    for f in range(CUT+1,COUNT):
        yield yuv(lens.apply(shot.frame(f),f))


def encode(image, sound, output):
    command = io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p',
        '-video_size','1344x768','-framerate','24','-i','pipe:0','-i',str(sound),
        '-map','0:v:0','-map','1:a:0','-c:a','copy','-vf','setsar=1','-c:v','libx264',
        '-threads','3','-preset','medium','-crf','13','-colorspace','bt709','-color_primaries','bt709',
        '-color_trc','bt709','-color_range','tv','-x264-params',
        'colorprim=bt709:transfer=bt709:colormatrix=bt709','-fps_mode','passthrough',
        '-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 010','-movflags','+faststart',str(output)]
    digest = hashlib.sha256()
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        try:
            for f,buf in enumerate(sequence(image)):
                require(len(buf)==io.W*io.H*3//2,'frame size')
                proc.stdin.write(buf)
                digest.update(buf)
                if f in (0,95,96,128,168,186,215):
                    print(f,flush=True)
            proc.stdin.close()
            require(proc.wait(timeout=60)==0,'encoder')
        finally:
            if proc.poll() is None:
                proc.terminate()
    result = verify(output)
    require(result['audio_packet_clock_sha256']==BASELINE['audio_packet_clock_sha256'],'audio changed')
    return dict(ordered_input_sha256=digest.hexdigest(),**result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['candidate','replay'])
    p.add_argument('image',type=Path)
    p.add_argument('sound',type=Path)
    p.add_argument('output',type=Path)
    a = p.parse_args()
    note = a.output.with_suffix('.json')
    require(a.output.suffix=='.mp4' and not a.output.exists() and not note.exists(),'new files only')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    ticket = reserve(a.mode,a.image,a.sound)
    start = time.monotonic()
    result = encode(a.image,a.sound,a.output)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024.**(2 if sys.platform=='darwin' else 1))
    report = dict(reservation=ticket, finished=utc(), wall_s=round(time.monotonic()-start,4),
                  peak_parent_mib=round(peak,2), **result)
    with note.open('x') as log:
        print(json.dumps(report,indent=2,allow_nan=False),file=log)
    print(report['video']['sha256'],report['wall_s'])


if __name__=='__main__':
    main()
