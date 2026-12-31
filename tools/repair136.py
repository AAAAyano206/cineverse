"""Single technical retry. No change to the experiment, decision or frame inputs."""
from lab136 import PUBLIC,PRIVATE,ROOT,dump,sha,job,Path,frames,SOURCE
from print136 import (MASTER,PROXY,SLOW,filter_frames,CODE,scene,ground,io,subprocess,
                      hashlib,json)

def run(d):
    prior=json.loads((PUBLIC/'screen/result.json').read_bytes())
    original=dict(frames(SOURCE,set(ground.CAL+(95,))))
    wet=scene.Smooth(ground.course(original),original[95])
    m=dict(patches=[],recovery=[],areas=[])
    clock=hashlib.sha256()
    col=['-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-color_range','tv']
    opts=[*col,'-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
          '-map_metadata','-1','-movflags','+faststart','-c:a','copy']
    cmd=io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p',
        '-video_size','1344x768','-framerate','24',*col,'-i','pipe:0','-i',str(SOURCE),
        '-map','0:v:0','-map','1:a:0','-vf','setsar=1','-c:v','libx264','-threads','3',
        '-preset','veryfast','-qp','0',*opts,str(d/MASTER)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for buf in filter_frames(wet,m):
                clock.update(buf)
                proc.stdin.write(buf)
            proc.stdin.close()
            if proc.wait(timeout=45):
                raise ValueError('master')
        finally:
            if proc.poll() is None:
                proc.terminate()
    m['yuv_input']=clock.hexdigest()
    if any(prior[k]!=value for k,value in m.items()):
        raise ValueError('unauthorized content change')
    subprocess.run(io.FF+['-n','-i',d/MASTER,'-c:v','libx264','-threads','3','-preset','fast',
                         '-profile:v','high','-crf','13','-pix_fmt','yuv420p',
                         *opts,d/PROXY],check=True,timeout=120)
    subprocess.run(io.FF+['-n','-i',d/PROXY,'-map','0:v:0','-an','-c:v','copy','-bsf:v',
                         'setts=pts=PTS*4:dts=DTS*4:duration=DURATION*4','-movflags','+faststart',
                         d/SLOW],check=True,timeout=45)
    m['prints']={name:sha(d/name) for name in [MASTER,PROXY,SLOW]}
    return m

if __name__=='__main__':
    a=PRIVATE/'screen/trial'
    if sha(a/'result.json')!=sha(PRIVATE/'screen/replay/result.json'):
        raise ValueError('verify original runs first')
    if not (a/'error.json').exists():
        dump(a/'error.json',json.loads((PUBLIC/'screen/technical.json').read_bytes()))
    job('screen','repair',[*(ROOT/'tools'/f'{n}.py' for n in CODE),Path(__file__).resolve(),
        PUBLIC/'screen/technical.json',PUBLIC/'screen/result.json',PUBLIC/'screen/lock.md',
        PUBLIC/'screen/preflight/result.json',PUBLIC/'recover/decision.json'],run)
