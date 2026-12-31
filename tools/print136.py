"""Local Rainline intervention. HQ lossless research master, playback & held-out probes."""
import hashlib,json,subprocess
from lab136 import (PUBLIC,ROOT,SOURCE,Path,frames,gray,sha,cv2,np,sys,job,HOLD)
import contact117 as scene
import ground097 as ground
import fold077 as fold
import recover057 as recover
import finish007 as io

SIZE=1344*768
F=np.float32
MASTER='Rainline-136-master.mp4'
PROXY='Rainline-136.mp4'
SLOW='Rainline-136-quarter.mp4'
CODE='body009 cabin008 cage008 contact117 finish007 fold077 ground097 impact007 lab136 matte008 print136 recover057 shell007 slide009'.split()

def fold_only(b,f):
    return fold.apply(b,f,spray=False,reflection=False)

def reflect(a,f,**args):
    point,(reg,mask,fog,sun)=scene.light(a,f,debug=True,**args)
    src=a[reg].astype(F)
    # Pixel footprint is applied to additional radiance only.
    difference=cv2.GaussianBlur(point[reg].astype(F)-src,(0,0),.78)
    difference[(mask<=0)|fog]=0
    diff=np.minimum(np.maximum(difference,np.minimum(0,3-src)),np.maximum(0,252-src))
    out=a.copy()
    out[reg]=np.rint(src+diff).astype(np.uint8)
    return out,reg,mask,fog,sun

def count(a,b):
    return int(np.count_nonzero(cv2.absdiff(a,b).max(2)>=2))

def radiometry(b,f,wet,record):
    a=fold_only(b,f)
    c,reg,cover,fog,sun=reflect(a,f)
    out=wet.apply(c,f)
    if f in scene.DIAG or f in HOLD:
        metric=dict(f=f,illumination=round(float(sun),5),shape_px=count(b,a),shine_px=count(a,c))
        d=(c[reg].astype(F)-a[reg].astype(F))[...,0]
        active=cover>.15
        def high(t):
            z=gray(t[reg]).astype(F)
            return np.sqrt(np.mean((z-cv2.GaussianBlur(z,(0,0),1.2))[active]**2))
        metric.update(off_support=int(np.count_nonzero(d[cover<=0])),
                      spray=float(abs(d[fog]).max(initial=0)),
                      clipped=int(np.sum(((c==0)|(c==255))&(a!=c))),
                      detail_ratio=round(float(high(c)/max(.01,high(a))),5))
        if f in (128,186):
            plane=reflect(a,f,flat=True)[0]
            signal=(c[reg].astype(F)-plane[reg].astype(F))[...,0][active]
            metric['span']=round(float(np.ptp(np.percentile(signal,[5,95]))),4)
        if f==186:
            cold=reflect(a,f,spring=True)[0]
            metric['elastic_vs_persistent']=[round(float(np.abs(x[reg].astype(F)-a[reg].astype(F))[active].mean()),6)
                                             for x in (cold,c)]
        if f>=96:
            first=wet.apply(b,f)
            other=reflect(fold_only(first,f),f)[0]
            metric.update(overlap=int(np.count_nonzero(np.any(first!=b,2)&np.any(c!=b,2))),
                          reverse_max=int(cv2.absdiff(out,other).max()))
            raw=wet.apply(c,f,lamps=False)
            effect=out.astype(np.int16)-raw
            metric['lamp_jump']=int(abs(np.diff(effect,axis=1)).max())
            if f in (99,123,147,173):
                geo=ground.support(f,wet.shell)
                def err(i):
                    p,e=ground.measure(i,geo)
                    return round(float(abs(p/e-wet.template)[6:65,24:-24].mean()),6)
                metric['contact']=[err(b),err(out)]
        record.append(metric)
    return out

def stream():
    iterator=iter(frames(SOURCE))
    last=None
    f,now=next(iterator)
    for i,nxt in iterator:
        yield f,last,now,nxt
        last,now,f=now,nxt,i
    yield f,last,now,None

def filter_frames(wet,metrics):
    with io.decode(SOURCE,'yuv420p') as native:
        for f,prev,b,nxt in stream():
            raw=native.read(SIZE*3//2)
            if len(raw)!=SIZE*3//2:
                raise ValueError('short input')
            if f in HOLD and 54<f<95:
                proposed=recover.propose(prev,b,nxt,f)
                gated=recover.apply(prev,b,nxt,f)
                metrics['recovery'].append([f,count(b,proposed),int(cv2.absdiff(b,gated).max())])
            out=b if f<70 else radiometry(b,f,wet,metrics['patches'])
            if out is b:
                yield raw
                continue
            buf=io.remap_delta(raw,b,out)
            changed=np.any(b!=out,axis=2)
            delta=np.frombuffer(raw,'u1')!=np.frombuffer(buf,'u1')
            uv=changed.reshape(384,2,672,2).any(axis=(1,3)).ravel()
            if np.any(delta[:SIZE]&~changed.ravel()) or np.any(delta[SIZE:].reshape(2,-1)&~uv):
                raise ValueError('nonlocal change')
            metrics['areas'].append([f,int(changed.sum()),int(delta.sum())])
            yield buf

def run(d):
    if not json.loads((PUBLIC/'screen/preflight/result.json').read_bytes())['taper']['allowed']:
        raise ValueError('wet contact has not cleared the preregistered controls')
    if json.loads((PUBLIC/'recover/decision.json').read_bytes())['adopted']:
        raise ValueError('changed recovery branch')
    dataset=dict(frames(SOURCE,set(ground.CAL+(95,))))
    wet=scene.Smooth(ground.course(dataset),dataset[95])
    m=dict(patches=[],recovery=[],areas=[])
    clock=hashlib.sha256()
    col=['-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-color_range','tv']
    options=['-map_metadata','-1','-movflags','+faststart','-c:a','copy']
    cmd=io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p',
        '-video_size','1344x768','-framerate','24','-i','pipe:0','-i',str(SOURCE),
        '-map','0:v:0','-map','1:a:0','-vf','setsar=1','-c:v','libx264','-threads','3',
        '-preset','veryfast','-qp','0',*col,*options,str(d/MASTER)]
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
    subprocess.run(io.FF+['-n','-i',d/MASTER,'-c:v','libx264','-threads','3','-preset','fast',
                         '-profile:v','high','-crf','13','-pix_fmt','yuv420p',*col,
                         *options,d/PROXY],check=True,timeout=120)
    subprocess.run(io.FF+['-n','-i',d/PROXY,'-map','0:v:0','-an','-c:v','copy','-bsf:v',
                         'setts=pts=PTS*4:dts=DTS*4:duration=DURATION*4','-movflags','+faststart',
                         d/SLOW],check=True,timeout=45)
    m['yuv_input']=clock.hexdigest()
    m['prints']={name:sha(d/name) for name in [MASTER,PROXY,SLOW]}
    return m

if __name__=='__main__':
    if sys.argv[1] not in ('trial','replay','repair'):
        raise SystemExit('trial, replay, or repair')
    job('screen',sys.argv[1],[*(ROOT/'tools'/f'{n}.py' for n in CODE),PUBLIC/'screen/lock.md',
            PUBLIC/'screen/preflight/result.json',PUBLIC/'recover/decision.json'],run)
