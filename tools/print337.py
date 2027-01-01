"""Deliver a playable 9 s revision of Rainline, with its original stereo foley."""
from proof337 import HOME,PUB,HELD,center,crop,air337,scrape337
from lab136 import ROOT,SOURCE,PIN,sha,dump,utc,cv2,np,Path,sys,frames,gray
from finish009 import verify,io
import damage337,hashlib,subprocess,json,time,resource

NAME='Cineverse-Rainline-337.mp4'
CODES='print337 air337 damage337 scrape337 proof337 finish009 finish007 lab136 sparks007 shell007 impact007 fold077 matte008 slide009 cage008 cabin008 body009 audit'.split()
COLOR=['-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709','-color_range','tv']
FRAMES=216
SIZE=1344*768

def process(img,f):
    if f<43:return img,0
    out=air337.apply(img.copy(),f)
    if f>=70:out=damage337.apply(out,f)
    flakes=scrape337.apply(out,f)
    return out,flakes

def core(b,f):
    levels=[];bins=[]
    for x,y,*_ in air337.wheels(f):
        x,y=round(x),round(y)
        patch=gray(b[y-9:y+10,x-9:x+10])
        levels.append(round(float(patch.mean()),4))
        bins.append(float(np.mean(patch>=250)))
    return dict(levels=levels,white=float(np.mean(bins)))

def reserve(mode):
    if mode not in ('candidate','revision','replay'):raise ValueError('mode')
    p=HOME/mode
    deps={f'tools/{n}.py':sha(ROOT/'tools'/(n+'.py')) for n in CODES}
    deps['research/337/protocol.md']=sha(PUB/'protocol.md')
    if sha(SOURCE)!=PIN:raise ValueError('plate')
    if mode=='replay':
        trial='revision' if (HOME/'revision').exists() else 'candidate'
        if not (HOME/trial/'result.json').exists():raise ValueError('no success')
        if deps!=json.loads((HOME/trial/'ticket.json').read_bytes())['inputs']:raise ValueError('recipe drift')
    if mode=='revision' and not (PUB/'revision.md').exists():raise ValueError('explain regression')
    p.mkdir(exist_ok=False)
    dump(p/'ticket.json',dict(id='CV337-'+mode,source=PIN,utc=utc(),inputs=deps,requests=0))
    return p

def encode(p):
    stats={};out=p/NAME
    opts=io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','yuv420p',
        '-video_size','1344x768','-framerate','24','-i','pipe:0','-i',str(SOURCE),
        '-map','0:v:0','-map','1:a:0','-vf','setsar=1','-c:v','libx264','-threads','1',
        '-preset','fast','-crf','13','-pix_fmt','yuv420p','-profile:v','high',*COLOR,
        '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
        '-fps_mode','passthrough','-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 337',
        '-movflags','+faststart','-c:a','copy',str(out)]
    dig=hashlib.sha256();changes=[];emissions=[];source_white={}
    with io.decode(SOURCE,'bgr24') as rgb,io.decode(SOURCE,'yuv420p') as native,subprocess.Popen(opts,stdin=subprocess.PIPE) as proc:
        try:
            for f in range(FRAMES):
                raw=native.read(SIZE*3//2)
                image=np.frombuffer(rgb.read(SIZE*3),np.uint8).reshape(768,1344,3)
                revised,n=process(image,f)
                if f in (56,60,64):source_white[str(f)]=core(image,f)
                if revised is not image:
                    buf=io.remap_delta(raw,image,revised)
                    diff=cv2.absdiff(image,revised)
                    area=int(np.count_nonzero(np.max(diff,axis=2)>=3))
                else:buf=raw;area=0
                if f<40 and raw!=buf:raise ValueError('opening changed')
                if f>=186 and n:raise ValueError('spark at rest')
                dig.update(buf);proc.stdin.write(buf)
                if n:emissions.append((f,n))
                changes.append(area)
            proc.stdin.close()
            if proc.wait(timeout=60):raise RuntimeError('encode failed')
        finally:
            if proc.poll() is None:proc.terminate()
    validation=verify(out)
    if io.audio(SOURCE)!=validation['audio_packet_clock_sha256']:raise ValueError('sound')
    selected=dict(frames(out,{56,60,64,186,207,215}))
    finished={str(f):core(selected[f],f) for f in (56,60,64)}
    before,after=[float(np.median([r['white'] for r in d.values()])) for d in (source_white,finished)]
    stats.update(source_hubs=source_white,output_hubs=finished,median_white=[before,after],
                 wheel_test=bool(before>0 and after*2<=before),changes_at_least_3=changes,emissions=emissions,
                 preencode_sha=dig.hexdigest(),source=PIN,output_sha=sha(out),**validation)
    return stats

def run(mode):
    p=reserve(mode);begin=time.monotonic()
    try:
        r=encode(p)
        if mode=='replay':
            ref='revision' if (HOME/'revision').exists() else 'candidate'
            a=json.loads((HOME/ref/'result.json').read_bytes())
            for k in ('preencode_sha','output_sha','audio_packet_clock_sha256'):
                if r[k]!=a[k]:raise ValueError('replay mismatch '+k)
        dump(p/'result.json',r)
    except Exception as exc:
        dump(p/'error.json',dict(type=type(exc).__name__,reason=str(exc)[:128],elapsed=time.monotonic()-begin))
        raise
    dump(p/'done.json',dict(s=round(time.monotonic()-begin,4),parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1)),2),
        output=sha(p/NAME),result=sha(p/'result.json'),end=utc()))
    print(mode,r['median_white'],r['output_sha'])
if __name__=='__main__':run(sys.argv[1])
