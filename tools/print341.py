"""Pinned local-only nine-second optical print. Existing prints are read-only."""
from lab136 import ROOT, sha, utc, dump, frames, cv2, np
from shutter341 import plate, expose
from contact341 import solve
from release341 import channel, hot, grounded
from proof337 import center
from parts341 import apply as parts, SOURCE, PIN
import sys, time, subprocess, hashlib, json, resource

HOME=ROOT/'.local/b341'
PUB=ROOT/'research/341'
CLEAN=ROOT/'.local/010/screening/Cineverse-Rainline-010.mp4'
SOUND=HOME/'sound/final.wav'
NAME='Cineverse-Rainline-341.mp4'
DEV=(44,51,57,62,67,69,72,74,77,80,85,93,101,114,128,153,186,215)
HELD=(54,65,71,75,79,83,89,96,109,137,199)
CLEAN_PIN='cfbf091055a3429fd820809b546a4ea49ff2b5e5e82004f632aac3209e566d40'


def read(p):
    return json.loads(p.read_bytes())


def reserve(mode):
    assert mode in ('dev1','dev2','dev3','render','repair','replay')
    assert sha(SOURCE)==PIN and sha(CLEAN)==CLEAN_PIN
    if mode=='repair':assert (PUB/'repair.md').exists()
    names='lab136 contact341 parts341 release341 shutter341 print341 proof337 matte008 fold077 body009 slide009 air337 damage337 scrape337'.split()
    deps={f'tools/{n}.py':sha(ROOT/'tools'/(n+'.py')) for n in names}
    deps['research/341/protocol.md']=sha(PUB/'protocol.md')
    ticket=dict(source=PIN,auxiliary=CLEAN_PIN,inputs=deps,
                sound=sha(SOUND) if not mode.startswith('dev') else None)
    if mode=='replay':
        folder=HOME/('repair' if (HOME/'repair').exists() else 'render')
        assert read(folder/'ticket.json')['recipe']==ticket
        assert (folder/'done.json').exists()
    d=HOME/mode
    d.mkdir(exist_ok=False)
    dump(d/'ticket.json',dict(id='CV341-'+mode,utc=utc(),recipe=ticket))
    return d


def generate(indices):
    selected=set(indices)
    need={min(215,max(0,f+j)) for f in selected for j in (-1,0,1)}
    # Neighbours are numerical flow inputs only. Only listed frames can be
    # displayed or sampled for development. Do not expose the next image.
    old=dict(frames(CLEAN,{n for n in need if 71<=n<=91}))
    bank={}
    for f,src in frames(SOURCE,need):
        bank[f]=plate(src,f,old.get(f))
        channel(bank[f],f)
        for k in ([f-1,215] if f==215 else [f-1]):
            if k not in selected:continue
            b,stats=expose(bank[max(0,k-1)],bank[k],bank[min(215,k+1)],k)
            hot(b,k)
            grounded(b,k)
            n=parts(b,k) if k>=72 else 0
            yield k,b,dict(f=k,trail_px=[round(a,3) for a in stats],parts=int(n))
        for key in list(bank):
            if key<f-1:del bank[key]


def preview(d):
    rows=[]
    for f,b,r in generate(DEV):
        x,y=center(f)
        l,t=max(0,x-401),max(0,y-178)
        assert cv2.imwrite(str(d/f'{f}.png'),b[t:t+456,l:l+768])
        rows.append(r)
    assert [r['f'] for r in rows]==list(DEV)
    return dict(frames=rows)


def run(mode):
    d=reserve(mode)
    start=time.monotonic()
    try:
        result=preview(d) if mode.startswith('dev') else encode(d)
        dump(d/'result.json',result)
        if mode=='replay':
            folder=HOME/('repair' if (HOME/'repair').exists() else 'render')
            assert sha(d/'result.json')==sha(folder/'result.json')
        dump(d/'done.json',dict(s=round(time.monotonic()-start,4),result=sha(d/'result.json'),
             parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**(2 if sys.platform=='darwin' else 1),1)))
        print(mode,read(d/'done.json'),result.get('sha256'))
    except BaseException as exc:
        dump(d/'error.json',dict(s=time.monotonic()-start,kind=type(exc).__name__,reason=str(exc)[:96]))
        raise

def encode(d):
    from finish009 import verify
    out=d/NAME
    args=['ffmpeg','-nostdin','-v','error','-n','-filter_threads','1','-threads','1',
          '-f','rawvideo','-pixel_format','bgr24','-video_size','1344x768',
          '-framerate','24','-i','pipe:0','-i',str(SOUND),'-map','0:v:0','-map','1:a:0',
          '-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1',
          '-c:v','libx264','-threads','1','-crf','13','-preset','fast','-profile:v','high',
          '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
          '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
          '-c:a','aac','-b:a','256k','-map_metadata','-1','-metadata',
          'title=Cineverse | 雨线 · 落顶','-movflags','+faststart',str(out)]
    digest=hashlib.sha256()
    rows=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for f,b,stats in generate(range(216)):
            assert f==len(rows)
            raw=b.tobytes()
            digest.update(raw)
            p.stdin.write(raw)
            rows.append(stats)
        p.stdin.close()
        assert p.wait(timeout=45)==0 and len(rows)==216
    info=verify(out)
    assert info['samples_per_channel']==432000
    return dict(frames=rows,contact=solve(),sha256=sha(out),raw_sha=digest.hexdigest(),**info)


if __name__=='__main__':run(sys.argv[1])
