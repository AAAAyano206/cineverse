"""Rainline 343. Original 24 Hz event indices, 36 Hz print, no interpolation."""
from lab136 import ROOT, sha, utc, dump, frames, cv2, np
from shutter341 import damp_sparks
from shutter343 import expose
from contact343 import solve, shell, sockets, park, water, reflection
from release341 import hot, grounded
from parts341 import apply as parts, SOURCE, PIN
from print341 import CLEAN, CLEAN_PIN, SOUND, read
from rest341 import screen_hold
from fractions import Fraction
import sys, time, subprocess, hashlib, json, resource

HOME=ROOT/'.local/b343'
PUB=ROOT/'research/343'
NAME='Cineverse-Rainline-343.mp4'
DEV=(0,34,44,51,57,62,67,69,72,74,77,80,85,93,101,114,128,153,180,186,215)
HELD=(50,60,70,73,78,82,90,98,119,144,166,196)
SOUND_PIN='6f1116409ab05b35f5f5b3951d0d6256bbff9a676000ea651f266d0ab40d3c79'
PROTOCOL='43fa3062774c5671d8ee5c915e29ab21d8c5f774752d859e7ddd297311c01e83'
BASE=SOUND.parents[1]/'repair/Cineverse-Rainline-341.mp4'
BASE_PIN='3e3fbd0985e036fbd48076426940461a9eb06d6043606a3dbe816cb6c2d83524'


def final_folder():
    return HOME/('repair' if (HOME/'repair/done.json').exists() else 'render')


def reserve(mode):
    assert mode in ('dev1','dev2','dev3','render','repair','replay')
    assert sha(SOURCE)==PIN and sha(CLEAN)==CLEAN_PIN
    assert sha(SOUND)==SOUND_PIN and sha(BASE)==BASE_PIN
    assert sha(PUB/'protocol.md')==PROTOCOL and not set(DEV)&set(HELD)
    if mode=='repair':
        assert (PUB/'repair.md').exists() and (HOME/'render').exists()
    names=('lab136 contact343 shutter343 print343 contact341 parts341 release341 '
           'rest341 shutter341 print341 proof337 matte008 fold077 body009 slide009 '
           'air337 damage337 scrape337 road009 shell007 sparks007 cabin008 cage008 '
           'impact007').split()
    deps={f'tools/{n}.py':sha(ROOT/'tools'/(n+'.py')) for n in names}
    deps['research/343/protocol.md']=PROTOCOL
    if mode in ('dev3','repair','replay'):
        deps['research/343/repair.md']=sha(PUB/'repair.md')
        assert deps['research/343/repair.md']=='f387dda401ee3412bb7276a134b075b352571482f036733faddbe8c55beeb70f'
    ticket=dict(source=PIN,auxiliary=CLEAN_PIN,inputs=deps,baseline=BASE_PIN,
                sound=SOUND_PIN,events=sha(SOUND.with_name('done.json')),
                selected=list(DEV) if mode.startswith('dev') else 'all')
    if mode=='replay':
        folder=final_folder()
        assert read(folder/'ticket.json')['recipe']==ticket
        assert (folder/'done.json').exists()
    d=HOME/mode
    d.mkdir(exist_ok=False,parents=True)
    dump(d/'ticket.json',dict(id='CV343-'+mode,utc=utc(),recipe=ticket,requests=0))
    return d


def generate(indices):
    selected=set(indices)
    need={min(215,max(0,f+j)) for f in selected for j in (-1,0,1)}
    # Neighbours provide motion vectors only. Never integrate neighbour RGB.
    old=dict(frames(CLEAN,{n for n in need if 71<=n<=91}))
    bank={}
    anchor=None
    for f,src in frames(SOURCE,need):
        damp_sparks(src,f,old.get(f))
        shell(src,f)
        sockets(src,f)
        bank[f]=src
        for k in ([f-1,215] if f==215 else [f-1]):
            if k not in selected:continue
            b,stats=expose(bank[max(0,k-1)],bank[k],bank[min(215,k+1)],k)
            water(b,k)
            hot(b,k)
            grounded(b,k)
            reflection(b,k)
            n=parts(b,k) if k>=72 else 0
            if k==186:anchor=b.copy()
            if k>186:park(b,anchor)
            yield k,b,dict(f=k,trail_px=[round(a,3) for a in stats],parts=int(n))
        for key in list(bank):
            if key<f-1:del bank[key]


def preview(d):
    rows=[]
    for f,b,r in generate(DEV):
        assert cv2.imwrite(str(d/f'{f}.png'),b,[cv2.IMWRITE_PNG_COMPRESSION,1])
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
            folder=final_folder()
            assert sha(d/'result.json')==sha(folder/'result.json')
            assert sha(d/NAME)==sha(folder/NAME)
        dump(d/'done.json',dict(s=round(time.monotonic()-start,4),result=sha(d/'result.json'),
             parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**(2 if sys.platform=='darwin' else 1),1)))
        print(mode,read(d/'done.json'),result.get('sha256'),result.get('held'))
    except BaseException as exc:
        dump(d/'error.json',dict(s=time.monotonic()-start,kind=type(exc).__name__,reason=str(exc)[:96]))
        raise


def verify(out):
    info=json.loads(subprocess.check_output(['ffprobe','-v','error','-threads','1',
        '-show_streams','-show_frames','-show_entries','frame=media_type,pts,duration',
        '-of','json',str(out)]))
    v,a=info['streams']
    assert (v['width'],v['height'],v['avg_frame_rate'])==(1344,768,'36/1')
    assert v['color_space']==v['color_transfer']==v['color_primaries']=='bt709'
    assert v['codec_name']=='h264' and v['pix_fmt']=='yuv420p'
    assert a['sample_rate']=='48000' and a['channels']==2 and a['codec_name']=='aac'
    assert all(s['start_pts']==0 and float(s['duration'])==6. for s in (v,a))
    assert int(a['duration_ts'])==288000
    frames=[r for r in info['frames'] if r['media_type']=='video']
    base=Fraction(v['time_base'])
    assert len(frames)==216 and all(int(r['pts'])*base*36==f and
           int(r['duration'])*base*36==1 for f,r in enumerate(frames))
    ff=['ffmpeg','-v','error','-xerror','-threads','1','-filter_threads','1','-i',str(out)]
    decoded=subprocess.check_output(ff+['-map','0:v:0','-an','-fps_mode','passthrough',
        '-c:v','rawvideo','-threads','1','-f','framehash','-hash','sha256','-']).decode()
    ids=[r.rsplit(',',1)[-1].strip() for r in decoded.splitlines() if r and r[0]!='#']
    assert len(set(ids))==len(ids)==216
    wav=subprocess.check_output(ff+['-vn','-f','f32le','-'])
    pcm=np.frombuffer(wav,'<f4').reshape(-1,2)[:288000]
    assert len(pcm)==288000
    events=read(SOUND.with_name('done.json'))['events']
    times=[dict(kind=kind,event_f=f,print_s=round(f/36.,6),target_sample=round(sample/1.5))
           for kind,f,_,sample in events]
    return dict(video=dict(status='decoded',frames=len(ids),unique_decoded_frames=len(set(ids)),
            video_rate='36',size=[1344,768],duration_seconds='6',time_base=str(base),
            first_pts_seconds='0',last_pts_seconds='215/36',pts_zero_based_uniform=True,
            ordered_decoded_sha256=hashlib.sha256('\n'.join(ids).encode()).hexdigest()),
            samples_per_channel=int(a['duration_ts']),pcm_sha256=hashlib.sha256(pcm.tobytes()).hexdigest(),
            audio_peak=float(np.max(abs(pcm))),events=times,held=screen_hold(out,341))


def encode(d):
    out=d/NAME
    args=['ffmpeg','-nostdin','-v','error','-n','-filter_threads','1','-threads','1',
          '-f','rawvideo','-pixel_format','bgr24','-video_size','1344x768',
          '-framerate','36','-i','pipe:0','-threads','1','-i',str(SOUND),'-map','0:v:0','-map','1:a:0',
          '-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1',
          '-af','atempo=1.5,apad=whole_len=288000,atrim=end_sample=288000,asetpts=N/SR/TB',
          '-c:v','libx264','-threads:v','1','-crf','12','-preset','fast','-profile:v','high',
          '-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
          '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
          '-c:a','aac','-threads:a','1','-b:a','256k','-map_metadata','-1','-metadata',
          'title=Cineverse | 雨线 · 滑停','-movflags','+faststart',str(out)]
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
    return dict(frames=rows,contact=solve(),sha256=sha(out),raw_sha=digest.hexdigest(),**verify(out))


if __name__=='__main__':run(sys.argv[1])
