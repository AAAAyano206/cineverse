"""A new, standalone rear chase-camera shot. Local only, bounded renders."""
from road340 import *
import sys,json,time,wave,resource
import fragments340
AUDIO=HOME/'foley/final.wav'
NAME='Cineverse-Rainline-340.mp4'
SAMPLES=(0,12,31,44,63,84,107)
PIN=['tools/mesh340.py','tools/tri340.cpp','tools/road340.py','tools/make340.py',
     'tools/fragments340.py','tools/foley340.py','research/339/rear.png',
     'research/340/clean.png','research/340/protocol.md']

def dump(p,v):
    with p.open('x') as w:json.dump(v,w,ensure_ascii=False,allow_nan=False,indent=1)
def read(p):return json.loads(p.read_bytes())
def reserve(mode):
    assert mode in ('test1','test2','test3','render','repair','replay')
    rec={s:sha(ROOT/s) for s in PIN}
    if mode=='replay':
        orig=HOME/('repair' if (HOME/'repair').is_dir() else 'render')
        assert (orig/'done.json').exists() and read(orig/'ticket.json')['deps']==rec
    d=HOME/mode;d.mkdir(exist_ok=False)
    dump(d/'ticket.json',dict(job='CV340-'+mode,deps=rec,audio=sha(AUDIO),utc=time.time()))
    return d

def preview(d,scene):
    rows=[]
    for f in SAMPLES:
        img,row=scene.frame(f,fragments340)
        assert cv2.imwrite(str(d/f'f{f}.png'),img)
        rows.append(row)
    return dict(measured=rows)
def encode(d,scene):
    with wave.open(str(AUDIO)) as stream:
        assert (stream.getnframes(),stream.getframerate(),stream.getnchannels())==(216000,48000,2)
    out=d/NAME
    args=['ffmpeg','-nostdin','-v','error','-n','-filter_threads','1','-threads','1','-f','rawvideo','-pixel_format','bgr24',
          '-video_size','1280x720','-framerate','24','-i','pipe:0','-i',str(AUDIO),'-map','0:v:0','-map','1:a:0',
          '-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-crf','14','-threads','1',
          '-preset','fast','-pix_fmt','yuv420p','-profile:v','high','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
          '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709','-c:a','aac','-b:a','224k',
          '-movflags','+faststart','-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 后方追拍',str(out)]
    h=hashlib.sha256();rows=[]
    with subprocess.Popen(args,stdin=subprocess.PIPE) as p:
        for f in range(108):
            img,row=scene.frame(f,fragments340)
            raw=img.tobytes();h.update(raw);p.stdin.write(raw)
            rows.append(row)
        p.stdin.close()
        if p.wait(timeout=45):raise ValueError('ffmpeg')
    probe=json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
        'stream=codec_name,width,height,r_frame_rate,nb_frames,duration,channels,sample_rate,color_transfer,color_space,color_primaries,start_pts',
        '-of','json',str(out)]))['streams']
    v,a=probe
    assert (v['r_frame_rate'],v['nb_frames'],a['sample_rate'],a['channels'])==('24/1','108','48000',2)
    assert v['color_space']==v['color_primaries']==v['color_transfer']=='bt709'
    assert float(a['duration'])==float(v['duration'])==4.5
    digest=hashlib.sha256()
    with subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',str(out),'-an','-f','rawvideo','-pixel_format','yuv420p','-'],stdout=subprocess.PIPE) as p:
        for f in range(108):
            buf=p.stdout.read(H*W*3//2)
            assert len(buf)==H*W*3//2;digest.update(buf)
        assert not p.stdout.read(1) and p.wait(timeout=10)==0
    return dict(raw_sha=h.hexdigest(),sha256=sha(out),decoded=digest.hexdigest(),measured=rows,streams=probe)

def main(mode):
    d=reserve(mode);start=time.monotonic()
    try:
        sc=Scene()
        data=preview(d,sc) if mode.startswith('test') else encode(d,sc)
        dump(d/'result.json',data)
        if mode=='replay':
            orig=HOME/('repair' if (HOME/'repair').is_dir() else 'render')
            if sha(d/'result.json')!=sha(orig/'result.json'):raise ValueError('replay mismatch')
        print(mode,time.monotonic()-start,data.get('sha256'))
        dump(d/'done.json',dict(seconds=round(time.monotonic()-start,4),sha=sha(d/'result.json'),
             peak_parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**(2 if sys.platform=='darwin' else 1)),1)))
    except Exception as e:
        dump(d/'error.json',dict(error=type(e).__name__,s=time.monotonic()-start))
        raise
if __name__=='__main__':main(sys.argv[1])
