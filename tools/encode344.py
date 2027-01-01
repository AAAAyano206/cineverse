"""One source event per output picture. Foley remains stereo at 48 kHz."""
from make340 import AUDIO,read,sha,subprocess,hashlib,json,wave,fragments340,np,W,H
RATE=48000
NAME='Cineverse-Rainline-344.mp4'

def soundtrack(d,scene):
    with wave.open(str(AUDIO)) as stream:
        assert (stream.getnframes(),stream.getframerate(),stream.getnchannels())==(216000,RATE,2)
    # Compress ambience and body scrape without making them higher in pitch.
    raw=subprocess.check_output(['ffmpeg','-v','error','-nostdin','-threads','1','-filter_threads','1',
        '-i',str(AUDIO),'-af','atempo=1.5,apad,atrim=end_sample=144000','-f','f32le','-'])
    mix=np.frombuffer(raw,dtype='<f4').reshape((144000,2)).astype(float)
    rng=np.random.default_rng(344)
    events=[]
    for obj in scene.bodies:
        for j,(step,speed,impulse,xyz) in enumerate(obj.hits[:3 if obj.kind!=3 else 1]):
            # Impulses are indexed in solver ticks. A playback second spans 720 ticks.
            start=round(step*RATE/720.)
            n=min(round(RATE*.129),len(mix)-start)
            if n<=0:continue
            t=np.arange(n)/RATE
            kind=obj.kind
            attack,fall=[(.00024,.026),(.00075,.031),(.0003,.012),(.00017,.008)][kind]
            grain=rng.normal(size=n)
            if kind in (2,3):grain[1:]-=.87*grain[:-1]
            else:grain=np.convolve(grain,np.ones(4)*.4,mode='same')
            env=(1-np.exp(-t/attack))*np.exp(-t/fall)
            transient=grain*np.exp(-t/.0036)
            for freq in ((717,1357,2543),(311,758,952),(1603,2371,3205),(2437,4167,5281))[kind]:
                transient+=np.sin(2*np.pi*freq*rng.uniform(.89,1.13)*t)*.33
            amplitude=(.148,.155,.115,.019)[kind]*min(1.35,impulse)*(.63**j)
            hit=amplitude*env*transient
            pan=.34 if kind==2 else (.67 if kind==3 else .8)
            mix[start:start+n]+=hit[:,None]*np.sqrt([1-pan,pan])
            events.append(dict(name=obj.name,step=step,sample=start,kind=kind))
    mix[-1000:]*=np.linspace(1.,0.,1000)[:,None]
    mix*=min(1.,.85/np.abs(mix).max())
    out=d/'final.wav'
    with out.open('xb') as f,wave.open(f,'wb') as writer:
        writer.setparams((2,2,RATE,len(mix),'NONE','not compressed'))
        writer.writeframes(np.rint(32767*mix).astype('<i2').tobytes())
    return out,dict(wav=sha(out),events=events,peak=float(np.abs(mix).max()))

def encode(d,scene):
    audio,sound=soundtrack(d,scene)
    out=d/NAME
    args=['ffmpeg','-nostdin','-v','error','-n','-filter_threads','1','-threads','1','-f','rawvideo','-pixel_format','bgr24',
          '-video_size','1280x720','-framerate','36','-i','pipe:0','-i',str(audio),'-map','0:v:0','-map','1:a:0',
          '-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-crf','14','-threads','1',
          '-preset','fast','-pix_fmt','yuv420p','-profile:v','high','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
          '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709','-c:a','aac','-b:a','224k',
          '-movflags','+faststart','-map_metadata','-1','-metadata','title=Cineverse | 雨线 · 逆光湿路',str(out)]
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
    assert (v['r_frame_rate'],v['nb_frames'],a['sample_rate'],a['channels'])==('36/1','108','48000',2)
    assert v['color_space']==v['color_primaries']==v['color_transfer']=='bt709'
    assert float(a['duration'])==float(v['duration'])==3.
    digest=hashlib.sha256()
    with subprocess.Popen(['ffmpeg','-v','error','-threads','1','-i',str(out),'-an','-f','rawvideo','-pixel_format','yuv420p','-'],stdout=subprocess.PIPE) as p:
        for f in range(108):
            buf=p.stdout.read(H*W*3//2)
            assert len(buf)==H*W*3//2;digest.update(buf)
        assert not p.stdout.read(1) and p.wait(timeout=10)==0
    return dict(sound=sound,raw_sha=h.hexdigest(),sha256=sha(out),decoded=digest.hexdigest(),measured=rows,streams=probe)
