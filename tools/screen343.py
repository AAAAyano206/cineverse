"""Sealed comparison panels, plus side-by-side slow prints from decoded masters."""
from lab136 import ROOT,sha,dump,utc,cv2,np
import sys, secrets, json, time, subprocess

GROUPS={343:((50,60,70),(73,78,82),(90,98,119),(144,166,196)),
        344:((6,14),(21,30),(38,50),(67,97))}
OLD={343:ROOT/'.local/b341/repair/Cineverse-Rainline-341.mp4',
     344:ROOT/'research/342/Cineverse-Rainline-342.mp4'}
PINS={343:'3e3fbd0985e036fbd48076426940461a9eb06d6043606a3dbe816cb6c2d83524',
      344:'23900e83ba3bb56b5e5e28c27481cc998fed1db918d219a32fd9e182e9781c6b'}


def frames(path,need=None):
    cap=cv2.VideoCapture(str(path),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    if not cap.isOpened() or cap.get(cv2.CAP_PROP_FPS)!=(24 if path in OLD.values() else 36):
        raise ValueError('clock or input')
    try:
        for f in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
            if need is not None and f>max(need):
                break
            if not cap.grab():
                raise ValueError(f)
            if need is None or f in need:
                ok,b=cap.retrieve()
                if not ok:
                    raise ValueError(f)
                yield f,b
    finally:
        cap.release()

def crop(b,f,n):
    # Keep the full frame so motion on the road and trees remains visible.
    return cv2.resize(b,(756 if n==343 else 768,432),interpolation=cv2.INTER_AREA)


def seal(n):
    repo=ROOT/f'research/{n}'
    home=ROOT/f'.local/b{n}'
    folder=home/'panel'; folder.mkdir(exist_ok=False)
    new=home/'render'/f'Cineverse-Rainline-{n}.mp4'
    assert sha(OLD[n])==PINS[n]
    pub=repo/'blind';pub.mkdir(exist_ok=False)
    ticket=dict(before=sha(OLD[n]),after=sha(new),protocol=sha(repo/'protocol.md'),time=utc())
    dump(folder/'reserve.json',ticket)
    ids=set(sum(GROUPS[n],()))
    banks=[dict(frames(path,ids)) for path in (OLD[n],new)]
    order={}
    for i,group in enumerate(GROUPS[n],1):
        direction=secrets.choice((-1,1))
        order[i]=dict(frames=group,columns=['baseline','first'][::direction])
        stacked=np.vstack([np.hstack([crop(b[f],f,n) for b in banks[::direction]]) for f in group])
        assert cv2.imwrite(str(folder/f'{i}.png'),stacked)
    dump(folder/'key.json',order)
    dump(pub/'pin.json',dict(ticket=ticket,key=sha(folder/'key.json'),
         panels={f'{i}.png':sha(folder/f'{i}.png') for i in range(1,5)}))


def compare(n,mode):
    home=ROOT/f'.local/b{n}'
    job='repair' if (home/'repair/done.json').exists() else 'render'
    new=home/job/f'Cineverse-Rainline-{n}.mp4'
    assert sha(OLD[n])==PINS[n] and sha(new)==sha(home/'replay'/new.name)
    d=home/mode;d.mkdir(exist_ok=False)
    old=341 if n==343 else 342
    out=d/f'Rainline-{old}-vs-{n}.mp4'
    dump(d/'ticket.json',dict(before=sha(OLD[n]),after=sha(new),script=sha(__file__),utc=utc()))
    start=time.monotonic()
    a,z=(40,200) if n==343 else (0,108)
    cmd=['ffmpeg','-v','error','-n','-filter_threads','1','-threads','1','-f','rawvideo','-pixel_format','bgr24',
         '-video_size','1536x480','-framerate','8','-i','pipe:0','-an','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1',
         '-c:v','libx264','-threads','1','-preset','fast','-crf','13','-colorspace','bt709','-color_trc','bt709',
         '-color_primaries','bt709','-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
         '-movflags','+faststart',str(out)]
    try:
        with subprocess.Popen(cmd,stdin=subprocess.PIPE) as enc:
            for (f,u),(g,v) in zip(frames(OLD[n],set(range(a,z))),frames(new,set(range(a,z))),strict=True):
                assert f==g
                row=np.full((480,1536,3),(24,20,17),np.uint8)
                for i,b in enumerate([u,v]):
                    c=crop(b,f,n);h,w=c.shape[:2];l=768*i+(768-w)//2
                    row[48:48+h,l:l+w]=c
                    cv2.putText(row,('%s  /  F%03d   %.3f s'%([old,n][i],f,f/(24 if i==0 else 36))),
                                (i*768+18,32),0,.68,[(197,197,197),(178,234,217)][i],1,cv2.LINE_AA)
                enc.stdin.write(row.tobytes())
            enc.stdin.close()
            assert enc.wait(timeout=30)==0
        from audit import media
        info,clock,_,_=media(out,count=z-a,fps=8,size=(1536,480),compare=False)
        assert info["media_contract"] and len(clock)==z-a and info['video_only'] and all(i==t*8 for i,t in enumerate(clock))
        dump(d/'done.json',dict(seconds=time.monotonic()-start,media=info))
        print(out.name,sha(out))
    except BaseException as e:
        dump(d/'error.json',dict(seconds=time.monotonic()-start,type=type(e).__name__))
        raise

if __name__=='__main__':
    n=int(sys.argv[1]);mode=sys.argv[2]
    if mode=='seal':seal(n)
    elif mode in ('compare','compare-repair'):compare(n,mode)
    else:raise ValueError(mode)
