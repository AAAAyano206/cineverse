"""Keep paired prints local; randomly order each anonymous group before review."""
import json,secrets,time,subprocess
from print337 import HOME,NAME,PUB,SOURCE,PIN,HELD,sha,dump,utc,cv2,np,Path,sys,frames,crop,center,io,COLOR
from slide009 import sample
from audit import media
GROUPS=((47,58),(66,76),(83,99),(123,147,207))
CAND=HOME/'revision'/NAME
def validate():
    if sha(SOURCE)!=PIN or sha(CAND)!=sha(HOME/'replay'/NAME):raise ValueError('playback mismatch')
    if sha(HOME/'revision/result.json')!=sha(HOME/'replay/result.json'):raise ValueError('audit mismatch')
    return dict(source=PIN,print=sha(CAND),script=sha(Path(__file__)),protocol=sha(PUB/'protocol.md'))
def make_panel():
    ticket=validate()
    dest=HOME/'review';dest.mkdir(exist_ok=False)
    dump(dest/'reserve.json',dict(utc=utc(),inputs=ticket))
    assert set(sum(GROUPS,()))==HELD
    banks=[dict(frames(p,HELD)) for p in (SOURCE,CAND)]
    key={}
    for i,ids in enumerate(GROUPS,1):
        direction=secrets.choice([-1,1])
        key[str(i)]=dict(frames=ids,columns=['010','337'][::direction])
        for tag in ('full','crop'):
            rows=[]
            for f in ids:
                a=[]
                for bank in banks[::direction]:
                    if tag=='full':b=cv2.resize(bank[f],(658,376),interpolation=cv2.INTER_AREA)
                    else:
                        w,h=(704,336) if f<=58 else (580,322) if f<83 else (472,266)
                        b=crop(bank[f],f,w,h)
                        b=cv2.resize(b,(720,round(h*720/w)),interpolation=cv2.INTER_LINEAR)
                    a.append(b)
                rows.append(np.hstack(a))
            if not cv2.imwrite(str(dest/f'{tag}{i}.png'),np.vstack(rows)):raise OSError(tag)
    dump(dest/'key.json',key)
    dump(PUB/'pin.json',dict(ticket=ticket,key=sha(dest/'key.json'),media={p.name:sha(p) for p in dest.glob('*.png')}))
def compare(mode):
    ticket=validate();d=HOME/mode;d.mkdir(exist_ok=False)
    dump(d/'reserve.json',dict(utc=utc(),inputs=ticket))
    begin=time.monotonic();path=d/'Rainline-010-vs-337.mp4'
    cmd=io.FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','bgr24','-video_size','1440x416',
        '-framerate','8','-i','pipe:0','-vf','scale=out_color_matrix=bt709,format=yuv420p,setsar=1',
        '-c:v','libx264','-threads','1','-preset','fast','-crf','12',*COLOR,
        '-x264-params','colorprim=bt709:transfer=bt709:colormatrix=bt709',
        '-movflags','+faststart','-an',str(path)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for (f,a),(j,b) in zip(frames(SOURCE),frames(CAND)):
            if j!=f:raise ValueError(j)
            if f<40:continue
            width=round(np.interp(f,[40,50,69,95,120,186],[734,690,590,483,460,526]))//2*2
            height=round(width*.5)
            row=np.full((416,1440,3),(32,24,17),np.uint8)
            for n,v in enumerate([a,b]):
                col=n*720
                row[48:408,col:col+720]=cv2.resize(crop(v,f,width,height),(720,360),interpolation=cv2.INTER_LINEAR)
                text=['010    /    ORIGINAL','337    /    REVISION'][n]
                cv2.putText(row,text,(col+14,31),0,.64,[(195,190,185),(179,231,127)][n],1,cv2.LINE_AA)
                cv2.putText(row,'F%03d    %.3f s'%(f,f/24),(col+513,31),0,.59,(208,208,208),1,cv2.LINE_AA)
            proc.stdin.write(row.tobytes())
        proc.stdin.close()
        if proc.wait(timeout=45):raise ValueError('comparison encoding')
    data,clock,_,_=media(path,count=176,fps=8,size=(1440,416),compare=True)
    assert len(clock)==176 and all(i==8*t for i,t in enumerate(clock)) and data['video_only']
    dump(d/'receipt.json',dict(output=data,seconds=round(time.monotonic()-begin,4)))
    print(mode,sha(path))
if __name__=='__main__':
    if sys.argv[1]=='panel':make_panel()
    elif sys.argv[1] in ('compare','compare-replay'):compare(sys.argv[1])
    else:raise ValueError('mode')
