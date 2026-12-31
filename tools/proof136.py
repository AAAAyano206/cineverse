"""Decode the actual local prints and repeat 010's independent road and vehicle tests."""
import hashlib,json,subprocess,time,resource
from lab136 import (SOURCE,PRIVATE,PUBLIC,ROOT,sha,sys,dump,utc,np,cv2,frames,Path)
from print136 import MASTER,PROXY,SLOW,SIZE
from finish009 import verify
from finish007 import audio,decode,FF
from audit import media
from check010 import appearance
from slide009 import sample

def read(p):
    return json.loads(p.read_bytes())

def inspect(d,dest):
    base=read(d/'result.json')
    if base['yuv_input']!=read(PUBLIC/'screen/result.json')['yuv_input']:
        raise ValueError('unrecognized raw contents')
    if any(sha(d/name)!=digest for name,digest in base['prints'].items()):
        raise ValueError('unknown print')
    assets={name:verify(d/name) for name in (MASTER,PROXY)}
    slow,clock,packets,_=media(d/SLOW,count=216,fps=6,size=(1344,768),compare=True)
    assets[SLOW]=slow
    lock=audio(SOURCE)
    sound=all(assets[n]['audio_packet_clock_sha256']==lock for n in (MASTER,PROXY))
    valid=slow['media_contract'] and all(slow[k]==assets[PROXY]['video'][k] for k in
          ('ordered_video_packets_sha256','ordered_decoded_sha256'))
    h=hashlib.sha256()
    changes=[]
    with decode(d/MASTER,'yuv420p') as a,decode(SOURCE,'yuv420p') as b:
        for f in range(216):
            one=a.read(SIZE*3//2)
            two=b.read(SIZE*3//2)
            if len(one)!=SIZE*3//2 or len(one)!=len(two):
                raise ValueError('incomplete read')
            h.update(one)
            if one!=two:
                changes.append(f)
    if h.hexdigest()!=base['yuv_input'] or min(changes)<52:
        raise ValueError('master mismatch')
    result=dict(assets=assets,clock_and_sound=sound and valid,
                exact_yuv= h.hexdigest(),first_delta=min(changes),changed_count=len(changes))
    old=read(ROOT/'research/010/motion.json')
    for name in (MASTER,PROXY):
        folder=dest/name.removesuffix('.mp4')
        folder.mkdir()
        subprocess.run(FF+['-n','-i',d/name,'-filter_threads','1','-vf',
                  'scale=in_color_matrix=bt709:out_color_matrix=bt601:out_range=pc,format=yuvj444p',
                  '-fps_mode','passthrough','-threads','1','-start_number','0','-q:v','1',
                  folder/'%03d.jpg'],check=True,timeout=60)
        look=appearance(folder)
        motion=folder/'motion.json'
        subprocess.run([sys.executable,'-B',ROOT/'tools/measure009.py','--frames',folder,
                         '--output',motion,*old['options']],check=True,timeout=90,stdout=subprocess.DEVNULL)
        moving=read(motion)
        for k in ['source','arguments']:
            moving.pop(k)
        dump(dest/(name+'.json'),moving)
        bins=moving['motion']['bins']
        silver='silver_car_px_per_frame'
        seam='seam_checks'
        jump=max(abs(np.array(v['frames']['96']['delta'])-
                     old[seam][silver][tag]['frames']['96']['delta']).max()
                 for tag,v in moving[seam][silver].items())
        result[name]=dict(road_max=max(abs(q['residual_px']) for q in look['paint'].values()),
                          seam=look['seam_abs_luma'],silver_step_difference=round(float(jump),5),
                          samples=look['samples'],rest=look['rest_med_percent_delta_ge_8'],
                          missing=[v for row in bins for v in row['missing_destination_frames']],
                          reverse=sum(row['negative_intervals_below_minus_2px'] for row in bins),
                          matched=sum(row['matched_intervals'] for row in bins),
                          stop_px=moving['stop']['worst_pairwise_px'],motion_sha256=sha(dest/(name+'.json')))
    return result

def compare(d,dest):
    # A diagnostic only. Identical camera centers in each crop; neither car is stabilized separately.
    video=dest/'010-vs-136.mp4'
    cmd=FF+['-n','-filter_threads','1','-f','rawvideo','-pixel_format','bgr24','-video_size',
         '1600x508','-framerate','12','-i','pipe:0','-an','-vf',
         'scale=out_color_matrix=bt709,format=yuv420p,setsar=1','-c:v','libx264','-threads','3',
         '-crf','13','-preset','fast','-colorspace','bt709','-color_trc','bt709','-color_primaries','bt709',
         '-movflags','+faststart',str(video)]
    need=set(range(52,216))
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        try:
            for (f,old),(j,new) in zip(frames(SOURCE,need),frames(d/MASTER,need),strict=True):
                if f!=j:
                    raise ValueError('clock')
                if f<95:
                    x=int(np.interp(f,[52,62,73,85,95],[590,518,480,444,437]))
                    y=int(np.interp(f,[52,62,73,85,95],[275,267,241,228,207]))
                else:
                    x,y=round(sample(f)['x']),round(sample(f)['y']-62)
                panel=np.full((508,1600,3),(23,21,18),np.uint8)
                for i,p in enumerate((old,new)):
                    box=p[y-144:y+144,x-256:x+256]
                    at=i*800
                    panel[50:500,at:at+800]=cv2.resize(box,(800,450),interpolation=cv2.INTER_CUBIC)
                    cv2.putText(panel,('010    /    REFERENCE','136    /    TEST PRINT')[i],(at+22,32),
                                cv2.FONT_HERSHEY_SIMPLEX,.60,[(207,202,194),(177,223,161)][i],1,cv2.LINE_AA)
                    cv2.putText(panel,'F%03d    %5.3f s     /     0.5x'%(f,f/24),(at+515,32),
                                cv2.FONT_HERSHEY_SIMPLEX,.53,(195,183,174),1,cv2.LINE_AA)
                panel[:,799:801]=22
                proc.stdin.write(panel.tobytes())
            proc.stdin.close()
            if proc.wait(timeout=45):
                raise ValueError('review export')
        finally:
            if proc.poll() is None:
                proc.terminate()
    return verify_compare(video)

def verify_compare(video):
    from fractions import Fraction
    info,pts,*_=media(video,count=164,fps=12,size=(1600,508),compare=True)
    # A 41/3 second duration cannot be expressed in ffprobe's microsecond
    # format field. Preserve the generic negative and verify each exact PTS.
    info['comparison_clock']=(pts==[Fraction(i,12) for i in range(164)]
        and info['duration_seconds']=='41/3' and info['last_frame_duration_seconds']=='1/12'
        and info['video_only'] and info['unique_decoded_frames']==164 and info['size']==[1600,508]
        and abs(Fraction(info['container_duration_seconds'])-Fraction(41,3))<=Fraction(1,2000000))
    if not info['comparison_clock']:
        raise ValueError('invalid crop export')
    return info

if __name__=='__main__':
    d=PRIVATE/'screen'/sys.argv[1]
    dest=Path(sys.argv[2])
    dest.mkdir(parents=True,exist_ok=False)
    start=time.monotonic()
    dump(dest/'ticket.json',dict(start=utc(),source=sha(SOURCE),print=sha(d/MASTER),
          purpose='verify corrected BT.709 master, timestamps, tracking and comparison',script=sha(Path(__file__).resolve())))
    r=inspect(d,dest)
    dump(dest/'validation.json',r)
    receipt=compare(d,dest)
    dump(dest/'diagnostic.json',dict(video=receipt,end=utc(),wall_s=round(time.monotonic()-start,4),
        parent_MiB=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1048576,3)))
    print('verified',r['first_delta'],r['clock_and_sound'])
