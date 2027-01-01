"""Three local viewing aids, no synthetic in-between frames and no external service."""
import os,sys,json,subprocess,time,hashlib
from pathlib import Path

def titles():
    from PIL import Image,ImageDraw,ImageFont
    import functools
    @functools.lru_cache(None)
    def font(size):return ImageFont.truetype(os.environ.get('CINE_FONT','/System/Library/Fonts/STHeiti Medium.ttc'),size)
    for spec in json.load(sys.stdin):
        canvas=Image.new('RGB',spec['shape'],'#0f1822')
        d=ImageDraw.Draw(canvas)
        for x,y,size,color,s in spec['text']:
            d.text((x,y),s,fill=color,font=font(size))
        for line in spec['lines']:d.rectangle(*line)
        canvas.save(spec['name'])
if __name__=='__main__' and sys.argv[1]=='titles':
    titles();sys.exit()
from rgbd187 import *
from lab136 import frames
from stage137 import SOURCES,PINS

GREEN='#72dbc6';GRAY='#9baebe';WHITE='#f3f1e9';GOLD='#ffc477'
OUT=LOCAL/'screen'
PILPY=os.environ.get('CINE_PILPY',str(ROOT/'.local/physon003/venv/bin/python'))

def layout(d,records):
    q=[]
    def spec(name,w,h,col,t,lines):
        q.append(dict(name=str(d/f'{name}.png'),shape=(w,h),text=t,lines=[[[36,28,44,59],col],*lines]))
    for f in range(40,76):
        note=('对照前轮与挡块的重叠' if f<=44 else '看后轮中心与门槛暗部' if f<=51 else
              '看两侧轮面的明暗差与车底管线' if f<=64 else '检查车头外角、轮胎与水花的先后')
        spec('A'+str(f),1376,696,GREEN,[
            (60,25,32,WHITE,'雨线    /    翻车前后的第一处失真'),(1012,30,21,GRAY,'CINEVERSE      336     /     01'),
            (36,90,23,GREEN,'原始生成片     FULL'),(720,90,23,GOLD,'现有版本     010'),
            (36,612,27,WHITE,'F%02d     %.3f s'%(f,f/24)),(337,614,23,GREEN if f!=47 else GOLD,
                '独立审片首次明确判假    ·    轮面泛白，车身像悬空' if f==47 else note),
            (1105,615,21,GRAY,'1/4 速    ·    无插帧')],
            [[[36,584,1339,586],'#344656'],[[36,584,36+int(1303*(f-39)/36),586],GREEN]])
    for j,k in enumerate(TEST):
        r=records[k];e=r['E']
        spec('B'+k,1640,650,GREEN,[
            (60,24,32,WHITE,'实车环拍    /    未参与重建的机位'),(1228,29,21,GRAY,'3DRealCar     ·     %02d / 27     ·     %s'%(j+1,k)),
            (36,91,24,GRAY,'最近单机位'),(564,91,24,GOLD,'四机位深度融合'),(1092,91,24,GREEN,'留出实拍'),
            (36,532,22,WHITE,'中心区误差     %.2f'%e['one']),(564,532,22,WHITE,'中心区误差     %.2f'%e['four']),
            (1092,532,22,GRAY,'只用于核对与评分'),
            (36,590,20,GRAY,'每张停留一秒    /    深蓝为无观测像素    /    固定中心区含部分背景，缺口每像素罚 64'),
            (1310,590,20,GRAY,'CINEVERSE   336   /   02')],
            [[[36,570,1603,572],'#344656'],[[36,570,36+int(1567*(j+1)/27),572],GREEN]])
    subprocess.run([PILPY,'-B',__file__,'titles'],input=json.dumps(q).encode(),check=True)

def encode(path,size,seq):
    ff=['ffmpeg','-hide_banner','-loglevel','error','-n','-threads','1','-f','rawvideo','-pixel_format','bgr24',
        '-video_size',size,'-framerate','24','-i','pipe:0','-an','-c:v','libx264','-threads','1',
        '-filter_threads','1','-crf','15','-preset','veryfast','-pix_fmt','yuv420p','-movflags','+faststart',str(path)]
    with subprocess.Popen(ff,stdin=subprocess.PIPE) as p:
        n=0
        for a,count in seq:
            assert '%dx%d'%(a.shape[1],a.shape[0])==size
            b=a.tobytes()
            for j in range(count):p.stdin.write(b)
            n+=count
        p.stdin.close()
        if p.wait():raise ValueError(path.name)
    dur=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=nb_frames,width,height,duration,r_frame_rate','-of','json',str(path)])
    meta=json.loads(dur)['streams'][0]
    assert int(meta['nb_frames'])==n and meta['r_frame_rate']=='24/1'
    check=hashlib.sha256();count=0;previous=-1
    for j,b in frames(path):
        check.update(b);count+=1
        if j in (0,n//3,n-1):assert b.std()>12
        previous=j
    assert n==count and previous==n-1
    return dict(sha256=sha(path),decoded=check.hexdigest(),bytes=path.stat().st_size,**meta)

def run(mode):
    assert mode in ('trial','replay','repair')
    d=OUT/mode;d.mkdir(parents=True,exist_ok=False)
    src=PUB/'rebuild/results.json'
    pins=dict(script=sha(__file__),data=sha(src),protocol=sha(PUB/'joint/protocol.md'),
              raw={k:sha(SOURCES[k]) for k in ['Full','010']})
    assert all(PINS[k]==v for k,v in pins['raw'].items())
    write(d/'ticket.json',dict(pins=pins,utc=time.time()))
    start=time.monotonic()
    diffs={}
    report=json.loads(src.read_bytes());records=report['records']
    layout(d,records)
    def A():
        need=set(range(40,76))
        for (f,a),(j,b) in zip(*[frames(SOURCES[k],need) for k in ['Full','010']]):
            assert f==j
            page=cv2.imread(str(d/f'A{f}.png'))
            for x,v in [(36,a),(700,b)]:
                page[128:568,x:x+640]=cv2.resize(v[:682,128:1120],(640,440),interpolation=cv2.INTER_AREA)
            yield page,4
    def B():
        for k in TEST:
            page=cv2.imread(str(d/f'B{k}.png'))
            for i,v in enumerate(['one','four','real']):
                p=LOCAL/'rebuild/trial'/f'{k}-{v}.png'
                assert sha(p)==report['png'][p.name]
                x=36+i*528;page[130:514,x:x+512]=cv2.resize(cv2.imread(str(p)),(512,384))
            yield page,24
    def original():
        for f,b in frames(SOURCES['010'],set(range(40,76))):yield b,1
    for name,size,func in [('Rainline-010-24fps','1344x768',original),('Rainline-F40-75','1376x696',A),('RealCar-27','1640x650',B)]:
        diffs[name]=encode(d/(name+'.mp4'),size,func())
    write(d/'receipt.json',dict(s=round(time.monotonic()-start,3),outputs=diffs))
    if mode=='replay':
        first=OUT/('repair' if (OUT/'repair').is_dir() else 'trial')
        r=json.loads((first/'receipt.json').read_bytes())
        assert r['outputs']==diffs
        assert json.loads((first/'ticket.json').read_bytes())['pins']==pins
        write(PUB/'joint/media.json',dict(pins=pins,outputs=diffs,seconds=[r['s'],round(time.monotonic()-start,3)]))
    print(mode,round(time.monotonic()-start,3),len(diffs))

if __name__=='__main__':run(sys.argv[1])

