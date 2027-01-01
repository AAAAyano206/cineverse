"""Fetch only the listed public ZIP64 ranges. The unattended client never expands paths."""
from pathlib import Path
import fcntl, os, urllib.request, struct, json, hashlib, zlib, sys, time, re, concurrent.futures
ROOT=Path(__file__).resolve().parents[1]
HOME=ROOT/'.local/b336/fetch'
URL='https://drive.usercontent.google.com/download?id=1nsYDY9hdat9LA4rHR0yQUFVfxNUfdChN&export=download&confirm=t'
SIZE=61888691048
ID='2024_07_05_16_24_36'

def reserve(data):
    HOME.mkdir(parents=True,exist_ok=True)
    with (HOME/'ledger.jsonl').open('a+') as stream:
        fcntl.flock(stream,fcntl.LOCK_EX)
        stream.seek(0)
        rows=[json.loads(l) for l in stream]
        if 'start' in data:
            prior=[r for r in rows if 'start' in r]
            if len(prior)>=748 or sum(r['size'] for r in prior)+data['size']+256>400000000:
                raise ValueError('range allowance reached')
            data['n']=len(prior)+3
        data['utc']=time.time()
        print(json.dumps(data),file=stream,flush=True)
        os.fsync(stream.fileno())
        return data['n']

def request(start,n):
    if not 0<=start<start+n<=SIZE or n>45_000_000:
        raise ValueError('bad range')
    path=HOME/f'{start}-{n}.range'
    if path.exists():
        raw=path.read_bytes()
        if len(raw)!=n:raise ValueError('cache')
        return raw
    index=reserve(dict(start=start,size=n))
    try:
        end=start+n-1
        req=urllib.request.Request(URL,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
        with urllib.request.urlopen(req,timeout=35) as h:
            if h.status!=206 or h.headers['Content-Range']!=f'bytes {start}-{end}/{SIZE}':
                raise ValueError('range not honored: '+str(h.headers['Content-Range']))
            raw=h.read(n+1)
        if len(raw)!=n:raise ValueError('short')
        with path.open('xb') as f:f.write(raw)
        reserve(dict(n=index,received=len(raw),digest=hashlib.sha256(raw).hexdigest()))
        return raw
    except Exception as ex:
        reserve(dict(n=index,error=type(ex).__name__))
        raise

def locate():
    tail=request(SIZE-4096,4096)
    i=tail.rfind(b'PK\x06\x06')
    if i<0:raise ValueError('not ZIP64')
    x=struct.unpack_from('<4sQ2H2I4Q',tail,i)
    return x[-3:]

if __name__=='__main__' and sys.argv[1]=='tail':
    print(locate())

def catalog():
    import zipfile,io
    _,n,o=locate()
    raw=request(o+int(n*.975),int(n*.010))
    tag=('0-200/'+ID+'/').encode()
    # Isolate the central records of the one capture and let zipfile decode Zip64 offsets.
    p=raw.index(tag)-46
    assert raw[p:p+4]==b'PK\x01\x02'
    q=p
    while raw[q+46:q+46+len(tag)]==tag:
        assert raw[q:q+4]==b'PK\x01\x02'
        q+=46+sum(struct.unpack_from('<3H',raw,q+28))
    assert raw[q:q+4]==b'PK\x01\x02' and raw.find(tag,q)==-1
    body=raw[p:q]
    m=body.count(b'PK\x01\x02')
    footer=struct.pack('<4s4H2IH',b'PK\x05\x06',0,0,m,m,len(body),0,0)
    with zipfile.ZipFile(io.BytesIO(body+footer)) as archive:
        return {f.filename[len(tag):]:f for f in archive.infolist() if not f.is_dir()}

def ids(c):
    return sorted(k[6:11] for k in c if re.fullmatch(r'frame_\d{5}.jpg',k) and
                  all(a+k[6:11]+b in c for a,b in [('frame_','.json'),('depth_','.png'),('conf_','.png')]))

if __name__=='__main__' and sys.argv[1]=='catalog':
    c=catalog()
    from collections import Counter
    print(len(c),len(ids(c)), Counter(k.split('.')[-1] for k in c))
    for t in ['conf_','frame_','depth_']:
        a=[f for k,f in c.items() if k.startswith(t)]
        print(t,len(a),a[0].filename,a[0].header_offset,sum(f.compress_size for f in a),a[-1].header_offset)
    print(ids(c)[:10],ids(c)[-10:])


BASE=HOME.parent/'sedan'
SPLIT=ROOT/'research/336/split.json'

def layout():
    c=catalog()
    assert len(ids(c))==214
    keys=ids(c)[::2]+ids(c)[-1:]
    keep={i:('test' if j%4==2 else 'dev') for j,i in enumerate(keys)}
    files={k:f for k,f in c.items() if re.fullmatch(r'(?:frame_\d{5}\.(?:jpg|json)|(?:depth|conf)_\d{5}\.png)',k) and k.split('.')[0][-5:] in keep}
    assert len(files)==len(keys)*4
    spans=[]
    for k,f in sorted(files.items(),key=lambda p:p[1].header_offset):
        a=f.header_offset;b=a+30+len(f.filename.encode())+f.compress_size+128
        if spans and a-spans[-1][1]<125000 and b-spans[-1][0]<=6_000_000:
            spans[-1][1]=b;spans[-1][2].append(k)
        else:spans.append([a,b,[k]])
    cfg=dict(id=ID,total=214,keys=keep,crc32={k:f.CRC for k,f in files.items()})
    return spans,files,cfg

def acquire():
    spans,files,cfg=layout()
    assert json.loads(SPLIT.read_text())==cfg
    BASE.mkdir(parents=True,exist_ok=True)
    def fetch(s):
        a,b,ks=s
        buf=request(a,b-a)
        for k in ks:
            f=files[k];off=f.header_offset-a
            assert buf[off:off+4]==b'PK\x03\x04'
            n,m=struct.unpack_from('<2H',buf,off+26)
            assert buf[off+30:off+30+n].decode()==f.filename
            p=off+30+n+m;raw=buf[p:p+f.compress_size]
            assert f.compress_type in (0,8)
            if f.compress_type==8:raw=zlib.decompress(raw,-15)
            assert len(raw)==f.file_size and zlib.crc32(raw)==f.CRC
            path=BASE/k
            if path.exists():assert path.read_bytes()==raw
            else:
                with path.open('xb') as w:w.write(raw)
    spans.sort(key=lambda s:not any('00000' in k for k in s[2]))
    errors=[]
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for job in concurrent.futures.as_completed([pool.submit(fetch,s) for s in spans]):
            if job.exception():errors.append(str(job.exception())[:100])
    print('requests',len(spans),'errors',len(errors),errors[:3])
    if errors:raise SystemExit(1)

if __name__=='__main__' and sys.argv[1]=='split':
    spans,files,cfg=layout()
    with SPLIT.open('x') as w:json.dump(cfg,w,indent=1)
    print('windows',len(spans),'bytes',sum(b-a for a,b,k in spans))
if __name__=='__main__' and sys.argv[1]=='fetch':acquire()

