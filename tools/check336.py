"""Verify the public record with the standard library. No image access or network."""
from pathlib import Path
import json,hashlib,sys,statistics
ROOT=Path(__file__).resolve().parents[1]
P=ROOT/'research/336'
GROUPS=('stage','pose','calibration','visibility','rebuild','light','support','joint')
def require(ok,why):
    if not ok:raise ValueError(why)
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def read(name):return json.loads((P/name).read_bytes())
def pinned(inputs):
    for name,digest in inputs.items():
        path=(ROOT/name).resolve()
        require(path.is_relative_to(ROOT) and path.is_file() and sha(path)==digest,'frozen input '+name)

def index():
    items={}
    for group in GROUPS:
        base=137+25*GROUPS.index(group)
        source=group+'/results.json'
        d=read(source)['rounds']
        require(set(d)==set(map(str,range(base,base+25))),group+' range')
        for i in range(base,base+25):
            r=d[str(i)]
            require(bool(r.get('question')) and bool(r.get('decision')) and any(x in r for x in ['measured','measurement','readings']),str(i))
            items[str(i)]=dict(question=r['question'],decision=r['decision'],source=source,
                level='单次完整输出' if group in ('stage','pose') else '基于单次姿态的条件复算' if group=='support' else '固定原判的交叉核对' if group=='joint' else '双次输出一致')
    require(len({r['question'] for r in items.values()})==200,'repeated literal question')
    return dict(questions=items,results_sha256={g:sha(P/g/'results.json') for g in GROUPS})

def verify():
    published=read('index.json')
    require(index()==published,'index mismatch')
    for group in GROUPS[2:]:
        ticket=read(group+'/replay.json')
        pinned(ticket['frozen'])
        require(ticket['sha256']==sha(P/group/'results.json'),group+' output hash')
        require(sum(a['ok'] for a in ticket['attempts'])==2 and ticket['attempts'][-1]['run']=='replay',group+' receipts')
    stage=read('stage/resources.json')['attempts']['replay/done.json']
    require(stage['result_sha256']==sha(P/'stage/results.json'),'source recheck')
    require(not read('pose/results.json')['verified_replay_pair'],'pose replay claim')
    require(sha(P/'pose/views.json') in (P/'pose/README.md').read_text(),'pose pin')
    views=read('pose/views.json')['frames']
    require(list(sorted(map(int,views)))==list(range(40,76)) and not any(r['use_for_coverage'] for r in views.values()),'unobserved pose')
    for label in ['A','B']:
        p='joint/'+label
        seal=(P/(p+'-seal.sha256')).read_text().split()[0]
        pin=read(p+'-pin.json')
        require(sha(P/(p+'-sealed.md'))==seal and pin['key']==sha(P/(p+'-key.json')),'blind seal')
        require(pin['ticket']['proto']==sha(P/'joint/protocol.md') and pin['ticket']['script']==sha(ROOT/'tools/panel336.py'),'panel preregistration')
    split=read('split.json');keys=split['keys']
    dev={k for k,v in keys.items() if v=='dev'};test={k for k,v in keys.items() if v=='test'}
    require(len(test)==27 and len(dev)==81 and test==set(list(keys)[2::4]),'split')
    src=read('sources.json')
    require(set(src['files_sha256'])==set(split['crc32']) and len(split['crc32'])==432,'capture manifest')
    require(len(src['ranges'])+2<=750 and sum(x['size'] for x in src['ranges'])+256==src['requested']<=400_000_000,'download allowance')
    re=read('rebuild/results.json');r=re['records']
    require(set(r)==test,'unseen coverage')
    for k,v in r.items():
        require(len(set(v['donors']))==4 and set(v['donors']+[v['time'],v['axis']])<=dev,'test pixels donated '+k)
        require(len(v['E'])==15 and all(0<=x<=255 for x in v['E'].values()),'method score')
    wins=sum(x['E']['four']<x['E']['one'] for x in r.values())
    require(wins==re['rounds']['251']['measured']['wins']==25,'win count')
    for m in ('one','four'):
        require(abs(statistics.mean(x['E'][m] for x in r.values())-re['rounds']['251']['measured'][m])<1e-8,'means')
    j=read('joint/results.json')['rounds']
    require(j['321']['measured']['first']==read('joint/A-key.json')['8']==47,'first report')
    require(j['322']['measured']['real_first']==6 and j['323']['measured']['four_wins']==6,'ranking')
    require(j['336']['measured']['accepted_s']==j['336']['measured']['accepted']==0,'unauthorized release')
    media=read('joint/media.json')
    require(media['pins']['script']==sha(ROOT/'tools/screen336.py') and media['pins']['data']==sha(P/'rebuild/results.json'),'media source')
    require(sorted(int(x['nb_frames']) for x in media['outputs'].values())==[36,144,648],'movie clocks')
    u=read('usage.json')
    require(u['attempts']==21 and u['failed']==5 and not u['model_generation'],'resource receipts')
    return dict(questions=len(published['questions']),dev=len(dev),held_out=len(test),wins=wins,first=47,
                source_and_pose='exploratory',accepted_seconds=0,film_accepted=False)

def local():
    home=ROOT/'.local/b336'
    for name,digest in read('sources.json')['files_sha256'].items():require(sha(home/'sedan'/name)==digest,name)
    for mode in ('trial','replay'):
        for name,digest in read('rebuild/results.json')['png'].items():require(sha(home/'rebuild'/mode/name)==digest,name)
        for name,data in read('joint/media.json')['outputs'].items():require(sha(home/'screen'/mode/(name+'.mp4'))==data['sha256'],name)
    for p in ('A','B'):
        for name,digest in read('joint/'+p+'-pin.json')['files'].items():require(sha(home/'panel'/p/name)==digest,name)

if __name__=='__main__':
    if '--index' in sys.argv:
        with (P/'index.json').open('x') as out:json.dump(index(),out,ensure_ascii=False,indent=1)
    if '--local' in sys.argv:local()
    print(json.dumps(verify(),ensure_ascii=False))
