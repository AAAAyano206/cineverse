"""Combine sealed review observations with sensor-independent checks. No re-render."""
from rgbd187 import *
import re,sys
J=PUB/'joint'
PATHS=[J/f'{p}-{s}' for p in 'AB' for s in ['key.json','pin.json','sealed.md','seal.sha256']]
PATHS += [PUB/p/'results.json' for p in ('stage','pose','rebuild','support','light','visibility','calibration')]
PATHS += [PUB/'pose/views.json',J/'media.json']
def get(p):return json.loads(p.read_bytes())
def measure(_):
    qs={x[:3]:x[4:] for x in (J/'protocol.md').read_text().splitlines() if x[:3].isdigit()}
    out={}
    def add(i,d,**m):
        assert i==len(out)+312
        out[str(i)]=dict(question=qs[str(i)],decision=d,measured=m)
    for p in 'AB':
        assert sha(J/f'{p}-key.json')==get(J/f'{p}-pin.json')['key']
        assert sha(J/f'{p}-sealed.md')==(J/f'{p}-seal.sha256').read_text().split()[0]
    a=get(J/'A-key.json');b=get(J/'B-key.json')
    votes=re.findall(r'^\| (\d) \| ([ABC] > [ABC] > [ABC]) \|',(J/'B-sealed.md').read_text(),re.M)
    assert len(votes)==len(b)==6
    f=a['8']
    assert f==47 and '08' in (J/'A-sealed.md').read_text()
    add(312,'晚于前轮可见悬空，与近侧两轮同时可见离地同帧。四轮时刻不明。',front=a['6'],both_near=a['8'],first=f)
    add(313,'没有可定位的两车撞点，挡块与轮胎的投影重叠不足以证明作用力。',overlap=[a['3'],a['4']],contact=None)
    add(314,'轮面局部疑点比暗部早一帧，明确判假仍在两者之后。',wheel=a['4'],sill=a['5'],explicit=f)
    add(315,'前窗和尾柱变扁，有透视及遮挡歧义，无法认定车架弯折。',early=[a['5'],a['8']],late=[a['9'],a['14']])
    add(316,'可追踪管线与横件，不能连续辨出弹簧、摆臂和连接。',structure=[a[str(n)] for n in [24,25,26]],suspension_verified=False)
    add(317,'先疑似前轮或车头，再见车身长边。水花不能确定哪一处先承力。',possible=[a['23'],a['24']],spray=[a['29'],a['33']],ordered=False)
    add(318,'无可一直追踪的固定折痕。遮挡期间的损伤未知。',last=a['36'],tracked_folds=0)
    add(319,'支持远车尾雾与道路湿光仍可信。近车下方暗影单独否决。',overlap=[a['8'],a['22']],spray=[a['29'],a['36']])
    add(320,'没有独立证据指向远车变形或跳位，遮挡中间未验证。',occlusion=[a['28'],a['31']],reappearance=[a['32'],a['36']])
    add(321,'连续帧首报更早，限定单次模型观察。',earlier_sample=58,first=f,delta_frames=58-f,delta_s=(58-f)/24)
    data=get(PUB/'rebuild/results.json');recs=data['records']
    order={};win=0;matches=0;display={}
    def readpanel(k,mode):
        p=LOCAL/'rebuild/trial'/f'{k}-{mode}.png'
        assert sha(p)==data['png'][p.name]
        return cv2.imread(str(p))[:,:,::-1].astype(float)
    for j,s in votes:
        k,t=b[j]
        r=[t[ord(l)-65] for l in s.split(' > ')]
        order[k]=r;win+=r.index('four')<r.index('one')
        real=readpanel(k,'real')
        e={n:float(np.mean(abs(readpanel(k,n)-real))) for n in ('one','four')}
        display[k]=e
        matches+=(e['four']<e['one'])==(r.index('four')<r.index('one')) and e['four']!=e['one']
    top=sum(r[0]=='real' for r in order.values())
    add(322,'实拍过半居首' if top>3 else '实拍未过半',real_first=top,n=len(order),order=order)
    add(323,'四源多数靠前' if win>3 else '四源未过半',four_wins=win,n=len(order))
    add(324,'缺口减少。第五组的中至重评价保守计为不确定。',clear_rows=[1,2,3,4,6],uncertain=[5])
    add(325,'未消除。第四组车头与窗框重叠，第六组轮孔及亮条重影。',panels=['4A','6C'])
    add(326,'拒绝保真。前轮变糊、侧窗碎边、格栅及亮条缺损仍在。',panels=['1A','3A','4A','5C','6C'])
    add(327,'方向一致达到门限' if matches>=5 else '一致性不足',matched=matches,display_rgb_mae_including_gap_color=display)
    g=(X>=40)&(X<216)&(Y>=48)&(Y<144)
    hi=[];count=0
    for k in TEST:
        m=g&(load(k).conf==2);count+=m.sum()
        m&=readpanel(k,'votes')[:,:,0]!=167
        hi.extend(abs(readpanel(k,'four')-readpanel(k,'real')).mean(2)[m])
    median=np.median(hi);fraction=len(hi)/count
    add(328,'最高档可过本项' if median<=10 and fraction>=.95 else '最高档不足',median_mae=median,coverage=fraction,pixels=count)
    def m(k):
        s,n=np.sum([r['edge'][k] for r in recs.values()],axis=0)
        return dict(coverage=np.mean([r['coverage'][k] for r in recs.values()]),edge_mae=s/n)
    one=m('one');four=m('four')
    add(329,'覆盖上升但共同边缘误差更高' if four['coverage']>one['coverage'] and four['edge_mae']>one['edge_mae'] else '未见覆盖掩盖共同边缘误差上升，梯度损失另见253',one=one,four=four)
    errors=np.array([r['E']['four'] for r in recs.values()]);q,p=np.percentile(errors,[50,90])
    add(330,'中位可代表预定范围' if p<=q*1.5 else '中位低估困难区段',median=q,p90=p,ratio=p/q)
    step=np.abs(np.diff(errors));j=int(np.argmax(step))
    add(331,'相邻差过门' if step[j]<=5 else '离散测试不足以证明稳定轨道',jump=step[j],pair=TEST[j:j+2])
    keys=sorted(TEST,key=lambda k:recs[k]['distance_m'][0],reverse=True)[:7]
    avg=lambda mode:np.mean([recs[k]['E'][mode] for k in keys])
    reduction=1-avg('four')/avg('one')
    add(332,'困难子集下降达到门限' if reduction>=.1 else '困难子集未达到门限',keys=keys,one=avg('one'),four=avg('four'),reduction=reduction)
    st=get(PUB/'stage/results.json')['rounds']
    add(333,'A0 对照 F47 两版均可见悬空感。Full 的空中轮面反差增大，010 另有近白增量，归因分开。F47 不能证明硬剪切。',frame=f,contrast=st['148']['summary'],clip=st['138']['summary'])
    v=get(PUB/'pose/views.json')['frames']
    add(334,'不能锚定。第一处确定失真时没有独立视向。',frame=f,direct_hubs=v[str(f)]['direct_hub_count'],use=v[str(f)]['use_for_coverage'])
    support=get(PUB/'support/results.json')['rounds']
    add(335,'不同身份、无实拍下视面对应、无可靠姿态，拒绝移植。',broad_underbody=[a['19'],a['36']],low_cameras=support['289']['measured'],usable=support['311']['measured']['usable'],same_car=False)
    add(336,'保留 010 作为未通过的对照，禁止提升成片状态。',accepted=0,required=12,accepted_s=0,identity=False,verified_contact=False,persistent_damage=False,motion_review=False)
    return dict(rounds=out)
if __name__=='__main__':study('joint',__file__,measure,312,sys.argv[1],PATHS)

