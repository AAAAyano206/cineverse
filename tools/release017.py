"""Publish byte-identical completed pairs; never collect raw scans or scratch directories."""
import argparse
import shutil
from batch017 import HOME, BASE, read, sha, require, write


def collect(n,script,note):
    key=f'{n:03}'
    public=BASE/'research'/key
    work=HOME/key
    rr=sorted([read(p) for p in work.glob('*/receipt.json')],key=lambda i:i['utc'])
    good=[r for r in rr if r['status']=='complete']
    require(len(rr)<=3 and len(good)==2 and good[0]['inputs']==good[1]['inputs'] and
            good[0]['artifacts']==good[1]['artifacts'],'invalid execution count or replay')
    for path,h in good[0]['inputs'].items():
        if path!='camry.ply':
            require(sha(BASE/path)==h,'dependency '+path)
    for name,h in good[0]['artifacts'].items():
        require(name.endswith(('.json','.jpg','.png','.mp4','.csv')) and '/' not in name,'file')
        a,b=[work/r['slot']/'out'/name for r in good]
        require(sha(a)==sha(b)==h and not (public/name).exists(),'digest or duplicate '+name)
        shutil.copyfile(a,public/name)
    write(public/'runs.json',rr)
    d=read(public/'metrics.json')
    title=(public/'protocol.md').read_text().splitlines()[0]
    verdict='该项判据达标' if d['gate'] else '该项判据未达标'
    images=[k for k in good[0]['artifacts'] if k.endswith(('.jpg','.png','.mp4'))]
    links=' · '.join('['+k+']('+k+')' for k in images)
    elapsed=sum(r['wall_s'] for r in rr)
    line=f"{title[2:]}　**{verdict}**。{d['finding']} {note}"
    print(line,flush=True)
    text=f"""{title}

**{verdict}。** {d['finding']}

{note}

{links}

[预登记](protocol.md) · [指标](metrics.json) · [预占及复现](runs.json) · [实现](../../tools/{script}.py) · [批次约束](../017/plan.md)

执行 {len(rr)} 笔，含失败 {len(rr)-len(good)} 笔，正式主程序累计 {elapsed:.2f} 秒，单进程峰值 {max(i['process_peak_mib'] for i in rr):.2f} MiB。两份成功结果逐文件相同。复跑用 `python3 -B tools/{script}.py {n} candidate --output "$out"`，在同一新目录中把 candidate 改为 replay 再运行。环境见 [016](../016/README.md)。没有生成请求或训练。

涉及扫描的衍生画面来自 Neel Gajera，[CC BY 4.0 原始出处与版本](../011/scan.md)。变换包括重投影、结构补充、外观处理与对照标注，按本轮协议取用。单项判据不授予电影签收。
"""
    (public/'README.md').write_text(text.replace('\n\n\n\n','\n\n'))
    with (BASE/'research/ledger.md').open('a') as f:
        f.write(f"\n## [{key}](<"+key+"/README.md>) · 2027-01-01 · "+title.split(' · ',1)[1]+'\n\n')
        f.write(f"{verdict}。{d['finding']} {note} {len(rr)} 笔共 {elapsed:.2f} 秒，含 {len(rr)-len(good)} 笔失败。\n")


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('number',type=int)
    parser.add_argument('script')
    parser.add_argument('note')
    args=parser.parse_args()
    collect(args.number,args.script,args.note)
