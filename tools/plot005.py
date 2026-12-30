"""Plot the two-rate contact diagnostic without reading private pixels or geometry."""
import argparse
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import FuncFormatter

from judge005 import BASE, report


def render(path):
    table=(BASE/"samples.csv").read_bytes()
    rec=json.loads((BASE/"runs.json").read_bytes())
    info=report(table,rec)
    with (BASE/"samples.csv").open() as f:
        lines=list(csv.DictReader(f))
    names=font_manager.get_font_names()
    font=next(n for n in ("Hiragino Sans GB","PingFang SC","Noto Sans CJK SC") if n in names)
    ink="#122D43"
    muted="#425D70"
    blue,red="#2267AA","#C34718"
    grid="#DFE6EA"
    plt.rcParams.update({"font.family":font,"text.color":ink,"font.size":12,"font.weight":300,
                         "xtick.color":muted,"ytick.color":muted,"axes.unicode_minus":False})
    fig=plt.figure(figsize=(13,7.5),dpi=120)
    def title(x,y,msg,sz=12,col=ink,heavy=False):
        fig.text(x,y,msg,fontsize=sz,color=col,weight=600 if heavy else 300)
    title(.053,.910,"顶框净空达标，落顶冲击和车身摆动却同时增大",23,heavy=True)
    title(.837,.925,"CINEVERSE   /   005",11,muted,True)
    title(.054,.848,"同一套 16 点几何代理   ·   4,800 Hz 求解   ·   原始 P 每秒 120 帧",13,muted)
    title(.661,.85,"●  S  渐进罚力",13,blue,True)
    title(.822,.85,"●  I  步末单侧约束",13,red,True)
    a,b=[fig.add_axes([x,.376,.388,.335]) for x in (.08,.562)]
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7)
        ax.grid(axis="y",color=grid)
        ax.set_axisbelow(True)
    a.set(xlim=(336,360),ylim=(0,302),xticks=[336,342,348,354,360],yticks=[0,100,200,300])
    b.set(xlim=(340,416),ylim=(171,180.5),xticks=[340,354,370,386,400,416],yticks=[172,175,178,180])
    for ax in (a,b):
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f"P{v:.0f}"))
    title(.055,.755,"落顶初期   /   窗内顶框峰值载荷（千牛）",14,heavy=True)
    title(.54,.755,"倒扣滑行   /   帧首车身倾角（度）",14,heavy=True)
    ibase=info["I4800"]
    low,hi=ibase["tilt_below_175_after_full"][0]
    b.axvspan(low,hi,color="#FDF0E9",lw=0,zorder=0)
    b.axhline(175,color=muted,ls="--",lw=1.25,zorder=2)
    b.text(414,175.29,"175° 门槛",ha="right",color=muted,fontsize=11)
    for m,c in (("S4800",blue),("I4800",red)):
        data=[r for r in lines if r["case"]==m]
        for ax,key in ((a,"peak_kN"),(b,"tilt_deg")):
            ax.plot([int(r["P"]) for r in data],[float(r[key]) for r in data],
                    color=c,lw=2.5,solid_capstyle="round",marker="o" if ax==a else None,ms=3.7)
        i=info[m]
        x,y=i["peak_P"],i["peak_kN"]
        a.scatter(x,y,s=46,color=c,zorder=5,edgecolor="white")
        a.text(x+1.05,y+1,f"{y:.1f}",color=c,fontsize=13,weight=600)
    lowidx=ibase["min_full_tilt_P"]
    y=ibase["min_full_tilt_deg"]
    b.scatter(lowidx,y,s=45,color=red,zorder=5,edgecolor="white")
    b.text(lowidx,y-.94,f"{y:.2f}°",ha="center",color=red,weight=600)
    b.text((low+hi)/2,179.65,"32 帧低于门槛",color=red,ha="center",fontsize=11)
    title(.054,.274,"步末最大穿入量",12,muted)
    title(.370,.274,"P340 到片尾的水平路程",12,muted)
    title(.685,.274,"持续满足倒扣条件的路程",12,muted)
    s=info["S4800"]
    title(.053,.205,f"{-s['min_end_mm']:.2f}  →  < 0.001 mm",18,heavy=True)
    title(.370,.205,f"{s['travel_from_340_m']:.3f}  →  {ibase['travel_from_340_m']:.3f} m",18,heavy=True)
    title(.685,.205,f"{s['stable_m']:.2f}  →  {ibase['stable_m']:.2f} m",18,red,True)
    title(.054,.112,"P340 起两组顶框每一步均有载荷。I 组在 P354–385 低于 175°，从 P386 起才持续达标至片尾。",12,muted)
    title(.054,.058,"9,600 Hz 复测仍有同一段姿态偏差。两组峰值分别为 171.5 和 281.1 千牛。图中仅比较几何代理，真实上舱表面仍待验证。",11,muted)
    with path.open("xb") as f:
        fig.savefig(f,dpi=120,format="png")
    plt.close(fig)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    render(p.parse_args().output)
