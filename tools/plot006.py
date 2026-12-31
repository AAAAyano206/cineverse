"""Render a diagnostic directly from the two public tables, without source footage."""
import argparse
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import FuncFormatter
from judge006 import BASE, controls, read, report


def render(path):
    previous, _ = controls()
    scores = report((BASE/"samples.csv").read_bytes(), read(BASE/"runs.json"))
    values = previous | scores
    names = font_manager.get_font_names()
    font = next(n for n in ("Hiragino Sans GB","PingFang SC","Noto Sans CJK SC") if n in names)
    ink, muted, grid = "#102D40", "#456275", "#DEE7EC"
    colors = {"S":"#657685","I":"#165FA7","C":"#BB4219"}
    plt.rcParams.update({"font.family":font,"font.size":11,"axes.unicode_minus":False,
                         "text.color":ink,"xtick.color":muted,"ytick.color":muted})
    fig = plt.figure(figsize=(13,7.8),dpi=120)
    def put(x,y,text,size=12,color=ink,bold=False):
        fig.text(x,y,text,fontsize=size,color=color,weight=600 if bold else 300)
    put(.05,.92,"顶框冲击峰值下降，但回弹让车顶短暂离地",23,ink,True)
    put(.835,.932,"CINEVERSE   /   006",11,muted,True)
    put(.05,.857,"蓝车 16 点代理    ·    4,800 Hz    ·    每秒 120 个记录窗",12,muted)
    for x,tag,text in ((.52,"S","罚力基线"),(.665,"I","步末约束"),(.81,"C","加压缩层")):
        put(x,.857,f"●  {tag}   {text}",12,colors[tag],True)
    put(.05,.758,"首触阶段   /   每窗峰值载荷（千牛）",14,ink,True)
    put(.535,.758,"翻覆后   /   帧首倾角（度）",14,ink,True)
    a,b = [fig.add_axes([x,.393,.39,.316]) for x in (.08,.56)]
    for ax in (a,b):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=6)
        ax.grid(axis="y",color=grid)
        ax.set_axisbelow(True)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f"P{x:.0f}"))
    a.set(xlim=(338,373),ylim=(-7,288),xticks=[339,345,350,355,360,365,370],yticks=[0,50,100,150,200,250])
    b.set(xlim=(340,479),ylim=(166,181),xticks=[340,360,380,400,420,449,479],yticks=[168,171,175,178,180])
    c = scores["C4800"]
    x0,x1 = c["zero_load_after_340"][0]
    a.axvspan(x0,x1,color="#FAEAE0",lw=0,zorder=0)
    a.text((x0+x1)/2,137,"C 连续 15 窗\n顶载为零",color=colors["C"],ha="center",size=12)
    b.axhline(175,color="#667986",ls="--",lw=1.1,zorder=2)
    b.text(477,174.0,"175° 门槛",color=muted,ha="right",size=10)
    with (BASE.parent/"005/samples.csv").open() as f, (BASE/"samples.csv").open() as g:
        data = list(csv.DictReader(f))+list(csv.DictReader(g))
    for tag,color in colors.items():
        name = tag+"4800"
        rows = [r for r in data if r["case"]==name]
        for ax,key in ((a,"peak_kN"),(b,"tilt_deg")):
            ax.plot([int(r["P"]) for r in rows],[float(r[key]) for r in rows],
                    color=color,lw=2.3,solid_capstyle="round")
        x,y = values[name]["peak_P"],values[name]["peak_kN"]
        a.scatter(x,y,color=color,s=39,zorder=5,edgecolor="white")
        a.text(x+1.35,y+1.8,f"{y:.1f}",size=12,weight=600,color=color)
    x,y = c["min_full_tilt_P"],c["min_full_tilt_deg"]
    b.scatter(x,y,color=colors["C"],s=39,zorder=5,edgecolor="white")
    b.text(x+4,y-.75,f"{y:.2f}°",color=colors["C"],size=12,weight=600)
    for col,(tag,color) in enumerate(colors.items()):
        x = .05+.31*col
        v = values[tag+"4800"]
        put(x,.286,f"{tag}    连续达标从 P{v['stable_suffix']} 开始",12,muted)
        put(x,.211,f"{v['stable_m']:.3f}  米",19,color,True)
    put(.05,.119,"连续达标要求车顶每步都有载荷，且每个帧首倾角至少 175°，一直保持到片尾。三组从 P340 起的实际路程均约 22.31 米。",11,muted)
    put(.05,.066,"9,600 Hz 复测中，C 同样在 P355–369 没有顶载，P449 起持续达标。图示为数值试验，未用私人样片测量。",11,muted)
    with path.open("xb") as f:
        fig.savefig(f,dpi=120,format="png")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    render(p.parse_args().output)
