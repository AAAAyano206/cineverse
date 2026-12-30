"""004-A. Show each contact pair, including misses and true negatives."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch


def main():
    base = Path(__file__).resolve().parents[1]/"research/004/a"
    with (base/"cases.csv").open() as f:
        rows = list(csv.DictReader(f))
    font = next(n for n in ("Hiragino Sans GB","PingFang SC","Noto Sans CJK SC","Microsoft YaHei")
                if n in font_manager.get_font_names())
    ink,muted="#142E42","#526A7A"
    plt.rcParams.update({"font.family":font,"font.weight":300,"font.size":11,"text.color":ink})
    fig=plt.figure(figsize=(11.1,4.85))
    fig.text(.046,.87,"临界擦碰的两次漏判",weight=600,fontsize=22)
    fig.text(.046,.78,"9 场合成直线追越，只改变横向间距。色块内为首次判定接触的时间（秒）。",color=muted)
    ax=fig.add_axes([.045,.20,.92,.51])
    ax.set_xlim(-1.88,9.03)
    ax.set_ylim(-.05,3.98)
    ax.axis("off")
    ax.text(-1.85,3.43,"横向间距",va="center",color=muted)
    for j,row in enumerate(rows):
        ax.text(j+.47,3.43,f'{float(row["offset_m"]):.2f} m',ha="center",va="center",color=muted)
    for idx,(prefix,label) in enumerate([("reference","MuJoCo 参考"),("u_main","Physon 车辆"),("constant_velocity","匀速外推")]):
        y=2-idx
        ax.text(-1.85,y+.45,label,weight=600,va="center")
        for j,r in enumerate(rows):
            t = r[prefix+"_first_s"]
            label,fg,bg="无接触",muted,"#EAF0F3"
            if t:
                label,fg,bg=f"{float(t):.3f}","#075F5F","#D7F0EA"
            if r[prefix+"_contact"] != r["reference_contact"]:
                label,fg,bg=("误报" if t else "漏判"),"white","#BB4628"
            ax.add_patch(FancyBboxPatch((j+.012,y+.04),.91,.79,boxstyle="round,pad=.01,rounding_size=.07",
                                       facecolor=bg,edgecolor="none"))
            ax.text(j+.467,y+.45,label,color=fg,ha="center",va="center",weight=600)
    fig.text(.046,.10,"参考按跨车接触法向力判定。两个预测均按 10 Hz 的部件几何重叠判定。",color=muted)
    fig.text(.955,.10,"CINEVERSE    /    004-A",ha="right",color=muted,fontsize=9)
    fig.savefig(base/"contact.png",dpi=150)
    plt.close(fig)


if __name__=="__main__":
    main()
