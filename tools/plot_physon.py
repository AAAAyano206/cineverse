"""Draw the 003 sampling diagnostic from the signed 001 loads, without video frames."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from physon_audit import HERE, signals, transfer


def main():
    font = next(n for n in ["Hiragino Sans GB","PingFang SC","Noto Sans CJK SC","Microsoft YaHei"]
                if n in font_manager.get_font_names())
    ink, muted, teal, red = "#162e43", "#4d6170", "#007b71", "#bf411b"
    plt.rcParams.update({"font.family":font, "text.color":ink, "xtick.color":muted, "ytick.color":muted,
                         "font.size":10, "axes.unicode_minus":False})
    fig, axes = plt.subplots(3,1,figsize=(10.6,6.6))
    fig.subplots_adjust(top=.79,bottom=.14,left=.22,right=.943,hspace=.68)
    fig.text(.052,.913,"每 0.1 秒取一个点，右前轮绊墩的两次受力都消失了",fontsize=19,weight="bold")
    fig.text(.052,.853,"Union30 原始载荷记录（千牛）",color=teal,weight="bold")
    fig.text(.365,.853,"●   从零时刻起每 12 个样本保留一个",color=red,weight="bold")
    fig.text(.944,.853,"横轴为原始时间（秒）",ha="right",color=muted)
    data, events = signals(), transfer()["events"]
    for ax, (key,name,start,end,limit) in zip(axes,[
            ("side_N","侧碰",96,228,150), ("curb_N","右前轮绊墩",168,216,1500),
            ("roof_N","落顶",324,384,200)]):
        p = range(start,end+1)
        base = [data[key][i]/1000 for i in p]
        ticks = list(p[::12])
        ax.bar([i/120 for i in p],base,width=.0071,color=teal,zorder=2)
        ax.scatter([i/120 for i in ticks],base[::12],c=red,s=48,edgecolors="white",lw=1.25,zorder=4)
        ax.set_xticks([i/120 for i in ticks], [f"{i/120:.1f}" for i in ticks])
        ax.set_xlim(start/120-.018,end/120+.018)
        ax.set_yticks([0,limit//2,limit])
        ax.set_ylim(-limit*.098,limit*1.04)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=5)
        ax.grid(axis="y",color="#dce5e5")
        ax.axhline(0,color=muted,lw=.8)
        stat = events[key]
        first = stat["source"]["first_P"]
        reduced = stat["stride12"]["first_P"]
        where = ax.get_position().y0 + .06
        fig.text(.052,where+.027,name,weight="bold",fontsize=14)
        fig.text(.052,where-.022,"全部漏掉" if reduced is None else f"晚 {(reduced-first)/.12:.1f} 毫秒",
                 fontsize=11,color=red)
        if reduced is None:
            ax.text(1.72,890,"13 个有载样本\n抽取后只剩零值",color=red,fontsize=11)
    fig.text(.052,.04,"三行分别放大各事件时段，纵轴量程不同。此图检验采样损失，未使用 Physon 的预测值。",color=muted)
    fig.savefig(HERE/"sampling.png", dpi=160,facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
