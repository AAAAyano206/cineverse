"""Plot measured cells. This figure does not contain video frames."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.patches import Rectangle

from swept import geometry, load, nearest, swept

OUT = Path(__file__).resolve().parents[1] / "research/001c/coverage.png"
INK, MUTED, GREEN, RED = "#122B3E", "#50687B", "#006A5A", "#B23920"


def main():
    installed = set(font_manager.get_font_names())
    options = ("Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei")
    font = next((n for n in options if n in installed), None)
    if not font:
        raise SystemExit("Install a Chinese font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": INK,
                         "axes.unicode_minus": False, "xtick.color": MUTED, "ytick.color": MUTED})
    w = next(w for w in load() if w["token"] == 19)
    old = geometry(w, "archive")
    fields = (old, geometry(w, "mean"), swept(w, old))
    path = [r[5] for r in w["rows"]]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 6.7))
    fig.subplots_adjust(left=.057, right=.956, top=.71, bottom=.185, wspace=.24)
    fig.text(.056, .911, "同样写 9 格，沿着车门的轨迹分配", fontsize=21, weight="bold")
    fig.text(.056, .847, "左后门 0 号点   /   F64–67   /   20 个物理时刻   /   42 × 24 控制网格局部放大", color=MUTED)
    for ax, field, name in zip(axes, fields, ("原采样位置", "引导帧均值", "沿轨迹分配")):
        writes = field[0]["writes"]
        count = sum(nearest(p) not in writes for p in path)
        ax.set_xlim(21.5, 27.5)
        ax.set_ylim(16.5, 10.5)
        ax.set_aspect("equal")
        ax.spines[:].set_visible(False)
        ax.set_xticks(range(22, 28))
        ax.set_yticks(range(11, 17))
        ax.tick_params(length=0, labelsize=9, pad=6)
        for x in range(22, 28):
            for y in range(11, 17):
                active = (x, y) in writes
                ax.add_patch(Rectangle((x-.5, y-.5), 1, 1, lw=1.6, ec="white",
                                       fc="#BBE8DC" if active else "#EDF2F5"))
        ax.plot(*zip(*path), color=INK, lw=1.5, zorder=3)
        for xy in set(map(nearest, path)):
            selected = xy in writes
            ax.scatter(*xy, marker="o" if selected else "X", s=72 if selected else 122,
                       fc=GREEN if selected else RED, ec="white", lw=1.1, zorder=4)
        for xy, label, offset in ((path[0], "P320", (10, -6)), (path[-1], "P339", (9, -2))):
            ax.annotate(label, xy, xytext=offset, textcoords="offset points", fontsize=9, va="center")
        ax.set_title(f"{name}     漏 {count} / {len(path)}", pad=15,
                     weight="bold", color=RED if count else GREEN, fontsize=13)
    fig.text(.056, .09, "浅绿格为写入区域，深色线为门点投影。绿点为覆盖的目标格，红叉为漏掉的目标格。", fontsize=11)
    fig.text(.056, .041, "漏写次数逐时刻统计。同一格可能重复计数。这张图只检验控制坐标，无法证明画面中凹痕可见。", color=MUTED, fontsize=10)
    fig.savefig(OUT, dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
