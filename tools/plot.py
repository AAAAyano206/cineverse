"""Plot observations and the measured camera relation. No film pixels are used."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parents[1] / "research/001"
INK, TEAL, ORANGE, GRAY = "#182C41", "#087667", "#C34721", "#526475"


def read(name):
    with (ROOT / name).open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def main():
    fonts = ["Hiragino Sans GB", "PingFang SC", "Noto Sans CJK SC", "Microsoft YaHei"]
    installed = set(font_manager.get_font_names())
    font = next((name for name in fonts if name in installed), None)
    if not font:
        raise SystemExit("Install a CJK font such as Noto Sans CJK SC.")
    plt.rcParams.update({"font.family": font, "font.size": 11, "text.color": INK,
                         "axes.unicode_minus": False, "xtick.color": GRAY, "ytick.color": INK})
    motion, observations = read("motion.csv"), read("ends.csv")
    fig, (view, clips) = plt.subplots(2, 1, figsize=(11, 6.1), height_ratios=[1, 1.55], sharex=True)
    fig.subplots_adjust(left=.094, right=.965, bottom=.155, top=.79, hspace=.15)
    fig.text(.052, .915, "蓝车近端出现前格栅时，引导仍显示车尾", fontsize=20, weight="bold")
    fig.text(.052, .845, "上图为物理预演，负值表示车尾更近。下图为成片车端判读，色带标记首次确认至末次观察的跨度。", color=GRAY)
    for ax in (view, clips):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=8)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#DDE3E8", linewidth=.7)
        ax.set_xlim(51, 96)
        ax.axvline(361/5, color=GRAY, lw=1, ls="--")
    view.plot([int(r["P"])/5 for r in motion], [float(r["front_cos"]) for r in motion], color=TEAL, lw=2.5)
    view.set_ylim(-1.05, .12)
    view.set_yticks([-1, -.5, 0], ["-1.0", "-0.5", "0"])
    view.axhline(0, color="#A4B3BE", lw=1)
    view.text(51.2, -.25, "车头轴与朝镜方向的点积", color=TEAL)
    view.text(72.8, -.25, "F72 至 F73 之间，投影左右换序", color=GRAY)
    clips.set_yticks(range(6), [r["clip"] for r in observations])
    clips.invert_yaxis()
    for i, row in enumerate(observations):
        last, first, final = (int(row[key]) for key in
                              ("last_clear_rear", "first_confirmed_conflict", "last_observed_conflict"))
        clips.barh(i, last+1-51, left=51, height=.61, color="#B9DDD4")
        clips.barh(i, final+1-first, left=first, height=.61, color="#F7D8CD")
        clips.scatter(first, i, color=ORANGE, s=26, zorder=3)
        clips.text(first+.6, i, f"F{first}", color="#9D3118", va="center", fontsize=10)
    clips.set_xticks([51,55,57,60,62,65,70,74,80,85,90,95])
    fig.text(.092, .037, "绿色为车尾可辨，留白为过渡待判，橙点为首次确认。横轴为零基帧号 F，每秒 24 帧。", color=GRAY)
    fig.savefig(ROOT / "timeline.png", dpi=150, facecolor="white")


if __name__ == "__main__":
    main()
