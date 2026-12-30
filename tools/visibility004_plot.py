"""Render only the derived door-ray timeline. Requires Pillow and a Chinese font."""
import argparse
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

from visibility004 import BASE, FIELDS, geometry, read_csv, replay
from visibility004_check import HEADER, check

INK, MUTED, RED, BLUE, PALE, GOLD = "#142D43", "#50677B", "#B23920", "#235CB2", "#DCE6EC", "#936221"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font", required=True, help="Chinese TTF or TTC")
    parser.add_argument("--bold-index", type=int, default=0)
    parser.add_argument("--output", type=Path, default=BASE/"visibility.png")
    args = parser.parse_args()
    rows = replay(geometry())
    extra = check()[0]
    if rows != read_csv(BASE/"rays.csv", FIELDS) or extra != read_csv(BASE/"crosscheck.csv", HEADER):
        raise ValueError("tables changed")
    picture = Image.new("RGB", (1650, 810), "white")
    draw = ImageDraw.Draw(picture)

    def label(x, y, text, size=23, color=INK, bold=False, anchor="lm"):
        font = ImageFont.truetype(args.font, size, index=args.bold_index if bold else 0)
        draw.text((x, y), text, anchor=anchor, font=font, fill=color)

    def at(p):
        return 124+17*(p-280)

    label(66, 62, "朝向检查未拦下的 160 条射线中，35 条先与左后轮面相交", 42, bold=True)
    label(68, 125, "Union30 主镜    /    蓝车左门 3 个名义锚点    /    每格为一次 120 Hz 存档采样    /    仅限局部轮面重建", 24, MUTED)
    spans = [(280, 300, "T17"), (300, 320, "T18"), (320, 340, "T19"), (340, 345, "T20"), (345, 365, "T21")]
    for a, b, name in spans:
        held = a >= 340
        draw.rectangle((at(a), 187, at(b)-3, 233), fill="#FFF0D4" if held else "#E7F0F5")
        label((at(a)+at(b))//2, 210, name, 22, GOLD if held else INK, True, "mm")
    draw.rectangle((at(340), 235, at(365)-3, 474), fill="#FFFAF0")
    for n in range(3):
        y = 264+n*78
        label(30, y+22, f"点 {n}", 23, INK, True)
    label((at(280)+at(300))//2, 286, "无条件", 21, MUTED, anchor="mm")
    for row, extra_row in zip(rows, extra, strict=True):
        x = at(int(row[2]))
        y = 264+int(row[1])*78
        color = {"front": RED, "back": BLUE, "miss": PALE}[row[9]]
        draw.rectangle((x, y, x+15, y+43), fill=color)
        if extra_row[-1] == "1":
            draw.ellipse((x+4, y+51, x+11, y+58), fill=INK)
    for p in range(280, 365, 5):
        draw.line((at(p), 482, at(p), 492), fill=MUTED, width=2)
        label(at(p)+7, 514, str(p), 20, MUTED, anchor="mm")
    label(36, 514, "P", 22, MUTED)
    draw.line((at(340)-2, 173, at(340)-2, 477), fill=GOLD, width=3)
    for x, color, name in [(68, RED, "轮面在锚前"), (295, BLUE, "仅交在后"), (493, PALE, "未交轮面")]:
        draw.rectangle((x, 572, x+28, 597), fill=color)
        label(x+41, 584, name, 22)
    draw.ellipse((709, 577, 722, 590), fill=INK)
    label(738, 584, "锚前左后轮样本中心距射线 ≤ 14 mm", 22)
    label(1281, 584, "T20、T21 整窗拦截", 22, GOLD, True)
    draw.line((68, 635, 1570, 635), fill=PALE, width=2)
    label(68, 682, "P280 点 1 首次前交。至 P339 共 35 次，其中 6 次在引导帧，29 次在引导帧之间。", 25, INK, True)
    label(68, 742, "网格交点和离散样本邻近性并不等价。缺完整扫描与部件深度，235 个点次的真实首个可见部件全部未知。", 23, MUTED)
    with args.output.open("xb") as stream:
        picture.save(stream, format="PNG")


if __name__ == "__main__":
    main()
