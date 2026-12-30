"""Local diagnostic only. Annotate the identical archived frames in all three columns."""
import argparse
from contextlib import ExitStack
from fractions import Fraction
import json
from pathlib import Path
import subprocess

from PIL import Image, ImageDraw, ImageFont

from audit import FUSION, file_hash, media
from door_facing import audit, read_facing
from swept import geometry, load, nearest, swept

EVIDENCE = Path(__file__).resolve().parents[1] / "research/001/media.json"
SIZE = 1728, 790
WIDTH, HEIGHT = 568, 526
LEFT, TOP = 590, 237
N = 85
BG, INK, MUTED = "#0E1B2A", "#EEF5FD", "#B0CADC"
GREEN, ORANGE = "#6BF7CB", "#FF9167"


def panel(frame, w, row, versions, counts, font, held, angle):
    p = row[0]
    canvas = Image.new("RGB", SIZE, BG)
    draw = ImageDraw.Draw(canvas)
    draw.text((26, 14), "左后门跟踪   /   同一预演，三种位置", font=font[30], fill=INK)
    note = "背向镜头" if angle <= 0 else "接近侧对" if angle <= .1 else "朝向镜头"
    status = "整窗拦截" if w["token"] in held else "遮挡待核"
    draw.text((590, 22), f"门板{note}   {angle:+.3f}    /    {status}", font=font[23],
              fill=ORANGE if w["token"] in held else MUTED)
    draw.text((1698, 22), f"P{p}     {p/120:.3f} s     T{w['token']}     12 倍慢放", anchor="ra", font=font[23], fill=MUTED)
    for i, (label, parts) in enumerate(zip(("原采样位置", "引导帧均值", "沿轨迹分配"), versions)):
        x0 = 4+i*576
        canvas.paste(frame, (x0, 121))
        overlay = ImageDraw.Draw(canvas, "RGBA")
        writes = set().union(*(part["writes"] for part in parts))
        for x, y in writes:
            gx, gy = x0+round(x*1536/42)-LEFT, y*36-TOP+121
            overlay.rectangle((gx, gy, gx+35, gy+35), fill=(26, 235, 192, 55), outline=(128, 255, 224, 166))
        missed = 0
        for xy, part in zip(row[5:], parts, strict=True):
            x, y = x0+round((xy[0]+.5)*1536/42)-LEFT, round((xy[1]+.5)*36)-TOP+121
            if nearest(xy) in part["writes"]:
                draw.ellipse((x-5, y-5, x+5, y+5), fill=GREEN, outline=BG, width=2)
            else:
                missed += 1
                for sign in (-1, 1):
                    line = (x-7, y-7*sign, x+7, y+7*sign)
                    draw.line(line, fill=BG, width=7)
                    draw.line(line, fill=ORANGE, width=4)
        counts[i] += missed
        draw.text((x0+22, 77), label, font=font[24], fill=INK)
        draw.text((x0+WIDTH-20, 80), f"本帧漏 {missed} / {len(parts)}    累计 {counts[i]}",
                  font=font[20], fill=ORANGE if missed else GREEN, anchor="ra")
    draw.text((26, 671), "浅绿格为控制范围。圆点表示自身覆盖，橙叉表示漏写。门板背向镜头时，绿点仍可能落在别的部件上。", font=font[23], fill=INK)
    draw.text((26, 718), "P280–364   /   历史预演 120 fps，逐帧以 10 fps 播放。上方数字为门点最小朝向余弦，采用未变形平面近似。", font=font[20], fill=MUTED)
    draw.rectangle((26, 767, 1701, 771), fill="#2B4053")
    draw.rectangle((26, 767, 26+round(1675*(p-279)/N), 771), fill=GREEN)
    return canvas


def build(root, output, fontpath):
    src = root / FUSION / "union30/normal.mp4"
    expected = json.loads(EVIDENCE.read_text())["pairs"]["union30"]["normal"]["sha256"]
    if file_hash(src) != expected or output.exists():
        raise ValueError("input mismatch or output already exists")
    fonts = {n: ImageFont.truetype(str(fontpath), n) for n in (20, 23, 24, 30)}
    facing = read_facing()
    held = audit(facing, verbose=False)
    angles = {}
    for _, _, index, _, _, value in facing:
        angles[int(index)] = min(angles.get(int(index), 1.), float(value))
    counts = [0, 0, 0]
    output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        reader = stack.enter_context(subprocess.Popen([
            "ffmpeg", "-v", "error", "-nostdin", "-threads", "2", "-i", str(src), "-an", "-vf",
            f"trim=start_frame=280:end_frame=365,format=rgb24,crop={WIDTH}:{HEIGHT}:{LEFT}:{TOP}",
            "-fps_mode", "passthrough", "-threads", "1", "-f", "rawvideo", "-"], stdout=subprocess.PIPE))
        writer = stack.enter_context(subprocess.Popen([
            "ffmpeg", "-v", "error", "-nostdin", "-n", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{SIZE[0]}x{SIZE[1]}", "-r", "10", "-i", "-", "-an", "-c:v", "libx264",
            "-threads", "3", "-crf", "14", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(output)
        ], stdin=subprocess.PIPE))
        for w in load():
            old = geometry(w, "archive")
            versions = old, geometry(w, "mean"), swept(w, old)
            for row in w["rows"]:
                raw = reader.stdout.read(WIDTH*HEIGHT*3)
                frame = Image.frombytes("RGB", (WIDTH, HEIGHT), raw)
                writer.stdin.write(panel(frame, w, row, versions, counts, fonts, held, angles[row[0]]).tobytes())
        writer.stdin.close()
        if reader.stdout.read(1) or reader.wait() or writer.wait() or counts != [46, 5, 0]:
            raise ValueError("diagnostic stream or counts")
    result, _, _, _ = media(output, count=N, fps=Fraction(10), size=SIZE, compare=True)
    if not result.get("media_contract") or result["unique_decoded_frames"] != N:
        raise ValueError("diagnostic playback contract")
    print(output.name, counts, result["frames"], result["duration_seconds"], result["sha256"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--font", type=Path, required=True, help="local Chinese font")
    parser.add_argument("--output", type=Path, required=True, help="new, local-only MP4")
    args = parser.parse_args()
    build(args.root, args.output, args.font)
