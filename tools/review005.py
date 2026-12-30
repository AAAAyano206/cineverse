"""Render 005's authorized 120 Hz proxy states through the archived main camera."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import runpy
import secrets
import subprocess
from tempfile import TemporaryDirectory
import time

for variable in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from audit import file_hash, media
from kinematics import COUPLED, FUSION, SHA, recorded_view, require

COUNT, RATE = 480, 120
SIZE, VIEW = (1536, 904), (480, 270)
METHODS = ('S', 'H', 'I')
NAMES = ('渐进罚力', '当前位姿单侧反力', '预测步末位姿单侧反力')
ORIGIN = np.array([0., 0., .56])
LIMIT = -.001
LAYOUT = dict(teacher=(COUNT, 28), mounts=(COUNT, 4, 3), mounts_b=(COUNT, 4, 3),
              cap=(COUNT, 2, 16), surface=(COUNT, 2, 16), loads=(COUNT, 20),
              duty=(COUNT, 3), roof=(COUNT, 2, 16, 16))
BASELINE = FUSION + 'solver/shear10001/motion.npz'
COLORS = ('#71c7ff', '#e1abf3', '#ffd474')
BG, PANEL, BORDER = '#101923', '#16232f', '#2b3d4d'
WHITE, MUTED, QUIET = '#edf4f8', '#b2c4d2', '#849baa'
POINT, UNDER, RIM = '#85eed3', '#ff897a', '#152838'
HUBS = np.array([[1.47, .775, -.25], [1.47, -.775, -.25],
                 [-1.28, .775, -.25], [-1.28, -.775, -.25]])
WIDTH = 488
X0 = (24, 524, 1024)
FONT_DEFAULTS = ('/System/Library/Fonts/Hiragino Sans GB.ttc',
                 '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')


def camera(root):
    paths = (COUPLED+'inputs/camera.npz', COUPLED+'code/camera.py',
             COUPLED+'scan.json', FUSION+'union30/render.json')
    for name in paths:
        require(file_hash(root / name) == SHA[name], f'历史输入摘要不符 {name}')
    with np.load(root / paths[0], allow_pickle=False) as track:
        path = track['path']
    require(path.shape == (COUNT, 2) and np.isfinite(path).all(), '原主镜轨迹')
    project = runpy.run_path(str(root / paths[1]))['project']
    eyes, archived, lenses = map(np.array, zip(*(project(i, path) for i in range(COUNT))))
    views = np.array([recorded_view(i, path, eye) for i, eye in enumerate(eyes)])
    require(np.max(np.abs(archived - views)) < 1e-11, '原主镜外参公式')
    digest = hashlib.sha256()
    for view, lens in zip(views, lenses, strict=True):
        digest.update(view.tobytes() + lens.tobytes())
    recorded = json.loads((root / paths[3]).read_bytes())['camera']
    require(digest.hexdigest() == recorded, '原主镜渲染摘要')
    sites = np.array(json.loads((root / paths[2]).read_bytes())['nodes'], dtype=np.float64)
    require(sites.shape == (16, 4) and np.isfinite(sites).all(), '16 个顶框点')
    return eyes, views, lenses, sites[:, :3] - ORIGIN, path, recorded


def rotation(poses):
    """Columns are body forward, left, and up in world metres."""
    yaw, pitch, roll = poses[..., 3:6].transpose()
    front = np.stack((np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)), axis=1)
    left_flat = np.stack((-np.sin(yaw), np.cos(yaw), np.zeros_like(yaw)), axis=1)
    left = left_flat*np.cos(roll[:, None]) + np.cross(front, left_flat)*np.sin(roll[:, None])
    return np.stack((front, left, np.cross(front, left)), axis=2)


def load_motion(path, local_sites, historical):
    with np.load(path, allow_pickle=False) as source:
        arrays = {key: source[key] for key in LAYOUT}
    for key, shape in LAYOUT.items():
        dtype = np.float32 if key == 'teacher' and historical else np.float64
        require(arrays[key].shape == shape and arrays[key].dtype == dtype
                and np.isfinite(arrays[key]).all(), f'排布／精度／有限值 {path.name} {key}')
    teacher = arrays['teacher'].astype(np.float64)
    arrays['teacher'] = teacher
    pose = (teacher[:, :10], teacher[:, 10:20])
    centers = np.stack([row[:, :3] + ORIGIN for row in pose], axis=1)
    bases = np.stack([rotation(row) for row in pose], axis=1)
    sites = np.broadcast_to(local_sites, (COUNT, 2, 16, 3)).copy()
    sites[..., 2] -= arrays['surface']
    points = np.einsum('...vj,...ij->...vi', sites, bases) + centers[:, :, None, :]
    gap = points[:, 0, :, 2] * 1000
    low = gap.argmin(axis=1)
    idx = (np.arange(COUNT), 0, low)
    arrays.update(points=points, sites=sites, centers=centers, bases=bases, gap=gap, low=low,
                  minimum=gap[np.arange(COUNT), low], set_mm=1000*arrays['cap'][idx],
                  max_set_mm=1000*arrays['cap'][:, 0, :].max(axis=1),
                  elastic_mm=1000*(arrays['surface'][idx]-arrays['cap'][idx]),
                  roof_kn=arrays['loads'][:, 1]/1000,
                  tilt=np.degrees(np.arccos(np.clip(bases[:, 0, 2, 2], -1, 1))))
    return arrays


def pixel_projection(eye_coords, lens, scale):
    p = eye_coords @ lens.T
    p[:, :2] /= np.maximum(p[:, 2, None], .1)
    return p[:, :2] * scale


def eye_coordinates(world, view):
    return world @ view[:3, :3].T + view[:3, 3]


def road_line(draw, projected, lens, scale, color, width):
    """Clip a world segment at the near plane before projecting it."""
    a, b = projected
    if max(a[2], b[2]) < .12:
        return
    if a[2] < .12:
        a = a + (.12-a[2])/(b[2]-a[2])*(b-a)
    if b[2] < .12:
        b = b + (.12-b[2])/(a[2]-b[2])*(a-b)
    uv = pixel_projection(np.array([a, b]), lens, scale)
    draw.line(list(map(tuple, uv)), fill=color, width=width)


def terrain(draw, view, lens, scale, center):
    lo = 4 * (int(center[0])//4) - 100
    hi = lo + 200
    for y in range(-36, 49, 2):
        world = np.array([[lo, y, 0.], [hi, y, 0.]])
        color = '#446172' if y == 0 else '#2f495a' if y % 4 == 0 else '#293f4f'
        road_line(draw, eye_coordinates(world, view), lens, scale, color, 2)
    for x in range(lo, hi+1, 2):
        world = np.array([[x, -36, 0.], [x, 48, 0.]])
        road_line(draw, eye_coordinates(world, view), lens, scale,
                  '#304c5d' if x % 4 == 0 else '#293f4f', 2)


def body_faces(sites, silver):
    body = ('#465969', '#71889a', '#203646', '#566b7d', '#adc0cf') if silver else (
        '#23587f', '#367cb1', '#153650', '#255174', '#80caff')
    side, deck, glass, floor, edge = body
    # Body profiles in (+forward, +left, +up), relative to the simulation CG.
    stations = [(-2.12, .76, .10, -.24), (-1.65, .92, .19, -.26),
                (-.84, .93, .22, -.27), (.64, .92, .24, -.27),
                (1.70, .89, .16, -.25), (2.21, .74, .01, -.22)]
    upper = np.array([[(x, sign*w, high) for sign in (-1, 1)] for x, w, high, low in stations])
    lower = np.array([[(x, sign*w, low) for sign in (-1, 1)] for x, w, high, low in stations])
    faces = []
    for j in range(len(stations)-1):
        for k in (0, 1):
            faces.append(([upper[j, k], upper[j+1, k], lower[j+1, k], lower[j, k]], side, edge))
        faces.append(([lower[j, 0], lower[j+1, 0], lower[j+1, 1], lower[j, 1]], floor, edge))
        faces.append(([upper[j, 0], upper[j+1, 0], upper[j+1, 1], upper[j, 1]], deck, edge))
    for j, sign in ((0, -1), (-1, 1)):
        faces.append(([upper[j, 0], upper[j, 1], lower[j, 1], lower[j, 0]], side, edge))
        x, w, high, _ = stations[j]
        lamp = '#ee7b73' if sign < 0 else '#d9f5ff'
        for k in (-1, 1):
            faces.append(([(x+sign*.006, k*y, z) for y, z in (
                (w*.56, high-.035), (w*.96, high-.035), (w*.94, high-.095), (w*.59, high-.095)
            )], lamp, None))
    for a in range(3):
        for b in range(3):
            i = 4*a + b
            faces.append((sites[[i, i+1, i+5, i+4]], deck, edge))
    for i, j, a, b in ((0, 12, 1, 3), (3, 15, 1, 3), (0, 3, 1, 1), (12, 15, 3, 3)):
        sa, sb = int(i % 4 == 3), int(j % 4 == 3)
        faces.append(([sites[i], sites[j], upper[b, sb], upper[a, sa]], glass, edge))
    # Door panel outlines and floor rails are deliberately schematic.
    for k in (-1, 1):
        faces.append(([(x, k*y, z) for x, y, z in (
            (-.82, .940, -.15), (.50, .939, -.17), (.55, .939, .18), (-.79, .941, .18)
        )], side, edge))
        faces.append(([(x, y, -.274) for x, y in (
            (-1.74, k*.37), (1.70, k*.37), (1.70, k*.47), (-1.74, k*.47)
        )], '#314a5e', edge))
    return faces


ANGLE = np.arange(20) * (2*np.pi/20)


def wheel_faces(mount, spin):
    faces = []
    for (x, y, z), angle in zip(HUBS+mount, spin, strict=True):
        inboard, outboard = y-np.sign(y)*.105, y+np.sign(y)*.105
        working_angle = ANGLE - angle
        radial = np.column_stack((np.cos(working_angle), np.zeros(len(ANGLE)), np.sin(working_angle)))
        outer = radial*.328 + [x, outboard, z]
        inner = radial*.328 + [x, inboard, z]
        faces.extend((ring, '#192a39', '#7a97a9') for ring in (outer, inner))
        for a, b in zip(range(20), np.roll(np.arange(20), -1), strict=True):
            faces.append(([outer[a], outer[b], inner[b], inner[a]], '#233746', '#425d70'))
        for yside in (outboard, inboard):
            direction = np.sign(yside-y)
            faces.append((radial*.18+[x, yside+direction*.003, z], '#586f80', '#a3becf'))
            for i in (0, 4, 8, 12, 16):
                faces.append((radial[[i, i+1, i+2]]*[[.15], [.04], [.15]] +
                              [x, yside+direction*.007, z], '#c1d4de', None))
    return faces


def draw_scene(frame, motion, camera_data, size, color_points):
    _, views, lenses, _, path, _ = camera_data
    view, lens = views[frame], lenses[frame]
    image = Image.new('RGB', (2*size[0], 2*size[1]), '#203443')
    draw = ImageDraw.Draw(image)
    scale = 2*np.array(size)/[1536, 864]
    terrain(draw, view, lens, scale, path[frame])
    faces, dots = [], []
    for car, col in ((0, 0), (1, 10)):
        basis, center = motion['bases'][frame, car], motion['centers'][frame, car]
        sites = motion['sites'][frame, car]
        mount = motion['mounts' if car == 0 else 'mounts_b'][frame]
        spin = motion['teacher'][frame, col+6:col+10] - motion['teacher'][0, col+6:col+10]
        body = body_faces(sites, car == 1) + wheel_faces(mount, spin)
        point_color = POINT if car == 0 else '#d3e3ec'
        for local, fill, stroke in body:
            eye = eye_coordinates(np.asarray(local) @ basis.T + center, view)
            if np.min(eye[:, 2]) >= .12:
                faces.append((float(np.mean(eye[:, 2])), eye, fill, stroke))
        world = motion['points'][frame, car]
        positions = eye_coordinates(world, view)
        for index, (world_point, eye) in enumerate(zip(world, positions, strict=True)):
            if eye[2] >= .12:
                color = UNDER if color_points and world_point[2]*1000 < LIMIT else point_color
                low = color_points and car == 0 and index == motion['low'][frame]
                dots.append((eye, color, 5 if low else 3, low))
    for _, eye, fill, stroke in sorted(faces, key=lambda part: -part[0]):
        dots2d = list(map(tuple, pixel_projection(eye, lens, scale)))
        draw.polygon(dots2d, fill=fill)
        if stroke:
            draw.line(dots2d + dots2d[:1], fill=stroke, width=2)
    # X-ray overlay keeps the exact projected scan-derived markers visible under the car.
    for eye, color, radius, low in sorted(dots, key=lambda point: -point[0][2]):
        x, y = pixel_projection(eye[None, :], lens, scale)[0]
        draw.ellipse((x-radius, y-radius, x+radius, y+radius), fill=color, outline=RIM, width=1)
        if low:
            draw.ellipse((x-8, y-8, x+8, y+8), outline=color, width=1)
    return image.resize(size, Image.Resampling.LANCZOS)


@lru_cache(maxsize=None)
def font(file, size, bold=False):
    return ImageFont.truetype(file, size, index=int(bold and file.endswith('Hiragino Sans GB.ttc')))


def text(draw, xy, value, size, font_path, color=WHITE, anchor='lt', bold=False):
    draw.text(xy, value, fill=color, font=font(font_path, size, bold), anchor=anchor)


def number(draw, xy, value, font_path, color=WHITE):
    text(draw, xy, value, 24, font_path, color, bold=True)


def legend_dot(draw, x, y, color):
    draw.ellipse((x, y, x+8, y+8), fill=color)


def diagnostics(draw, x, frame, motion, local_sites, font_path):
    y = 475
    draw.rounded_rectangle((x, y, x+WIDTH-1, 651), 12, fill=PANEL, outline=BORDER)
    text(draw, (x+17, y+15), '顶框点位俯视图', 16, font_path, MUTED)
    text(draw, (x+168, y+15), '帧首最低净空', 15, font_path, MUTED)
    minimum = motion['minimum'][frame]
    gap_label = f'{minimum:+.4f}' if .00005 <= abs(minimum) < .0015 else f'{minimum:+.3f}'
    if abs(minimum) < .00005:
        gap_label = '0.000'
    number(draw, (x+168, y+40), f'{gap_label} mm', font_path, UNDER if minimum < LIMIT else POINT)
    text(draw, (x+168, y+73), f"最低点编号 {motion['low'][frame]:02d} · 车身倾角 {motion['tilt'][frame]:.1f}°",
         13, font_path, MUTED)
    draw.line((x+17, y+103, x+WIDTH-17, y+103), fill=BORDER)
    data = (('该点永久量', motion['set_mm'][frame], 'mm'),
            ('该点弹性量', motion['elastic_mm'][frame], 'mm'),
            ('蓝车当窗顶载峰值', motion['roof_kn'][frame], 'kN'))
    for j, (label, value, unit) in enumerate(data):
        px = (17, 152, 294)[j] + x
        text(draw, (px, y+116), label, 14, font_path, MUTED)
        number(draw, (px, y+140), f'{value:.2f} {unit}', font_path)
    site_xy = np.column_stack((x+119+77*local_sites[:, 0], y+63-44*local_sites[:, 1]))
    for i, (u, v) in enumerate(site_xy):
        color = UNDER if motion['gap'][frame, i] < LIMIT else POINT
        legend_dot(draw, u-4, v-4, color)
        if i == motion['low'][frame]:
            draw.ellipse((u-8, v-8, u+8, v+8), outline=color, width=1)
    text(draw, (x+25, y+59), '后', 12, font_path, QUIET, 'mt')
    text(draw, (x+151, y+59), '前', 12, font_path, QUIET, 'mt')


def bounds(ymin, ymax, zero=False):
    if zero:
        step = (10, 20, 30, 40, 50, 60, 80, 100, 150, 200, 300, 500, 1000, 2000, 5000)
        floor = next((v for v in step if ymin >= -v), abs(ymin))
        ceil = next((v for v in step if ymax <= v), ymax)
        return -floor, ceil
    maximum = next((v for v in (20, 50, 100, 150, 200, 250, 300, 500, 1000, 2000, 5000)
                    if ymax <= v), ymax)
    return 0., maximum


def chart_layer(motions, start, font_path):
    image = Image.new('RGB', (SIZE[0], 193), BG)
    draw = ImageDraw.Draw(image)
    text(draw, (24, 6), '落顶前后 · 以同一坐标轴比较', 20, font_path, bold=True)
    for j, (label, field, zero) in enumerate((('帧首最低净空 (mm)', 'minimum', True),
                                             ('16 点最大永久量 (mm)', 'max_set_mm', False),
                                             ('蓝车当窗顶载峰值 (kN)', 'roof_kn', False))):
        x = X0[j]
        draw.rounded_rectangle((x, 40, x+WIDTH-1, 182), 12, fill=PANEL, outline=BORDER)
        text(draw, (x+17, 51), label, 15, font_path, MUTED)
        left, right, top, bottom = x+52, x+WIDTH-19, 77, 153
        vals = np.array([m[field][start:] for m in motions])
        low, hi = bounds(vals.min(), vals.max(), zero)
        tick_px = (bottom-top)/(hi-low)
        for v in sorted(set([low, hi, 0.])):
            y = bottom - (v-low)*tick_px
            draw.line((left, y, right, y), fill='#526a79' if v == 0 else BORDER)
            text(draw, (left-7, y), f'{v:.0f}', 12, font_path, QUIET, 'rm')
        xs = np.linspace(left, right, COUNT-start)
        for values, color in zip(vals, COLORS, strict=True):
            ys = bottom - (values-low)*tick_px
            draw.line(list(zip(xs, ys, strict=True)), fill=color, width=2)
        text(draw, (left, 160), f'P{start:03d}', 12, font_path, QUIET)
        text(draw, (right, 160), 'P479', 12, font_path, QUIET, 'rt')
    return image


def make_frame(frame, motions, camera_data, chart, chart_start, font_path, historical):
    image = Image.new('RGB', SIZE, BG)
    draw = ImageDraw.Draw(image)
    title = '顶框接地  /  原主镜对照'
    text(draw, (24, 24), title, 36, font_path, bold=True)
    sub = '几何代理示意 · 不作实车镜头验收'
    if historical:
        sub += '  |  历史同档占位预览'
    text(draw, (25, 74), sub, 17, font_path, MUTED)
    text(draw, (1511, 37), f'P{frame:03d} / P479    {frame/RATE:.3f} s', 28, font_path, anchor='rt', bold=True)
    text(draw, (1511, 76), '4 800 Hz 求解 · 120 Hz 帧首采样', 16, font_path, QUIET, 'rt')
    for x, method, name, color, motion in zip(X0, METHODS, NAMES, COLORS, motions, strict=True):
        draw.rounded_rectangle((x, 108, x+WIDTH-1, 422), 10, fill=PANEL, outline=BORDER)
        text(draw, (x+13, 118), method, 22, font_path, color, bold=True)
        text(draw, (x+41, 120), name, 18, font_path)
        image.paste(draw_scene(frame, motion, camera_data, VIEW, True), (x+4, 149))
        diagnostics(draw, x, frame, motion, camera_data[3], font_path)
    text(draw, (24, 440), '顶框点按变形后位置投影叠加显示；点间连线和车身轮廓为示意。', 15, font_path, MUTED)
    for x, color, label in ((1128, POINT, '蓝车顶框点'), (1250, '#d3e3ec', '银车顶框点'),
                            (1374, UNDER, '点低于 -0.001 mm')):
        legend_dot(draw, x, 443, color)
        text(draw, (x+14, 439), label, 13, font_path, MUTED)
    image.paste(chart, (0, 665))
    if frame >= chart_start:
        draw = ImageDraw.Draw(image)
        for x in X0:
            cursor = x+52 + (WIDTH-71)*(frame-chart_start)/(479-chart_start)
            draw.line((cursor, 740, cursor, 820), fill=WHITE, width=1)
    draw = ImageDraw.Draw(image)
    draw.line((24, 864, 1512, 864), fill=BORDER)
    text(draw, (24, 876), '道路参考平面 z = 0。峰值跨当前采样窗统计，其余数值取帧首。', 14, font_path, QUIET)
    text(draw, (1512, 876), '原画幅 · 固定标定与镜头轨迹 · 各组不另行跟拍', 14, font_path, QUIET, 'rt')
    return image


def save_blind(out, frames, camera_data, motions, font_path):
    blind = out / 'blind'
    blind.mkdir()
    random = secrets.SystemRandom()
    order = random.sample(range(len(motions)), len(motions))
    codes = random.sample(('K4', 'L7', 'M2', 'N5', 'Q3', 'R8', 'V6', 'W2', 'X9'), len(motions))
    series = {}
    for j, frame in enumerate(frames, start=1):
        size = (544, 306)
        image = Image.new('RGB', (1680, 390), BG)
        draw = ImageDraw.Draw(image)
        text(draw, (16, 13), f'时点 {j:02d}', 23, font_path, bold=True)
        for k, (route, code) in enumerate(zip(order, codes, strict=True)):
            x = 16+k*552
            text(draw, (x+8, 362), code, 18, font_path, MUTED)
            image.paste(draw_scene(frame, motions[route], camera_data, size, False), (x, 44))
        name = f'view-{j:02d}.png'
        image.save(blind / name)
        series[name] = frame
    sealed = {path.name: file_hash(path) for path in sorted(blind.glob('*.png'))}
    write_json(out / 'blind-sha256.json', sealed)
    write_json(out / 'blind-map.local.json', {'methods': dict(zip(codes, (METHODS[i] for i in order), strict=True)),
                                             'source_P': series, 'blind_sha256': sealed})
    return sealed


def encode_movies(out, motions, camera_data, chart, start, font_path, historical, frames):
    normal, slow = (out / name for name in ('comparison.mp4', 'comparison-slow.mp4'))
    command = ['ffmpeg', '-loglevel', 'error', '-nostdin', '-filter_threads', '1',
               '-f', 'rawvideo', '-pix_fmt', 'rgb24', '-s', f'{SIZE[0]}x{SIZE[1]}',
               '-r', str(RATE), '-i', '-', '-an', '-map_metadata', '-1', '-c:v', 'libx264',
               '-threads', '2', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', str(normal)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        with encoder.stdin as sink:
            for p in range(COUNT):
                image = make_frame(p, motions, camera_data, chart, start, font_path, historical)
                if p in frames:
                    image.save(out / f'P{p:03d}.png')
                sink.write(image.tobytes())
        require(encoder.wait() == 0, '原速编码失败')
    subprocess.run(['ffmpeg', '-loglevel', 'error', '-nostdin', '-threads', '2',
                    '-i', str(normal), '-c:v', 'copy', '-bsf:v',
                    'setts=pts=PTS*5:dts=DTS*5:duration=DURATION*5',
                    '-movflags', '+faststart', str(slow)], check=True)
    a, pts_a, packets_a, decoded_a = media(normal, count=COUNT, fps=RATE, size=SIZE, compare=True)
    b, pts_b, packets_b, decoded_b = media(slow, count=COUNT, fps=RATE//5, size=SIZE, compare=True)
    require(a.get('media_contract') and b.get('media_contract') and
            len(packets_a) == len(decoded_a) == COUNT and packets_a == packets_b and
            decoded_a == decoded_b and [t*5 for t in pts_a] == pts_b, '复算双速视频帧和时钟')
    return {'comparison.mp4': a, 'comparison-slow.mp4': b}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')


def write_metrics(path, motions):
    with path.open('w', newline='', encoding='utf-8') as handle:
        writer = csv.writer(handle)
        writer.writerow(['method', 'P', 'seconds', 'min_gap_mm', 'min_site',
                         'min_site_permanent_mm', 'min_site_elastic_mm', 'max_site_permanent_mm',
                         'window_roof_peak_kN',
                         'blue_tilt_deg', 'silver_tilt_deg', 'blue_door_mm'])
        for method, motion in zip(METHODS, motions, strict=True):
            for p in range(COUNT):
                writer.writerow([method, p, p/RATE, *(motion[field][p] for field in (
                    'minimum', 'low', 'set_mm', 'elastic_mm', 'max_set_mm', 'roof_kn', 'tilt')),
                    np.degrees(np.arccos(np.clip(motion['bases'][p, 1, 2, 2], -1, 1))),
                    motion['teacher'][p, 20]*1000])


def render_frames(out, motions, camera_data, font_path, historical, stills_only, dashboard_only):
    first = np.flatnonzero(motions[0]['roof_kn'] > 0)
    require(first.size > 0, 'S 没有顶载，无法建立预先约定的落顶时段')
    first = int(first[0])
    chart_start = max(0, min(478, first-2))
    chart = chart_layer(motions, chart_start, font_path)
    frames = sorted({max(0, min(479, first+delta)) for delta in (-1, 0, 1, 4, 12, 30)} | {479})
    if historical or dashboard_only:
        blind = None
    else:
        blind = save_blind(out, frames, camera_data, motions, font_path)
    write_metrics(out / 'frame-metrics.csv', motions)
    if stills_only:
        for p in frames:
            make_frame(p, motions, camera_data, chart, chart_start, font_path, historical).save(out / f'P{p:03d}.png')
        return {}, blind
    return encode_movies(out, motions, camera_data, chart, chart_start, font_path, historical, frames), blind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('.local/snapshot/research'))
    parser.add_argument('--runs', type=Path, default=Path('.local/005/runs'))
    parser.add_argument('--output', type=Path, required=True, help='使用新的本地输出目录')
    parser.add_argument('--font', type=Path, help='用于简体中文标注的字体')
    parser.add_argument('--historical-preview', action='store_true', help='使用三份同版历史样本，标注为占位')
    parser.add_argument('--stills-only', action='store_true')
    parser.add_argument('--dashboard-only', action='store_true', help='沿用已封存盲样，只复跑主对照')
    args = parser.parse_args()
    font_path = str(args.font) if args.font else next((p for p in FONT_DEFAULTS if Path(p).is_file()), '')
    require(font_path and Path(font_path).is_file(), '请通过 --font 提供简体中文字体')
    require(not args.output.exists(), f'输出目录已存在 {args.output}')
    start = time.monotonic()
    rt = camera(args.source)
    inputs = [args.source / BASELINE if args.historical_preview else args.runs / f'{key}4800/motion.npz'
              for key in METHODS]
    hashes = [file_hash(path) for path in inputs]
    if args.historical_preview:
        require(hashes == [SHA[BASELINE]]*3, '历史占位样本摘要')
    motions = [load_motion(path, rt[3], args.historical_preview) for path in inputs]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        staging = Path(temp) / 'visual'
        staging.mkdir()
        clips, blind = render_frames(staging, motions, rt, font_path, args.historical_preview,
                                     args.stills_only, args.dashboard_only)
        require(hashes == [file_hash(path) for path in inputs], '输入数组在生成期间变化')
        report = dict(historical_preview=args.historical_preview, camera_sha256=rt[-1],
                      scan_sha256=SHA[COUPLED+'scan.json'], inputs=dict(zip(METHODS, hashes, strict=True)),
                      videos=clips, blind=blind, render_seconds=round(time.monotonic()-start, 3))
        write_json(staging / 'receipt.json', report)
        # Use a final atomic move within the same filesystem after media verification.
        require(not args.output.exists(), f'输出目录已存在 {args.output}')
        staging.rename(args.output)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
