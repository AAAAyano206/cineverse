"""Check the published Union30 audit, optionally rebuilding from authorized arrays."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TABLE = Path(__file__).resolve().parents[1] / 'research/001/motion.csv'
FIELDS = ('P F seconds yaw_deg pitch_deg roll_deg up_tilt_deg front_cos '
          'front_x front_y rear_x rear_y side_N curb_N roof_N roof_ticks '
          'door_mm roof_set_mm node_gap_mm scan_gap_mm').split()
FUSION = '2026-12-30-fusion/'
COUPLED = '2026-12-29-coupled/'
SHA = {
    FUSION + 'solver/shear10001/motion.npz': 'b482863b2b8404f0cf2e26c2597ff09ca3624e80060a702e5346cc66dc5b50cf',
    FUSION + 'solver/shear10001/solve.json': '423e0e62cc57cf698ea224a364ac9c0238b57a15ead95518121130ac26ae4350',
    FUSION + 'union30/render.json': '656493a633a5222c9db627594068d0a133b8e6c154610faba967517f8c280e9c',
    FUSION + 'union30/surface.npy': '645642be6013b2f446a95b7876a5b4f7d395f42ecd35ff1baebaa7543a89c041',
    FUSION + 'memory.json': '507d1692c6b0c33f53a8d0be31324461f1e03116f6c89c019c4d56c16348d85f',
    COUPLED + 'inputs/camera.npz': '9c8b98c5aa305dd0e9223603a182b828125dccf099aa60fdc3ab3a6ec8773072',
    COUPLED + 'scan.json': '129b2e6da82e016d1fe331882f2e84a9ea9723785220ef227ab43f867d9aa6c7',
    COUPLED + 'code/camera.py': '8c3e3652ff2cc12efb01c766b801dcb39d6c70d552ba859b53987dd29d6db309',
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def recorded_view(i, track, eye):
    """Reproduce the archived camera's three-term reductions across BLAS variants."""
    import numpy as np
    from fractions import Fraction

    def fused(a, b, c):
        if hasattr(math, 'fma'):
            return math.fma(a, b, c)
        return float(Fraction(float(a))*Fraction(float(b)) + Fraction(float(c)))

    def unit(v):
        x, y, z = v
        return v / math.sqrt(fused(z, z, fused(y, y, x*x)))

    def ease(t):
        u = min(1., max(0., t))
        return u*u*(3-2*u)

    u, late = ease((i/120-.78)/1.75), ease((i/120-1.75)/1.15)
    target = np.array([*track[i], .72+.38*u]) + [0., -.70*late, -.28*late]
    forward = unit(target - eye)
    right = unit(np.cross(forward, [0., 0., 1.]))
    view = np.eye(4)
    view[:3, :3] = np.diag([1., -1., 1.]) @ np.stack((right, np.cross(right, forward), forward))
    for j, (x, y, z) in enumerate(view[:3, :3]):
        view[j, 3] = -fused(z, eye[2], fused(x, eye[0], y*eye[1]))
    return view


def rebuild(root):
    import numpy as np
    import runpy
    # Only run the pinned, reviewed projection routine. No renderer or network needed.
    for relative, digest in SHA.items():
        require(hashlib.sha256((root / relative).read_bytes()).hexdigest() == digest, relative)
    base, shot = root / COUPLED, root / FUSION
    solve = json.loads((shot / 'solver/shear10001/solve.json').read_text())
    render = json.loads((shot / 'union30/render.json').read_text())
    conditions = json.loads((shot / 'memory.json').read_text())
    require(solve['hz'] == 4800 and render['mode'] == 'teacher' and
            SHA[FUSION+'solver/shear10001/motion.npz'] == render['trajectory'] ==
            solve['metrics']['motion_sha256'] == conditions['trajectory'], 'trajectory')
    with np.load(shot / 'solver/shear10001/motion.npz', allow_pickle=False) as pack:
        state = pack['teacher'].astype(float)
        force, duty = pack['loads'], pack['duty']
        cap, flex = pack['cap'][:, 0], pack['surface'][:, 0]
    scan = np.load(shot / 'union30/surface.npy', allow_pickle=False)[:, 0, 6].astype(float)
    nodes = np.array(json.loads((base / 'scan.json').read_text())['nodes'])[:, :3]
    nodes -= [0, 0, .56]
    with np.load(base / 'inputs/camera.npz', allow_pickle=False) as camera:
        track = camera['path']
    project = runpy.run_path(str(base / 'code/camera.py'))['project']
    eyes, views, lenses = map(np.array, zip(*(project(i, track) for i in range(480))))
    ordered = np.array([recorded_view(i, track, eye) for i, eye in enumerate(eyes)])
    print('本机默认运算与固定乘加顺序的外参最大差', np.max(np.abs(ordered - views)))
    require(np.max(np.abs(ordered - views)) < 1e-11, 'camera formula')
    views = ordered
    digest = hashlib.sha256()
    for v, k in zip(views, lenses):
        digest.update(v.tobytes() + k.tobytes())
    print('camera receipt', render['camera'], 'recomputed', digest.hexdigest())
    require(render['camera'] == digest.hexdigest(), 'camera receipt mismatch')

    # Local basis in world coordinates. Positive pitch lifts the nose.
    y, p, r = state[:, 3:6].T
    front = np.stack((np.cos(y)*np.cos(p), np.sin(y)*np.cos(p), np.sin(p)), axis=1)
    flat_left = np.stack((-np.sin(y), np.cos(y), np.zeros_like(y)), axis=1)
    left = flat_left*np.cos(r[:, None]) + np.cross(front, flat_left)*np.sin(r[:, None])
    up = np.cross(front, left)
    rot = np.stack((front, left, up), axis=2)
    require(np.min(np.linalg.norm(front[:, :2], axis=1)) > .79, 'heading singularity')
    heading = np.degrees(np.unwrap(np.arctan2(front[:, 1], front[:, 0])))
    roll = np.degrees(np.unwrap(np.arctan2(left[:, 2], up[:, 2])))
    tilt = np.degrees(np.arccos(np.clip(up[:, 2], -1, 1)))
    center = state[:, :3] + [0, 0, .56]
    toward = eyes - center
    cosine = (front * toward).sum(axis=1) / np.linalg.norm(toward, axis=1)
    gap = (center[:, 2, None] + rot[:, 2, :] @ nodes.T - up[:, 2, None]*flex).min(axis=1)

    def pixels(i, point):
        q = lenses[i] @ (views[i, :3, :3] @ point + views[i, :3, 3])
        require(q[2] > 0, 'point behind camera')
        return q[:2] / q[2]

    errors = []
    for event in conditions['events']:
        i, j = event['sample_frame'], event['node'] if 'node' in event else None
        if event['kind'] == 'door':
            local = np.asarray(event['panel_point_m']) - [0., 0., .56]
            local[1] -= event['frozen_m'] * (1. if j == 1 else .65)
        elif event['kind'] == 'roof':
            local = nodes[j] - [0., 0., event['total_m']]
        else:
            continue
        cell = pixels(i, center[i] + rot[i] @ local)*[42/1536, 24/864] - .5
        errors.append(np.linalg.norm(cell - event['xy']))
    require(len(errors) == 44 and max(errors) < 1e-7, 'condition reprojection')
    print('条件重投影数量与最大格距误差', len(errors), max(errors))
    print('P340→479 水平净位移（米）', np.linalg.norm(center[-1, :2]-center[340, :2]))
    rows = []
    for i in range(480):
        a, b = (pixels(i, center[i] + d*front[i]) for d in (2., -2.))
        values = (i/120, heading[i], np.degrees(p[i]), roll[i], tilt[i], cosine[i],
                  *a, *b, *force[i, [3, 0, 1]], duty[i, 0], 1000*state[i, 20],
                  1000*cap[i].max(), 1000*gap[i], 1000*scan[i])
        rows.append([str(i), str(i//5) if i % 5 == 0 else ''] + [f'{x:.8f}' for x in values])
    return rows


def audit(rows):
    require(len(rows) == 480 and all(len(row) == len(FIELDS) for row in rows), 'layout')
    for i, row in enumerate(rows):
        require(row[:2] == [str(i), str(i//5) if i % 5 == 0 else ''], 'sampling')
        require(abs(float(row[2])-i/120) < 1e-8 and all(math.isfinite(float(v)) for v in row[2:]), 'clock')
    data = {k: [float(row[j]) for row in rows] for j, k in enumerate(FIELDS) if j >= 2}
    span = slice(275, 371)
    for name in ('yaw_deg', 'roll_deg', 'up_tilt_deg', 'front_cos'):
        v = data[name][span]
        print(name, 'start/end/min/max', v[0], v[-1], min(v), max(v))
    dx = [x-y for x, y in zip(data['front_x'], data['rear_x'])]
    dy = [x-y for x, y in zip(data['front_y'], data['rear_y'])]
    require(max(data['front_cos'][span]) < -.82, 'near end')
    changes = [i for i in range(1, 480) if dx[i]*dx[i-1] < 0]
    require(changes == [361] and min(math.hypot(dx[i], dy[i]) for i in range(275,371)) > 175, 'projection')
    require([next(i for i, x in enumerate(data[k]) if x > 0)
             for k in ('side_N', 'curb_N', 'roof_N')] == [109, 182, 339], 'events')
    require(all(x == 40 for x in data['roof_ticks'][340:]), 'roof support')
    require(len(set(data['door_mm'][114:])) == 1 and data['door_mm'][113] < data['door_mm'][114], 'door')
    require(next(i for i, x in enumerate(data['roof_set_mm']) if x > 0) == 342, 'roof set')
    for name in ('node_gap_mm', 'scan_gap_mm'):
        v = data[name]
        print(name, 'min/P/count below -0.001 mm', min(v), v.index(min(v)), sum(x < -.001 for x in v))
    require(data['scan_gap_mm'].index(min(data['scan_gap_mm'])) == 343 and
            sum(x < -.001 for x in data['scan_gap_mm']) == 140, 'scan penetration')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='获授权快照的 research 目录')
    parser.add_argument('--write', type=Path, help='另存重算表，需提供 --source')
    args = parser.parse_args()
    if args.write and not args.source:
        parser.error('--write needs --source')
    if args.source:
        rows = rebuild(args.source)
        audit(rows)
        if args.write:
            with args.write.open('w', newline='', encoding='utf-8') as out:
                csv.writer(out, lineterminator='\n').writerows([FIELDS, *rows])
            return
    with TABLE.open(newline='', encoding='utf-8') as src:
        header, *published = csv.reader(src)
    require(header == FIELDS, 'header')
    audit(published)
    if args.source:
        require(all(a[:2] == b[:2] and all(abs(float(x)-float(y)) < 1e-6
                    for x, y in zip(a[2:], b[2:])) for a, b in zip(rows, published)), 'table mismatch')
        print('480 行复算与发布表一致')


if __name__ == '__main__':
    main()
