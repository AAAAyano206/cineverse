"""004-B. Reconcile last force evaluations and frame-start geometry without retiming."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path

from kinematics import COUPLED, FUSION, TABLE, require

OUT = TABLE.parents[1] / '004/b'
DATA = OUT / 'clearance.csv'
LOCK = json.loads((OUT / 'inputs.json').read_text())
LIMIT = LOCK['threshold_mm']
LAYERS = ('last', 'rigid', 'set', 'node')
FIELDS = ['P', 'roof_ticks', 'last_step', 'last_site_N']
for key in LAYERS:
    FIELDS.extend((key + '_mm', key + '_site', key + '_negative_sites'))
FIELDS.extend(('scan_mm', 'scan_minus_node_mm'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check_inputs(root, definitions=None):
    for name, sha in LOCK['source'].items():
        require(digest(root / name) == sha, name)
    if definitions:
        for name, sha in LOCK['read_only'].items():
            path = definitions / name
            require(digest(path if path.is_file() else root / name) == sha, name)


def node_gaps(height, pitch, roll, sites, displacement):
    """Global z, in mm. Yaw cancels out in the vertical row of the rotation."""
    require(len(sites) == len(displacement) == 16, 'sixteen sites')
    a, b = math.sin(pitch), math.cos(pitch)
    c, d = b * math.sin(roll), b * math.cos(roll)
    return [1000 * (height + .56 + a*x + c*y + d*(z - .56 - offset))
            for (x, y, z), offset in zip(sites, displacement)]


def packet(values, truncated=False):
    low = min(values)
    if truncated and low == 0:
        return ['', '', '']  # Only the positive part of compression survives.
    return [f'{low:.8f}', str(values.index(low)),
            '|'.join(str(j) for j, v in enumerate(values) if v < LIMIT)]


def verify_telemetry(roof, cap, surface, duty, load, top):
    import numpy as np

    require(roof.shape == (480, 16, 16) and cap.shape == surface.shape == (480, 16)
            and duty.shape == (480, 3) and load.shape == (480,), 'layout')
    require(all(np.isfinite(x).all() for x in (roof, cap, surface, duty, load)), 'non-finite')
    require(np.array_equal(roof[:, :, 2], cap) and np.array_equal(roof[:-1, :, 3], cap[1:])
            and not surface[0].any() and np.array_equal(roof[:-1, :, 5], surface[1:])
            and np.array_equal(roof[:, :, 3]+roof[:, :, 4], roof[:, :, 5]), 'end vs start')
    depth, normal = roof[:, :, 13], roof[:, :, 6]
    require((depth >= 0).all() and (normal >= 0).all()
            and np.array_equal(depth > 0, normal > 0), 'force vs depth')
    require((normal <= roof[:, :, 0]).all() and (normal.sum(1) <= load+1e-6).all()
            and np.array_equal(load > 0, duty[:, 0] > 0), 'peak vs last force')
    err = np.abs(roof[:, :, 1].sum(1)-duty[:, 1]).max()
    require(err <= 1e-6, 'impulse')
    law = LOCK['contact_law']
    base = top*law['top_fraction']*(depth+(law['ratio']-1)*np.maximum(0, depth-law['knee_m']))
    require((normal >= base*law['scale_min']-1e-6).all()
            and (normal <= base*law['scale_max']+1e-6).all(), 'contact force bounds')
    print(f'窗冲量最大误差 {err:.3g} N·s，超过 14 mm 的末次压入 {int((depth > .014).sum())} 点次')


def rebuild(root, definitions=None):
    for key in ('OMP_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    import numpy as np

    check_inputs(root, definitions)
    base = root / FUSION
    solver = base / 'solver/shear10001'
    solve = json.loads((solver / 'solve.json').read_text())
    render = json.loads((base / 'union30/render.json').read_text())
    require(solve['hz'] == 4800 and solve['preset'] == 'hullsoft' and render['mode'] == 'teacher'
            and render['trajectory'] == solve['metrics']['motion_sha256']
            == LOCK['source'][FUSION+'solver/shear10001/motion.npz'], 'wrong trajectory')
    require(solve['constraints']['roof_knee_m'] == LOCK['contact_law']['knee_m']
            and solve['constraints']['roof_stiffness_ratio'] == LOCK['contact_law']['ratio'],
            'wrong contact preset')
    with np.load(solver / 'motion.npz', allow_pickle=False) as pack:
        state, duty = pack['teacher'].astype(float), pack['duty']
        roof, cap, surface = [pack[k][:, 0] for k in ('roof', 'cap', 'surface')]
        verify_telemetry(roof, cap, surface, duty, pack['loads'][:, 1], solve['top'])
    nodes = [row[:3] for row in json.loads((root / COUPLED / 'scan.json').read_text())['nodes']]
    scan = np.load(base / 'union30/surface.npy', allow_pickle=False)[:, 0, 6]
    # The historical witness multiplies float32 by 1000 before comparing.
    witness = json.loads((base / 'signed.json').read_text())['union30']
    require(witness['frame'] == int(scan.argmin()) and witness['scan_min'] == float((scan*1000).min())
            and abs(witness['worst']-witness['scan_min']) <= witness['worst_difference']
            and (np.abs(scan*1000-LIMIT) > witness['worst_difference']).all(), 'support receipt')
    rows = []
    for p in range(480):
        depth = roof[p, :, 13]
        j = int(depth.argmax())
        last = [str(40*p+39), f'{roof[p,j,6]:.8f}'] if depth[j] > 0 else ['', '']
        row = [str(p), str(int(duty[p, 0])), *last, *packet((-1000*depth).tolist(), True)]
        for shift in ([0.]*16, cap[p], surface[p]):
            gap = node_gaps(state[p, 2], state[p, 4], state[p, 5], nodes, shift)
            row.extend(packet(gap))
        measured = 1000*float(scan[p])
        row.extend((f'{measured:.8f}', f'{measured-min(gap):.8f}'))
        rows.append(dict(zip(FIELDS, row, strict=True)))
    return rows


def load(path=DATA):
    with path.open(newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == FIELDS, 'header')
        return list(reader)


def audit(rows):
    require(digest(TABLE) == LOCK['motion_csv_sha256']
            and digest(OUT / 'design.md') == LOCK['design_sha256'], 'changed baseline')
    with TABLE.open(newline='', encoding='utf-8') as f:
        baseline = list(csv.DictReader(f))
    require(len(rows) == len(baseline) == 480, 'length')
    for p, (row, ref) in enumerate(zip(rows, baseline)):
        require(set(row) == set(FIELDS) and row['P'] == ref['P'] == str(p), 'clock')
        ticks = int(row['roof_ticks'])
        require(ticks == float(ref['roof_ticks']) and 0 <= ticks <= 40, 'duty')
        last = row['last_mm'] != ''
        require(last == (ticks > 0), 'frozen contact windows')
        if last:
            require(row['last_step'] == str(40*p+39)
                    and 0 < float(row['last_site_N']) <= float(ref['roof_N'])+1e-6
                    and float(row['last_mm']) < 0, 'last force')
        else:
            require(not any(row[k] for k in ('last_step', 'last_site_N', 'last_site',
                                             'last_negative_sites')), 'unobserved clearance')
        for k in LAYERS if last else LAYERS[1:]:
            gap, site = float(row[k+'_mm']), int(row[k+'_site'])
            ids = list(map(int, filter(None, row[k+'_negative_sites'].split('|'))))
            require(math.isfinite(gap) and 0 <= site < 16 and ids == sorted(set(ids))
                    and all(0 <= i < 16 for i in ids)
                    and (gap < LIMIT) == bool(ids) and (not ids or site in ids), k+' sites')
        node, scan = float(row['node_mm']), float(row['scan_mm'])
        require(abs(scan-float(ref['scan_gap_mm'])) <= 1e-6
                and abs(node-float(ref['node_gap_mm'])) <= 1e-6, '001 geometry')
        require(abs(scan-node-float(row['scan_minus_node_mm'])) < 2e-8, 'same-clock difference')
        require(float(row['rigid_mm']) <= float(row['set_mm']) <= node, 'control order')
        if p < 340:
            require(float(row['rigid_mm']) == node, 'pre-contact deformation')

    result = {}
    for k in (*LAYERS, 'scan'):
        gaps = [(p, float(r[k+'_mm'])) for p, r in enumerate(rows) if r[k+'_mm']]
        negative = [p for p, gap in gaps if gap < LIMIT]
        expected = 339 if k == 'last' else 340
        require(negative == list(range(expected, 480)), k+' regression')
        worst, gap = min(gaps, key=lambda pair: pair[1])
        stats = dict(first=negative[0], count=len(negative), strict=sum(v < 0 for _, v in gaps),
                     worst_P=worst, min_mm=gap)
        if k in LAYERS:
            stats.update(site=int(rows[worst][k+'_site']),
                         point_hits=sum(len(rows[p][k+'_negative_sites'].split('|')) for p in negative))
        result[k] = stats
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='固定历史快照的 research 目录')
    parser.add_argument('--definitions', type=Path, help='附加源码的 research 目录，只核验散列')
    parser.add_argument('--write', type=Path, help='另存复算表，要求新文件')
    args = parser.parse_args()
    if (args.definitions or args.write) and not args.source:
        parser.error('--definitions and --write require --source')
    rows = rebuild(args.source, args.definitions) if args.source else load()
    print(json.dumps(audit(rows), indent=2))
    if args.write:
        with args.write.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS, lineterminator='\n')
            writer.writeheader()
            writer.writerows(rows)
    elif args.source:
        require(rows == load(), 'public table mismatch')
        print('480 行与发布表一致')


if __name__ == '__main__':
    main()
