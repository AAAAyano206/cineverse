"""Dev-only cross-view occlusion tests, R212–236. See the frozen protocol."""
import os
for name in ('OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'OMP_NUM_THREADS',
             'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '1'

from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import rgbd187 as data
from rgbd187 import np, cv2, project, unproject

PUB = data.PUB / 'visibility'
LOC = data.LOCAL / 'visibility'
SCRIPT = Path(__file__).resolve()
FILES = [data.SPLIT, PUB / 'protocol.md', Path(data.__file__).resolve(), SCRIPT,
         SCRIPT.with_name('source187.py'), SCRIPT.with_name('test_visibility212.py')]
PROTOCOL = '876a180f4154c2e5db5b9ff786b06f02591c64de83ef5e5bafa1d31e4da5d9f2'
SPLIT = '4739e80e296897e023f6b2d8e5e4ba4396f74dde4efd3e24f3017cb582019884'
EPS = .06
EDGE = .15
COS_NORMAL = np.cos(np.radians(30))
COS_BASE = np.cos(np.radians(10))
OFFSETS = (-18, -6, -1, 1, 6, 18)


def dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def length(a):
    return np.sqrt(dot(a, a))


def unit(a):
    return a / np.maximum(length(a)[..., None], 1e-12)


def valid(z):
    return np.isfinite(z) & (z > 0)


def dev_records():
    dev = [key for key, partition in data.META['keys'].items() if partition == 'dev']
    if len(dev) != 81 or dev != sorted(dev) or dev != list(data.DEV) or set(dev) & set(data.TEST):
        raise ValueError('split changed')
    return [data.load(k) for k in dev]


def axis_center(cams):
    axes = unit(np.stack([c.R[:, 2] for c in cams]))
    projector = np.eye(3) - axes[:, :, None] * axes[:, None, :]
    rhs = np.einsum('kij,kj->i', projector, np.stack([c.t for c in cams]))
    return np.linalg.solve(projector.sum(0), rhs)


def radial(world, center):
    return ((world[..., 0] - center[0])**2 + (world[..., 2] - center[2])**2) <= 2.8**2


def edges(z):
    """Near/far sides of discontinuities, with no wrapping or zero padding."""
    near = np.zeros(z.shape, bool)
    far = np.zeros_like(near)
    for step in [(1, 0), (0, 1)]:
        dy, dx = step
        a = np.s_[:z.shape[0] - dy, :z.shape[1] - dx]
        b = np.s_[dy:, dx:]
        ok = valid(z[a]) & valid(z[b])
        rise = ok & (z[b] - z[a] > EDGE)
        fall = ok & (z[a] - z[b] > EDGE)
        near[a] |= rise
        far[b] |= rise
        near[b] |= fall
        far[a] |= fall
    return near, far


def normals(cam, world):
    z = cam.depth
    out = np.zeros_like(world)
    c = z[1:-1, 1:-1]
    ok = valid(c)
    for other in (z[1:-1, 2:], z[1:-1, :-2], z[2:, 1:-1], z[:-2, 1:-1]):
        ok &= valid(other) & (np.abs(other - c) <= EPS)
    normal = np.cross(world[1:-1, 2:] - world[1:-1, :-2],
                      world[2:, 1:-1] - world[:-2, 1:-1])
    ok &= length(normal) > 1e-12
    normal[dot(normal, cam.t - world[1:-1, 1:-1]) < 0] *= -1
    out[1:-1, 1:-1][ok] = unit(normal[ok])
    return out


@dataclass
class View:
    cam: object
    world: np.ndarray
    body: np.ndarray
    normal: np.ndarray


def prepare(cams):
    center = axis_center(cams)
    clouds = [unproject(c) for c in cams]
    floor = []
    for cam, p in zip(cams, clouds):
        m = valid(cam.depth) & radial(p, center) & (np.abs(p[..., 1] - center[1]) <= 1.8)
        if not m.any():
            raise ValueError('no floor samples')
        floor.append(np.percentile(p[..., 1][m], 5))
    ground = np.median(floor)
    views = []
    for cam, p in zip(cams, clouds):
        height = p[..., 1] - ground
        body = valid(cam.depth) & radial(p, center) & (height >= .12) & (height <= 2.)
        if not body.any():
            raise ValueError('empty body proxy')
        views.append(View(cam, p, body, normals(cam, p)))
    return views, center, ground


def nearest(uvz, shape):
    h, w = shape
    u, v, z = uvz.T
    inside = valid(z) & (u >= -.5) & (u < w - .5) & (v >= -.5) & (v < h - .5)
    x = np.floor(u + .5).clip(0, w - 1).astype(int)
    y = np.floor(v + .5).clip(0, h - 1).astype(int)
    return inside, y, x


@dataclass
class Sample:
    uvz: np.ndarray
    y: np.ndarray
    x: np.ndarray
    inside: np.ndarray
    measured: np.ndarray
    agree: np.ndarray
    occluded: np.ndarray
    free: np.ndarray


def sample(cam, p):
    uvz = project(cam, p)
    inside, y, x = nearest(uvz, cam.depth.shape)
    observed = cam.depth[y, x]
    m = inside & valid(observed)
    d = uvz[:, 2] - observed
    return Sample(uvz, y, x, inside, m, m & (np.abs(d) <= EPS), m & (d > EPS), m & (d < -EPS))


def footprint(z, r, counts):
    h, w = z.shape
    u, v, pred = r.uvz.T
    full = r.inside & (u >= 0) & (v >= 0) & (u < w - 1) & (v < h - 1)
    x = np.floor(u).clip(0, w - 2).astype(int)
    y = np.floor(v).clip(0, h - 2).astype(int)
    four = np.stack([z[y, x], z[y, x + 1], z[y + 1, x], z[y + 1, x + 1]])
    full &= valid(four).all(0)
    at_corner = np.abs(four - pred) <= EPS
    all_ok = full & at_corner.all(0)
    a, b = u - x, v - y
    interp = ((1 - b) * ((1 - a) * four[0] + a * four[1]) +
              b * ((1 - a) * four[2] + a * four[3]))
    bilinear = full & (np.abs(interp - pred) <= EPS)
    phantom = bilinear & ~at_corner.any(0)
    counts['full_A'] += count(full & r.agree)
    counts['all_A'] += count(all_ok & r.agree)
    counts['bilinear'] += count(bilinear)
    counts['phantom'] += count(phantom)
    counts['phantom_gap'] += count(phantom & (np.ptp(four, axis=0) > EDGE))
    return all_ok


def window_rescue(z, r, counts):
    m = r.occluded | r.free
    y, x, pred = r.y[m], r.x[m], r.uvz[m, 2]
    h, w = z.shape
    found = np.zeros(len(y), bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy != 0 or dx != 0:
                obs = z[(y + dy).clip(0, h - 1), (x + dx).clip(0, w - 1)]
                found |= valid(obs) & (np.abs(obs - pred) <= EPS)
    counts['rescued'] += count(found)
    counts['rescued_O'] += count(found & r.occluded[m])


def links(body, depth):
    index = np.full(body.shape, -1, int)
    index[body] = np.arange(count(body))
    i, j = [], []
    for a, b in ((index[:, :-1], index[:, 1:]), (index[:-1], index[1:])):
        both = (a >= 0) & (b >= 0)
        i.append(a[both])
        j.append(b[both])
    i, j = np.concatenate(i), np.concatenate(j)
    dz = np.abs(depth[body][i] - depth[body][j])
    return {tag: (i[m], j[m]) for tag, m in [('gap', dz > EDGE), ('smooth', dz <= .03)]}


def midpoints(neighbors, p, a, cam, counts):
    for tag, (i, j) in neighbors.items():
        m = a[i] & a[j]
        r = sample(cam, .5 * (p[i[m]] + p[j[m]]))
        counts[tag] += count(m)
        counts[tag + '_miss'] += count(~r.agree)


def repeated(r, shape, counts):
    ids = r.y[r.agree] * shape[1] + r.x[r.agree]
    depth = r.uvz[r.agree, 2]
    n = shape[0] * shape[1]
    lo = np.full(n, np.inf)
    hi = np.full(n, -np.inf)
    np.minimum.at(lo, ids, depth)
    np.maximum.at(hi, ids, depth)
    counts['repeated'] += count(np.bincount(ids, minlength=n) > 1)
    counts['thick'] += count(hi - lo > EPS)


def forward(t, s, a, counts):
    """Project *all* valid source points before any foreground masking."""
    z = t.cam.depth
    valid_s = valid(s.cam.depth)
    uvz = project(t.cam, s.world[valid_s])
    inside, y, x = nearest(uvz, z.shape)
    m = inside & t.body[y, x]
    idx = y[m] * z.shape[1] + x[m]
    depth = uvz[m, 2]
    in_body = s.body[valid_s][m]
    nearest_z = np.full(z.size, np.inf)
    cropped_z = nearest_z.copy()
    np.minimum.at(nearest_z, idx, depth)
    np.minimum.at(cropped_z, idx[in_body], depth[in_body])
    multi = np.bincount(idx, minlength=z.size) > 1
    good = np.abs(z.ravel()[idx] - depth) <= EPS
    any_good = np.bincount(idx[good], minlength=z.size) > 0
    nearest_good = np.abs(z.ravel() - nearest_z) <= EPS
    cropped_good = np.abs(z.ravel() - cropped_z) <= EPS
    counts['no_forward'] += count(a & ~np.isfinite(nearest_z.reshape(z.shape)[t.body]))
    counts['multi_good'] += count(multi & any_good)
    counts['lost_front'] += count(multi & any_good & ~nearest_good)
    counts['cropped_good'] += count(cropped_good)
    counts['revealed'] += count(cropped_good & (nearest_z < z.ravel() - EPS))


def count(mask):
    return int(np.count_nonzero(mask))


def component_sizes(body, supported):
    missing = body.copy()
    missing[body] = ~supported
    _, _, stats, _ = cv2.connectedComponentsWithStats(missing.astype(np.uint8), connectivity=8)
    return stats[1:, cv2.CC_STAT_AREA]


def diverse(prev, ray, a, strong, strict, observed, output):
    for old_ray, old_a, old_strong, old_strict, old_obs in prev:
        sep = dot(ray, old_ray) <= COS_BASE
        output['separated'] |= sep & old_a & a
        output['joint'] |= sep & old_strict & strict
        m = sep & strong & old_strong
        output['corroborated'][m] |= length(observed[m] - old_obs[m]) <= EPS
    prev.append((ray, a, strong, strict, observed))


def compare(views, index):
    t = views[index]
    cam, body = t.cam, t.body
    y, x = np.nonzero(body)
    p = t.world[body]
    n = len(p)
    tn = t.normal[body]
    normal_t = dot(tn, tn) > .5
    high = cam.conf[body] == 2
    near, far = (m[body] for m in edges(cam.depth))
    edge = near | far
    neighbors = links(body, cam.depth)
    ghost_valid = length(p - cam.t) > .2
    ghost = p[ghost_valid] + .2 * unit(cam.t - p[ghost_valid])
    votes = {k: np.zeros(n, np.uint8) for k in ('support', 'inside', 'strong')}
    fake = {k: np.zeros(len(ghost), np.uint8) for k in ('support', 'inside')}
    masks = {k: np.zeros(n, bool) for k in ('separated', 'joint', 'corroborated')}
    prev, adjacent = [], {}
    c = Counter(body=n, high=count(high), edge=count(edge), ghost_n=len(ghost))
    for offset in OFFSETS:
        j = index + offset
        if not 0 <= j < len(views):
            continue
        c['pairs'] += 1
        s = views[j]
        r = sample(s.cam, p)
        a, m, o = r.agree, r.measured, r.occluded
        obs = s.world[r.y, r.x]
        same_region = s.body[r.y, r.x]
        strong = a & (s.cam.conf[r.y, r.x] == 2)
        ray = unit(s.cam.t - p)
        facing = dot(tn, ray) > 0
        back = project(cam, obs)
        closed = (back[:, 2] > 0) & ((back[:, 0] - x)**2 + (back[:, 1] - y)**2 <= 1.5**2)
        sn = s.normal[r.y, r.x]
        normal_pair = normal_t & (dot(sn, sn) > .5)
        parallel = normal_pair & (dot(tn, sn) >= COS_NORMAL)
        c.update(dict(I=count(r.inside), M=count(m), A=count(a), O=count(o), F=count(r.free),
                      paired_normals=count(a & normal_pair), parallel=count(a & parallel),
                      edge_A=count(a & edge), edge_conflict=count(edge & m & ~a)))
        for tag, mask in [('high_pair', high & (s.cam.conf[r.y, r.x] == 2)),
                          ('same_region', same_region), ('closed', closed)]:
            c[tag] += count(m & mask)
            c[tag + '_bad'] += count(m & mask & ~a)
        for tag, mask in [('facing', normal_t & facing), ('turned', normal_t & ~facing),
                          ('near', near & ~far), ('far', far & ~near)]:
            c[tag] += count(m & mask)
            c[tag + '_O'] += count(o & mask)
        repeated(r, s.cam.depth.shape, c)
        full = footprint(s.cam.depth, r, c)
        window_rescue(s.cam.depth, r, c)
        midpoints(neighbors, p, a, s.cam, c)
        forward(t, s, a, c)
        votes['support'] += a
        votes['inside'] += r.measured & same_region
        votes['strong'] += strong
        f = sample(s.cam, ghost)
        fake['inside'] += f.measured & s.body[f.y, f.x]
        fake['support'] += f.agree
        strict = high & strong & full & closed & parallel
        diverse(prev, ray, a, strong, strict, obs, masks)
        if abs(offset) == 1:
            adjacent[offset] = a
            k = index + 2 * offset
            if 0 <= k < len(views):
                third = views[k].cam
                chain = sample(third, obs[a]).agree
                direct = sample(third, p[a][chain])
                c['chain'] += count(chain)
                c['chain_lost'] += count(~direct.agree)
                c['chain_O'] += count(direct.occluded)
                c['chain_F'] += count(direct.free)
    support = votes['support'] > 0
    holes = component_sizes(body, support)
    joint = masks['joint']
    c.update(dict(supported=count(support), multiple=count(votes['support'] >= 2),
                  separated=count(masks['separated']), joint=count(joint),
                  joint_edge=count(joint & edge), weak_strong=count(~high & (votes['strong'] > 0)),
                  weak_corroborated=count(~high & masks['corroborated']),
                  large_holes=count(holes > 20), hole_count=len(holes)))
    for tag in ('inside', 'support'):
        c['ghost_' + tag] += count(fake[tag] >= 2)
        c['real_' + tag] += count(votes[tag][ghost_valid] >= 2)
    if len(adjacent) == 2:
        near_support = adjacent[-1] | adjacent[1]
        c.update(dict(bracket=n, two_sides=count(near_support),
                      best_side=max(count(adjacent[-1]), count(adjacent[1])),
                      remote_only=count(support & ~near_support)))
    if not (c['M'] == c['A'] + c['O'] + c['F'] <= c['I'] and
            c['joint'] <= c['separated'] <= c['multiple'] <= c['supported'] <= n and
            c['weak_corroborated'] <= c['weak_strong'] <= n - c['high']):
        raise ValueError('incoherent counts')
    stats = dict(key=cam.key, pairs=c['pairs'], body=n, edge=c['edge'], supported=c['supported'],
                 largest_hole=int(holes.max(initial=0)), joint=c['joint'], joint_edge=c['joint_edge'],
                 joint_share=round(c['joint'] / n, 8))
    return c, stats


def fraction(n, d):
    if not 0 <= n <= d:
        raise ValueError((n, d))
    return dict(n=n, total=d, share=round(n / d, 9) if d else None)


def questions():
    items = {}
    for line in (PUB / 'protocol.md').read_text().splitlines():
        fields = line.split('|')
        if len(fields) == 5 and fields[1].isdigit():
            items[int(fields[1])] = fields[2:4]
    if list(items) != list(range(212, 237)):
        raise ValueError('protocol table')
    return items


def report(c, stats):
    rows = {}
    prompts = questions()

    def record(i, ok, yes, no, **values):
        q, rule = prompts[i]
        rows[str(i)] = dict(question=q, criterion=rule, measured=values,
                            decision='样本不足，暂不支持' if ok is None else (yes if ok else no))

    def trial(i, n, d, maximum, yes, no, name, **values):
        ok = n <= maximum * d if d else None
        record(i, ok, yes, no, **{name: fraction(n, d)}, **values)

    I, M, A, O, F = (c[k] for k in 'IMAOF')
    trial(212, I-A, I, .01, '本组入画近似可用', '入画后仍须核对深度', '入画未支持',
          支持=A, 前方遮挡=O, 自由空间冲突=F, 入画缺测=I-M)
    trial(213, F, M-O, .01, '单侧门达到本组标准', '保留自由空间检验', '前无遮挡仍然冲突', 双向通过=A)
    for i, tag, name, yes, no in [
        (214, 'high_pair', '两端最高置信', '高置信组达到筛查标准', '高置信仍须跨机位核对'),
        (215, 'same_region', '两端车身范围内', '范围门达到筛查标准', '同属车身范围仍可能跨层'),
        (217, 'closed', '往返闭合', '闭合组达到筛查标准', '往返闭合仍须查深度')]:
        n, d = c[tag + '_bad'], c[tag]
        trial(i, n, d, .01, yes, no, name + '冲突', 其余可测点冲突=fraction(M-A-n, M-d))
    trial(216, c['facing_O'], c['facing'], .01, '朝向组遮挡低于门限或持平',
          '表面朝向供体仍会被挡', '朝向供体受挡', 背向或相切受挡=fraction(c['turned_O'], c['turned']))
    trial(218, c['paired_normals']-c['parallel'], c['paired_normals'], .05, '有效法向组可近似沿用方向',
          '另验局部表面朝向', '已支持但法向分歧', 已支持但缺法向=A-c['paired_normals'])
    trial(219, c['thick'], c['repeated'], .01, '重复像素厚度达到门限',
          '拒绝把重复像素合成单层', '重复箱跨度超限')
    trial(220, c['full_A']-c['all_A'], c['full_A'], .01, '完整足迹达到门限',
          '需逐角点筛选深度层', '足迹含冲突', 支持但足迹不完整=A-c['full_A'])
    record(221, c['phantom'] > 0 if c['bilinear'] else None, '检出无角点支持的插值，拒作独立证据',
           '未发现无角点支持的插值', 无角点支持=fraction(c['phantom'], c['bilinear']),
           跨越十五厘米=c['phantom_gap'])
    trial(222, c['rescued_O'], c['rescued'], .01, '补回中前遮挡比例达标',
          '拒绝跨过近遮挡取样', '补回中原受挡', 原冲突补回=fraction(c['rescued'], O+F))
    trial(223, c['gap_miss'], c['gap'], .01, '跳变边中点支持达标', '拒绝跨深度跳变直接连面',
          '跳变边中点缺支持', 连续边中点缺支持=fraction(c['smooth_miss'], c['smooth']))
    delta = abs(c['near_O']/c['near'] - c['far_O']/c['far']) if c['near'] and c['far'] else None
    record(224, delta <= .05 if delta is not None else None, '近沿与远沿风险差在筛查范围内',
           '分开处理近沿和远沿', 近沿受挡=fraction(c['near_O'], c['near']),
           远沿受挡=fraction(c['far_O'], c['far']), 遮挡率绝对差=round(delta, 9) if delta is not None else None)
    ok = (A-c['edge_A'] >= .95*A and c['edge_conflict'] >= .5*(M-A)) if A and M-A else None
    record(225, ok, '删除轮廓带满足取舍条件', '单靠删除轮廓带未达到取舍条件',
           保留支持=fraction(A-c['edge_A'], A), 清除冲突=fraction(c['edge_conflict'], M-A))
    largest = max(stats, key=lambda s: s['largest_hole'])
    record(226, largest['largest_hole'] <= 20, '未支持区均不超过二十像素', '存在成片未支持区',
           未支持目标点=fraction(c['body']-c['supported'], c['body']), 最大块像素=largest['largest_hole'],
           最大块机位=largest['key'], 超限块数=c['large_holes'], 总块数=c['hole_count'])
    trial(227, c['no_forward'], A, .01, '正向覆盖达到门限', '反查支持不能保证正投覆盖', '反查通过但无正投')
    trial(228, c['lost_front'], c['multi_good'], .01, '最近层保留证据达到门限',
          '保留同格竞争层', '最近层丢失已有支持')
    trial(229, c['revealed'], c['cropped_good'], 0, '未检出裁剪错误露层',
          '保留供体车身外围遮挡', '裁剪后通过但原有近遮挡')
    gain = c['two_sides'] - c['best_side']
    record(230, gain >= .01*c['bracket'] if c['bracket'] else None, '保留双侧采样', '未达到双侧采样增益',
           较强单侧=fraction(c['best_side'], c['bracket']), 两侧并集=fraction(c['two_sides'], c['bracket']),
           覆盖增量=fraction(gain, c['bracket']))
    misses = c['bracket']-c['two_sides']
    record(231, c['remote_only'] >= .10*misses if misses else None, '保留非邻接机位回查',
           '非邻接回查未达到补回要求', 相邻均未支持后补回=fraction(c['remote_only'], misses))
    trial(232, c['multiple']-c['separated'], c['multiple'], .05, '支持次数近似方向多样性达到门限',
          '须另查供体视向间隔', '多次支持但视向集中')
    weak = c['body'] - c['high']
    record(233, c['weak_corroborated'] >= .90*weak if weak else None, '低置信组补证率达到门限',
           '低置信目标不能普遍补证', 两强读数交叉补证=fraction(c['weak_corroborated'], weak),
           至少一个强读数=fraction(c['weak_strong'], weak))
    trial(234, c['chain_lost'], c['chain'], .01, '两步传递在本组达到门限',
          '逐机位重新核对可见性', '链路通过但直接失败', 直接受挡=c['chain_O'],
          直接自由空间冲突=c['chain_F'], 直接出界或缺测=c['chain_lost']-c['chain_O']-c['chain_F'])
    trial(235, c['ghost_inside'], c['ghost_n'], .01, '范围交集排除前移负例达到门限',
          '拒绝将车身范围交集当作实测表面', '前移点通过范围门',
          前移点通过深度门=fraction(c['ghost_support'], c['ghost_n']),
          原点通过范围门=fraction(c['real_inside'], c['ghost_n']),
          原点通过深度门=fraction(c['real_support'], c['ghost_n']))
    worst = min(stats, key=lambda s: s['joint']/s['body'])
    record(236, worst['joint'] >= .60*worst['body'], '各开发机位达到联合覆盖门限',
           '联合覆盖不足，保留未知', 全体联合=fraction(c['joint'], c['body']),
           轮廓联合=fraction(c['joint_edge'], c['edge']),
           非轮廓联合=fraction(c['joint']-c['joint_edge'], c['body']-c['edge']),
           最低机位=worst['key'], 最低机位联合=fraction(worst['joint'], worst['body']),
           达标机位数=sum(s['joint'] >= .60*s['body'] for s in stats))
    return {str(i): rows[str(i)] for i in prompts}


def run(_prefix):
    views, center, ground = prepare(dev_records())
    totals, stats = Counter(), []
    for i in range(len(views)):
        view_counts, item = compare(views, i)
        totals.update(view_counts)
        stats.append(item)
    return dict(rounds=report(totals, stats), capture=data.META['id'], dev_count=len(views),
                test_records_loaded=0, pairs=totals['pairs'], offsets=OFFSETS,
                proxy_center_m=center, estimated_ground_y_m=ground, views=stats,
                scope='仅开发机位间的静态深度自洽性。车身范围与轮廓为几何代理，未验证身份或动态。')


def freeze():
    if data.sha(FILES[1]) != PROTOCOL or data.sha(data.SPLIT) != SPLIT:
        raise ValueError('changed protocol or split')
    questions()
    return {str(p.relative_to(data.ROOT)): data.sha(p) for p in FILES}


def main(mode):
    frozen = freeze()
    LOC.mkdir(exist_ok=True, parents=True)
    if mode == 'freeze':
        # Record dependencies before issuing the exclusive trial reservation.
        data.write(LOC / 'frozen.json', dict(sha256=frozen, utc=time.time()))
        return
    if mode not in ('trial', 'replay', 'repair'):
        raise ValueError(mode)
    existing = {tag for tag in ('trial', 'repair', 'replay') if (LOC / (tag + '.json')).exists()}
    if any(not (LOC / (tag + '-time.json')).exists() for tag in existing):
        raise RuntimeError('prior reservation has no final receipt')
    if mode in existing or 'replay' in existing or (mode == 'trial' and existing):
        raise RuntimeError('already reserved')
    if mode in ('repair', 'replay'):
        last = 'repair' if 'repair' in existing else 'trial'
        receipt = json.loads((LOC / (last + '-time.json')).read_text())
        if bool(receipt['ok']) != (mode == 'replay'):
            raise RuntimeError('invalid retry or replay')
    if mode == 'repair':
        data.write(LOC / 'repair-frozen.json', dict(sha256=frozen, utc=time.time()))
    baseline = LOC / ('repair-frozen.json' if mode == 'repair' or 'repair' in existing else 'frozen.json')
    if json.loads(baseline.read_text())['sha256'] != frozen:
        raise ValueError('dependencies differ from freeze')
    data.study('visibility', SCRIPT, run, 212, mode, extra=FILES[4:])


if __name__ == '__main__':
    main(sys.argv[1])
