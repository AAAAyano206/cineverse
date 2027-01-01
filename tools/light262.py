"""Development-only, same-instance photometric controls for R262–286."""
import json
import re
import signal
import sys
from pathlib import Path
from collections import defaultdict
import rgbd187 as db
from rgbd187 import cv2, np

HOME = db.PUB / 'light'
POLY = HOME / 'polygons.json'
BODY = ('paint', 'glass')
PARTS = (*BODY, 'road')
YCOEF = np.array([.2126, .7152, .0722])
WINDOW = np.ones((5, 5), np.uint8)


def safe_keys(marks):
    if not marks or not set(marks).issubset(db.DEV) or set(marks).intersection(db.TEST):
        raise ValueError('not development data')
    return list(marks)


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def gain(target, donor):
    return np.clip(np.median(target / np.maximum(donor, 4.), axis=0), .5, 2.)


def mae(delta):
    return np.mean(np.abs(delta))


def chroma(delta):
    return mae(delta[:, (0, 2)] - delta[:, 1:2])


def brightest(y):
    ranked = np.argsort(-y, kind='stable')
    return ranked[:int(np.ceil(len(y) * .2))]


def spread(y):
    return np.diff(np.percentile(y, [10, 90]))[0]


def sample(img, uv):
    x, y = np.floor(uv).astype(int).T
    a, b = (uv - np.floor(uv)).T[:, :, None]
    return ((1-b)*((1-a)*img[y, x] + a*img[y, x+1]) +
            b*((1-a)*img[y+1, x] + a*img[y+1, x+1]))


class View:
    """Only one calibrated development record. Never opens a test record."""
    def __init__(self, cam, mark):
        self.cam, self.key, self.lap = cam, cam.key, mark['pass']
        self.labels = np.zeros_like(cam.conf, np.uint8)
        for i, name in enumerate(BODY, 1):
            cv2.fillPoly(self.labels, [np.int32(mark[name])], i)
        self.labels[mark['road_y']:] = 3
        self.inner = np.zeros_like(self.labels)
        for i in range(1, 4):
            inside = cv2.erode(np.uint8(self.labels == i), WINDOW,
                               borderType=cv2.BORDER_CONSTANT, borderValue=0)
            self.inner[inside > 0] = i
        self.y, self.x = np.where(self.labels > 0)
        self.xy = np.column_stack((self.x, self.y))
        self.label = self.labels[self.y, self.x]
        self.eval = (self.x//6 + self.y//6) % 2 == 1
        self.good = (cam.depth > 0) & (cam.conf >= 1)
        self.valid = self.good[self.y, self.x]
        self.rgb = cam.rgb[self.y, self.x].astype(float)
        lum = cam.rgb @ YCOEF
        self.luma = lum[self.y, self.x]
        self.gray = np.rint(lum).astype(np.uint8)
        self.low = cv2.erode(lum, WINDOW)
        self.high = cv2.dilate(lum, WINDOW)
        self.world = db.unproject(cam)[self.y, self.x]
        self.ray = unit(cam.t - self.world)
        self.bounds = {}
        for i, part in enumerate(PARTS, 1):
            region = self.xy[self.label == i]
            self.bounds[part] = np.linalg.norm(np.ptp(region, axis=0))

    def normals(self):
        # The normal is a local depth proxy. Reject holes and depth steps.
        x, y = self.x, self.y
        cloud = db.unproject(self.cam)
        normal = unit(np.cross(np.gradient(cloud, axis=1)[y, x],
                               np.gradient(cloud, axis=0)[y, x]))
        k = np.ones((3, 3), np.uint8)
        d = self.cam.depth
        good = cv2.erode(np.uint8(self.good), k, borderType=cv2.BORDER_CONSTANT, borderValue=0)
        good = (good > 0) & ((cv2.dilate(d, k) - cv2.erode(d, k)) <= .10)
        return normal, good[y, x] & (np.linalg.norm(normal, axis=1) > .9)


def correspond(t, s):
    uvz = db.project(s.cam, t.world)
    u, v, z = uvz.T
    x, y = np.rint(uvz[:, :2]).astype(int).T
    h, w = s.labels.shape
    idx = np.flatnonzero(t.valid & (z > 0) & (x >= 2) & (x < w-2) & (y >= 2) & (y < h-2))
    j = idx[s.good[y[idx], x[idx]] & (t.label[idx] == s.inner[y[idx], x[idx]])]
    depth = s.cam.depth[y[j], x[j]]
    signed = depth - z[j]
    tol = np.maximum(.05, .03*z[j])
    counts = {}
    for i, part in enumerate(PARTS, 1):
        on = t.label[j] == i
        counts[part] = dict(both=int(on.sum()), nearer=int((on & (signed < -tol)).sum()),
                            farther=int((on & (signed > tol)).sum()))
    rays = np.column_stack((u[j], v[j], np.ones(len(j)))) @ np.linalg.inv(s.cam.K).T
    returned = db.project(t.cam, (rays * depth[:, None]) @ s.cam.R.T + s.cam.t)
    agree = (np.abs(signed) <= tol) & (returned[:, 2] > 0)
    agree &= np.linalg.norm(returned[:, :2] - t.xy[j], axis=1) <= 2
    idx = j[agree]
    return idx, uvz[idx, :2], counts


def track(t, s, xy, projected):
    args = dict(winSize=(9, 9), maxLevel=1, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    start, pred = np.float32(xy), np.float32(projected)
    out, a, _ = cv2.calcOpticalFlowPyrLK(t.gray, s.gray, start, pred.copy(), **args)
    back, b, _ = cv2.calcOpticalFlowPyrLK(s.gray, t.gray, out, start.copy(), **args)
    ok = a.ravel().astype(bool) & b.ravel().astype(bool)
    ok &= np.linalg.norm(back-start, axis=1) <= 1
    conflict = ok & (np.linalg.norm(out-pred, axis=1) > 2)
    return ok, conflict


def rank_pairs(xy, true, predicted):
    # Only compare pairs that survived both geometric gates within the eval blocks.
    x, y = xy.T
    grid = np.full((192+3, 256+3), -1, int)
    grid[y, x] = np.arange(len(x))
    other = np.concatenate((grid[y, x+3], grid[y+3, x]))
    base = np.tile(np.arange(len(x)), 2)
    keep = (other >= 0) & (np.abs(true[base] - true[other]) >= 8)
    i, j = base[keep], other[keep]
    fail = (true[i]-true[j]) * (predicted[i]-predicted[j]) <= 0
    return len(i), int(fail.sum())


def fit_road(ref, raw):
    g = gain(ref, raw)
    x, y = raw - raw.mean(), ref - ref.mean()
    slope = np.clip(x @ y / max(1e-12, x @ x), .5, 2.)
    return g, slope, ref.mean() - slope*raw.mean()


def observe(t, s, tables, donors):
    """Map target points to one donor. Only the road fits camera gains."""
    key = (t.key, s.key)
    idx, uv, count = correspond(t, s)
    for part, val in count.items():
        if val['both']:
            tables[263][part][key] = val
    parts, test = t.label[idx], t.eval[idx]
    road = parts == 3
    if min((road & test).sum(), (road & ~test).sum()) < 32:
        return
    rgb = sample(s.cam.rgb, uv)
    raw = rgb @ YCOEF
    true = t.luma[idx]
    fit = road & ~test
    g, slope, intercept = fit_road(true[fit], raw[fit])
    wb = gain(t.rgb[idx[fit]], rgb[fit])
    corrected = np.clip(g*raw, 0., 255.)
    delta = true - corrected
    ok, bad = track(t, s, t.xy[idx[test]], uv[test])
    visible = np.zeros(len(idx), bool)
    conflict = np.zeros(len(idx), bool)
    visible[test], conflict[test] = ok, bad
    ray = unit(s.cam.t - t.world[idx])
    angle = np.degrees(np.arccos(np.clip(np.sum(ray * t.ray[idx], axis=1), -1, 1)))
    paint_off = None
    for i, part in enumerate(PARTS, 1):
        train, ev = (parts == i) & ~test, (parts == i) & test
        if min(train.sum(), ev.sum()) < (32 if part == 'road' else 16):
            continue

        def put(n, **values):
            tables[n][part][key] = values

        j = idx[ev]
        xy = t.xy[j]
        x, y = np.rint(uv[ev]).astype(int).T
        y0, y1, dy = true[ev], corrected[ev], delta[ev]
        rgb0, rgb1 = t.rgb[j], rgb[ev]
        drgb = rgb0 - np.clip(g*rgb1, 0, 255)
        base, ref = mae(y0 - raw[ev]), mae(dy)
        low, high = np.clip(g*s.low[y, x], 0, 255), np.clip(g*s.high[y, x], 0, 255)
        floor = np.maximum(0., np.maximum(low - y0, y0 - high))
        n_lk = int(visible[ev].sum())
        put(264, attempted=len(j), tracked=n_lk, disagree=int(conflict[ev].sum()))
        put(265, mae=ref, best_mae=floor.mean(), above5=np.mean(floor > 5))
        energy = (drgb**2).sum()
        if energy > 1e-9:
            put(270, share=(3*drgb.mean(axis=1)**2).sum()/energy)
        if part == 'road':
            put(266, raw=base, gain=ref, improvement=base-ref, multiplier=g)
            alt = mae(y0 - np.clip(slope*raw[ev]+intercept, 0, 255))
            put(268, gain=ref, affine=alt, improvement=ref-alt, slope=slope, intercept=intercept)
        else:
            a, b = chroma(drgb), chroma(rgb0 - np.clip(rgb1*wb, 0, 255))
            put(267, scalar=a, channels=b, improvement=a-b)
            put(269, raw=base, gain=ref, improvement=base-ref)
            offset = np.median(delta[train])
            adj = mae(y0 - np.clip(y1 + offset, 0, 255))
            put(271, gain=ref, constant=adj, improvement=ref-adj)
            if part == 'paint':
                paint_off = offset
            elif paint_off is not None:
                cross = mae(y0 - np.clip(y1+paint_off, 0, 255))
                put(272, glass=adj, paint=cross, gain=ref, penalty=cross-adj, improvement=ref-cross)
            coef = np.linalg.lstsq(np.c_[t.xy[idx[train]], np.ones(train.sum())],
                                   delta[train], rcond=None)[0]
            planar = mae(y0 - np.clip(y1 + xy @ coef[:2] + coef[2], 0, 255))
            put(273, constant=adj, plane=planar, improvement=adj-planar)
        span0, span1 = spread(y0), spread(y1)
        if min(span0, span1) >= 8:
            a, b = brightest(y0), brightest(y1)
            common = len(np.intersect1d(a, b))
            dist = np.linalg.norm(xy[a].mean(axis=0) - xy[b].mean(axis=0))
            put(274, iou=common/(len(a)+len(b)-common))
            put(278, px=dist, normalized=dist/t.bounds[part])
        if span0 >= 8:
            put(276, target=span0, donor=span1, relative_error=abs(span1/span0-1))
        large = np.abs(dy) > 12
        sat = (np.maximum(rgb0, rgb1) >= 250).any(axis=1)
        put(275, large=int(large.sum()), clipped=int((sat & large).sum()))
        tests, failed = rank_pairs(xy, y0, y1)
        put(277, tested=tests, failed=failed)
        if t.lap != s.lap:
            put(279, bias=abs(np.median(dy)), angle=np.median(angle[ev]))
        donors[part].append((s, j, angle[ev], y1, ray[ev]))


def fit_grazing(xx, yy, x0):
    """Bounded prediction from donor observations. Missing donors are NaN."""
    center, level = np.nanmean(xx, axis=1), np.nanmean(yy, axis=1)
    dx, dy = xx-center[:, None], yy-level[:, None]
    slope = np.nansum(dx*dy, axis=1) / np.maximum(1e-12, np.nansum(dx**2, axis=1))
    return np.clip(level + slope*(x0-center), 0., 255.)


def multiple(t, donors, tables):
    normal, valid_normal = t.normals()
    for part in PARTS:
        columns = donors[part]
        if len(columns) < 2:
            continue
        # Each row denotes one fixed target location, never an interpolated donor.
        grid = (len(t.xy), len(columns))
        angles = np.full(grid, np.inf)
        luma = np.full(grid, np.nan)
        fifth = np.full(grid, np.nan)
        side, time_dist = [], []
        for k, (s, j, deg, y, ray) in enumerate(columns):
            angles[j, k], luma[j, k] = deg, y
            fifth[j, k] = (1 - np.clip(np.abs(np.sum(ray*normal[j], axis=1)), 0, 1))**5
            side.append((s.cam.t-t.cam.t) @ t.cam.R[:, 0])
            time_dist.append(abs(int(t.key)-int(s.key)))
        side = np.array(side)
        mask = np.isfinite(angles)
        j = np.flatnonzero(mask.sum(axis=1) >= 2)
        if len(j) < 16:
            continue
        a, y, f = angles[j], luma[j], fifth[j]
        ok, target = mask[j], t.luma[j]
        rows = np.arange(len(j))
        near = a.argmin(axis=1)
        far = np.where(ok, a, -1).argmax(axis=1)
        closest = np.where(ok, time_dist, np.inf).argmin(axis=1)
        err = np.abs(y-target[:, None])
        best = err[rows, near]
        d = a[rows, far]-a[rows, near]

        def put(n, count, **values):
            if count >= 16:
                tables[n][part][(t.key,)] = dict(n=int(count), **values)

        m = d >= 12
        if m.sum() >= 16:
            err1, err2 = best[m].mean(), err[rows, far][m].mean()
            put(280, m.sum(), near=err1, far=err2, penalty=err2-err1, gap=d[m].mean())
        e = err[rows, closest].mean()
        put(281, len(rows), time=e, angle=best.mean(), improvement=e-best.mean(),
            changed=np.mean(near != closest))
        left = np.where(side < 0, a, np.inf)
        right = np.where(side > 0, a, np.inf)
        l, r = left.argmin(axis=1), right.argmin(axis=1)
        m = np.isfinite(left[rows, l]) & np.isfinite(right[rows, r])
        if m.sum() >= 16:
            ii = rows[m]
            al, ar = a[ii, l[m]], a[ii, r[m]]
            mix = (ar*y[ii, l[m]] + al*y[ii, r[m]]) / np.maximum(al+ar, 1e-12)
            mixing = mae(mix-target[m])
            one = np.where(al <= ar, err[ii, l[m]], err[ii, r[m]]).mean()
            put(282, len(ii), single=one, mixed=mixing, improvement=one-mixing)
        m = ok.sum(axis=1) >= 3
        if m.sum() < 16:
            continue
        target3, cols, index3 = target[m], y[m], j[m]
        mean3 = np.nanmean(cols, axis=1)
        avg = np.percentile(np.abs(mean3-target3), 90)
        med = np.percentile(np.abs(np.nanmedian(cols, axis=1)-target3), 90)
        put(283, len(cols), mean_p90=avg, median_p90=med, improvement=avg-med)
        if spread(target3) >= 8:
            top = brightest(target3)
            nearest = y[rows, near][m]
            deficit = (target3[top]-mean3[top]).mean()
            single = (target3[top]-nearest[top]).mean()
            put(284, len(cols), mean_deficit=deficit, near_deficit=single, extra=deficit-single)
        fv = f[m]
        use = valid_normal[index3] & ((np.nanmax(fv, axis=1)-np.nanmin(fv, axis=1)) >= .005)
        if use.sum() >= 16:
            jj = index3[use]
            normal_dot = np.sum(normal[jj]*t.ray[jj], axis=1)
            f0 = (1-np.clip(np.abs(normal_dot), 0., 1.))**5
            y0 = fit_grazing(fv[use], cols[use], f0)
            baseline, fit = mae(mean3[use]-target3[use]), mae(y0-target3[use])
            put(285, len(jj), constant=baseline, grazing=fit, improvement=baseline-fit)
        q1, q3 = np.nanpercentile(cols, [25, 75], axis=1)
        ranked = np.argsort(q3-q1, kind='stable')
        cut = int(np.floor(len(ranked)*.75))
        risk = best[m][ranked]
        keep, reject = risk[:cut].mean(), risk[cut:].mean()
        put(286, len(ranked), baseline=risk.mean(), kept=keep, rejected=reject,
            kept_fraction=cut/len(ranked), reduction=(risk.mean()-keep)/max(risk.mean(), 1e-12),
            separation=reject/max(keep, 1e-12))


def merge_pair(rows, parts):
    """Only average two materials if the very same pair supports both."""
    pairs = set.intersection(*(set(rows[part]) for part in parts))
    return {k: {name: np.mean([rows[p][k][name] for p in parts])
                for name in rows[parts[0]][k]} for k in sorted(pairs)}


def summary(values, n):
    out = dict(samples=len(values), targets=len(set(k[0] for k in values)))
    if not values:
        return out
    names = list(next(iter(values.values())))
    total = n in (263, 264, 275, 277)
    for name in names:
        v = [row[name] for row in values.values()]
        out[name] = int(sum(v)) if total or name == 'n' else float(np.median(v))
    if n == 263:
        out['conflicts'] = out['nearer']+out['farther']
        if out['conflicts']:
            out['near_fraction'] = out['nearer']/out['conflicts']
    if n == 264:
        out['track_fraction'] = out['tracked']/out['attempted']
        if out['tracked']:
            out['disagree_fraction'] = out['disagree']/out['tracked']
    if n == 275 and out['large']:
        out['clip_fraction'] = out['clipped']/out['large']
    if n == 277 and out['tested']:
        out['fail_fraction'] = out['failed']/out['tested']
    return out


def decision(n, m):
    # Conditions mirror the preregistered table. Use unrounded measurements.
    need = {262: ['gap'], 263: ['glass'], 264: BODY, 265: BODY,
            266: ['road'], 268: ['road'], 270: ['paint'], 272: ['glass'],
            279: ['vehicle_minus_road']}.get(n, ['vehicle'])
    if any(m[p]['targets'] < 3 or (263 <= n <= 279 and m[p]['samples'] < 6)
           for p in need):
        return None
    v = m[need[0]]
    if n == 262:
        return v['share'] >= .15
    if n == 263:
        return v['conflicts'] >= 100 and v['near_fraction'] >= .75
    if n == 264:
        return all(m[p]['track_fraction'] >= .5 and m[p]['disagree_fraction'] <= .05 for p in BODY)
    if n == 265:
        return all(m[p]['above5'] <= .05 for p in BODY)
    if n in (266, 267, 268, 269, 271, 273, 281, 282, 283, 285):
        return v['improvement'] >= {267: .5, 283: 2}.get(n, 1)
    if n == 270:
        return v['share'] >= .9
    if n == 272:
        return v['penalty'] <= 1 and v['improvement'] >= 0
    if n == 274:
        return v['iou'] >= .5
    if n == 275:
        return v['large'] >= 100 and v['clip_fraction'] >= .50
    if n == 276:
        return v['relative_error'] <= .20
    if n == 277:
        return v['tested'] >= 100 and v['fail_fraction'] <= .10
    if n == 278:
        return v['px'] <= 2 and v['normalized'] <= .05
    if n == 279:
        return v['bias_gap'] >= 3
    if n == 280:
        return v['penalty'] >= 2
    if n == 284:
        return v['extra'] >= 3
    if n == 286:
        return v['reduction'] >= .20 and v['separation'] >= 2
    raise ValueError(n)


def conclude(tables):
    protocol = (HOME/'protocol.md').read_text()
    questions = dict(re.findall(r'^\|(\d+)\|([^|]+)\|', protocol, re.MULTILINE))
    results = {}
    for n in range(262, 287):
        rows = tables[n]
        if n == 262:
            rows['gap'] = {k: dict(share=v['share'] - rows['glass'][k]['share'])
                           for k, v in rows['paint'].items()}
        elif n == 279:
            joint = merge_pair(rows, BODY)
            keys = [k for k in joint if k in rows['road'] and
                    max(rows[p][k]['angle'] for p in BODY) <= 8]
            rows['vehicle_minus_road'] = {
                k: dict(bias_gap=joint[k]['bias']-rows['road'][k]['bias'],
                        vehicle=joint[k]['bias'], road=rows['road'][k]['bias'],
                        angle=joint[k]['angle']) for k in keys}
            for p in PARTS:
                rows[p] = {k: rows[p][k] for k in keys}
        elif n in (275, 277) or n >= 280:
            rows['vehicle'] = {(*k, p): v for p in BODY for k, v in rows[p].items()}
        elif n not in (263, 264, 265, 266, 268, 270, 272):
            rows['vehicle'] = merge_pair(rows, BODY)
        for p in PARTS:
            rows.setdefault(p, {})
        measured = {p: summary(r, n) for p, r in rows.items()}
        supported = decision(n, measured)
        verdict = '缺测，不能支持' if supported is None else ('支持' if supported else '否决')
        results[str(n)] = dict(question=questions[str(n)], decision=verdict,
                               measured={k: v for k, v in measured.items() if v['samples'] or
                                         k in ('vehicle', 'vehicle_minus_road')})
    return results


def analyze(views):
    tables = defaultdict(lambda: defaultdict(dict))
    for t in views:
        donors = defaultdict(list)
        for i, part in enumerate(PARTS, 1):
            m = t.labels == i
            good = (t.cam.depth > 0) & (t.cam.conf == 2)
            tables[262][part][(t.key,)] = dict(share=float(good[m].mean()), n=int(m.sum()))
        for s in views:
            if s.key != t.key:
                observe(t, s, tables, donors)
        multiple(t, donors, tables)
    return conclude(tables)


def run(_):
    marks = json.loads(POLY.read_text())
    keys = safe_keys(marks)
    views = [View(db.load(k), marks[k]) for k in keys]
    return dict(rounds=analyze(views), development_keys=keys, directed_pairs=len(keys)*(len(keys)-1),
                capture=db.META['id'], test_images_used=0, accepted_seconds=0,
                units='亮度与色差为 8 位编码级，距离为工作网格像素，视角为度，比率为 0–1 或倍数。',
                scope='仅开发静态内区，非标定辐射度、材质真值或动态验收。')


def timeout(*_):
    raise TimeoutError('120s CPU study window reached')


if __name__ == '__main__':
    for line in (HOME/'freeze.sha256').read_text().splitlines():
        expected, path = line.split()
        if db.sha(db.ROOT/path) != expected:
            raise ValueError('frozen inputs changed')
    signal.signal(signal.SIGALRM, timeout)
    signal.alarm(120)
    try:
        db.study('light', __file__, run, 262, sys.argv[1],
                 [POLY, HOME/'freeze.sha256', Path(__file__).with_name('source187.py')])
    finally:
        signal.alarm(0)
