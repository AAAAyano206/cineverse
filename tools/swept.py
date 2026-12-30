"""Budgeted swept weights for offline preflight. No model calls or training."""
import argparse
import copy
import itertools
import json
import math
import sys

from door_tracking import GRID, footprint, geometry, load, nearest

SHIFTS = {"original": (0, 0), "left": (-.5, 0), "right": (.5, 0), "up": (0, -.5), "down": (0, .5)}


def shift(tracks, dx, dy):
    windows = copy.deepcopy(tracks)
    for w in windows:
        for xy in [e["xy"] for e in w["door"]] + w["roof"]:
            xy[0] += dx
            xy[1] += dy
        for row in w["rows"]:
            for i in (1, 3):
                row[i] += dx
                row[i+1] += dy
            for xy in row[5:]:
                xy[0] += dx
                xy[1] += dy
    return windows


def segment_d2(point, a, b):
    vx, vy = b[0]-a[0], b[1]-a[1]
    dx, dy = point[0]-a[0], point[1]-a[1]
    length2 = vx*vx + vy*vy
    u = min(1., max(0., (vx*dx + vy*dy) / length2)) if length2 else 0.
    return (dx-u*vx)**2 + (dy-u*vy)**2


def kernel(guide, weight):
    """Only guide positions reach the selector. A final segment covers 4/5 of a guide step."""
    if not guide or not math.isfinite(weight) or weight <= 0 or not all(
            len(xy) == 2 and all(map(math.isfinite, xy)) for xy in guide):
        raise ValueError("missing or invalid guide")
    start, end = guide[max(0, len(guide)-2)], guide[-1]
    tail = [b + .8*(b-a) for a, b in zip(start, end)]
    segments = list(itertools.pairwise([*guide, tail]))
    support, strength = set(), {}
    for grid in GRID:
        d2 = min(segment_d2(grid, a, b) for a, b in segments)
        if d2 < 3.24:
            support.add(grid)
            value = weight * math.exp(-.5*d2/.72**2)
            if value > .045:
                strength[grid] = value
    return support, strength


def top(scores, limit):
    order = sorted(scores, key=lambda xy: (-scores[xy], xy[1], xy[0]))
    return {xy: scores[xy] for xy in order[:limit]}


def select(guides, weights, caps, total):
    """Keep each point's strongest cells, then cap the union, with stable tie breaks."""
    selected, maximum = [], {}
    for guide, weight, cap in zip(guides, weights, caps, strict=True):
        support, strength = kernel(guide, weight)
        sparse = top(strength, cap)
        selected.append((support, sparse))
        for xy, value in sparse.items():
            maximum[xy] = max(value, maximum.get(xy, 0.))
    keep = top(maximum, total)
    return [(support, {xy: v for xy, v in sparse.items() if xy in keep})
            for support, sparse in selected]


def union_size(parts):
    return len(set().union(*(p["writes"] for p in parts)))


def swept(w, baseline):
    guides = [[r[5+k] for r in w["rows"] if r[0] % 5 == 0] for k in range(len(w["door"]))]
    weights = [d["weight"] for d in w["door"]]
    cells = select(guides, weights, [len(p["writes"]) for p in baseline], union_size(baseline))
    roof = [footprint(*r) for r in w["roof"]]
    parts = []
    for support, values in cells:
        writes = set(values)
        silver = any(x0-1 <= x <= x1+1 and y0-1 <= y <= y1+1
                     for _, x0, y0, x1, y1, *_ in w["rows"] for x, y in writes)
        mixed = any((writes & s) or (support & g) for s, g in roof)
        parts.append(dict(writes=writes, empty=not writes, silver=silver, mixed=mixed, values=values))
    return parts


def measure(w, parts, old):
    n = union_size(parts)
    caps = [len(part["writes"]) for part in old]
    costs = [len(part["writes"]) for part in parts]
    misses, sparse = [], []
    for k, part in enumerate(parts):
        point = w["door"][k]["node"]
        for row in w["rows"]:
            if nearest(row[5+k]) not in part["writes"]:
                misses.append((point, row[0]))
        if "values" in part:
            sparse.append(dict(node=point, cells=[[x, y, v] for (x, y), v in part["values"].items()]))
    return dict(token=w["token"], writes=n, point_counts=costs, missed=misses,
                empty=sum(p["empty"] for p in parts), silver=sum(p["silver"] for p in parts),
                mixed=sum(p["mixed"] for p in parts), over=n > union_size(old) or
                any(v > cap for v, cap in zip(costs, caps, strict=True)), sparse=sparse)


def run(windows):
    if not windows:
        raise ValueError("no windows")
    rows = {"archive": [], "mean": [], "swept": []}
    for w in windows:
        if not w["door"] or any(len(r) != 5+len(w["door"]) for r in w["rows"]):
            raise ValueError("missing anchor")
        old = geometry(w, "archive")
        for name, fields in (("archive", old), ("mean", geometry(w, "mean")), ("swept", swept(w, old))):
            rows[name].append(measure(w, fields, old))
    result = {}
    for name, group in rows.items():
        missing = [p for r in group for _, p in r["missed"]]
        stats = {k: sum(r[k] for r in group) for k in ("writes", "empty", "silver", "mixed", "over")}
        stats.update(guide=sum(p % 5 == 0 for p in missing), between=sum(p % 5 != 0 for p in missing))
        stats["passed"] = not missing and not any(stats[k] for k in ("empty", "silver", "mixed", "over"))
        result[name] = stats
    return result, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--require-all", action="store_true", help="reject any failure, including shifts")
    parser.add_argument("--details", action="store_true", help="print per-window totals and missed indices")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--weights", action="store_true", help="require both coverage and nominal facing")
    group.add_argument("--diagnostic-weights", action="store_true", help="offline inspection with hold labels")
    args = parser.parse_args()
    tracks = load()
    results = {name: run(shift(tracks, *offset)) for name, offset in SHIFTS.items()}
    if args.weights or args.diagnostic_weights:
        from door_facing import audit, read_facing
        summary, rows = results["original"]
        if not summary["swept"]["passed"]:
            parser.error("original geometry rejected, no weights")
        held = audit(read_facing(), verbose=False)
        if args.weights and held:
            print(f"nominal panel facing blocks windows {held}, no weights exported", file=sys.stderr)
            return 1
        if args.diagnostic_weights:
            print(json.dumps({"diagnostic_only": True, "held": held,
                              "windows": [{"token": r["token"], "points": r["sparse"]}
                                          for r in rows["swept"]]}, indent=2))
        else:
            print(json.dumps([{"token": r["token"], "points": r["sparse"]} for r in rows["swept"]], indent=2))
    else:
        for name, (summary, rows) in results.items():
            for arm, stats in summary.items():
                print(name, arm, json.dumps(stats))
                if args.details:
                    for r in rows[arm]:
                        print(json.dumps({k: v for k, v in r.items() if k != "sparse"}))
    return int(not results["original"][0]["swept"]["passed"] or
               (args.require_all and not all(s["swept"]["passed"] for s, _ in results.values())))


if __name__ == "__main__":
    raise SystemExit(main())
