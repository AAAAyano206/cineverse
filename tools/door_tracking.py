"""Offline geometric preflight for moving door anchors. Never submits a job."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "research/001b"
SHA = "99aafba8da438a4a72214223c1d9ae9964234954f791d47320a5119abb47b4c2"
GRID = tuple(itertools.product(range(1, 41), range(1, 23)))
MODES = ("archive", "mean")
METRICS = ("self_guide", "self_between", "door_guide", "door_between")


def load():
    raw = (ROOT / "tracks.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("frozen tracks changed")
    return json.loads(raw)


def nearest(xy):
    return tuple(math.floor(v+.5) for v in xy)


def footprint(x, y, weight):
    support, writes = set(), set()
    for i, j in GRID:
        d2 = (i-x)**2 + (j-y)**2
        if d2 < 3.24:
            support.add((i, j))
            if weight * math.exp(-.5*d2/.72**2) > .045:
                writes.add((i, j))
    return support, writes


def geometry(w, mode):
    if mode not in MODES:
        raise ValueError("unknown mode")
    a, b = w["window"]
    if [r[0] for r in w["rows"]] != list(range(5*a, 5*b)) or a >= b:
        raise ValueError("incomplete window")
    guide = [r for r in w["rows"] if r[0] % 5 == 0]
    roof = [footprint(*point) for point in w["roof"]]
    parts = []
    for k, door in enumerate(w["door"]):
        if door["xy"] != w["rows"][0][5+k]:
            raise ValueError("inconsistent archive center")
        center = (door["xy"] if mode == "archive" else
                  [math.fsum(row[5+k][axis] for row in guide) / len(guide) for axis in (0, 1)])
        support, writes = footprint(*center, door["weight"])
        # Swept silver-car projection, expanded to include all one-cell reads.
        silver = any(low_x-1 <= x <= high_x+1 and low_y-1 <= y <= high_y+1
                     for _, low_x, low_y, high_x, high_y, *_ in w["rows"] for x, y in writes)
        mixed = any((writes & roof_support) or (support & roof_writes)
                    for roof_support, roof_writes in roof)
        parts.append(dict(center=center, writes=writes, silver=silver, mixed=mixed, empty=not writes))
    return parts


def evaluate(tracks):
    details = []
    for w in tracks:
        fields = {m: geometry(w, m) for m in MODES}
        for k, door in enumerate(w["door"]):
            targets = {row[0]: nearest(row[5+k]) for row in w["rows"]}
            diameter = max(math.dist(a, b) for a, b in itertools.combinations(targets.values(), 2))
            item = dict(token=w["token"], node=door["node"], diameter=diameter,
                        guide=sum(p % 5 == 0 for p in targets), count=len(targets))
            for m, parts in fields.items():
                part = parts[k]
                union = set().union(*(t["writes"] for t in parts))
                missed = {key: [] for key in METRICS}
                for p, xy in targets.items():
                    suffix = "between" if p % 5 else "guide"
                    if xy not in part["writes"]:
                        missed["self_"+suffix].append(p)
                    if xy not in union:
                        missed["door_"+suffix].append(p)
                item[m] = dict(**missed, silver=part["silver"], mixed=part["mixed"], empty=part["empty"],
                               center=part["center"], written_cells=len(part["writes"]))
            details.append(item)
    return details


def summarize(details):
    out = dict(anchors=len(details), guide=sum(r["guide"] for r in details),
               between=sum(r["count"]-r["guide"] for r in details))
    out["diameter_ge_3_6"] = [[r["token"], r["node"]] for r in details if r["diameter"] >= 3.6]
    for m in MODES:
        counts = {key: sum(len(r[m][key]) for r in details) for key in METRICS}
        counts.update({key: sum(r[m][key] for r in details) for key in ("silver", "mixed", "empty")})
        out[m] = counts
    def misses(arm):
        return len(arm["self_guide"])+len(arm["self_between"])
    out["regressions"] = [[r["token"], r["node"]] for r in details if misses(r["mean"]) > misses(r["archive"])]
    old, new = out["archive"], out["mean"]
    safe = not any(new[k] for k in ("silver", "mixed", "empty"))
    out["improved"] = bool(details and safe and not out["regressions"] and
                           new["self_between"] < old["self_between"] and new["self_guide"] <= old["self_guide"])
    out["complete_and_isolated"] = bool(details and safe and new["self_between"] == new["self_guide"] == 0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--details", action="store_true", help="include per-anchor missed P indices")
    parser.add_argument("--require-complete", action="store_true", help="exit 1 for any candidate miss or conflict")
    args = parser.parse_args()
    details = evaluate(load())
    result = summarize(details)
    print(json.dumps(dict(summary=result, anchors=details) if args.details else result, indent=2))
    return int(args.require_complete and not result["complete_and_isolated"])


if __name__ == "__main__":
    raise SystemExit(main())
