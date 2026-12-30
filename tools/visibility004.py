"""004-E. Trace Union30 door rays against known wheel patches. Offline diagnostics only."""
import argparse
from collections import Counter
import csv
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from door_facing import audit, read_facing
from kinematics import require

BASE = Path(__file__).resolve().parents[1]/"research/004/e"
GEOMETRY_SHA = "a8a36cc9aa8e3e6029afb0911b11fcf778503d75110beec83724ad3911fa5f37"
GEOMETRY = ("token node P dx dy dz fr_x fr_y fr_z rl_x rl_y rl_z other_line_m hub_z_m "
            "hub_curb_m segment_curb_m segment_z_m mask_gap_m").split()
FIELDS = ("token node P world_cos held ray_m part hit_m lead_mm order fine_part fine_hit_m "
          "fine_order mask visibility").split()
EPS = .001
TARGET = "A/left-door"


def read_csv(path, header, digest=None):
    raw = path.read_bytes()
    if digest:
        require(hashlib.sha256(raw).hexdigest() == digest, "geometry changed")
    names, *rows = csv.reader(raw.decode("ascii").splitlines())
    require(names == header and all(len(r) == len(header) for r in rows), "columns")
    return rows


def write_new(path, header, rows):
    with path.open("x", encoding="ascii", newline="") as stream:
        csv.writer(stream, lineterminator="\n").writerows([header, *rows])


def geometry():
    return read_csv(BASE/"geometry.csv", GEOMETRY, GEOMETRY_SHA)


def patch_mesh(points):
    """Join adjacent samples only. The circumferential seam is repeated in the input."""
    a, b, c, d = points[:-1, :-1], points[1:, :-1], points[1:, 1:], points[:-1, 1:]
    return np.stack((a, b, c, a, c, d), axis=2).reshape(-1, 3, 3)


@lru_cache(maxsize=4)
def patches(scale, left):
    angle = np.linspace(0, 2*np.pi, 96*scale+1)[:, None]
    s = np.linspace(-1., 1., 4*scale+1)[None, :]
    radius = .322-.009*s**4
    tire = np.stack(np.broadcast_arrays(radius*np.cos(angle), .106*s, radius*np.sin(angle)), axis=2)
    angle = np.linspace(0, 2*np.pi, 107*scale+1)[:, None]
    radius = np.linspace(.025, .315, 15*scale+1)[None, :]
    wall = np.stack(np.broadcast_arrays(radius*np.cos(angle), -.094 if left else .094,
                                        radius*np.sin(angle)), axis=2)
    return (("tread", patch_mesh(tire)), ("inboard", patch_mesh(wall)))


def nearest(origin, direction, triangles):
    """Nearest positive distance in metres, double-sided Möller–Trumbore intersections."""
    a, b, c = triangles.transpose(1, 0, 2)
    edge, other = b-a, c-a
    h = np.cross(direction, other)
    det = np.einsum("ij,ij->i", edge, h)
    delta = origin-a
    u = np.einsum("ij,ij->i", delta, h)
    ok = (np.abs(det) > 1e-14) & (u*det >= 0) & (np.abs(u) <= np.abs(det))
    if not ok.any():
        return None
    q = np.cross(delta[ok], edge[ok])
    v = (q@direction)/det[ok]
    distance = np.einsum("ij,ij->i", other[ok], q)/det[ok]
    hits = distance[(v >= 0) & (u[ok]/det[ok]+v <= 1) & (distance > 0)]
    return float(hits.min()) if hits.size else None


def first_surface(length, hits, complete):
    """A known target must itself be a measured hit. A nearer anonymous hit stays unknown."""
    if not complete or not hits:
        return "unknown"
    require(np.isfinite(length) and length > 0 and
            all(np.isfinite(d) and d > 0 for d, _ in hits), "invalid depth")
    depth = min(d for d, _ in hits)
    identities = {part for d, part in hits if d <= depth+EPS}
    if len(identities) != 1 or not all(identities):
        return "unknown"
    part = identities.pop()
    if depth < length-EPS and part != TARGET:
        return "occluded"
    if length-EPS <= depth <= length+EPS and part == TARGET:
        return "confirmed"
    return "unknown"


def control_checks(origin, direction, length):
    """Independent labelled planes in an otherwise empty, complete synthetic scene."""
    tangent = np.cross(direction, [0., 0., 1.])
    tangent /= np.linalg.norm(tangent)
    up = np.cross(direction, tangent)
    tri = np.array([-tangent-up, tangent-up, 2*up])*.1
    distances = [nearest(origin, direction, (origin+direction*(length+x)+tri)[None])
                 for x in (-.25, 0., .25)]
    require(all(d is not None and abs(d-length-x) < 1e-8 for d, x in
                zip(distances, (-.25, 0., .25), strict=True)), "control depths")
    front, center, back = distances
    target = (center, TARGET)
    fixtures = (
        ([(front, "other"), target], True, "occluded"),
        ([(back, "other"), target], True, "confirmed"),
        ([(front, None), target], True, "unknown"),
        ([(center, None)], True, "unknown"),
        ([(center, "other"), target], True, "unknown"),
        ([target], False, "unknown"),
        ([], True, "unknown"),
    )
    for hits, complete, expected in fixtures:
        require(first_surface(length, hits, complete) == expected, "control verdict")


def trace(direction, length, offsets, scale):
    hits = []
    for name, offset in zip(("A/FR", "A/RL"), offsets, strict=True):
        if np.linalg.norm(np.cross(offset, direction)) > .34:
            continue
        origin = offset-length*direction
        for kind, triangles in patches(scale, name == "A/RL"):
            depth = nearest(origin, direction, triangles)
            if depth is not None:
                hits.append((depth, name+"/"+kind))
    if not hits:
        return ["", "", "", "miss"], hits
    depth, part = min(hits)
    order = "front" if depth < length-EPS else "back" if depth > length+EPS else "tie"
    return [part, f"{depth:.8f}", f"{(length-depth)*1000:.5f}", order], hits


def replay(rows):
    facing = read_facing()
    held = audit(facing, False)
    require(len(rows) == len(facing) == 235 and held == [20, 21], "missing rays or altered holds")
    out = []
    for row, old in zip(rows, facing, strict=True):
        require(row[:3] == old[:3] and len(row) == len(GEOMETRY), "token/node/P")
        values = np.array(row[3:], dtype=float)
        require(np.isfinite(values).all(), "non-finite geometry")
        direction = values[:3]
        offsets = values[3:9].reshape(2, 3)
        other, hub_z, hub_curb, segment_curb, ground, mask_gap = values[9:]
        require(abs(np.linalg.norm(direction)-1) < 1e-8 and
                abs(direction[1]+float(old[5])) < 1e-8, "ray mismatch")
        # 0.34 m contains the nominal patches. 0.117 m is the maximum support travel.
        require(other > .34+.117 and hub_z > .34 and hub_curb > .34 and
                segment_curb > 0 and ground > 0, "excluded geometry needs explicit tracing")
        length = float(old[3])
        control_checks(offsets[1]-length*direction, direction, length)
        coarse, hits = trace(direction, length, offsets, 1)
        fine, _ = trace(direction, length, offsets, 2)
        out.append(old[:3]+[old[5], str(int(int(old[0]) in held)), old[3], *coarse, *fine[:2], fine[3],
                            "wheel" if mask_gap < 0 else "body", first_surface(length, hits, complete=False)])
    return out


def summary(rows):
    data = [dict(zip(FIELDS, row, strict=True)) for row in rows]
    groups = {}
    for name in ["all", "unheld", "held", "17", "18", "19", "20", "21"]:
        subset = [d for d in data if name == "all" or d["token"] == name or
                  ("held" if d["held"] == "1" else "unheld") == name]
        groups[name] = {field: dict(Counter(d[field] for d in subset))
                        for field in ("order", "fine_order", "mask", "visibility")}
    changed = sum((d["order"], d["part"]) != (d["fine_order"], d["fine_part"]) for d in data)
    return dict(groups=groups, refinement_changes=changed, controls_per_case=len(data),
                held=[20, 21], export_allowed=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="authorized historical research directory")
    parser.add_argument("--extra", type=Path, help="supplemental historical research directory")
    parser.add_argument("--write-geometry", type=Path, help="new output path, requires --source")
    parser.add_argument("--write-rays", type=Path, help="new output path")
    parser.add_argument("--require-visible", action="store_true")
    args = parser.parse_args()
    if (args.extra or args.write_geometry) and not args.source:
        parser.error("--extra and --write-geometry require --source")
    if args.source:
        from visibility004_source import rebuild
        fresh = rebuild(args.source, args.extra or args.source)
        if args.write_geometry:
            write_new(args.write_geometry, GEOMETRY, fresh)
    saved = geometry()
    if args.source:
        require(all(a[:3] == b[:3] and np.max(np.abs(np.array(a[3:], float)-np.array(b[3:], float))) < 1e-8
                    for a, b in zip(fresh, saved, strict=True)), "source geometry mismatch")
    rows = replay(saved)
    if args.write_rays:
        write_new(args.write_rays, FIELDS, rows)
    else:
        require(rows == read_csv(BASE/"rays.csv", FIELDS), "published ray mismatch")
    report = summary(rows)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return int(args.require_visible and not report["export_allowed"])


if __name__ == "__main__":
    raise SystemExit(main())
