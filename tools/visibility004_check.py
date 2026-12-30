"""Independent smooth-profile and discrete sample checks for 004-E."""
import argparse
from collections import Counter
from pathlib import Path
import hashlib

import numpy as np

from door_facing import read_facing
from kinematics import require
from visibility004 import BASE, EPS, FIELDS, geometry, read_csv, write_new

HEADER = ("token node P smooth_part smooth_hit_m smooth_order front_rl_center_gap_mm within_sigma").split()
RAYS_SHA = "62f48488452fc3199cab8b30047af1f17e25d4685004c71801fe7cbb74e5d52b"


def smooth(direction, length, offsets):
    # t(s) is distance relative to the target, with s the normalized lateral coordinate.
    hits = []
    require(abs(direction[1]) > 1e-8, "parallel ray requires separate treatment")
    for name, offset in zip(("A/FR", "A/RL"), offsets, strict=True):
        slope = .106/direction[1]
        intercept = -offset[1]/direction[1]
        lateral = -.094 if name == "A/RL" else .094
        hit = (lateral-offset[1])/direction[1]
        point = offset+hit*direction
        if .025 <= np.hypot(point[0], point[2]) <= .315 and hit+length > 0:
            hits.append((length+hit, name+"/inboard"))
        radial = (offset+intercept*direction)[[0, 2]]
        velocity = (slope*direction)[[0, 2]]
        # ||radial + s*velocity||^2 - (.322 - .009*s^4)^2
        coeff = [radial@radial-.322**2, 2*radial@velocity, velocity@velocity,
                 0., 2*.322*.009, 0., 0., 0., -.009**2]
        for root in np.polynomial.polynomial.polyroots(coeff):
            if abs(root.imag) >= 1e-8 or abs(root.real) > 1:
                continue
            s = root.real
            hit = intercept+s*slope
            point = offset+hit*direction
            require(abs(np.hypot(point[0], point[2])-(.322-.009*s**4)) < 1e-7, "root residual")
            if length+hit > 0:
                hits.append((length+hit, name+"/tread"))
    if not hits:
        return ["", "", "miss"]
    depth, part = min(hits)
    order = "front" if depth < length-EPS else "back" if depth > length+EPS else "tie"
    return [part, f"{depth:.8f}", order]


def check():
    raw = (BASE/"rays.csv").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == RAYS_SHA, "primary result changed")
    published = read_csv(BASE/"rays.csv", FIELDS)
    theta, s = np.meshgrid(np.arange(96)*np.pi/48, np.linspace(-1., 1., 5))
    r = .322-.009*s**4
    samples = np.stack((r*np.cos(theta), .106*s, r*np.sin(theta)), axis=-1).reshape(-1, 3)
    results, changes, differences = [], [], []
    support = Counter()
    for old, row, reference in zip(published, geometry(), read_facing(), strict=True):
        require(old[:3] == row[:3] == reference[:3], "key")
        direction = np.array(row[3:6], float)
        offsets = np.array(row[6:12], float).reshape(2, 3)
        length = float(reference[3])
        smooth_hit = smooth(direction, length, offsets)
        rel = samples-offsets[1]
        along = rel@direction
        selected = rel[(along < -EPS) & (along > -length)]
        gap, inside = "", ""
        if len(selected):
            gap_m = np.linalg.norm(np.cross(selected, direction), axis=1).min()
            gap, inside = f"{gap_m*1000:.6f}", str(int(gap_m <= .014))
        if (old[6], old[9]) != (smooth_hit[0], smooth_hit[2]):
            changes.append((old[:3], old[9], smooth_hit[2]))
        if old[6] and old[6] == smooth_hit[0]:
            differences.append((abs(float(old[7])-float(smooth_hit[1]))*1000, old[:3]))
        support[old[4], old[9], inside] += 1
        results.append(old[:3]+smooth_hit+[gap, inside])
    return results, changes, max(differences), support


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", type=Path, help="new output path")
    args = parser.parse_args()
    rows, changes, worst, support = check()
    if args.write:
        write_new(args.write, HEADER, rows)
    else:
        require(rows == read_csv(BASE/"crosscheck.csv", HEADER), "check mismatch")
    print("changes", changes, "worst mm", worst)
    print("held, order, within sigma", sorted(support.items()))


if __name__ == "__main__":
    main()
