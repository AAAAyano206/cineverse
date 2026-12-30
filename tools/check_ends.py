"""Check hand-labelled visible ends against the camera curve, without video inference."""
import argparse
import csv
import hashlib
from pathlib import Path

EVIDENCE = Path(__file__).resolve().parents[1] / "research/001"
SEALED = {
    "sealed.md": "3da2236ff4af47881c083e3fbfac80a28c330fcaf3217a9772ead1805db2bf5b",
    "supplement.md": "b195f18f95dfc52dc923ed7ad362cec7fa59375d92ebaa8731369567b325f687",
    "key.json": "115dc7d0fc367d86c64201d8063d9cec77e582bfe47f0b8a4b1e8b4c89bc6659",
    "ends.csv": "f3df1a74bec293a8dc7152fa8f7d85a322a2e8b3cd66bfefdb87802787c862de",
}


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def compare(cosine, label):
    # Side-on views are ambiguous. This guard band is a diagnostic convention.
    if abs(cosine) <= 0.1 or label == "unknown":
        return "unknown"
    expected = "front" if cosine > 0 else "rear"
    return "match" if label == expected else "conflict"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, default=EVIDENCE / "references.csv")
    parser.add_argument("--require-compatible", action="store_true")
    args = parser.parse_args()
    for filename, digest in SEALED.items():
        if hashlib.sha256((EVIDENCE / filename).read_bytes()).hexdigest() != digest:
            parser.error(f"frozen evidence changed: {filename}")
    curve = {int(row["F"]): float(row["front_cos"]) for row in read(EVIDENCE / "motion.csv") if row["F"]}
    records = read(args.labels)
    if [(x["source"], x["guide_frame"]) for x in records] != [("hero.png", "0"), ("landing.png", "95")]:
        parser.error("expected the two ordered reference observations for this shot")
    verdicts = []
    for record in records:
        frame, label = int(record["guide_frame"]), record["near_end"]
        if label not in {"front", "rear", "unknown"}:
            parser.error("expected front, rear or unknown")
        score = curve[frame]
        state = compare(score, label)
        print(f"{record['source']} F{frame} {score:+.4f} {label} {state}")
        verdicts.append(state)
    if args.require_compatible:
        return int(verdicts != ["match", "match"])
    if verdicts != ["match", "conflict"]:
        parser.error("historical conflict was not reproduced")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
