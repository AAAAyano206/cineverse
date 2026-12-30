#!/usr/bin/env python3
"""Audit the five-route media and run receipts from a local historical snapshot."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


CANDIDATES = tuple(f"{route}{i}" for route in "abcde" for i in range(1, 4))
SEEDS = (810421, 810422, 810423)
FIVE = Path("research/2026-12-30-five")
FUSION = Path("research/2026-12-30-fusion")
REFRAME = Path("research/2026-12-29-reframe")
COUPLED = Path("research/2026-12-29-coupled")
INPUTS = {
    "00202.jpg": FIVE / "00202.jpg",
    "00996.jpg": FIVE / "00996.jpg",
    "hero.png": COUPLED / "inputs/hero.png",
    "landing.png": COUPLED / "inputs/landing.png",
    "memory.json": FUSION / "memory.json",
    "prompt.txt": FIVE / "prompt.txt",
    "street.mp4": FIVE / "street.mp4",
    "union.mp4": FUSION / "union.mp4",
}


def read_json(path):
    return json.loads(path.read_bytes()) if path.is_file() else None


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ordered_hash(hashes):
    return hashlib.sha256("\n".join(hashes).encode("ascii")).hexdigest()


def run(*args):
    return subprocess.run(
        args, capture_output=True, check=True, text=True, timeout=90
    ).stdout


def probe(path, *args):
    return json.loads(run(
        "ffprobe", "-v", "error", "-protocol_whitelist", "file", "-of", "json", *args, str(path),
    ))


def media(path, expected_hash=None, *, count=None, fps=None, size=None, compare=False):
    if not path.is_file():
        return {"status": "missing"}, [], [], []
    digest = file_hash(path)
    data = {"sha256": digest, "archive_sha256_matches": digest == expected_hash if expected_hash else None}
    try:
        info = probe(
            path, "-show_streams", "-show_frames", "-show_format", "-show_entries",
            "stream=codec_type,width,height,avg_frame_rate,time_base,duration_ts:"
            "frame=media_type,pts,duration,pkt_duration:format=duration",
        )
        videos = [stream for stream in info["streams"] if stream["codec_type"] == "video"]
        stream, = videos
        frames = [frame for frame in info["frames"] if frame["media_type"] == "video"]
        time_base = Fraction(stream["time_base"])
        pts = [int(frame["pts"]) * time_base for frame in frames]
        rate = Fraction(stream["avg_frame_rate"])
        step = 1 / Fraction(fps or rate)
        duration = int(stream["duration_ts"]) * time_base
        container_duration = Fraction(info["format"]["duration"])
        last_duration = frames[-1].get("duration", frames[-1].get("pkt_duration"))
        cadence = all(timestamp == i * step for i, timestamp in enumerate(pts))
        shape = [int(stream["width"]), int(stream["height"])]
        kinds = [stream["codec_type"] for stream in info["streams"]]
        data.update(
            status="decoded",
            size=shape,
            frames=len(pts),
            frame_index_range=[0, len(pts) - 1],
            video_rate=str(rate),
            time_base=str(time_base),
            first_pts_seconds=str(pts[0]),
            last_pts_seconds=str(pts[-1]),
            duration_seconds=str(duration),
            container_duration_seconds=str(container_duration),
            last_frame_duration_seconds=str(int(last_duration) * time_base) if last_duration else None,
            nominal_frame_step_seconds=str(step),
            pts_zero_based_uniform=cadence,
            pts_strictly_increasing=all(a < b for a, b in zip(pts, pts[1:])),
            video_only=kinds == ["video"],
        )
        if fps is not None:
            data["media_contract"] = (
                kinds == ["video"] and cadence and duration == container_duration == count * step
                and rate == fps and len(pts) == count and shape == list(size)
                and bool(last_duration) and int(last_duration) * time_base == step
            )
        if not compare:
            return data, pts, [], []
        packets = probe(
            path, "-select_streams", "v:0", "-show_packets", "-show_data_hash", "sha256",
            "-show_entries", "packet=data_hash",
        )
        packet_hashes = [packet["data_hash"] for packet in packets["packets"]]
        decoded = run(
            "ffmpeg", "-v", "error", "-xerror", "-nostdin", "-threads", "2",
            "-protocol_whitelist", "file", "-i", str(path), "-map", "0:v:0",
            "-an", "-fps_mode", "passthrough", "-c:v", "rawvideo", "-threads", "1",
            "-f", "framehash", "-hash", "sha256", "-",
        )
        frame_hashes = [
            line.rsplit(",", 1)[1].strip() for line in decoded.splitlines() if line and not line.startswith("#")
        ]
        data.update(
            packet_count=len(packet_hashes),
            pixel_hash_count=len(frame_hashes),
            unique_decoded_frames=len(set(frame_hashes)),
            ordered_decoded_sha256=ordered_hash(frame_hashes),
            ordered_video_packets_sha256=ordered_hash(packet_hashes),
        )
        return data, pts, packet_hashes, frame_hashes
    except (KeyError, ValueError, TypeError, IndexError, subprocess.SubprocessError):
        data["status"] = "decode_failed"
        return data, [], [], []


def pair(root, directory, expected, count, fps, size):
    normal, pts, packets, frames = media(
        root / directory / "normal.mp4", expected.get("normal"),
        count=count, fps=fps, size=size, compare=True,
    )
    slow, slow_pts, slow_packets, slow_frames = media(
        root / directory / "slow.mp4", expected.get("slow"),
        count=count, fps=Fraction(fps, 5), size=size, compare=True,
    )
    if normal["status"] != "decoded" or slow["status"] != "decoded":
        return {"status": "incomplete", "normal": normal, "slow": slow}
    timing = len(pts) == count and [p * 5 for p in pts] == slow_pts
    packet_match = len(packets) == count and packets == slow_packets
    pixels_match = len(frames) == count and frames == slow_frames
    verified = timing and packet_match and pixels_match and all(
        item["media_contract"] and item["archive_sha256_matches"] is not False
        for item in (normal, slow)
    )
    return {
        "status": "verified" if verified else "mismatch",
        "normal": normal,
        "slow": slow,
        "all_presentation_times_scaled_by_five": timing,
        "same_ordered_packet_payloads": packet_match,
        "same_ordered_decoded_pixels": pixels_match,
    }


def input_hashes(root):
    manifest = root / FIVE / "inputs.sha256"
    hashes = {}
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            if len(digest) == 64 and all(char in "0123456789abcdef" for char in digest):
                hashes[Path(name.lstrip("*")).name] = digest
    checks = {}
    for name, relative in INPUTS.items():
        path = root / relative
        # The photo references were not distributed. An auditor may supply local copies.
        actual = file_hash(path) if path.is_file() else None
        expected = hashes.get(name)
        status = "missing_file" if actual is None else "missing_digest"
        if actual and expected:
            status = "match" if actual == expected else "mismatch"
        checks[name] = {"status": status, "expected_sha256": expected, "observed_sha256": actual}
    return checks


def history(root):
    rows = {name: read_json(root / FIVE / name / "job.json") for name in CANDIDATES}
    success = {
        name: row for name, row in rows.items()
        if row and row.get("name") == name and row.get("status") == "completed" and row.get("rc") == 0
    }
    pairings = []
    for index, seed in enumerate(SEEDS, 1):
        names = [f"{route}{index}" for route in "abcde"]
        matching = [name for name in names if name in success and success[name].get("seed") == seed]
        pairings.append({"seed": seed, "matching_candidates": matching, "complete": matching == names})
    route_args = {}
    for route in "abcde":
        candidates = [success.get(f"{route}{i}") for i in range(1, 4)]
        route_args[route] = all(candidates) and all(
            row["args"] == candidates[0]["args"] for row in candidates
        )
    failed = read_json(root / FIVE / "preflight.json")
    result = {
        "successful_receipts": len(success),
        "missing_or_unsuccessful_receipts": [name for name in CANDIDATES if name not in success],
        "seed_pairings": pairings,
        "full_is_unpaired_historical_control": True,
        "same_reported_model_for_all_candidates": len(success) == len(CANDIDATES) and len({
            row["model"] for row in success.values()
        }) == 1,
        "same_recorded_arguments_within_each_route": route_args,
        "raw_receipts_with_1344x768": sum(row.get("size") == "1344x768" for row in success.values()),
        "reported_raw_duration_seconds": sorted({float(row["seconds"]) for row in success.values()}),
        "raw_frame_count_inferred_at_24_fps": sorted({
            round(Fraction(row["seconds"]) * 24) for row in success.values()
        }),
        "raw_frame_evidence": "inferred_from_receipt_duration_at_24_fps",
        "success_elapsed_seconds_sum": sum(row["elapsed"] for row in success.values()),
    }
    if failed is None:
        result["historical_budget"] = {"status": "preflight_missing"}
        return result
    failed_names = {row["name"] for row in failed}
    failed_services = sum(bool(row.get("id")) for row in failed)
    failed_denoising = sum(row.get("denoising_started") is True for row in failed)
    result["historical_budget"] = {
        "status": "complete" if len(success) == len(CANDIDATES) else "incomplete",
        "client_calls": len(success) + len(failed),
        "service_tasks": len(success) + failed_services,
        "entered_denoising": len(success) + failed_denoising,
        "failed_during_denoising": failed_denoising,
        "failed_in_text_encoding": sum(row.get("stage") == "text encoding" for row in failed),
        "failed_without_service_task": len(failed) - failed_services,
        "completed_candidates": len(success),
        "first_attempt_successes": len(success.keys() - failed_names),
        "first_attempt_success_candidates": sorted(success.keys() - failed_names),
        "recovered_candidates": sorted(success.keys() & failed_names),
        "failed_attempts_match_successful_seed": all(
            row["name"] in success and row["seed"] == success[row["name"]]["seed"] for row in failed
        ),
        "revised_service_task_limit": 18,
        "revised_denoising_entry_limit": 15,
        "service_task_overrun": max(0, len(success) + failed_services - 18),
        "denoising_entry_overrun": max(0, len(success) + failed_denoising - 15),
    }
    return result


def audit(root):
    five_pairs = read_json(root / FIVE / "pairs.json") or {}
    fusion_pairs = read_json(root / FUSION / "pairs.json") or {}
    jobs = [
        (name, FIVE / name, five_pairs.get(name, {}), 96, 24, (1344, 768))
        for name in CANDIDATES
    ]
    jobs.extend([
        ("full", REFRAME / "full", {}, 96, 24, (1344, 768)),
        ("union30", FUSION / "union30", fusion_pairs.get("union30", {}), 480, 120, (1536, 864)),
    ])
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {
            name: pool.submit(pair, root, directory, expected, count, fps, size)
            for name, directory, expected, count, fps, size in jobs
        }
        pairs = {name: future.result() for name, future in futures.items()}
    inputs = input_hashes(root)
    guides = {}
    guide_times = {}
    for name in ("union.mp4", "street.mp4"):
        guides[name], guide_times[name], _, _ = media(
            root / INPUTS[name], inputs[name]["expected_sha256"],
            count=96, fps=24, size=(1024, 576),
        )
    guide_clocks_match = None
    if all(guide_times.values()):
        guide_clocks_match = guide_times["union.mp4"] == guide_times["street.mp4"]
    union_normal = pairs["union30"]["normal"]
    guide_matches_preview_clock = None
    if union_normal.get("media_contract") and guide_times["union.mp4"]:
        expected = [Fraction(i, 120) for i in range(0, union_normal["frames"], 5)]
        guide_matches_preview_clock = guide_times["union.mp4"] == expected
    return {
        "schema_version": 1,
        "summary": {
            "pairs_expected": len(jobs),
            "pairs_verified": sum(result["status"] == "verified" for result in pairs.values()),
            "archive_pair_file_hashes_matched": sum(
                result[role].get("archive_sha256_matches") is True
                for result in pairs.values() for role in ("normal", "slow")
            ),
            "matched_input_hashes": sum(item["status"] == "match" for item in inputs.values()),
        },
        "pairs": pairs,
        "input_hashes": inputs,
        "guides": guides,
        "guide_presentation_timestamps_match": guide_clocks_match,
        "union_guide_pts_match_every_fifth_union30_frame": guide_matches_preview_clock,
        "history": history(root),
        "evidence_limits": [
            "The 107 raw frames are inferred from the job receipts. "
            "The 96 delivered frames can be decoded independently.",
            "Raw candidate video bytes and the complete prefix-to-export link were outside this audit.",
            "The archive records E compositing before export. "
            "The exported pairs cannot test its original generation frames.",
            "The published pair manifests cover A1–E3 and Union30. "
            "Full has observed container hashes and pair equivalence.",
            "The photo input hashes are checked only when local copies are supplied.",
            "The guide comparison verifies the observed clocks. "
            "The guide-to-preview video content linkage was outside this audit.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Local archive checkout containing research/")
    parser.add_argument("--output", type=Path, help="Write JSON here instead of standard output")
    args = parser.parse_args()
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        parser.exit(2, "ffmpeg and ffprobe are required.\n")
    try:
        report = audit(args.root.resolve())
        output = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
        if args.output is None:
            print(output, end="")
        else:
            args.output.write_text(output, encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError):
        parser.exit(2, "Could not read the local snapshot or write the audit report.\n")
    inputs = report["input_hashes"]
    required_inputs = INPUTS.keys() - {"00202.jpg", "00996.jpg"}
    verified = (
        all(pair["status"] == "verified" for pair in report["pairs"].values())
        and report["summary"]["archive_pair_file_hashes_matched"] == 32
        and all(inputs[name]["status"] == "match" for name in required_inputs)
        and all(item["status"] != "mismatch" for item in inputs.values())
        and all(guide.get("media_contract") for guide in report["guides"].values())
        and report["guide_presentation_timestamps_match"]
        and report["union_guide_pts_match_every_fifth_union30_frame"]
        and report["history"]["same_reported_model_for_all_candidates"]
        and all(report["history"]["same_recorded_arguments_within_each_route"].values())
        and report["history"]["historical_budget"]["status"] == "complete"
        and all(pairing["complete"] for pairing in report["history"]["seed_pairings"])
    )
    return 0 if verified else 1


if __name__ == "__main__":
    raise SystemExit(main())
