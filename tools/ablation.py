#!/usr/bin/env python3
"""校验 D2、D3 去终态关键帧提案和可用的本地归档。"""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

from audit import FIVE, INPUTS


DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "research" / "001" / "ablation.json"
# 摘要覆盖排序键、紧凑分隔符和 UTF-8 编码的 historical 对象。
HISTORICAL_SHA256 = "228f4cc163709c0b99daca76c71fe703ef2388ee25d7213fa4b6f2d74b0b0e12"


def load_manifest(path):
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
        historical = manifest["historical"]
        proposal = manifest["proposal"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError("无法读取提案清单或清单结构无效") from exc

    if manifest.get("schema_version") != 1 or manifest.get("status") != "proposal_only":
        raise ValueError("清单类型或版本无效")
    frozen = json.dumps(historical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    if hashlib.sha256(frozen.encode("utf-8")).hexdigest() != HISTORICAL_SHA256:
        raise ValueError("历史配置或归档摘要已偏离冻结记录")
    if not isinstance(proposal, dict) or proposal.get("future_request_ceiling_including_failures") != 2:
        raise ValueError("提案配额无效")
    return historical, proposal.get("patch")


def build_pairs(historical, patch):
    request = historical["request"]
    terminal = {"type": "image", "role": "keyframe", "frame_index": -1, "input": "landing.png"}
    terminal_indices = [
        index
        for index, condition in enumerate(request["conditions"])
        if condition["role"] == "keyframe" and condition.get("frame_index") == -1
    ]
    if len(terminal_indices) != 1:
        raise ValueError("历史请求必须含唯一终态关键帧")
    index = terminal_indices[0]
    if request["conditions"][index] != terminal:
        raise ValueError("历史终态关键帧属性异常")
    if patch != [{"op": "remove", "path": f"/conditions/{index}", "old_value": terminal}]:
        raise ValueError("提案差分必须恰好移除一条终态关键帧")

    pairs = {}
    for take, settings in historical["takes"].items():
        baseline = {
            "request": dict(request, seed=settings["seed"]),
            "instance_memory": dict(
                historical["instance_memory"],
                name=settings["memory_name"],
                configured_sha256=settings["derived_memory_sha256"],
            ),
        }
        candidate = deepcopy(baseline)
        candidate["request"]["conditions"].pop(index)
        pairs[take] = {
            "baseline_raw_sha256": settings["raw_output_sha256"],
            "baseline": baseline,
            "candidate": candidate,
            "request_patch": patch,
        }
    return pairs


def inspect_files(directory, expected, paths=None):
    results = {}
    for name, digest in expected.items():
        result = {"expected_sha256": digest, "status": "not_checked"}
        results[name] = result
        if directory is None:
            continue
        path = directory / (paths.get(name, name) if paths else name)
        try:
            if not path.is_file():
                result["status"] = "unreadable" if path.exists() else "missing"
                continue
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    checksum.update(chunk)
        except OSError:
            result["status"] = "unreadable"
            continue
        actual = checksum.hexdigest()
        result["status"] = "verified" if actual == digest else "mismatch"
        result["actual_sha256"] = actual
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="提案清单")
    parser.add_argument("--root", type=Path, help="含 research 目录的授权快照")
    parser.add_argument("--archive-dir", type=Path, help="历史脚本、摘要清单与 D2、D3 回执所在目录")
    parser.add_argument("--input-dir", type=Path, help="冻结提示词、图像、视频和实例记忆所在目录")
    parser.add_argument("--baseline-dir", type=Path, help="历史原始输出 d2.mp4 和 d3.mp4 所在目录")
    parser.add_argument("--require-files", action="store_true", help="缺少任一归档、输入或对照片即退出失败")
    args = parser.parse_args()
    if args.root and (args.archive_dir or args.input_dir):
        parser.error("--root 与分开的归档或输入目录互斥")

    try:
        historical, patch = load_manifest(args.manifest)
        pairs = build_pairs(historical, patch)
    except ValueError as exc:
        print(f"离线预检失败，{exc}", file=sys.stderr)
        return 1

    raw_baselines = {
        f"{take.lower()}.mp4": settings["raw_output_sha256"]
        for take, settings in historical["takes"].items()
    }
    receipts = {"d2.json": "d2/job.json", "d3.json": "d3/job.json"}
    files = {
        "archives": inspect_files(
            args.root / FIVE if args.root else args.archive_dir,
            historical["archives_sha256"], receipts if args.root else None,
        ),
        "inputs": inspect_files(
            args.root or args.input_dir, historical["inputs_sha256"], INPUTS if args.root else None,
        ),
        "raw_baselines": inspect_files(args.baseline_dir, raw_baselines),
    }
    statuses = {result["status"] for group in files.values() for result in group.values()}
    all_files_verified = statuses == {"verified"}
    failed = bool(statuses & {"mismatch", "unreadable"}) or (args.require_files and not all_files_verified)
    report = {
        "status": "local_file_check_failed" if failed else "offline_preflight_passed",
        "configuration_verified": True,
        "historical_files_verified": all_files_verified,
        "strict_reproduction_verified": False,
        "missing_historical_runtime_revisions": list(historical["runtime_revision"]),
        "file_checks": files,
        "pairs": pairs,
        "generation_requests": 0,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
