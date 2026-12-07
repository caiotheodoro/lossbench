"""Download and hash-check the pinned public Phi GGUF for D030."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lossbench.vnext.pilot import MODEL_BYTES, MODEL_SHA256, STOP_BUDGETS  # noqa: E402

URL = (
    "https://huggingface.co/bartowski/microsoft_Phi-4-mini-instruct-GGUF/resolve/"
    "7ff82c2aaa4dde30121698a973765f39be5288c0/"
    "microsoft_Phi-4-mini-instruct-Q4_K_M.gguf"
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record", type=Path, required=True)
    args = parser.parse_args()
    started_wall = time.perf_counter()
    started_cpu = time.process_time()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pre_download_usage = shutil.disk_usage(args.out.parent)
    pre_download_record = {
        "schema_version": "vnext-hidden-predownload-disk-v1",
        "path": str(args.out.parent),
        "measured_at_monotonic_offset_seconds": time.perf_counter() - started_wall,
        "total_bytes": pre_download_usage.total,
        "used_bytes": pre_download_usage.used,
        "free_bytes": pre_download_usage.free,
        "required_free_bytes": 7 * 1024**3,
        "gate_pass": pre_download_usage.free >= 7 * 1024**3,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    predownload_path = args.record.with_name(args.record.stem + "_predownload_disk.json")
    predownload_path.write_text(json.dumps(pre_download_record, indent=2, sort_keys=True) + "\n")
    if not pre_download_record["gate_pass"]:
        record = {
            "schema_version": "vnext-hidden-download-v1",
            "url": URL,
            "path": str(args.out),
            "status": "failed",
            "error": "pre-download disk gate failed",
            "bytes_written_or_read": 0,
            "pre_download_disk_free_bytes": pre_download_usage.free,
            "pre_download_disk_gate_pass": False,
            "pre_download_disk_artifact": str(predownload_path),
            "sha256": None,
            "sha256_matches": False,
            "wall_seconds": time.perf_counter() - started_wall,
            "cpu_seconds": time.process_time() - started_cpu,
            "paid_api_usd": 0.0,
        }
        args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(json.dumps({"status": "failed", "error": record["error"]}, sort_keys=True))
        raise SystemExit(1)
    part = args.out.with_suffix(args.out.suffix + ".part")
    digest = hashlib.sha256()
    written = 0
    status = "downloaded"
    error = None
    try:
        if args.out.exists():
            written = args.out.stat().st_size
            with args.out.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(chunk)
            status = "already_present"
        else:
            with urllib.request.urlopen(URL, timeout=60) as response, part.open("wb") as handle:
                while True:
                    if (
                        time.perf_counter() - started_wall
                        > STOP_BUDGETS["max_download_wall_seconds"]
                    ):
                        raise TimeoutError("registered download wall cap exceeded")
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    digest.update(chunk)
                    handle.write(chunk)
                    written += len(chunk)
                handle.flush()
            if written != MODEL_BYTES:
                raise ValueError(f"download size {written} != registered {MODEL_BYTES}")
            part.rename(args.out)
    except (OSError, TimeoutError, ValueError, urllib.error.URLError) as exc:
        error = str(exc)
        status = "failed"
    actual = digest.hexdigest()
    hash_matches = actual == MODEL_SHA256
    if status != "failed" and not hash_matches:
        status = "failed"
        error = f"sha256 {actual} != registered {MODEL_SHA256}"
    record = {
        "schema_version": "vnext-hidden-download-v1",
        "url": URL,
        "path": str(args.out),
        "status": status,
        "error": error,
        "bytes_written_or_read": written,
        "pre_download_disk_free_bytes": pre_download_usage.free,
        "pre_download_disk_gate_pass": pre_download_record["gate_pass"],
        "pre_download_disk_artifact": str(predownload_path),
        "sha256": actual,
        "sha256_matches": hash_matches,
        "wall_seconds": time.perf_counter() - started_wall,
        "cpu_seconds": time.process_time() - started_cpu,
        "paid_api_usd": 0.0,
    }
    args.record.parent.mkdir(parents=True, exist_ok=True)
    args.record.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"status": status, "bytes": written, "sha256_matches": hash_matches}, sort_keys=True
        )
    )
    if status == "failed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
