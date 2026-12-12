from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any


DEFAULT_BASE_URL = "https://huggingface.co/datasets/QCRI/M2CQA/resolve/main/"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_unique_image_paths(jsonl_paths: list[Path]) -> list[str]:
    images: set[str] = set()
    for jsonl_path in jsonl_paths:
        with jsonl_path.open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                images.add(str(row["image_path"]))
    return sorted(images)


def safe_relative_path(raw_path: str) -> Path:
    parsed = PurePosixPath(raw_path)
    if parsed.is_absolute() or ".." in parsed.parts:
        raise ValueError(f"unsafe image path: {raw_path}")
    if not parsed.parts or parsed.parts[0] != "images":
        raise ValueError(f"M2CQA image path must start with images/: {raw_path}")
    return Path(*parsed.parts)


def image_url(base_url: str, relative_path: str) -> str:
    safe_path = safe_relative_path(relative_path)
    quoted = "/".join(urllib.parse.quote(part) for part in safe_path.parts)
    return urllib.parse.urljoin(base_url.rstrip("/") + "/", quoted)


def download_one(
    relative_path: str,
    output_root: Path,
    base_url: str,
    retries: int,
    timeout: float,
) -> dict[str, Any]:
    destination = output_root / safe_relative_path(relative_path)
    if destination.is_file() and destination.stat().st_size > 0:
        return {
            "image_path": relative_path,
            "status": "existing",
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
        }
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_suffix(destination.suffix + ".part")
    url = image_url(base_url, relative_path)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "AAAI27-M2CQA/1.0"})
            with urllib.request.urlopen(request, timeout=timeout) as response, part.open("wb") as handle:
                while chunk := response.read(1024 * 1024):
                    handle.write(chunk)
            if part.stat().st_size == 0:
                raise OSError("downloaded image is empty")
            os.replace(part, destination)
            return {
                "image_path": relative_path,
                "status": "downloaded",
                "bytes": destination.stat().st_size,
                "sha256": sha256_file(destination),
            }
        except Exception as exc:  # noqa: BLE001 - each failure is recorded in the manifest.
            last_error = f"{type(exc).__name__}: {exc}"
            if part.exists():
                part.unlink()
            if attempt < retries:
                time.sleep(2**attempt)
    return {"image_path": relative_path, "status": "failed", "error": last_error}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jsonl", type=Path, action="append", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()

    images = load_unique_image_paths(args.jsonl)
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [
            executor.submit(
                download_one,
                image_path,
                args.output_root,
                args.base_url,
                args.retries,
                args.timeout,
            )
            for image_path in images
        ]
        records = [future.result() for future in concurrent.futures.as_completed(futures)]
    records.sort(key=lambda record: record["image_path"])
    counts: dict[str, int] = {}
    for record in records:
        counts[record["status"]] = counts.get(record["status"], 0) + 1
    manifest = {
        "schema": "m2cqa_open_image_download_v1",
        "source_jsonl": [str(path) for path in args.jsonl],
        "base_url": args.base_url,
        "output_root": str(args.output_root),
        "requested_images": len(images),
        "status_counts": counts,
        "records": records,
    }
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({key: value for key, value in manifest.items() if key != "records"}, indent=2))
    if counts.get("failed", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
