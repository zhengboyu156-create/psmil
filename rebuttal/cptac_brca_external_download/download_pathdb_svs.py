#!/usr/bin/env python3
"""Resume-safe downloader for a locally verified TCIA PathDB SVS manifest.

The input manifest is local and must not be committed because it contains
slide/patient identifiers and direct image URLs. By default, download one
candidate as a transport preflight. Use --all only after the preflight file
passes OpenSlide and provenance checks.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import os
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

TIFF_HEADERS = (b"II*\x00", b"MM\x00*")


def safe_filename(value: str) -> str:
    name = Path(urlparse(value).path).name
    if not name or not name.lower().endswith(".svs"):
        raise ValueError("Manifest URL does not resolve to an SVS filename")
    if name in {".", ".."} or re.search(r"[<>:\"/\\|?*\x00-\x1f]", name):
        raise ValueError("Unsafe filename in manifest")
    return name


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def openslide_check(path: Path) -> tuple[int, int, int]:
    try:
        import openslide
    except ImportError as exc:
        raise RuntimeError("OpenSlide Python bindings are required for validation") from exc
    slide = openslide.OpenSlide(str(path))
    try:
        width, height = slide.dimensions
        levels = slide.level_count
        if width <= 0 or height <= 0 or levels <= 0:
            raise RuntimeError("OpenSlide returned invalid dimensions or level count")
        slide.read_region((0, 0), 0, (min(256, width), min(256, height)))
        return width, height, levels
    finally:
        slide.close()


def download_one(row: dict[str, str], out_dir: Path, retries: int) -> dict[str, str]:
    url = row.get("image_url", "").strip()
    if not url.startswith("https://pathdb.cancerimagingarchive.net/"):
        raise ValueError("Only verified TCIA PathDB HTTPS URLs are accepted")
    name = safe_filename(url)
    final_path = out_dir / name
    part_path = out_dir / (name + ".part")
    known_size = int(row["size_bytes"]) if row.get("size_bytes", "").strip().isdigit() else None

    if final_path.exists():
        if known_size is None or final_path.stat().st_size != known_size:
            raise RuntimeError("Existing file is not proven complete")
        with final_path.open("rb") as stream:
            if stream.read(4) not in TIFF_HEADERS:
                raise RuntimeError("Existing file is not a TIFF/SVS")
        width, height, levels = openslide_check(final_path)
        return {"status": "validated_existing", "bytes": str(known_size),
                "sha256": file_sha256(final_path), "width": str(width), "height": str(height),
                "levels": str(levels)}

    expected_total = known_size
    last_error = "unknown"
    for attempt in range(1, retries + 1):
        offset = part_path.stat().st_size if part_path.exists() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(20, 120)) as response:
                if offset and response.status_code != 206:
                    raise RuntimeError("Server did not honor resume Range; partial file preserved")
                if response.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP status {response.status_code}")
                content_range = response.headers.get("Content-Range", "")
                if response.status_code == 206:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if not match or int(match.group(1)) != offset:
                        raise RuntimeError("Invalid Content-Range; partial file preserved")
                    total = int(match.group(3))
                    if expected_total is not None and total != expected_total:
                        raise RuntimeError("Remote size changed from manifest evidence")
                    expected_total = total
                elif offset:
                    raise RuntimeError("Refusing to append a non-Range response")
                elif response.headers.get("Content-Length", "").isdigit():
                    expected_total = int(response.headers["Content-Length"])

                mode = "ab" if offset else "wb"
                with part_path.open(mode) as stream:
                    for block in response.iter_content(chunk_size=1024 * 1024):
                        if block:
                            stream.write(block)

            actual = part_path.stat().st_size
            if expected_total is None or actual != expected_total:
                raise RuntimeError(f"Incomplete file: {actual} of {expected_total} bytes")
            with part_path.open("rb") as stream:
                if stream.read(4) not in TIFF_HEADERS:
                    raise RuntimeError("Downloaded file lacks a TIFF/SVS header")
            width, height, levels = openslide_check(part_path)
            digest = file_sha256(part_path)
            os.replace(part_path, final_path)
            return {"status": "validated_download", "bytes": str(actual),
                    "sha256": digest, "width": str(width), "height": str(height),
                    "levels": str(levels)}
        except Exception as exc:  # preserve .part and resume from its current size
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(min(2 ** attempt, 12))
    return {"status": "failed",
            "bytes": str(part_path.stat().st_size if part_path.exists() else 0),
            "error": last_error}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path,
                        help="Local cptac_brca_manifest.csv. Do not commit this file.")
    parser.add_argument("--output", type=Path, default=Path(r"E:\cptac\svs"))
    parser.add_argument("--all", action="store_true",
                        help="Download all included rows after a validated one-file preflight")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.workers <= 3:
        parser.error("--workers must be between 1 and 3")
    args.output.mkdir(parents=True, exist_ok=True)
    with args.manifest.open(newline="", encoding="utf-8-sig") as stream:
        rows = [row for row in csv.DictReader(stream)
                if row.get("include", "").lower() == "true" and row.get("image_url")]
    if not rows:
        parser.error("Manifest contains no included rows with image_url")

    selected = rows if args.all else rows[:1]
    results: list[dict[str, str]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        future_map = {pool.submit(download_one, row, args.output, args.retries): row for row in selected}
        for future in concurrent.futures.as_completed(future_map):
            result = future.result()
            results.append(result)
            print(f"{result['status']} bytes={result.get('bytes', '0')}", flush=True)

    status_path = args.output / "download_status_local.csv"
    with status_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in results for k in r}))
        writer.writeheader()
        writer.writerows(results)
    return 0 if all(r["status"].startswith("validated_") for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
