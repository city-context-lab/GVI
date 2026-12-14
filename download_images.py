#!/usr/bin/env python3
"""Download CMU grid images from Google Drive using the local manifest."""

from __future__ import annotations

import argparse
import random
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

MANIFEST = Path(__file__).resolve().parent / "images_manifest.tsv"
OUT_DIR = Path(__file__).resolve().parent / "images"
UA = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36"
)
print_lock = threading.Lock()


def is_valid_jpeg(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1000:
        return False
    with path.open("rb") as f:
        return f.read(3) == b"\xff\xd8\xff"


def fetch(file_id: str) -> bytes:
    urls = [
        f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t",
        f"https://drive.google.com/uc?export=download&id={file_id}&confirm=t",
    ]
    last_err: Exception | None = None
    for url in urls:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            if data.startswith(b"\xff\xd8\xff"):
                return data
            last_err = RuntimeError("non-jpeg response (quota/html?)")
        except Exception as exc:  # noqa: BLE001
            last_err = exc
    raise RuntimeError(str(last_err))


def download_one(file_id: str, name: str, max_retries: int) -> str:
    dest = OUT_DIR / name
    if is_valid_jpeg(dest):
        return "skip"
    for attempt in range(1, max_retries + 1):
        try:
            data = fetch(file_id)
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return "ok"
        except Exception as exc:  # noqa: BLE001
            if attempt == max_retries:
                with print_lock:
                    print(f"FAILED {name}: {exc}", flush=True)
                return "fail"
            time.sleep(min(45.0, (2 ** attempt) + random.uniform(0.3, 1.2)))
    return "fail"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--max-retries", type=int, default=6)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = [line.strip().split("\t") for line in MANIFEST.read_text().splitlines() if line.strip()]
    total = len(rows)
    counts = {"ok": 0, "skip": 0, "fail": 0}
    done = 0

    print(f"manifest={total} workers={args.workers} out={OUT_DIR}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(download_one, file_id, name, args.max_retries): name
            for file_id, name in rows
        }
        for fut in as_completed(futures):
            status = fut.result()
            counts[status] += 1
            done += 1
            if done % 100 == 0 or done == total:
                print(
                    f"[{done}/{total}] ok={counts['ok']} skip={counts['skip']} fail={counts['fail']}",
                    flush=True,
                )

    print(
        f"DONE ok={counts['ok']} skip={counts['skip']} fail={counts['fail']} total={total}",
        flush=True,
    )


if __name__ == "__main__":
    main()
