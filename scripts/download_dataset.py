"""
Download all CDR files from Harvard Dataverse
==============================================
Dataset: Telecom Italia Big Data Challenge 2014
DOI    : doi:10.7910/DVN/EGZHFV

Usage:
    python scripts/download_dataset.py
    python scripts/download_dataset.py --output-dir data/raw --workers 3
"""

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from tqdm import tqdm

DATAVERSE_BASE = "https://dataverse.harvard.edu"
PERSISTENT_ID = "doi:10.7910/DVN/EGZHFV"
METADATA_URL = f"{DATAVERSE_BASE}/api/datasets/:persistentId/?persistentId={PERSISTENT_ID}"
DOWNLOAD_URL = f"{DATAVERSE_BASE}/api/access/datafile"

CHUNK_SIZE = 1024 * 1024   # 1 MB chunks
MAX_RETRIES = 3
RETRY_DELAY = 5            # seconds between retries


def fetch_file_list() -> list[dict]:
    """Fetch file metadata from Dataverse API."""
    print("Fetching file list from Dataverse API...")
    resp = requests.get(METADATA_URL, timeout=30)
    resp.raise_for_status()

    data = resp.json()
    files = data["data"]["latestVersion"]["files"]

    result = [
        {
            "id": f["dataFile"]["id"],
            "filename": f["dataFile"]["filename"],
            "size": f["dataFile"]["filesize"],
        }
        for f in files
    ]
    result.sort(key=lambda x: x["filename"])
    print(f"Found {len(result)} files.")
    return result


def download_file(file_info: dict, output_dir: Path) -> tuple[str, bool, str]:
    """
    Download a single file with resume support and retry logic.
    Returns (filename, success, message).
    """
    filename = file_info["filename"]
    file_id = file_info["id"]
    expected_size = file_info["size"]
    dest = output_dir / filename

    # Skip if already fully downloaded
    if dest.exists() and dest.stat().st_size == expected_size:
        return filename, True, "already exists (skipped)"

    url = f"{DOWNLOAD_URL}/{file_id}"

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            # Resume support: send Range header if partial file exists
            headers = {}
            downloaded = 0
            if dest.exists():
                downloaded = dest.stat().st_size
                headers["Range"] = f"bytes={downloaded}-"

            resp = requests.get(url, headers=headers, stream=True, timeout=60)

            # 416 = range not satisfiable → file already complete
            if resp.status_code == 416:
                return filename, True, "already complete"

            resp.raise_for_status()

            mode = "ab" if downloaded > 0 else "wb"
            total = expected_size

            with open(dest, mode) as f:
                with tqdm(
                    total=total,
                    initial=downloaded,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    desc=filename,
                    leave=False,
                ) as bar:
                    for chunk in resp.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))

            # Verify size after download
            actual_size = dest.stat().st_size
            if actual_size != expected_size:
                return filename, False, f"size mismatch: got {actual_size}, expected {expected_size}"

            return filename, True, "downloaded"

        except requests.RequestException as e:
            if attempt < MAX_RETRIES:
                print(f"\n  [{filename}] Attempt {attempt} failed: {e}. Retrying in {RETRY_DELAY}s...")
                time.sleep(RETRY_DELAY)
            else:
                return filename, False, f"failed after {MAX_RETRIES} attempts: {e}"

    return filename, False, "unknown error"


def main():
    parser = argparse.ArgumentParser(description="Download Telecom Italia CDR dataset")
    parser.add_argument(
        "--output-dir",
        default="data/raw",
        help="Directory to save files (default: data/raw)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=2,
        help="Parallel download workers (default: 2, max recommended: 3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="List files without downloading",
    )
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = fetch_file_list()

    total_bytes = sum(f["size"] for f in files)
    print(f"Total size: {total_bytes / 1024**3:.1f} GB")
    print(f"Output dir: {output_dir.resolve()}")

    if args.dry_run:
        print("\nFiles to download:")
        for f in files:
            status = "EXISTS" if (output_dir / f["filename"]).exists() else "MISSING"
            print(f"  [{status}] {f['filename']}  ({f['size'] / 1024**2:.0f} MB)")
        return

    print(f"\nStarting download with {args.workers} worker(s)...\n")

    results = {"ok": [], "skip": [], "fail": []}

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(download_file, f, output_dir): f["filename"]
            for f in files
        }
        for future in as_completed(futures):
            filename, success, msg = future.result()
            if not success:
                results["fail"].append(filename)
                print(f"  FAIL  {filename}: {msg}")
            elif "skipped" in msg or "already" in msg:
                results["skip"].append(filename)
                print(f"  SKIP  {filename}")
            else:
                results["ok"].append(filename)
                print(f"  OK    {filename}")

    print(f"\n{'='*50}")
    print(f"Downloaded : {len(results['ok'])}")
    print(f"Skipped    : {len(results['skip'])}")
    print(f"Failed     : {len(results['fail'])}")

    if results["fail"]:
        print("\nFailed files:")
        for f in results["fail"]:
            print(f"  - {f}")
        sys.exit(1)


if __name__ == "__main__":
    main()
