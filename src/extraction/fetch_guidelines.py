"""
src/extraction/fetch_guidelines.py
────────────────────────────────────
Download state AI guideline PDFs from URLs in state_metadata.csv.

What this does:
  - Reads URLs from state_metadata.csv
  - Downloads each PDF to data/raw/<STATE_ABBR>.pdf
  - Handles redirects, retries, and non-PDF responses
  - Logs download status to data/raw/download_log.csv

Important notes:
  - Some state DoE websites block scrapers. If a download fails,
    the script logs the URL so you can download manually.
  - Some states publish HTML pages, not PDFs. The script detects
    this and flags for manual handling.
  - Run with --verify to check all existing PDFs are valid.

Usage:
  python src/extraction/fetch_guidelines.py
  python src/extraction/fetch_guidelines.py --state CA
  python src/extraction/fetch_guidelines.py --verify
"""

import argparse
import time
import logging
from pathlib import Path

import pandas as pd
import requests
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import DATA_RAW, STATE_METADATA

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger(__name__)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (compatible; K12AIGovernanceResearch/1.0; "
        "academic research; mailto:anukumar@uw.edu)"
    )
}
TIMEOUT = 30
MAX_RETRIES = 3
RETRY_DELAY = 2  # seconds


def download_pdf(url: str, dest: Path) -> dict:
    """
    Download a PDF from url to dest.
    Returns status dict with keys: success, status_code, content_type, error, file_size
    """
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = requests.get(url, headers=HEADERS, timeout=TIMEOUT,
                                    allow_redirects=True, stream=True)
            content_type = response.headers.get("Content-Type", "")
            status_code = response.status_code

            if status_code != 200:
                return {
                    "success": False,
                    "status_code": status_code,
                    "content_type": content_type,
                    "error": f"HTTP {status_code}",
                    "file_size": 0,
                }

            # Check if it's actually a PDF
            is_pdf = (
                "application/pdf" in content_type
                or url.lower().endswith(".pdf")
                or response.content[:4] == b"%PDF"
            )

            if not is_pdf:
                return {
                    "success": False,
                    "status_code": status_code,
                    "content_type": content_type,
                    "error": f"Not a PDF (Content-Type: {content_type}). Manual download needed.",
                    "file_size": 0,
                }

            # Write to file
            dest.write_bytes(response.content)
            file_size = dest.stat().st_size

            if file_size < 1000:
                dest.unlink()
                return {
                    "success": False,
                    "status_code": status_code,
                    "content_type": content_type,
                    "error": f"File too small ({file_size} bytes) — likely an error page",
                    "file_size": file_size,
                }

            return {
                "success": True,
                "status_code": status_code,
                "content_type": content_type,
                "error": "",
                "file_size": file_size,
            }

        except requests.exceptions.Timeout:
            if attempt < MAX_RETRIES:
                log.warning(f"Timeout on attempt {attempt}, retrying...")
                time.sleep(RETRY_DELAY * attempt)
            else:
                return {"success": False, "status_code": 0,
                        "content_type": "", "error": "Timeout after retries", "file_size": 0}

        except Exception as e:
            return {"success": False, "status_code": 0,
                    "content_type": "", "error": str(e), "file_size": 0}


def verify_pdf(path: Path) -> bool:
    """Check that a file is a valid PDF by reading its header."""
    try:
        with open(path, "rb") as f:
            header = f.read(4)
        return header == b"%PDF"
    except Exception:
        return False


def run_downloads(state_filter: str | None = None, verify_only: bool = False):
    metadata = pd.read_csv(STATE_METADATA)

    if state_filter:
        metadata = metadata[metadata["abbreviation"] == state_filter]

    results = []

    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Downloading"):
        abbr = row["abbreviation"]
        url = row.get("url", "")
        dest = DATA_RAW / f"{abbr}.pdf"

        # Verify mode
        if verify_only:
            if dest.exists():
                valid = verify_pdf(dest)
                status = "valid" if valid else "corrupt"
            else:
                status = "missing"
            print(f"  {abbr}: {status}" + (f" ({dest.stat().st_size:,} bytes)" if dest.exists() else ""))
            results.append({"state": abbr, "status": status, "path": str(dest)})
            continue

        # Skip if already downloaded and valid
        if dest.exists() and verify_pdf(dest):
            size = dest.stat().st_size
            print(f"  [SKIP] {abbr}: already exists ({size:,} bytes)")
            results.append({"state": abbr, "url": url, "success": True,
                            "error": "already exists", "file_size": size})
            continue

        if not url or pd.isna(url):
            print(f"  [SKIP] {abbr}: no URL in metadata")
            results.append({"state": abbr, "url": "", "success": False,
                            "error": "no URL", "file_size": 0})
            continue

        result = download_pdf(url, dest)
        result["state"] = abbr
        result["url"] = url

        if result["success"]:
            print(f"  [OK]   {abbr}: {result['file_size']:,} bytes")
        else:
            print(f"  [FAIL] {abbr}: {result['error']}")
            print(f"         Manual download: {url}")

        results.append(result)
        time.sleep(0.5)  # polite delay

    # Save log
    log_path = DATA_RAW / "download_log.csv"
    pd.DataFrame(results).to_csv(log_path, index=False)

    if not verify_only:
        succeeded = sum(1 for r in results if r.get("success"))
        failed = [r for r in results if not r.get("success")]
        print(f"\nDownloaded: {succeeded}/{len(results)}")
        if failed:
            print("\nFailed — download these manually:")
            for r in failed:
                print(f"  {r['state']}: {r.get('url', 'no URL')}")
                print(f"    Reason: {r.get('error', '')}")
        print(f"\nDownload log saved to {log_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--state", type=str, default=None)
    parser.add_argument("--verify", action="store_true",
                        help="Verify existing PDFs without downloading")
    args = parser.parse_args()
    run_downloads(state_filter=args.state, verify_only=args.verify)
