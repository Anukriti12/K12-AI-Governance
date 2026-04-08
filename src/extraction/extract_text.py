"""
src/extraction/extract_text.py
Extract clean plain text from state AI guideline PDFs.
  - Reads each PDF from data/raw/ using PyMuPDF (fitz)
  - Removes repeated page headers/footers (detected by frequency)
  - Removes reference/bibliography sections (to handle citations separately)
  - Saves clean text to data/processed/texts/<state_abbr>.txt

Why:
  - Policy diffusion similarity algorithm requires clean prose text
  - Noisy headers/footers would inflate false similarity between any two docs
  - References would confuse the diffusion signal (two states citing same paper
    doesn't mean one copied the other)

Usage:
  python src/extraction/extract_text.py
  python src/extraction/extract_text.py --state CA   # single state
"""

import re
import argparse
from pathlib import Path
from collections import Counter

import fitz  # PyMuPDF
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import DATA_RAW, TEXTS_DIR, STATE_METADATA


# ── Text cleaning helpers ──────────────────────────────────────────────────────

def extract_raw_text(pdf_path: Path) -> list[str]:
    """
    Extract text page by page from a PDF.
    Returns list of strings, one per page.
    """
    doc = fitz.open(pdf_path)
    pages = []
    for page in doc:
        text = page.get_text("text")  # "text" mode: plain text, no layout
        pages.append(text)
    doc.close()
    return pages


def remove_headers_footers(pages: list[str], min_freq: int = 5) -> list[str]:
    """
    Detect and remove repeated lines (headers/footers) across pages.

    Strategy: split each page into lines, count line frequencies across all pages.
    Lines appearing >= min_freq times are likely headers/footers.

    min_freq=5 means a line must appear on at least 5 pages to be considered
    a header/footer. Adjust downward for short documents.
    """
    # Count line frequency across all pages
    all_lines = []
    for page in pages:
        all_lines.extend(page.strip().split("\n"))

    line_counts = Counter(line.strip() for line in all_lines if line.strip())

    # Build set of header/footer candidates
    repeated_lines = {
        line for line, count in line_counts.items()
        if count >= min_freq and len(line) > 3  # ignore very short repeated strings
    }

    # Remove from each page
    cleaned_pages = []
    for page in pages:
        lines = page.split("\n")
        filtered = [l for l in lines if l.strip() not in repeated_lines]
        cleaned_pages.append("\n".join(filtered))

    return cleaned_pages


def remove_references_section(text: str) -> str:
    """
    Remove bibliography/references section from end of document.

    We handle citations separately (extract_citations.py), so we don't want
    the references list to inflate similarity scores in the diffusion analysis.
    """
    patterns = [
        r"\n\s*References\s*\n.*$",
        r"\n\s*Bibliography\s*\n.*$",
        r"\n\s*Works Cited\s*\n.*$",
        r"\n\s*Endnotes\s*\n.*$",
        r"\n\s*Footnotes\s*\n.*$",
        r"\n\s*Sources\s*\n.*$",
    ]
    for pattern in patterns:
        text = re.sub(pattern, "", text, flags=re.DOTALL | re.IGNORECASE)
    return text


def normalize_whitespace(text: str) -> str:
    """Collapse multiple blank lines and normalize spacing."""
    # Replace 3+ newlines with 2
    text = re.sub(r"\n{3,}", "\n\n", text)
    # Normalize spaces
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_pdf_text(pdf_path: Path) -> str:
    """
    Full pipeline: PDF → clean text ready for similarity analysis.
    """
    pages = extract_raw_text(pdf_path)

    # Some PDFs have very few pages -- lower the header detection threshold
    min_freq = max(2, len(pages) // 4)
    pages = remove_headers_footers(pages, min_freq=min_freq)

    full_text = "\n\n".join(pages)
    full_text = remove_references_section(full_text)
    full_text = normalize_whitespace(full_text)

    return full_text


# ── Main pipeline ──────────────────    

def process_all_states(state_filter: str | None = None):
    """
    Extract text from all state PDFs listed in state_metadata.csv.

    Args:
        state_filter: If provided (e.g. "CA"), only process that state.
    """
    metadata = pd.read_csv(STATE_METADATA)

    if state_filter:
        metadata = metadata[metadata["abbreviation"] == state_filter]
        if metadata.empty:
            print(f"State '{state_filter}' not found in metadata.")
            return

    results = []
    failed = []

    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extracting text"):
        abbr = row["abbreviation"]
        pdf_path = DATA_RAW / f"{abbr}.pdf"

        if not pdf_path.exists():
            print(f"  [SKIP] {abbr}: PDF not found at {pdf_path}")
            failed.append({"state": abbr, "reason": "PDF not found"})
            continue

        try:
            text = clean_pdf_text(pdf_path)

            if len(text) < 500:
                print(f"  [WARN] {abbr}: Very short text ({len(text)} chars) — check PDF")

            out_path = TEXTS_DIR / f"{abbr}.txt"
            out_path.write_text(text, encoding="utf-8")

            results.append({
                "state": abbr,
                "char_count": len(text),
                "word_count": len(text.split()),
                "output_path": str(out_path),
            })
            print(f"  [OK]   {abbr}: {len(text.split()):,} words → {out_path.name}")

        except Exception as e:
            print(f"  [ERROR] {abbr}: {e}")
            failed.append({"state": abbr, "reason": str(e)})

    # Summary
    print(f"\n{'='*50}")
    print(f"Processed: {len(results)} states")
    print(f"Failed:    {len(failed)} states")
    if failed:
        print("Failed states:")
        for f in failed:
            print(f"  {f['state']}: {f['reason']}")

    return results


def load_state_text(abbr: str) -> str | None:
    """Helper: load processed text for a single state."""
    path = TEXTS_DIR / f"{abbr}.txt"
    if not path.exists():
        return None
    return path.read_text(encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract text from state AI guideline PDFs")
    parser.add_argument("--state", type=str, default=None,
                        help="Process single state by abbreviation (e.g. CA)")
    args = parser.parse_args()

    process_all_states(state_filter=args.state)
