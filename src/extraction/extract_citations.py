"""
src/extraction/extract_citations.py
────────────────────────────────────
Extract all citations and references from state AI guideline PDFs.
  - Extracts embedded hyperlinks from PDFs (PyMuPDF)
  - Extracts structured bibliographic references from the text
  - Resolve DOIs via the Crossref REST API
  - Saves all citations to data/processed/citations.csv

Why:
  RQ1 asks HOW states construct authority and legitimacy.
  The answer is partly in who they cite. States citing federal agencies
  construct authority differently than states citing industry (OpenAI, Google)
  or academic research. Citation patterns reveal the epistemic community
  a state is positioning itself within.

Usage:
  python src/extraction/extract_citations.py
  python src/extraction/extract_citations.py --state CA
"""

import re
import time
import argparse
from pathlib import Path
from urllib.parse import urlparse

import fitz  # PyMuPDF
import pandas as pd
import requests
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    DATA_RAW, DATA_PROCESSED, STATE_METADATA, CITATIONS_CSV,
    CITATION_TYPES, ACTOR_KEYWORDS
)


# ── Hyperlink extraction ───────────────────────────────────────────────────────

def extract_hyperlinks(pdf_path: Path) -> list[dict]:
    """
    Extract all embedded hyperlinks from a PDF.

    Returns list of dicts with keys:
      page, url, link_text, domain
    """
    doc = fitz.open(pdf_path)
    links = []

    for page_num, page in enumerate(doc, start=1):
        # Get all link annotations on this page
        for link in page.get_links():
            if link.get("kind") == fitz.LINK_URI:
                url = link.get("uri", "")
                if not url or url.startswith("mailto:"):
                    continue

                # Try to get the text at the link's position
                rect = link.get("from")
                link_text = page.get_text("text", clip=rect).strip() if rect else ""

                links.append({
                    "page": page_num,
                    "citation_text": link_text or url,
                    "url": url,
                    "domain": urlparse(url).netloc,
                    "extraction_method": "hyperlink",
                })

    doc.close()
    return links


# ── Reference list extraction ──────────────────────────────────────────────────

# reference patterns in policy documents
REFERENCE_PATTERNS = [
    # Numbered references: "1. Author (Year). Title..."
    r"^\s*\d+\.\s+(.{20,300})",
    # Bracketed: "[1] Author, Title..."
    r"^\s*\[\d+\]\s+(.{20,300})",
    # APA-ish: "Author, A. (2024). Title..."
    r"([A-Z][a-z]+(?:,\s+[A-Z]\.)+\s+\(\d{4}\)\.\s+.{20,200})",
    # URL as citation: lines starting with http
    r"(https?://\S+)",
]

def extract_references_from_text(text: str) -> list[dict]:
    """
    Extract reference list entries from document text using regex patterns.
    Works best on the references section at the end of the document.

    This is heuristic: will miss some citations and may include
    false positives. 
    """
    references = []
    lines = text.split("\n")

    # First, try to find the references section
    ref_section_start = None
    for i, line in enumerate(lines):
        if re.match(r"^\s*(References|Bibliography|Works Cited|Sources)\s*$",
                    line, re.IGNORECASE):
            ref_section_start = i
            break

    # Use references section if found, otherwise search whole document
    search_lines = lines[ref_section_start:] if ref_section_start else lines

    for line in search_lines:
        line = line.strip()
        if len(line) < 20:
            continue

        for pattern in REFERENCE_PATTERNS:
            match = re.search(pattern, line, re.MULTILINE)
            if match:
                references.append({
                    "citation_text": match.group(1) if match.lastindex else match.group(0),
                    "url": "",
                    "domain": "",
                    "extraction_method": "regex",
                })
                break  # Only add once per line

    return references


# ── Citation classification ────────────────────────────────────────────────────

def classify_citation(citation_text: str, url: str = "", domain: str = "") -> str:
    """
    Classify a citation into one of the CITATION_TYPES categories.

    Strategy:
    1. Check URL domain against known domains
    2. Check citation text against keyword lists
    3. Return "unclear" if no match

    Returns one of the CITATION_TYPES strings.
    """
    text_lower = citation_text.lower()
    domain_lower = domain.lower()

    # Domain-based classification 
    domain_rules = {
        "federal_agency": [
            "ed.gov", "nsf.gov", "whitehouse.gov", "ftc.gov", "dol.gov",
            "ies.ed.gov", "nist.gov", "gao.gov",
        ],
        "industry": [
            "openai.com", "google.com", "microsoft.com", "anthropic.com",
            "meta.com", "apple.com", "khanacademy.org", "coursera.org",
        ],
        "nonprofit_professional": [
            "iste.org", "csteachers.org", "digitalpromise.org", "cosn.org",
            "nea.org", "aft.org", "ascd.org", "all4ed.org",
        ],
        "academic_research": [
            "arxiv.org", "scholar.google.com", "jstor.org", "pubmed.ncbi.nlm.nih.gov",
            "doi.org", "ssrn.com", "eric.ed.gov",
        ],
        "international_org": [
            "unesco.org", "oecd.org", "europa.eu", "weforum.org",
        ],
    }

    for actor_type, domains in domain_rules.items():
        if any(d in domain_lower for d in domains):
            return actor_type

    # Text-based classification
    for actor_type, keywords in ACTOR_KEYWORDS.items():
        if any(kw in text_lower for kw in keywords):
            return actor_type

    # Legal framework heuristic
    if re.search(r"\b(ferpa|coppa|idea|u\.s\.c\.|c\.f\.r\.|§\s*\d|public law)\b",
                 text_lower):
        return "legal_framework"

    # State policy reference heuristic
    if re.search(r"\b(state|department of education|board of education)\b.*\b(guideline|policy|framework|standard)\b",
                 text_lower):
        return "other_state"

    return "unclear"


# ── Crossref DOI resolution ────────────────────────────────────────────────────

def resolve_doi(citation_text: str) -> dict | None:
    """
    Attempt to resolve a citation to its DOI via Crossref API.
    Returns metadata dict or None if resolution fails.

    Rate limit: Crossref allows ~50 requests/second for polite pool.
    We use the "polite pool" by identifying ourselves in User-Agent.
    """
    base_url = "https://api.crossref.org/works"
    headers = {
        "User-Agent": "K12AIGovernanceResearch/1.0 (mailto:anukumar@uw.edu)"
    }
    params = {
        "query": citation_text[:200],  # Truncate long citations
        "rows": 1,
        "select": "DOI,title,author,published,type,publisher",
    }

    try:
        response = requests.get(base_url, params=params, headers=headers, timeout=10)
        response.raise_for_status()
        data = response.json()

        items = data.get("message", {}).get("items", [])
        if not items:
            return None

        item = items[0]
        return {
            "doi": item.get("DOI"),
            "resolved_title": item.get("title", [""])[0] if item.get("title") else "",
            "resolved_type": item.get("type"),
            "resolved_publisher": item.get("publisher"),
        }

    except Exception:
        return None


# ── Main pipeline ──────────────────────────────────────────────────────────────

def process_state_citations(abbr: str, pdf_path: Path, text_path: Path,
                             resolve_dois: bool = False) -> list[dict]:
    """
    Extract all citations from a single state's PDF and text.
    """
    citations = []

    # 1. Hyperlinks from PDF
    try:
        links = extract_hyperlinks(pdf_path)
        for link in links:
            link["state"] = abbr
            citations.append(link)
    except Exception as e:
        print(f"  [WARN] {abbr}: hyperlink extraction failed: {e}")

    # 2. References from text
    try:
        text = text_path.read_text(encoding="utf-8")
        refs = extract_references_from_text(text)
        for ref in refs:
            ref["state"] = abbr
            citations.append(ref)
    except Exception as e:
        print(f"  [WARN] {abbr}: reference extraction failed: {e}")

    # 3. Classify each citation
    for c in citations:
        c["actor_type"] = classify_citation(
            c.get("citation_text", ""),
            c.get("url", ""),
            c.get("domain", ""),
        )

    # 4. resolve DOIs 
    if resolve_dois:
        for c in citations:
            if c.get("actor_type") == "academic_research":
                resolved = resolve_doi(c.get("citation_text", ""))
                if resolved:
                    c.update(resolved)
                time.sleep(0.1)  # polite rate limiting

    return citations


def run_all_states(state_filter: str | None = None, resolve_dois: bool = False):
    metadata = pd.read_csv(STATE_METADATA)

    if state_filter:
        metadata = metadata[metadata["abbreviation"] == state_filter]

    all_citations = []

    for _, row in tqdm(metadata.iterrows(), total=len(metadata), desc="Extracting citations"):
        abbr = row["abbreviation"]
        pdf_path = DATA_RAW / f"{abbr}.pdf"
        text_path = DATA_RAW.parent / "processed" / "texts" / f"{abbr}.txt"

        if not pdf_path.exists():
            print(f"  [SKIP] {abbr}: PDF not found")
            continue

        if not text_path.exists():
            print(f"  [SKIP] {abbr}: Text not found (run extract_text.py first)")
            continue

        citations = process_state_citations(abbr, pdf_path, text_path, resolve_dois)
        all_citations.extend(citations)
        print(f"  [OK]   {abbr}: {len(citations)} citations extracted")

    # Save
    df = pd.DataFrame(all_citations)
    # Reorder columns
    col_order = ["state", "actor_type", "citation_text", "url", "domain",
                 "extraction_method", "page", "doi", "resolved_title",
                 "resolved_type", "resolved_publisher"]
    col_order = [c for c in col_order if c in df.columns]
    df = df[col_order]
    df.to_csv(CITATIONS_CSV, index=False, encoding="utf-8")

    print(f"\nSaved {len(df)} citations to {CITATIONS_CSV}")
    print("\nCitation type breakdown:")
    print(df["actor_type"].value_counts().to_string())

    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extract citations from state AI guideline PDFs")
    parser.add_argument("--state", type=str, default=None)
    parser.add_argument("--resolve-dois", action="store_true",
                        help="Resolve academic citations via Crossref API (slow)")
    args = parser.parse_args()

    run_all_states(state_filter=args.state, resolve_dois=args.resolve_dois)
