"""
src/diffusion/similarity.py
────────────────────────────
Compute pairwise policy similarity across all state AI guidelines.
  - Converts each state's cleaned text into MinHash signatures
  - Computes Jaccard similarity between all pairs (n*(n-1)/2 comparisons)
  - For high-similarity pairs, runs Smith-Waterman-style alignment to validate
  - Saves full similarity matrix to data/processed/similarity_matrix.csv

Why MinHash + Smith-Waterman:
  MinHash (via datasketch) is approximate but extremely fast - O(n) per doc.
  Smith-Waterman is exact local alignment but O(m*n) per pair.
  We use MinHash to screen all pairs, then SW to validate the top hits.

Interpreting similarity scores:
  < 0.20  → No meaningful similarity (different documents)
  0.20–0.30 → Weak: possibly common source / common topic
  0.30–0.50 → Moderate: substantive text borrowing likely
  > 0.50  → Strong: extensive copy-paste or near-identical sections

Usage:
  python src/diffusion/similarity.py
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from datasketch import MinHash
from nltk import word_tokenize, ngrams
from tqdm import tqdm
from difflib import SequenceMatcher

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    TEXTS_DIR, STATE_METADATA, SIMILARITY_CSV,
    SHINGLE_SIZE, MINHASH_PERMS,
    SIMILARITY_WEAK, SIMILARITY_MODERATE, SIMILARITY_STRONG
)


# ── MinHash computation ────────────────────────────────────────────────────────

def text_to_shingles(text: str, n: int = SHINGLE_SIZE) -> list[str]:
    """
    Convert text to n-gram shingles for MinHash.

    Example (n=3):
      "AI can help students" → ["ai can help", "can help students"]

    Lowercases and tokenizes before shingling.
    Using n=5 per Linder et al. recommendation.
    """
    tokens = word_tokenize(text.lower())
    shingles = [" ".join(gram) for gram in ngrams(tokens, n)]
    return shingles


def text_to_minhash(text: str, num_perm: int = MINHASH_PERMS) -> MinHash:
    """
    Create a MinHash signature for a document.

    MinHash approximates the Jaccard similarity between sets of shingles.
    Two documents with similar language patterns will have similar MinHash
    signatures, even if the exact wording differs slightly.
    """
    m = MinHash(num_perm=num_perm)
    shingles = text_to_shingles(text)
    for shingle in shingles:
        m.update(shingle.encode("utf-8"))
    return m


def jaccard_from_minhash(m1: MinHash, m2: MinHash) -> float:
    """Estimate Jaccard similarity from two MinHash signatures."""
    return m1.jaccard(m2)


# ── Smith-Waterman validation ─────────────────────────────────────────────────

def extract_similar_passages(text1: str, text2: str,
                              window: int = 80,
                              threshold: float = 0.75) -> list[tuple[str, str, float]]:
    """
    Find and extract passages that are similar between two documents.

    Uses a sliding window approach with SequenceMatcher (Python's built-in
    difflib, which uses a similar algorithm to Smith-Waterman for local
    alignment).

    Args:
        text1, text2: Document texts to compare
        window: Number of tokens per passage
        threshold: Minimum similarity for a passage to be returned

    Returns:
        List of (passage_from_text1, passage_from_text2, similarity_score)
        sorted by similarity descending.

    Used for:
      1. Validating that MinHash similarity reflects true borrowing
      2. Generating qualitative examples for the paper
    """
    tokens1 = word_tokenize(text1.lower())
    tokens2 = word_tokenize(text2.lower())

    similar_passages = []

    # Sample every window/2 tokens for efficiency (step = window // 2)
    step = max(1, window // 2)

    for i in range(0, max(1, len(tokens1) - window), step):
        passage1 = " ".join(tokens1[i:i + window])

        for j in range(0, max(1, len(tokens2) - window), step):
            passage2 = " ".join(tokens2[j:j + window])

            sim = SequenceMatcher(None, passage1, passage2).ratio()

            if sim >= threshold:
                similar_passages.append((
                    " ".join(tokens1[i:i + window]),  # original case version
                    " ".join(tokens2[j:j + window]),
                    sim
                ))

    # Deduplicate: remove passages that are subsets of higher-scored ones
    similar_passages.sort(key=lambda x: x[2], reverse=True)

    # Return top passages
    return similar_passages[:20]


# ── Main pipeline ──────────────────────────────────────────────────────────────

def build_similarity_matrix() -> pd.DataFrame:
    """
    Compute pairwise similarity between all state documents.

    Pipeline:
      1. Load all cleaned texts
      2. Compute MinHash for each
      3. Compute Jaccard similarity for all pairs
      4. Flag high-similarity pairs for manual validation
      5. Save results

    Returns:
      DataFrame with columns:
        state1, state2, similarity, date1, date2,
        earlier_state, later_state, time_gap_days,
        similarity_category, flagged_for_review
    """
    # Load state metadata (for dates)
    metadata = pd.read_csv(STATE_METADATA)
    metadata["publication_date"] = pd.to_datetime(metadata["publication_date"])
    date_map = dict(zip(metadata["abbreviation"], metadata["publication_date"]))
    region_map = dict(zip(metadata["abbreviation"], metadata["region"]))

    # Load texts and compute MinHash signatures
    texts = {}
    minhashes = {}
    states_with_text = []

    print("Computing MinHash signatures...")
    for txt_path in sorted(TEXTS_DIR.glob("*.txt")):
        abbr = txt_path.stem
        text = txt_path.read_text(encoding="utf-8")

        if len(text.split()) < 100:
            print(f"  [SKIP] {abbr}: text too short ({len(text.split())} words)")
            continue

        texts[abbr] = text
        minhashes[abbr] = text_to_minhash(text)
        states_with_text.append(abbr)

    print(f"Loaded {len(states_with_text)} states with text")

    # Compute all pairwise similarities
    pairs = list(combinations(states_with_text, 2))
    results = []

    print(f"Computing {len(pairs)} pairwise similarities...")
    for state1, state2 in tqdm(pairs):
        sim = jaccard_from_minhash(minhashes[state1], minhashes[state2])

        date1 = date_map.get(state1)
        date2 = date_map.get(state2)

        # Determine temporal direction
        if date1 and date2:
            if date1 < date2:
                earlier, later = state1, state2
            elif date2 < date1:
                earlier, later = state2, state1
            else:
                earlier, later = state1, state2  # same date, can't determine
            time_gap = abs((date1 - date2).days)
        else:
            earlier, later = state1, state2
            time_gap = None

        # Categorize similarity
        if sim >= SIMILARITY_STRONG:
            category = "strong"
        elif sim >= SIMILARITY_MODERATE:
            category = "moderate"
        elif sim >= SIMILARITY_WEAK:
            category = "weak"
        else:
            category = "none"

        results.append({
            "state1": state1,
            "state2": state2,
            "similarity": round(sim, 4),
            "date1": date1,
            "date2": date2,
            "earlier_state": earlier,
            "later_state": later,
            "time_gap_days": time_gap,
            "region1": region_map.get(state1),
            "region2": region_map.get(state2),
            "same_region": region_map.get(state1) == region_map.get(state2),
            "similarity_category": category,
            "flagged_for_review": sim >= SIMILARITY_MODERATE,
        })

    df = pd.DataFrame(results).sort_values("similarity", ascending=False)
    df.to_csv(SIMILARITY_CSV, index=False)

    # Summary statistics
    print(f"\n{'='*50}")
    print(f"Similarity matrix saved to {SIMILARITY_CSV}")
    print(f"\nSimilarity distribution:")
    print(df["similarity_category"].value_counts().to_string())
    print(f"\nTop 10 most similar pairs:")
    print(df[["state1", "state2", "similarity", "earlier_state", "time_gap_days"]]
          .head(10).to_string(index=False))

    return df


def validate_top_pairs(df: pd.DataFrame, n: int = 10):
    """
    For the top-n most similar pairs, extract similar passages for manual review.
    Saves a validation report to outputs/tables/validation_candidates.txt
    """
    from config import TABLES_DIR

    top_pairs = df[df["flagged_for_review"]].head(n)
    print(top_pairs)
    report_path = TABLES_DIR / "validation_candidates.txt"

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("POLICY DIFFUSION VALIDATION CANDIDATES\n")
        f.write("="*60 + "\n\n")
        f.write("Instructions: Review each pair and mark as:\n")
        f.write("  Y = True borrowing (substantive text reuse)\n")
        f.write("  N = False positive (common topic, not borrowing)\n")
        f.write("  U = Unclear\n\n")

        for _, row in top_pairs.iterrows():
            s1, s2 = row["state1"], row["state2"]
            f.write(f"PAIR: {s1} ↔ {s2}  |  Similarity: {row['similarity']:.3f}\n")
            f.write(f"  Earlier: {row['earlier_state']} ({row['date1'].date() if pd.notna(row['date1']) else 'unknown'})\n")
            f.write(f"  Later:   {row['later_state']} ({row['date2'].date() if pd.notna(row['date2']) else 'unknown'})\n")
            f.write(f"  Time gap: {row['time_gap_days']} days\n\n")

            t1_path = TEXTS_DIR / f"{s1}.txt"
            t2_path = TEXTS_DIR / f"{s2}.txt"

            if t1_path.exists() and t2_path.exists():
                passages = extract_similar_passages(
                    t1_path.read_text(encoding="utf-8"),
                    t2_path.read_text(encoding="utf-8"),
                    window=60, threshold=0.70
                )
                f.write(f"  Similar passages found: {len(passages)}\n")
                for i, (p1, p2, sim) in enumerate(passages[:3], 1):
                    f.write(f"\n  Passage {i} (sim={sim:.3f}):\n")
                    f.write(f"    {s1}: ...{p1[:200]}...\n")
                    f.write(f"    {s2}: ...{p2[:200]}...\n")

            f.write("\n  Manual judgment: ___\n")
            f.write("  Notes: ___\n")
            f.write("-"*60 + "\n\n")

    print(f"Validation report saved to {report_path}")


if __name__ == "__main__":
    df = build_similarity_matrix()
    validate_top_pairs(df, n=15)
