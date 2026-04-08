#!/usr/bin/env python3
"""
run_pipeline.py: runs the full analysis pipeline in order.

Steps:
  1. Extract text from PDFs
  2. Extract and classify citations
  3. Compute pairwise similarity
  4. Build and analyze diffusion network
  5. Run RQ1 analysis (authority / citations)
  6. Generate all visualizations

Skip steps you've already completed using --start-from.

Usage:
  python run_pipeline.py                    # Full pipeline
  python run_pipeline.py --start-from 3    # Start from similarity step
  python run_pipeline.py --state CA        # Single state (for testing)
  python run_pipeline.py --steps 1 2       # Only steps 1 and 2
"""

import argparse
import sys
import time
from pathlib import Path

def run_step(step_num: int, name: str, fn, *args, **kwargs):
    """Run a pipeline step with timing and error handling."""
    print(f"\n{'='*60}")
    print(f"STEP {step_num}: {name}")
    print(f"{'='*60}")
    t0 = time.time()
    try:
        result = fn(*args, **kwargs)
        elapsed = time.time() - t0
        print(f"\n✓ Step {step_num} complete ({elapsed:.1f}s)")
        return result
    except Exception as e:
        print(f"\n✗ Step {step_num} FAILED: {e}")
        raise


def main():
    parser = argparse.ArgumentParser(description="Run K-12 AI Governance analysis pipeline")
    parser.add_argument("--start-from", type=int, default=1,
                        help="Start from step N (skip earlier steps)")
    parser.add_argument("--steps", nargs="+", type=int,
                        help="Run only specific steps (e.g. --steps 1 2 3)")
    parser.add_argument("--state", type=str, default=None,
                        help="Process single state only (for testing)")
    parser.add_argument("--resolve-dois", action="store_true",
                        help="Resolve citations via Crossref API (slow)")
    args = parser.parse_args()

    # Import modules
    sys.path.insert(0, str(Path(__file__).parent))

    steps_to_run = args.steps or list(range(args.start_from, 8))

    # ── Step 1: Extract text ──────────────────────────────────────────────────
    if 1 in steps_to_run:
        from src.extraction.extract_text import process_all_states
        run_step(1, "PDF Text Extraction", process_all_states,
                 state_filter=args.state)

    # ── Step 2: Extract citations ─────────────────────────────────────────────
    if 2 in steps_to_run:
        from src.extraction.extract_citations import run_all_states
        run_step(2, "Citation Extraction & Classification", run_all_states,
                 state_filter=args.state, resolve_dois=args.resolve_dois)

    # ── Step 3: Similarity matrix ─────────────────────────────────────────────
    if 3 in steps_to_run:
        from src.diffusion.similarity import build_similarity_matrix, validate_top_pairs
        def step3():
            df = build_similarity_matrix()
            validate_top_pairs(df, n=15)
            return df
        run_step(3, "Policy Similarity Matrix", step3)

    # ── Step 4: Network analysis ──────────────────────────────────────────────
    if 4 in steps_to_run:
        from src.diffusion.network import run_network_analysis
        run_step(4, "Diffusion Network Analysis", run_network_analysis)

    # ── Step 5: RQ1 analysis ──────────────────────────────────────────────────
    if 5 in steps_to_run:
        from src.analysis.rq1_authority import run_rq1_analysis
        run_step(5, "RQ1: Authority & Citation Analysis", run_rq1_analysis)

    # ── Step 6: Visualizations ────────────────────────────────────────────────
    if 7 in steps_to_run:
        from src.visualization.network_viz import run_visualizations
        run_step(7, "Network Visualizations", run_visualizations)

    print(f"\n{'='*60}")
    print("PIPELINE COMPLETE")
    print(f"{'='*60}")
    print("\nOutputs:")
    print("  data/processed/citations.csv       ← All extracted citations")
    print("  data/processed/similarity_matrix.csv ← Pairwise similarity scores")
    print("  outputs/tables/                    ← Analysis tables")
    print("  outputs/figures/                   ← Publication figures")
    print("  outputs/networks/diffusion_network.gexf ← Gephi network file")
    print("\nNext steps:")
    print("  1. Review outputs/tables/validation_candidates.txt")
    print("     → Manually validate top similar pairs (true borrowing vs. false positive)")
    print("  2. Complete qualitative coding using docs/codebook.md")
    print("     → Save to data/processed/coding_<initials>.csv")
    print("  3. Run IRR: python src/coding/irr.py --coders AK LS MR")
    print("  4. Re-run step 6 after coding is complete")


if __name__ == "__main__":
    main()
