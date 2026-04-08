"""
src/coding/irr.py
──────────────────
Inter-rater reliability (IRR) computation for qualitative coding.

What this does:
  - Loads coding data from multiple coders
  - Computes Cohen's kappa (for 2 coders) or Krippendorff's alpha (for 3+)
  - Identifies specific items with low agreement for discussion
  - Generates an IRR report

Why IRR matters:
  Qualitative coding introduces subjectivity. IRR quantifies agreement
  between coders, establishing that the coding scheme is being applied
  consistently. Standard thresholds:
    κ/α < 0.40 → Poor agreement → revise codebook
    0.40–0.60  → Moderate → discuss and refine
    0.60–0.80  → Substantial → acceptable for most research
    > 0.80     → Near-perfect → excellent

  We target κ > 0.70 per Landis & Koch (1977).

Coder file format:
  Each coder saves their coding as a CSV named:
    data/processed/coding_<coder_initials>.csv
  With the same columns as coding_template.csv.

Usage:
  python src/coding/irr.py --coders AK LS MR
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import krippendorff
from sklearn.metrics import cohen_kappa_score

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import DATA_PROCESSED, TABLES_DIR, IRR_KAPPA_TARGET


# ── Load coder data ────────────────────────────────────────────────────────────

def load_coder_data(coder_initials: list[str]) -> dict[str, pd.DataFrame]:
    """Load coding CSV for each coder."""
    coders = {}
    for initials in coder_initials:
        path = DATA_PROCESSED / f"coding_{initials}.csv"
        if not path.exists():
            print(f"[WARN] Coding file not found: {path}")
            continue
        coders[initials] = pd.read_csv(path, index_col="state")
        print(f"Loaded coding from {initials}: {len(coders[initials])} states, "
              f"{len(coders[initials].columns)} columns")
    return coders


# ── IRR computation ────────────────────────────────────────────────────────────

def compute_pairwise_kappa(df1: pd.DataFrame, df2: pd.DataFrame,
                            col: str) -> float | None:
    """
    Cohen's kappa for a single coding column between two coders.
    Returns None if computation fails (e.g., all same value).
    """
    if col not in df1.columns or col not in df2.columns:
        return None

    # Align on common states
    common = df1.index.intersection(df2.index)
    if len(common) < 5:
        return None

    y1 = df1.loc[common, col].astype(str).values
    y2 = df2.loc[common, col].astype(str).values

    try:
        kappa = cohen_kappa_score(y1, y2)
        return round(float(kappa), 3)
    except Exception:
        return None


def compute_krippendorff_alpha(coders: dict[str, pd.DataFrame],
                                col: str) -> float | None:
    """
    Krippendorff's alpha for a single column across multiple coders.
    Handles missing data (states not yet coded by all coders).
    """
    all_states = sorted(set.union(*[set(df.index) for df in coders.values()]))

    # Build reliability matrix: rows = coders, cols = states
    matrix = []
    for initials, df in coders.items():
        row = []
        for state in all_states:
            if state in df.index and col in df.columns:
                val = df.loc[state, col]
                row.append(str(val) if pd.notna(val) else None)
            else:
                row.append(None)
        matrix.append(row)

    try:
        alpha = krippendorff.alpha(
            reliability_data=matrix,
            level_of_measurement="nominal"
        )
        return round(float(alpha), 3)
    except Exception:
        return None


def full_irr_report(coders: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """
    Compute IRR for all coding columns.

    Returns DataFrame with:
      column, krippendorff_alpha, [pairwise kappas], meets_threshold, flag
    """
    if len(coders) < 2:
        print("[ERROR] Need at least 2 coders for IRR.")
        return pd.DataFrame()

    # Get all columns present in any coder's data
    all_cols = sorted(set.union(*[set(df.columns) for df in coders.values()]))

    coder_names = list(coders.keys())
    results = []

    for col in all_cols:
        row = {"column": col}

        # Krippendorff's alpha (multi-coder)
        alpha = compute_krippendorff_alpha(coders, col)
        row["krippendorff_alpha"] = alpha

        # Pairwise kappas
        for i in range(len(coder_names)):
            for j in range(i + 1, len(coder_names)):
                c1, c2 = coder_names[i], coder_names[j]
                kappa = compute_pairwise_kappa(coders[c1], coders[c2], col)
                row[f"kappa_{c1}_{c2}"] = kappa

        # Flag low agreement
        primary_metric = alpha if alpha is not None else None
        row["meets_threshold"] = (
            primary_metric is not None and primary_metric >= IRR_KAPPA_TARGET
        )
        row["needs_discussion"] = (
            primary_metric is not None and primary_metric < IRR_KAPPA_TARGET
        )

        results.append(row)

    df = pd.DataFrame(results)
    df = df.sort_values("krippendorff_alpha", ascending=True)  # worst first
    return df


def identify_disagreements(coders: dict[str, pd.DataFrame],
                             col: str) -> pd.DataFrame:
    """
    For a specific column, identify states where coders disagree.
    Returns DataFrame showing each coder's value for states with disagreement.
    """
    all_states = sorted(set.union(*[set(df.index) for df in coders.values()]))

    comparison = {}
    for initials, df in coders.items():
        comparison[initials] = {
            state: df.loc[state, col] if (state in df.index and col in df.columns)
            else "MISSING"
            for state in all_states
        }

    comp_df = pd.DataFrame(comparison)
    comp_df.index.name = "state"

    # Flag rows where not all coders agree
    comp_df["all_agree"] = comp_df.nunique(axis=1) == 1
    disagreements = comp_df[~comp_df["all_agree"]].drop(columns=["all_agree"])

    return disagreements


# ── Main ───────────────────────────────────────────────────────────────────────

def run_irr(coder_initials: list[str]):
    coders = load_coder_data(coder_initials)

    if len(coders) < 2:
        print("Need at least 2 coder files. Exiting.")
        return

    print(f"\nComputing IRR for {len(coders)} coders: {list(coders.keys())}")

    irr_df = full_irr_report(coders)

    # Save full report
    report_path = TABLES_DIR / "irr_report.csv"
    irr_df.to_csv(report_path, index=False)
    print(f"\nIRR report saved to {report_path}")

    # Summary
    print("\n" + "="*60)
    print("IRR SUMMARY")
    print("="*60)
    print(f"\nTarget: Krippendorff's α > {IRR_KAPPA_TARGET}")

    n_total = len(irr_df)
    n_pass = irr_df["meets_threshold"].sum()
    print(f"\nColumns meeting threshold: {n_pass}/{n_total} "
          f"({100*n_pass/n_total:.0f}%)")

    print("\n-- Columns BELOW threshold (need discussion) --")
    below = irr_df[irr_df["needs_discussion"]][["column", "krippendorff_alpha"]]
    print(below.to_string(index=False))

    print("\n-- Top 5 columns with HIGHEST agreement --")
    top = irr_df.nlargest(5, "krippendorff_alpha")[["column", "krippendorff_alpha"]]
    print(top.to_string(index=False))

    # For each low-agreement column, show specific disagreements
    low_agreement_cols = irr_df[irr_df["needs_discussion"]]["column"].tolist()
    if low_agreement_cols:
        disagreement_path = TABLES_DIR / "irr_disagreements.txt"
        with open(disagreement_path, "w") as f:
            f.write("CODING DISAGREEMENTS FOR DISCUSSION\n")
            f.write("="*60 + "\n\n")
            for col in low_agreement_cols[:5]:  # Show top 5 worst
                f.write(f"COLUMN: {col}\n")
                disag = identify_disagreements(coders, col)
                f.write(disag.to_string())
                f.write("\n\n")
        print(f"\nDisagreement details saved to {disagreement_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute inter-rater reliability")
    parser.add_argument("--coders", nargs="+", required=True,
                        help="Coder initials (e.g. AK LS MR)")
    args = parser.parse_args()
    run_irr(args.coders)
