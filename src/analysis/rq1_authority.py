"""
src/analysis/rq1_authority.py
──────────────────────────────
Analysis for RQ1: How do states construct authority and legitimacy?

Answers:
  - What types of external actors do states cite most?
  - Which specific actors are most cited (top 10)?
  - Do "Original Framer" states cite more external sources than borrowers?
  - Is industry influence associated with later publication dates?
  - Are there regional patterns in citation strategies?

Outputs:
  - outputs/tables/rq1_citation_counts.csv
  - outputs/tables/rq1_actor_type_by_state.csv
  - outputs/tables/rq1_legitimation_strategies.csv
  
  - outputs/figures/rq1_citation_types.pdf
  - outputs/figures/rq1_citation_heatmap.pdf

Usage:
  python src/analysis/rq1_authority.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import seaborn as sns
from scipy import stats

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    CITATIONS_CSV, STATE_METADATA, TABLES_DIR, FIGURES_DIR,
    CITATION_TYPES, PALETTE, FIG_DPI, FIG_FORMAT
)


# ── Load data ──────────────────────────────────────────────────────────────────

def load_data():
    citations = pd.read_csv(CITATIONS_CSV)
    metadata = pd.read_csv(STATE_METADATA)
    metadata["publication_date"] = pd.to_datetime(metadata["publication_date"])

    # Merge region and date info into citations
    citations = citations.merge(
        metadata[["abbreviation", "region", "publication_date"]],
        left_on="state", right_on="abbreviation", how="left"
    )

    # Load network metrics if available (for typology)
    network_metrics_path = TABLES_DIR / "network_metrics.csv"
    if network_metrics_path.exists():
        network_metrics = pd.read_csv(network_metrics_path)
        citations = citations.merge(
            network_metrics[["state", "typology"]],
            on="state", how="left"
        )
    else:
        citations["typology"] = "Unknown"

    return citations, metadata


# ── Citation pattern analysis ──────────────────────────────────────────────────

def citation_counts_by_type(citations: pd.DataFrame) -> pd.DataFrame:
    """
    Count citations by actor type, overall and per state.

    Returns DataFrame with:
      - Per-state counts for each actor type
      - Row for means
    """
    # Per-state counts
    counts = citations.groupby(["state", "actor_type"]).size().unstack(fill_value=0)

    # Ensure all citation types are present
    for ct in CITATION_TYPES:
        if ct not in counts.columns:
            counts[ct] = 0

    counts = counts[CITATION_TYPES]  # consistent ordering
    counts["total"] = counts.sum(axis=1)

    return counts


def citation_proportions(counts: pd.DataFrame) -> pd.DataFrame:
    """Convert raw counts to proportions of total citations per state."""
    type_cols = [c for c in CITATION_TYPES if c in counts.columns]
    props = counts[type_cols].div(counts["total"], axis=0).fillna(0)
    return props


def legitimation_strategy(row: pd.Series) -> str:
    """
    Classify each state's primary legitimation strategy based on
    what type of actor they cite most.

    Categories (aligned with how authority is constructed):
      research_based: academic_research dominates
      legally_mandated: legal_framework dominates
      expert_consensus: academic + nonprofit > other types
      industry_partnered: industry dominates
      peer_emulation: other_state dominates
      federal_aligned: federal_agency dominates
      thin: very few citations overall (< 5 total)
    """
    if row.get("total", 0) < 5:
        return "thin"

    type_cols = [c for c in CITATION_TYPES if c in row.index and c != "unclear"]
    dominant = max(type_cols, key=lambda c: row.get(c, 0))

    mapping = {
        "federal_agency": "federal_aligned",
        "industry": "industry_partnered",
        "nonprofit_professional": "expert_consensus",
        "academic_research": "research_based",
        "other_state": "peer_emulation",
        "international_org": "expert_consensus",
        "legal_framework": "legally_mandated",
        "think_tank_ngo": "expert_consensus",
    }
    return mapping.get(dominant, "mixed")


# ── Statistical tests ──────────────────────────────────────────────────────────

def compare_original_vs_borrowers(citations: pd.DataFrame,
                                   counts: pd.DataFrame) -> dict:
    """
    Test H1: Original Framer states cite more external sources than Borrowers.

    Rationale: States that don't borrow from peers need to construct authority
    through external sources (federal, academic, industry). States that borrow
    from peers use peer emulation as their primary legitimation strategy.

    Uses Mann-Whitney U (non-parametric, appropriate for n=32).
    """
    if "typology" not in citations.columns:
        return {}

    # Get per-state typology
    state_typology = citations.groupby("state")["typology"].first().reset_index()
    counts_reset = counts.reset_index()
    merged = counts_reset.merge(state_typology, on="state", how="left")

    originators = merged[merged["typology"] == "Original Framer"]["total"].values
    borrowers = merged[merged["typology"] == "Policy Borrower"]["total"].values

    if len(originators) < 2 or len(borrowers) < 2:
        return {"note": "Insufficient sample sizes for comparison"}

    stat, p = stats.mannwhitneyu(originators, borrowers, alternative="two-sided")

    return {
        "originators_median": float(np.median(originators)),
        "borrowers_median": float(np.median(borrowers)),
        "mwu_statistic": float(stat),
        "p_value": float(p),
        "significant_at_05": p < 0.05,
        "interpretation": (
            "Original framers cite significantly more external sources than borrowers."
            if p < 0.05 else
            "No significant difference in citation counts between original framers and borrowers."
        )
    }


def industry_citation_over_time(citations: pd.DataFrame,
                                  metadata: pd.DataFrame) -> dict:
    """
    Test H2: Industry citation rate has increased over time (later adopters
    cite industry more, as AI companies have become more prominent).

    Uses Spearman correlation (non-parametric).
    """
    industry_by_state = (
        citations[citations["actor_type"] == "industry"]
        .groupby("state").size()
        .reset_index(name="industry_count")
    )

    total_by_state = citations.groupby("state").size().reset_index(name="total")
    merged = industry_by_state.merge(total_by_state, on="state")
    merged["industry_pct"] = merged["industry_count"] / merged["total"]

    # Add publication date
    merged = merged.merge(
        metadata[["abbreviation", "publication_date"]],
        left_on="state", right_on="abbreviation", how="left"
    )
    merged["days_since_first"] = (
        merged["publication_date"] - merged["publication_date"].min()
    ).dt.days

    corr, p = stats.spearmanr(merged["days_since_first"], merged["industry_pct"])

    return {
        "spearman_r": round(float(corr), 3),
        "p_value": round(float(p), 3),
        "interpretation": (
            f"Industry citations {'increased' if corr > 0 else 'decreased'} "
            f"over time (r={corr:.3f}, p={p:.3f})."
        )
    }


# ── Visualization ──────────────────────────────────────────────────────────────

def plot_citation_type_distribution(citations: pd.DataFrame):
    """
    Stacked bar chart: citation type breakdown for each state.
    States sorted by total citations.
    """
    counts = citation_counts_by_type(citations)
    props = citation_proportions(counts)

    # Sort states by total citations
    order = counts["total"].sort_values(ascending=True).index
    props = props.loc[order]

    fig, ax = plt.subplots(figsize=(12, 8))

    bottom = np.zeros(len(props))
    for ct in CITATION_TYPES:
        if ct in props.columns and ct != "unclear":
            values = props[ct].values
            ax.barh(range(len(props)), values, left=bottom,
                    color=PALETTE.get(ct, "#cccccc"),
                    label=ct.replace("_", " ").title())
            bottom += values

    ax.set_yticks(range(len(props)))
    ax.set_yticklabels(props.index, fontsize=9)
    ax.xaxis.set_major_formatter(mtick.PercentFormatter(1.0))
    ax.set_xlabel("Proportion of Citations")
    ax.set_title("Citation Types by State\n(RQ1: How states construct authority)",
                 fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", fontsize=8)

    plt.tight_layout()
    out_path = FIGURES_DIR / f"rq1_citation_types.{FIG_FORMAT}"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_citation_heatmap(citations: pd.DataFrame, metadata: pd.DataFrame):
    """
    Heatmap: states × citation types, colored by count.
    States sorted by publication date (earliest = top).
    """
    counts = citation_counts_by_type(citations)
    type_cols = [c for c in CITATION_TYPES if c in counts.columns and c != "unclear"]

    # Sort by publication date
    date_order = metadata.sort_values("publication_date")["abbreviation"]
    date_order = [s for s in date_order if s in counts.index]
    heat_data = counts.loc[date_order, type_cols]

    # Rename columns for readability
    col_labels = {c: c.replace("_", "\n") for c in type_cols}
    heat_data = heat_data.rename(columns=col_labels)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(heat_data, ax=ax, cmap="YlOrRd", linewidths=0.5,
                linecolor="#f0f0f0", cbar_kws={"label": "Citation Count"},
                yticklabels=True, xticklabels=True)

    ax.set_title("Citation Counts by Actor Type and State\n"
                 "(sorted by publication date, earliest at top)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Actor Type")
    ax.set_ylabel("State (publication order)")
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    out_path = FIGURES_DIR / f"rq1_citation_heatmap.{FIG_FORMAT}"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_rq1_analysis():
    citations, metadata = load_data()

    # Citation counts
    counts = citation_counts_by_type(citations)
    counts.to_csv(TABLES_DIR / "rq1_citation_counts.csv")

    # Proportions
    props = citation_proportions(counts)
    props.to_csv(TABLES_DIR / "rq1_citation_proportions.csv")

    # Legitimation strategies
    combined = counts.join(props, rsuffix="_pct")
    combined["legitimation_strategy"] = combined.apply(legitimation_strategy, axis=1)
    combined.to_csv(TABLES_DIR / "rq1_legitimation_strategies.csv")

    # Statistical tests
    h1 = compare_original_vs_borrowers(citations, counts)
    h2 = industry_citation_over_time(citations, metadata)

    # Print findings
    print("\n" + "="*60)
    print("RQ1: AUTHORITY CONSTRUCTION FINDINGS")
    print("="*60)

    print("\n-- Citation type totals (across all states) --")
    type_totals = citations["actor_type"].value_counts()
    print(type_totals.to_string())

    print("\n-- Legitimation strategy distribution --")
    print(combined["legitimation_strategy"].value_counts().to_string())

    print("\n-- H1: Original framers vs. borrowers citation counts --")
    for k, v in h1.items():
        print(f"  {k}: {v}")

    print("\n-- H2: Industry citation trend over time --")
    for k, v in h2.items():
        print(f"  {k}: {v}")

    # Visualizations
    plot_citation_type_distribution(citations)
    plot_citation_heatmap(citations, metadata)

    return citations, counts, combined


if __name__ == "__main__":
    run_rq1_analysis()
