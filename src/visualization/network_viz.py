"""
src/visualization/network_viz.py
──────────────────────────────────
Publication-quality visualizations of the policy diffusion network.

Produces:
  1. Temporal diffusion network (states arranged left→right by publication date)
  2. Geographic map overlay (states positioned by geography)
  3. Typology summary chart

Usage:
  python src/visualization/network_viz.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import networkx as nx

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    SIMILARITY_CSV, STATE_METADATA, TABLES_DIR, FIGURES_DIR,
    SIMILARITY_MODERATE, FIG_DPI, FIG_FORMAT
)

# Import network builder
sys.path.insert(0, str(Path(__file__).parent.parent))
from diffusion.network import build_diffusion_network, compute_network_metrics


# ── Color scheme ───────────────────────────────────────────────────────────────

TYPOLOGY_COLORS = {
    "Original Framer":   "#2166ac",   # Blue — originator
    "Policy Borrower":   "#d73027",   # Red — derivative
    "Hybrid Adapter":    "#4dac26",   # Green — mixed
    "Isolated":          "#bababa",   # Gray — no borrowing detected
    "Unknown":           "#bababa",
}


# ── Temporal network layout ────────────────────────────────────────────────────

def plot_temporal_network(G: nx.DiGraph, metrics: pd.DataFrame,
                           metadata: pd.DataFrame):
    """
    Visualize the policy diffusion network with states arranged temporally.

    X-axis: publication date (earlier = left)
    Y-axis: jittered for readability (no semantic meaning)
    Node color: typology (Original Framer, Borrower, Hybrid, Isolated)
    Node size: out-degree (more influential = larger)
    Edge weight: similarity score
    Edge direction: earlier → later (influence direction)
    """
    date_map = dict(zip(metadata["abbreviation"],
                        pd.to_datetime(metadata["publication_date"])))

    # Build position layout
    pos = {}
    min_date = min(d for d in date_map.values() if d is not None)
    max_date = max(d for d in date_map.values() if d is not None)
    date_range = max((max_date - min_date).days, 1)

    np.random.seed(42)
    for node in G.nodes():
        date = date_map.get(node)
        if date:
            x = (date - min_date).days / date_range
        else:
            x = 0.5
        y = np.random.uniform(0.05, 0.95)
        pos[node] = (x, y)

    # Node properties
    typology_map = dict(zip(metrics["state"], metrics["typology"]))
    out_degree_map = dict(zip(metrics["state"], metrics["out_degree"]))

    node_colors = [TYPOLOGY_COLORS.get(typology_map.get(n, "Unknown"), "#bababa")
                   for n in G.nodes()]
    node_sizes = [max(300, 300 + 200 * out_degree_map.get(n, 0))
                  for n in G.nodes()]

    # Edge properties
    edge_weights = [G[u][v]["weight"] for u, v in G.edges()]
    edge_widths = [max(0.5, w * 4) for w in edge_weights]

    fig, ax = plt.subplots(figsize=(16, 10))

    # Draw edges first (behind nodes)
    nx.draw_networkx_edges(
        G, pos, ax=ax,
        width=edge_widths,
        alpha=0.4,
        edge_color="#555555",
        arrows=True,
        arrowsize=12,
        arrowstyle="-|>",
        connectionstyle="arc3,rad=0.15",
    )

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos, ax=ax,
        node_color=node_colors,
        node_size=node_sizes,
        alpha=0.85,
        linewidths=1.5,
        edgecolors="white",
    )

    # Labels
    nx.draw_networkx_labels(
        G, pos, ax=ax,
        font_size=8,
        font_weight="bold",
        font_color="white",
    )

    # Legend
    legend_patches = [
        mpatches.Patch(color=color, label=typology)
        for typology, color in TYPOLOGY_COLORS.items()
        if typology != "Unknown"
    ]
    ax.legend(handles=legend_patches, loc="upper left",
              fontsize=10, title="State Typology", title_fontsize=10)

    # X-axis date ticks
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)

    # Add date axis annotation
    ax.text(0, -0.03, str(min_date.year), ha="center", fontsize=9, color="#666")
    ax.text(1, -0.03, str(max_date.year), ha="center", fontsize=9, color="#666")
    ax.annotate("", xy=(1, -0.025), xytext=(0, -0.025),
                arrowprops=dict(arrowstyle="->", color="#666"))
    ax.text(0.5, -0.04, "Publication date →", ha="center", fontsize=9, color="#666")

    ax.axis("off")
    ax.set_title(
        "Policy Diffusion Network: State AI Governance Guidelines\n"
        "Arrows show direction of influence (earlier → later)\n"
        "Node size ∝ influence (out-degree)",
        fontsize=13, fontweight="bold", pad=15
    )

    plt.tight_layout()
    out_path = FIGURES_DIR / f"diffusion_network_temporal.{FIG_FORMAT}"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


def plot_typology_summary(metrics: pd.DataFrame):
    """
    Simple bar chart summarizing state typology distribution.
    """
    typology_counts = metrics["typology"].value_counts()
    colors = [TYPOLOGY_COLORS.get(t, "#bababa") for t in typology_counts.index]

    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(typology_counts.index, typology_counts.values,
                  color=colors, edgecolor="white", linewidth=1.5)

    for bar, val in zip(bars, typology_counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2,
                str(val), ha="center", fontsize=12, fontweight="bold")

    ax.set_ylabel("Number of States")
    ax.set_title(
        "State Typology in Policy Diffusion Network\n"
        "(RQ1: How states construct authority)",
        fontsize=12, fontweight="bold"
    )
    ax.tick_params(axis="x", labelsize=11)
    ax.set_ylim(0, typology_counts.max() + 2)
    ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out_path = FIGURES_DIR / f"typology_summary.{FIG_FORMAT}"
    plt.savefig(out_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"Saved: {out_path}")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_visualizations():
    similarity_df = pd.read_csv(SIMILARITY_CSV)
    similarity_df["date1"] = pd.to_datetime(similarity_df["date1"], errors="coerce")
    similarity_df["date2"] = pd.to_datetime(similarity_df["date2"], errors="coerce")

    metadata = pd.read_csv(STATE_METADATA)

    G = build_diffusion_network(similarity_df)
    metrics = compute_network_metrics(G)

    # Add typology from saved file if available
    saved_metrics = TABLES_DIR / "network_metrics.csv"
    if saved_metrics.exists():
        metrics = pd.read_csv(saved_metrics)

    plot_temporal_network(G, metrics, metadata)
    plot_typology_summary(metrics)

    print("\nAll network visualizations complete.")


if __name__ == "__main__":
    run_visualizations()
