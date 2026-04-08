"""
src/diffusion/network.py
─────────────────────────
Build and analyze the policy diffusion network from similarity scores.

  - Loads pairwise similarity matrix
  - Creates a directed network: earlier_state → later_state (for pairs above threshold)
  - Computes network metrics (centrality, community detection)
  - Classifies states into typology: Original Framer / Policy Borrower / Hybrid
  - Exports network for Gephi visualization (.gexf format)
  - Saves node-level metrics for analysis

The network answers RQ1:
  "Which actors serve as the giants on whose shoulders states stand?"
  High out-degree nodes = states that others borrowed from (influential framers)
  High in-degree nodes = states that borrowed from others (policy adopters)
  Isolated nodes = states that developed guidance independently

Usage:
  python src/diffusion/network.py
"""

from pathlib import Path

import numpy as np
import pandas as pd
import networkx as nx
from networkx.algorithms import community as nx_community

import sys
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from config import (
    SIMILARITY_CSV, STATE_METADATA, NETWORK_GEXF, TABLES_DIR,
    SIMILARITY_MODERATE, SIMILARITY_STRONG, MIN_DATE_GAP_DAYS
)


# ── Network construction ───────────────────────────────────────────────────────

def build_diffusion_network(similarity_df: pd.DataFrame,
                             threshold: float = SIMILARITY_MODERATE,
                             min_date_gap: int = MIN_DATE_GAP_DAYS) -> nx.DiGraph:
    """
    Build a directed network from pairwise similarity scores.

    Nodes: states
    Edges: state_A → state_B if:
      - similarity >= threshold
      - state_A was published at least min_date_gap days before state_B
      - (direction = influence, earlier → later)

    Edge weights = similarity score

    Args:
        threshold: Minimum similarity to create an edge (default: 0.30)
        min_date_gap: Minimum days between documents to infer direction
    """
    metadata = pd.read_csv(STATE_METADATA)
    metadata["publication_date"] = pd.to_datetime(metadata["publication_date"])

    # Node attributes
    node_attrs = metadata.set_index("abbreviation").to_dict("index")

    G = nx.DiGraph()

    # Add all states as nodes, even those with no edges
    for abbr, attrs in node_attrs.items():
        G.add_node(abbr, **{k: str(v) for k, v in attrs.items()})

    # Add edges from similarity matrix
    n_edges = 0
    for _, row in similarity_df.iterrows():
        sim = row["similarity"]
        time_gap = row.get("time_gap_days", 0) or 0

        if sim < threshold:
            continue
        if time_gap < min_date_gap:
            continue  # Too close in time to infer direction

        source = row["earlier_state"]
        target = row["later_state"]

        if source == target:
            continue

        G.add_edge(
            source, target,
            weight=float(sim),
            similarity=float(sim),
            time_gap_days=int(time_gap),
            similarity_category=row.get("similarity_category", ""),
        )
        n_edges += 1

    print(f"Network: {G.number_of_nodes()} nodes, {n_edges} edges")
    print(f"Threshold: {threshold} | Min date gap: {min_date_gap} days")

    return G


# ── Network metrics ────────────────────────────────────────────────────────────

def compute_network_metrics(G: nx.DiGraph) -> pd.DataFrame:
    """
    Compute node-level network metrics.

    Metrics:
      out_degree: How many states did this state influence?
      in_degree:  How many states did this state borrow from?
      pagerank:   Recursive influence score (who influenced influential states?)
      betweenness: Is this state a bridge between clusters?

    Returns DataFrame indexed by state abbreviation.
    """
    nodes = list(G.nodes())

    # Degree
    out_degree = dict(G.out_degree())
    in_degree = dict(G.in_degree())

    # Weighted degree (by similarity)
    out_strength = {n: sum(d["weight"] for _, _, d in G.out_edges(n, data=True))
                    for n in nodes}
    in_strength = {n: sum(d["weight"] for _, _, d in G.in_edges(n, data=True))
                   for n in nodes}

    # PageRank (who influenced important states?)
    try:
        pagerank = nx.pagerank(G, weight="weight")
    except Exception:
        pagerank = {n: 0.0 for n in nodes}

    # Betweenness centrality (who bridges clusters?)
    try:
        betweenness = nx.betweenness_centrality(G, weight="weight")
    except Exception:
        betweenness = {n: 0.0 for n in nodes}

    metrics = pd.DataFrame({
        "state": nodes,
        "out_degree": [out_degree[n] for n in nodes],
        "in_degree": [in_degree[n] for n in nodes],
        "out_strength": [round(out_strength[n], 3) for n in nodes],
        "in_strength": [round(in_strength[n], 3) for n in nodes],
        "pagerank": [round(pagerank[n], 4) for n in nodes],
        "betweenness": [round(betweenness[n], 4) for n in nodes],
    })

    # Add typology classification
    metrics["typology"] = metrics.apply(classify_state_typology, axis=1)

    return metrics.sort_values("out_degree", ascending=False)


def classify_state_typology(row) -> str:
    """
    Classify each state into one of three typology categories.

    Original Framer:
      - Low in_degree (borrowed from few or no states)
      - High out_degree (others borrowed from them)
      → These states constructed authority from scratch via external citations

    Policy Borrower:
      - High in_degree (borrowed from other states)
      - Low out_degree (others didn't borrow from them)
      → These states constructed authority via peer emulation

    Hybrid Adapter:
      - Moderate in_degree AND moderate out_degree
      → Borrowed some structure but also influenced later states

    Isolated:
      - Zero in_degree AND zero out_degree
      → No detected borrowing relationships
    """
    out_d = row["out_degree"]
    in_d = row["in_degree"]

    if in_d == 0 and out_d == 0:
        return "Isolated"
    elif in_d == 0 and out_d > 0:
        return "Original Framer"
    elif in_d > 0 and out_d == 0:
        return "Policy Borrower"
    else:
        return "Hybrid Adapter"


# ── Community detection ────────────────────────────────────────────────────────

def detect_communities(G: nx.DiGraph) -> dict[str, int]:
    """
    Detect clusters of states with similar policies using the Louvain method.

    Returns dict mapping state abbreviation → community ID.
    """
    # Community detection works on undirected graphs
    G_undirected = G.to_undirected()

    # Remove isolated nodes for detection
    connected = [n for n in G_undirected.nodes() if G_undirected.degree(n) > 0]
    G_sub = G_undirected.subgraph(connected)

    if len(G_sub.nodes()) < 2:
        return {n: 0 for n in G.nodes()}

    try:
        communities = nx_community.louvain_communities(G_sub, weight="weight", seed=42)
        community_map = {}
        for i, comm in enumerate(communities):
            for node in comm:
                community_map[node] = i
        # Assign isolated nodes to community -1
        for node in G.nodes():
            if node not in community_map:
                community_map[node] = -1
        return community_map

    except Exception as e:
        print(f"  Community detection failed: {e}")
        return {n: 0 for n in G.nodes()}


# ── Regional analysis ──────────────────────────────────────────────────────────

def analyze_regional_diffusion(G: nx.DiGraph) -> dict:
    """
    Measure whether policy borrowing is geographically clustered.

    Returns dict with:
      within_region_edges: count of edges between same-region states
      cross_region_edges: count of edges between different-region states
      regional_homophily: fraction of edges that are within-region
    """
    within = 0
    cross = 0

    for u, v in G.edges():
        region_u = G.nodes[u].get("region", "")
        region_v = G.nodes[v].get("region", "")
        if region_u and region_v and region_u == region_v:
            within += 1
        else:
            cross += 1

    total = within + cross
    return {
        "within_region_edges": within,
        "cross_region_edges": cross,
        "total_edges": total,
        "regional_homophily": round(within / total, 3) if total > 0 else 0,
    }


# ── Export ─────────────────────────────────────────────────────────────────────

def export_network(G: nx.DiGraph):
    """Export network to GEXF format for Gephi visualization."""
    # GEXF requires string attributes
    G_export = G.copy()
    for node in G_export.nodes():
        for k, v in G_export.nodes[node].items():
            G_export.nodes[node][k] = str(v)

    nx.write_gexf(G_export, NETWORK_GEXF)
    print(f"Network exported to {NETWORK_GEXF}")


# ── Main ───────────────────────────────────────────────────────────────────────

def run_network_analysis():
    # Load similarity data
    similarity_df = pd.read_csv(SIMILARITY_CSV)
    similarity_df["date1"] = pd.to_datetime(similarity_df["date1"], errors="coerce")
    similarity_df["date2"] = pd.to_datetime(similarity_df["date2"], errors="coerce")

    # Build network
    G = build_diffusion_network(similarity_df)

    # Compute metrics
    metrics = compute_network_metrics(G)

    # Detect communities
    community_map = detect_communities(G)
    metrics["community"] = metrics["state"].map(community_map)

    # Regional analysis
    regional = analyze_regional_diffusion(G)

    # Save metrics
    metrics_path = TABLES_DIR / "network_metrics.csv"
    metrics.to_csv(metrics_path, index=False)
    print(f"\nNode metrics saved to {metrics_path}")

    # Print summary
    print(f"\n{'='*50}")
    print("NETWORK SUMMARY")
    print(f"{'='*50}")
    print(f"\nTypology distribution:")
    print(metrics["typology"].value_counts().to_string())

    print(f"\nTop 5 most influential states (out-degree):")
    print(metrics[["state", "out_degree", "in_degree", "pagerank"]]
          .head(5).to_string(index=False))

    print(f"\nTop 5 most borrowing states (in-degree):")
    print(metrics.sort_values("in_degree", ascending=False)
          [["state", "in_degree", "out_degree", "typology"]]
          .head(5).to_string(index=False))

    print(f"\nRegional homophily: {regional}")

    # Export for Gephi
    export_network(G)

    return G, metrics


if __name__ == "__main__":
    G, metrics = run_network_analysis()
