"""
Graph Clustering stage: groups confirmed duplicate pairs into product families.

After pairwise detection gives us edges (A↔B, B↔C), we need to resolve them
into families: {A, B, C} → one canonical listing.

This is the step commonly referred to in production catalog systems as
"graph-based methods" and "family-level orchestration and consolidation tooling."

Algorithm: Union-Find (Disjoint Set Union)
  - O(α(n)) per operation — effectively O(n) for n products
  - No need to specify k (number of families is unknown upfront)
  - Singletons stay singletons naturally (no forced cluster assignment)
  - Fully deterministic and auditable

Why not K-means:
  - K-means requires specifying k: you don't know how many duplicate families exist
  - K-means assigns every product to a cluster: most products are singletons (no duplicate)
    and would be wrongly grouped
  - K-means assumes spherical clusters: product duplicate groups are not spherical —
    they are tight connected components in a sparse similarity graph
  - No confidence score: K-means gives assignments, not edge-level confidence;
    this pipeline needs per-pair scores for the precision-first decision layer

Why not HDBSCAN on embeddings directly:
  - HDBSCAN would cluster all products in embedding space, finding groups based on
    embedding density. This bypasses the structured scoring signals (color, size,
    brand) that we rely on to prevent variant mis-merges.
  - Graph clustering on confirmed pairs inherits all the precision guarantees
    of the scoring layer — only edges that passed the 0.85 threshold form the graph.

Graph clustering on confirmed pairs is the correct approach because:
  1. Edges are high-confidence (scored by 7 signals, threshold 0.85)
  2. Graph structure naturally represents transitive duplicates
  3. Connected components = product families without specifying k
"""

from typing import Dict, List, Any
import pandas as pd


class UnionFind:
    """
    Disjoint Set Union with path compression and union by rank.
    Standard O(α(n)) implementation for connected components.

    Path compression: on find(), flatten the tree so future finds are O(1)
    Union by rank: always attach the smaller tree under the larger tree root,
                   keeping tree height logarithmic
    """

    def __init__(self, elements: List[str]):
        self.parent: Dict[str, str] = {e: e for e in elements}
        self.rank: Dict[str, int] = {e: 0 for e in elements}

    def find(self, x: str) -> str:
        """Find root with path compression."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # path compression
        return self.parent[x]

    def union(self, x: str, y: str) -> None:
        """Union by rank: attach smaller-rank tree under larger-rank root."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return  # already in the same component
        # Ensure rx has higher or equal rank
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1

    def get_components(self) -> Dict[str, List[str]]:
        """Return dict mapping root_id → list of member product_ids."""
        components: Dict[str, List[str]] = {}
        for element in self.parent:
            root = self.find(element)
            components.setdefault(root, []).append(element)
        return components


def build_families(
    df: pd.DataFrame,
    results_df: pd.DataFrame,
    confirmed_label: str = 'AUTO_DUPLICATE',
) -> pd.DataFrame:
    """
    Run Union-Find on confirmed duplicate pairs to produce family assignments.

    Every product starts as its own component (singleton family).
    For each AUTO_DUPLICATE pair, the two products are unioned into one component.
    The result is a set of connected components — each one is a product family.

    Args:
        df: Product DataFrame with product_id column
        results_df: Scored pairs DataFrame with decision column
        confirmed_label: Label treated as confirmed duplicate edge

    Returns:
        DataFrame with columns:
            product_id    - the product
            family_id     - root product_id of the family (deterministic)
            family_size   - number of members in this family
            is_singleton  - True if no duplicates found for this product
            is_canonical  - True for the one member designated as the canonical listing
    """
    all_products = df['product_id'].astype(str).tolist()
    uf = UnionFind(all_products)

    # Add an edge for every confirmed duplicate pair
    confirmed_pairs = results_df[results_df['decision'] == confirmed_label]
    n_edges = 0
    for _, row in confirmed_pairs.iterrows():
        uf.union(str(row['product_id_1']), str(row['product_id_2']))
        n_edges += 1

    print(f"  Union-Find: {n_edges} confirmed edges processed.")

    # Extract connected components
    components = uf.get_components()
    n_families = sum(1 for members in components.values() if len(members) > 1)
    print(f"  Found {n_families} duplicate families, "
          f"{len(components) - n_families} singletons.")

    # Build output rows
    # Canonical member = lowest product_id alphabetically (deterministic, reproducible)
    rows = []
    for root, members in components.items():
        family_size = len(members)
        is_singleton = family_size == 1
        canonical_pid = min(members)  # deterministic canonical selection

        for pid in members:
            rows.append({
                'product_id':   pid,
                'family_id':    root,
                'family_size':  family_size,
                'is_singleton': is_singleton,
                'is_canonical': pid == canonical_pid,
            })

    families_df = (
        pd.DataFrame(rows)
        .sort_values(['family_size', 'family_id'], ascending=[False, True])
        .reset_index(drop=True)
    )
    return families_df


def evaluate_clusters(
    families_df: pd.DataFrame,
    df: pd.DataFrame,
) -> Dict[str, Any]:
    """
    Evaluate cluster quality against ground-truth duplicate_group_id.

    Cluster Precision: of all predicted multi-member families, what fraction
      are "pure" — all members belong to the same ground-truth group?
      A family containing products from two different ground-truth groups is
      an over-merge: a false positive at the family level.

    Cluster Recall: of all true duplicate groups, what fraction were fully
      recovered as a single family? A true group split across two families
      is an under-merge: a false negative at the family level.

    These mirror pairwise Precision/Recall but at the family level — important
    for the Resolve layer, where the merge unit is a family, not a pair.
    """
    # Join families with ground truth
    gt = df[['product_id', 'duplicate_group_id']].copy()
    gt['product_id'] = gt['product_id'].astype(str)
    gt['duplicate_group_id'] = gt['duplicate_group_id'].astype(str)
    merged = families_df.merge(gt, on='product_id', how='left')

    # True families = ground truth groups with more than one product
    true_group_sizes = df.groupby('duplicate_group_id').size()
    true_families = set(true_group_sizes[true_group_sizes > 1].index.astype(str))

    # Evaluate predicted multi-member families
    predicted_multi = merged[~merged['is_singleton']]
    pure_count = 0
    total_predicted = 0
    recovered_true_groups = set()

    for fid, group in predicted_multi.groupby('family_id'):
        total_predicted += 1
        gt_groups_in_family = set(group['duplicate_group_id'].unique())

        # Pure family: all members share the same ground-truth group
        if len(gt_groups_in_family) == 1:
            pure_count += 1
            recovered_true_groups.update(gt_groups_in_family & true_families)

    cluster_precision = pure_count / total_predicted if total_predicted > 0 else 0.0
    cluster_recall = len(recovered_true_groups) / len(true_families) if true_families else 0.0

    return {
        'n_products':              len(families_df),
        'n_singletons':            int(families_df['is_singleton'].sum()),
        'n_duplicate_families':    total_predicted,
        'n_true_families':         len(true_families),
        'n_pure_families':         pure_count,
        'n_recovered_true_groups': len(recovered_true_groups),
        'cluster_precision':       cluster_precision,
        'cluster_recall':          cluster_recall,
    }


def print_cluster_report(
    families_df: pd.DataFrame,
    df: pd.DataFrame,
    metrics: Dict[str, Any],
) -> None:
    """Print family cluster summary with member titles."""
    print("\n" + "=" * 60)
    print("  GRAPH CLUSTERING RESULTS (Union-Find)")
    print("=" * 60)
    print(f"  Total products           : {metrics['n_products']}")
    print(f"  Singleton products       : {metrics['n_singletons']}  (no duplicates found)")
    print(f"  Duplicate families found : {metrics['n_duplicate_families']}")
    print(f"  True duplicate groups    : {metrics['n_true_families']}")
    print("-" * 60)
    print(f"  Cluster Precision  : {metrics['cluster_precision']:.3f}"
          f"  ({metrics['n_pure_families']}/{metrics['n_duplicate_families']} families are pure)")
    print(f"  Cluster Recall     : {metrics['cluster_recall']:.3f}"
          f"  ({metrics['n_recovered_true_groups']}/{metrics['n_true_families']} true groups recovered)")
    print("=" * 60)

    # Print each non-singleton family with member titles
    non_singletons = families_df[~families_df['is_singleton']].copy()
    if non_singletons.empty:
        print("\n  No duplicate families detected.")
        return

    title_map = df.set_index(df['product_id'].astype(str))['title'].to_dict()
    gt_map = df.set_index(df['product_id'].astype(str))['duplicate_group_id'].astype(str).to_dict()

    print("\n  DETECTED FAMILIES:")
    for fid, group in non_singletons.groupby('family_id'):
        members = group['product_id'].tolist()
        print(f"\n  ┌─ Family [{fid}] — {len(members)} members")
        for pid in sorted(members):
            canonical_tag = " ← canonical" if group.loc[group['product_id'] == pid, 'is_canonical'].values[0] else ""
            gt_tag = f"  [gt: {gt_map.get(pid, '?')}]"
            print(f"  │  [{pid}] {title_map.get(pid, '?')}{canonical_tag}{gt_tag}")
        print(f"  └─")
    print()
