"""
Candidate generation via blocking + ANN search.

WHY ANN INSTEAD OF EXACT COSINE SIMILARITY:
--------------------------------------------
The old approach used sklearn's cosine_similarity() which computes the FULL
similarity matrix within each block — O(block_size²) comparisons.

At large e-commerce scale:
  - 40M products, ~13 categories → avg block = 3M products
  - 3M × 3M = 9 TRILLION comparisons per block
  - Completely infeasible

This module uses hnswlib (Hierarchical Navigable Small World graphs) for ANN:
  - HNSW is the algorithm behind Weaviate, Pinecone, and many production
    vector search systems
  - Builds a multi-layer proximity graph at index time
  - At query time, navigates the graph greedily → sublinear search
  - Better recall/speed tradeoff than FAISS IVF for most dataset sizes
  - ef_construction=200, M=16: standard production settings

  For small blocks (< ANN_THRESHOLD): exact sklearn cosine similarity
  For large blocks (>= ANN_THRESHOLD): hnswlib HNSW index

AT WAYFAIR PRODUCTION SCALE:
  FAISS IndexIVFPQ would be used on GPU:
  - PQ compresses 384-dim float32 to ~32 bytes (12x smaller)
  - 40M product embeddings fit in ~1.2GB GPU VRAM per shard
  - Top-100 ANN query latency: ~2ms per product on A100 GPU
  - Full catalog refresh (40M queries): ~22hrs single GPU → ~3hrs on 8 GPUs

Falls back to sklearn cosine similarity if hnswlib is not installed.
"""

import numpy as np
from typing import List, Dict, Any
import pandas as pd


# Block size threshold: use exact IndexFlatIP below this, ANN IndexIVFFlat above
ANN_THRESHOLD = 1000

# IVFFlat parameters for large blocks
NLIST_FACTOR = 10      # nlist = block_size // NLIST_FACTOR (number of Voronoi cells)
NPROBE = 10            # number of cells to search at query time (recall vs speed tradeoff)
MIN_NLIST = 4          # minimum nlist (FAISS requires nlist >= 1)


def _search_block_hnsw(
    embeddings: np.ndarray,
    top_k: int,
    min_similarity: float,
) -> List[tuple]:
    """
    Search a single block using hnswlib HNSW index.

    HNSW (Hierarchical Navigable Small World) builds a multi-layer graph
    where each node connects to M nearest neighbors per layer. Queries
    navigate this graph greedily, achieving sublinear search time.

    Space metric: cosine (equivalent to inner product on L2-normalized vectors).

    Parameters:
        ef_construction=200 : size of candidate list during graph build
                              Higher = better recall, slower build
        M=16               : number of bidirectional links per node
                              Higher = better recall, more memory
        ef=50              : size of candidate list during search
                              Higher = better recall, slower query
    """
    import hnswlib

    n, dim = embeddings.shape
    k = min(top_k + 1, n)  # +1 because self is always the nearest neighbor

    # Build index
    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=n, ef_construction=200, M=16)
    index.add_items(embeddings.astype('float32'), list(range(n)))
    index.set_ef(50)  # query-time ef

    # Query all products at once (batched)
    # hnswlib returns (indices, distances) where distance = 1 - cosine_similarity
    neighbor_indices, distances = index.knn_query(embeddings.astype('float32'), k=k)

    pairs = []
    for i in range(n):
        for rank in range(k):
            j = int(neighbor_indices[i][rank])
            # hnswlib cosine distance = 1 - cosine_similarity → convert back
            sim = float(1.0 - distances[i][rank])

            if j == i:
                continue
            if sim < min_similarity:
                continue

            pairs.append((i, j, sim))

    return pairs


def _search_block_sklearn(
    embeddings: np.ndarray,
    top_k: int,
    min_similarity: float,
) -> List[tuple]:
    """Fallback: sklearn cosine similarity. Used when FAISS not installed."""
    from sklearn.metrics.pairwise import cosine_similarity

    sim_matrix = cosine_similarity(embeddings)
    n = len(embeddings)
    pairs = []

    for i in range(n):
        row_sims = [
            (j, float(sim_matrix[i][j]))
            for j in range(n)
            if j != i and float(sim_matrix[i][j]) >= min_similarity
        ]
        row_sims.sort(key=lambda x: x[1], reverse=True)
        for j, sim in row_sims[:top_k]:
            pairs.append((i, j, sim))

    return pairs


def generate_candidates(
    df: pd.DataFrame,
    embeddings: np.ndarray,
    top_k: int = 5,
    min_text_similarity: float = 0.3,
    blocking_col: str = 'std_category',
) -> List[Dict[str, Any]]:
    """
    Generate candidate duplicate pairs using blocking + FAISS ANN search.

    Pipeline:
      1. Group products by blocking_col (category)
      2. For each block, build a FAISS index on the block's embeddings
      3. Query each product against the index → top-k neighbors
      4. Filter by min_text_similarity threshold
      5. Deduplicate pairs (A,B) and (B,A) → keep only (min, max)

    Args:
        df:                  Preprocessed product DataFrame
        embeddings:          L2-normalized embedding matrix [n_products, dim]
        top_k:               Max neighbors per product per block
        min_text_similarity: Minimum cosine similarity to include as candidate
        blocking_col:        Column to group products into blocks

    Returns:
        List of dicts: {idx_1, idx_2, text_similarity}
        idx_1, idx_2 are DataFrame row indices (aligned with embeddings rows)
    """
    # Detect whether hnswlib is available
    try:
        import hnswlib
        search_fn = _search_block_hnsw
        index_type = "hnswlib (HNSW)"
    except ImportError:
        search_fn = _search_block_sklearn
        index_type = "sklearn (hnswlib not installed)"

    df = df.reset_index(drop=True)
    seen_pairs = set()
    candidates = []
    block_summary = []

    for block_val, group in df.groupby(blocking_col):
        indices = group.index.tolist()
        n = len(indices)
        if n < 2:
            continue  # singleton block — nothing to compare

        block_embeddings = embeddings[indices]

        # Label which engine is being used for this block
        used_index = index_type

        block_summary.append(f"    {block_val:<20} {n:>4} products → {used_index}")

        # Search within this block
        raw_pairs = search_fn(block_embeddings, top_k, min_text_similarity)

        # Map local block indices back to global DataFrame indices
        for local_i, local_j, sim in raw_pairs:
            global_i = indices[local_i]
            global_j = indices[local_j]
            pair_key = (min(global_i, global_j), max(global_i, global_j))

            if pair_key not in seen_pairs:
                seen_pairs.add(pair_key)
                candidates.append({
                    'idx_1': pair_key[0],
                    'idx_2': pair_key[1],
                    'text_similarity': sim,
                })

    print(f"  Search engine  : {index_type}")
    print(f"  Blocks searched: {len(block_summary)}")
    for line in block_summary:
        print(line)
    print(f"  Candidate pairs: {len(candidates)}")

    return candidates
