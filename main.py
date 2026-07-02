"""
Product Catalog Semantic Deduplication Pipeline -- MVP

Architecture: Detect -> Review -> Resolve -> Learn

Stages:
  1. Load & Preprocess
  2. Embed (sentence-transformers / TF-IDF fallback)
  3. Candidate Generation (blocking + cosine similarity)
  4. Pairwise Scoring & Decision
  5. Graph Clustering (Union-Find → product families)
  6. Evaluate (pairwise precision/recall + cluster quality)

Usage:
    python main.py
    python main.py --input data/sample_products.csv --output outputs/dedup_results.csv --threshold 0.85
    python main.py --threshold 0.80 --review-threshold 0.60 --top-k 10
    python main.py --no-sentence-transformers
"""

import argparse
import os
import sys
import time

import pandas as pd

from src.preprocessor import preprocess
from src.embedder import Embedder
from src.candidate_generator import generate_candidates
from src.scorer import compute_duplicate_score
from src.decision import make_decision
from src.graph_clusterer import build_families, evaluate_clusters, print_cluster_report
from src.evaluator import build_ground_truth_pairs, evaluate, print_evaluation_report


def parse_args():
    parser = argparse.ArgumentParser(
        description='Product Catalog Semantic Deduplication Pipeline'
    )
    parser.add_argument(
        '--input', default='data/sample_products.csv',
        help='Path to products CSV (default: data/sample_products.csv)'
    )
    parser.add_argument(
        '--output', default='outputs/dedup_results.csv',
        help='Path for pairs results CSV (default: outputs/dedup_results.csv)'
    )
    parser.add_argument(
        '--families-output', default='outputs/families.csv',
        help='Path for family cluster CSV (default: outputs/families.csv)'
    )
    parser.add_argument(
        '--threshold', type=float, default=0.85,
        help='AUTO_DUPLICATE score threshold (default: 0.85)'
    )
    parser.add_argument(
        '--review-threshold', type=float, default=0.65,
        help='HUMAN_REVIEW score threshold (default: 0.65)'
    )
    parser.add_argument(
        '--top-k', type=int, default=5,
        help='Top-k candidates per product within a block (default: 5)'
    )
    parser.add_argument(
        '--no-sentence-transformers', action='store_true',
        help='Force TF-IDF fallback (skip sentence-transformers)'
    )
    return parser.parse_args()


def run_pipeline(args):
    t0 = time.time()

    # ── Stage 1: Load & Preprocess ───────────────────────────────────────────
    print("\n[1/6] Loading and preprocessing products...")
    if not os.path.exists(args.input):
        print(f"ERROR: Input file not found: {args.input}")
        sys.exit(1)

    df = pd.read_csv(args.input)
    print(f"  Loaded {len(df)} products.")
    df = preprocess(df)
    print(f"  Preprocessing complete. Example combined text:")
    print(f"    {df['combined_text'].iloc[0][:120]}...")

    # ── Stage 2: Embed ────────────────────────────────────────────────────────
    print("\n[2/6] Generating embeddings...")
    use_st = not args.no_sentence_transformers
    embedder = Embedder(use_sentence_transformers=use_st)
    embedder.fit(df['combined_text'].tolist())
    embeddings = embedder.encode(df['combined_text'].tolist())
    print(f"  Embedding shape: {embeddings.shape}")

    # ── Stage 3: Candidate Generation ────────────────────────────────────────
    print("\n[3/6] Generating candidates via blocking + cosine similarity...")
    candidates = generate_candidates(
        df=df,
        embeddings=embeddings,
        top_k=args.top_k,
    )

    # ── Stage 4: Score & Decide ───────────────────────────────────────────────
    print(f"\n[4/6] Scoring {len(candidates)} candidate pairs...")
    results = []
    for cand in candidates:
        row1 = df.iloc[cand['idx_1']]
        row2 = df.iloc[cand['idx_2']]
        score, feature_scores = compute_duplicate_score(row1, row2, cand['text_similarity'])
        decision = make_decision(score, args.threshold, args.review_threshold)

        results.append({
            'product_id_1':         row1['product_id'],
            'product_id_2':         row2['product_id'],
            'title_1':              row1['title'],
            'title_2':              row2['title'],
            'duplicate_score':      round(score, 4),
            'text_similarity':      round(feature_scores['text_similarity'], 4),
            'brand_match':          round(feature_scores['brand_match'], 4),
            'category_match':       round(feature_scores['category_match'], 4),
            'color_match':          round(feature_scores['color_match'], 4),
            'price_similarity':     round(feature_scores['price_similarity'], 4),
            'dimension_similarity': round(feature_scores['dimension_similarity'], 4),
            'size_token_match':     round(feature_scores['size_token_match'], 4),
            'decision':             decision,
        })

    results_df = pd.DataFrame(results)
    results_df = results_df.sort_values('duplicate_score', ascending=False)

    decision_counts = results_df['decision'].value_counts()
    print(f"  Decision summary:")
    for label in ['AUTO_DUPLICATE', 'HUMAN_REVIEW', 'NOT_DUPLICATE']:
        print(f"    {label}: {decision_counts.get(label, 0)}")

    # ── Stage 5: Graph Clustering ─────────────────────────────────────────────
    print("\n[5/6] Running graph clustering (Union-Find on confirmed pairs)...")
    families_df = build_families(df, results_df)
    cluster_metrics = evaluate_clusters(families_df, df)
    print_cluster_report(families_df, df, cluster_metrics)

    # ── Stage 6: Evaluate ─────────────────────────────────────────────────────
    print("[6/6] Evaluating pairwise detection against ground truth...")
    true_pairs = build_ground_truth_pairs(df)
    print(f"  Ground truth: {len(true_pairs)} true duplicate pairs.")
    pair_metrics = evaluate(results_df, true_pairs)
    print_evaluation_report(pair_metrics, results_df)

    # ── Save Outputs ──────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    results_df.to_csv(args.output, index=False)
    print(f"Pairs saved to    : {args.output}")

    families_out = args.families_output
    os.makedirs(os.path.dirname(families_out), exist_ok=True)

    # Enrich families output with title for readability
    families_with_title = families_df.merge(
        df[['product_id', 'title', 'brand', 'category', 'duplicate_group_id']].astype({'product_id': str}),
        on='product_id',
        how='left',
    )
    families_with_title.to_csv(families_out, index=False)
    print(f"Families saved to : {families_out}")
    print(f"\nTotal runtime: {time.time() - t0:.1f}s")

    return results_df, families_df, pair_metrics, cluster_metrics


if __name__ == '__main__':
    args = parse_args()
    run_pipeline(args)
