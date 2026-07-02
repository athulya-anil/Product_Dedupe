"""
Evaluation module: measures pipeline quality against ground-truth labels.

Ground truth is derived from duplicate_group_id in the dataset:
  - Products sharing a duplicate_group_id are true duplicates.
  - We evaluate only AUTO_DUPLICATE predictions (what would be auto-resolved).

Metrics:
  Precision = TP / (TP + FP)  <- most important: avoid false merges
  Recall    = TP / (TP + FN)  <- secondary: catch as many real dupes as possible
  F1        = harmonic mean of precision and recall
"""

from itertools import combinations
from typing import Set, Tuple, Dict, Any
import pandas as pd


def build_ground_truth_pairs(df: pd.DataFrame) -> Set[Tuple[str, str]]:
    """
    Build the set of all true duplicate pairs from duplicate_group_id.
    Only groups with >1 product contribute pairs.
    Returns set of (pid_low, pid_high) tuples (normalized order).
    """
    true_pairs = set()
    for gid, group in df.groupby('duplicate_group_id'):
        pids = group['product_id'].tolist()
        if len(pids) > 1:
            for p1, p2 in combinations(sorted(pids), 2):
                true_pairs.add((p1, p2))
    return true_pairs


def evaluate(
    results_df: pd.DataFrame,
    true_pairs: Set[Tuple[str, str]],
) -> Dict[str, Any]:
    """
    Evaluate precision, recall, F1 for AUTO_DUPLICATE decisions.

    Args:
        results_df: Output DataFrame with columns product_id_1, product_id_2, decision
        true_pairs: Ground truth set of duplicate pairs

    Returns:
        Dict with metrics and false positive/negative details
    """
    predicted_pairs = set()
    auto_dups = results_df[results_df['decision'] == 'AUTO_DUPLICATE']
    for _, row in auto_dups.iterrows():
        p1, p2 = sorted([str(row['product_id_1']), str(row['product_id_2'])])
        predicted_pairs.add((p1, p2))

    tp = predicted_pairs & true_pairs
    fp = predicted_pairs - true_pairs
    fn = true_pairs - predicted_pairs

    precision = len(tp) / (len(tp) + len(fp)) if (len(tp) + len(fp)) > 0 else 0.0
    recall    = len(tp) / (len(tp) + len(fn)) if (len(tp) + len(fn)) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {
        'precision': precision,
        'recall':    recall,
        'f1':        f1,
        'n_true_pairs':      len(true_pairs),
        'n_predicted_pairs': len(predicted_pairs),
        'true_positives':    tp,
        'false_positives':   fp,
        'false_negatives':   fn,
    }


def print_evaluation_report(metrics: Dict[str, Any], results_df: pd.DataFrame):
    """Pretty-print evaluation results with FP/FN details."""
    print("\n" + "=" * 60)
    print("  EVALUATION RESULTS")
    print("=" * 60)
    print(f"  Ground truth duplicate pairs : {metrics['n_true_pairs']}")
    print(f"  Pairs predicted AUTO_DUPLICATE: {metrics['n_predicted_pairs']}")
    print(f"  True Positives  : {len(metrics['true_positives'])}")
    print(f"  False Positives : {len(metrics['false_positives'])}  <- wrong merges (costly!)")
    print(f"  False Negatives : {len(metrics['false_negatives'])}  <- missed duplicates")
    print("-" * 60)
    print(f"  Precision : {metrics['precision']:.3f}  <- % of predicted that are correct")
    print(f"  Recall    : {metrics['recall']:.3f}  <- % of true dupes caught")
    print(f"  F1 Score  : {metrics['f1']:.3f}")
    print("=" * 60)

    if metrics['false_positives']:
        print("\n  FALSE POSITIVES (predicted duplicate but NOT actually):")
        for (p1, p2) in sorted(metrics['false_positives']):
            rows = results_df[
                ((results_df['product_id_1'].astype(str) == p1) & (results_df['product_id_2'].astype(str) == p2)) |
                ((results_df['product_id_1'].astype(str) == p2) & (results_df['product_id_2'].astype(str) == p1))
            ]
            for _, row in rows.iterrows():
                print(f"    [{row['product_id_1']}] {row['title_1']}")
                print(f"    [{row['product_id_2']}] {row['title_2']}")
                print(f"    Score: {row['duplicate_score']:.3f}")
                print()

    if metrics['false_negatives']:
        print("\n  FALSE NEGATIVES (true duplicate but NOT detected at AUTO threshold):")
        for (p1, p2) in sorted(metrics['false_negatives']):
            print(f"    {p1} <-> {p2}  (check HUMAN_REVIEW queue -- may be captured there)")

    print()
