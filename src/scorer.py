"""
Pairwise scoring module.

For each candidate pair, compute multiple similarity signals and combine
them into a single duplicate_score in [0, 1].

Design philosophy:
- Text similarity (embedding cosine) is the primary signal but not the only one.
- Structured signals (brand, color, price, dimensions, size tokens) act as evidence to
  either boost or penalize text-similar pairs.
- A pair of sofas from different brands with very similar titles might score
  high on text but low on brand -> score pulled down -> avoids false merge.
- Same product in different sizes (60" vs 72" table, 5x8 vs 8x10 rug) must
  be caught by the size_token signal, which extracts explicit size numbers
  from titles and treats a mismatch as a strong variant indicator.
"""

import numpy as np
import re
from typing import Dict, Tuple, Set
import pandas as pd


# Feature weights -- must sum to 1.0
#
# Design rationale:
#   color_match (0.18): Color is the most reliable structural variant signal.
#     A gray sofa vs navy sofa are definitively different products. Color mismatches
#     (score=0.0) must exert enough penalty to push color-variants below 0.85 even
#     when text_sim is 0.88-0.91 (which happens for same-model different-color pairs).
#
#   size_token_match (0.12): Explicit size tokens (72in, 60in, 5x8, 8x10) are
#     deterministic variant signals. A 0.0 here combined with a price difference
#     must push size-variants below 0.85 even when text_sim is 0.93-0.96.
#
#   text_similarity (0.30): Reduced from 0.45 to make room for structural signals.
#     Still the dominant single feature, but structural mismatches can override it.
WEIGHTS = {
    'text_similarity':      0.30,  # Semantic content (primary but not dominant)
    'brand_match':          0.18,  # Same brand = strong evidence
    'category_match':       0.07,  # Sanity check; same category expected after blocking
    'color_match':          0.18,  # Different colors = definitive variant signal
    'price_similarity':     0.10,  # Price within ~10% is normal for duplicates
    'dimension_similarity': 0.05,  # Structural numeric check
    'size_token_match':     0.12,  # Explicit size numbers in titles (72" vs 60", 5x8 vs 8x10)
}

assert abs(sum(WEIGHTS.values()) - 1.0) < 1e-9, "Weights must sum to 1.0"


def brand_match_score(b1: str, b2: str) -> float:
    """Exact match after normalization (already done in preprocessing)."""
    if not b1 or not b2:
        return 0.5  # neutral if missing
    return 1.0 if b1.lower().strip() == b2.lower().strip() else 0.0


def category_match_score(c1: str, c2: str) -> float:
    """Should almost always be 1.0 after blocking, but included for completeness."""
    if not c1 or not c2:
        return 0.5
    return 1.0 if c1.lower().strip() == c2.lower().strip() else 0.0


def color_match_score(col1: str, col2: str) -> float:
    """
    Color mismatch is a strong signal for variants (not duplicates).
    If colors differ substantially, this penalizes the duplicate score.
    """
    if not col1 or not col2:
        return 0.5  # neutral if color unknown
    if col1 == col2:
        return 1.0
    # Partial match: if one color is mentioned in the other (e.g., "dark gray" vs "gray")
    if col1 in col2 or col2 in col1:
        return 0.7
    return 0.0


def price_similarity_score(p1: float, p2: float) -> float:
    """
    Price ratio similarity. Duplicate products should be priced identically
    or very close (same supplier <= 2%, different supplier <= 15%).
    """
    if p1 <= 0 or p2 <= 0:
        return 0.5  # neutral if price missing
    ratio = min(p1, p2) / max(p1, p2)
    return float(ratio)


def dimension_similarity_score(d1: dict, d2: dict) -> float:
    """
    Compare parsed dimension dicts. Returns similarity based on how close
    the numeric values are. Returns 0.5 (neutral) if dimensions unavailable.
    """
    if not d1 or not d2:
        return 0.5

    common_keys = set(d1.keys()) & set(d2.keys())
    if not common_keys:
        return 0.5

    similarities = []
    for key in common_keys:
        v1, v2 = d1[key], d2[key]
        if max(v1, v2) == 0:
            continue
        ratio = min(v1, v2) / max(v1, v2)
        similarities.append(ratio)

    return float(np.mean(similarities)) if similarities else 0.5


def extract_size_tokens(title: str) -> Set[str]:
    """
    Extract explicit size tokens from a product title. Size tokens are
    numeric quantities with units that distinguish size variants:
      - "72 inch" / '72"' / '72""'  -> {"72in"}
      - "60 inch" / '60"'           -> {"60in"}
      - "5x8" / "5 ft x 8 ft"       -> {"5x8"}  (rug sizes normalized)
      - "8x10"                       -> {"8x10"}
      - "3-Seat" / "3 Seater"        -> {"3seat"}
      - "Queen"                      -> {"queen"}
      - "5-shelf" / "5 shelf"        -> {"5shelf"}

    Normalization: lowercase, strip spaces, unify units.
    Rug format: "N ft x M ft" is normalized to "NxM" for consistent matching.
    """
    if not isinstance(title, str):
        return set()

    tokens = set()
    # Normalize double-quote escapes (CSV artifact: 72"" -> 72")
    t = title.lower().replace('""', '"')

    # Rug / grid sizes: NxM or N ft x M ft or N'xM' -> normalize all to NxM
    # Pattern: N ft x M ft (e.g., "5 ft x 8 ft")
    for m in re.finditer(r'\b(\d+)\s*ft\s*[x×]\s*(\d+)\s*ft\b', t):
        tokens.add(f"{m.group(1)}x{m.group(2)}")
    # Pattern: NxM (e.g., "5x8", "8x10")
    for m in re.finditer(r'\b(\d+)\s*[x×]\s*(\d+)\b', t):
        tokens.add(f"{m.group(1)}x{m.group(2)}")

    # Inch dimensions: 72", 72 inch, 72-inch (after double-quote normalization above)
    # Use (?!\d) instead of \b after quote since " is not a word character
    for m in re.finditer(r'(\d+)\s*(?:"(?!\d)|inch(?:es)?(?!\w)|-inch(?!\w))', t):
        val = m.group(1)
        tokens.add(f"{val}in")

    # Seat count: 3-seat, 3 seat, 3 seater, 3-seater
    for m in re.finditer(r'(\d+)\s*-?\s*seat(?:er)?\b', t):
        tokens.add(f"{m.group(1)}seat")

    # Shelf count: 5-shelf, 5 shelf
    for m in re.finditer(r'(\d+)\s*-?\s*shelf\b', t):
        tokens.add(f"{m.group(1)}shelf")

    # Drawer count: 6-drawer, 8-drawer
    for m in re.finditer(r'(\d+)\s*-?\s*drawer\b', t):
        tokens.add(f"{m.group(1)}drawer")

    # Bed sizes: queen, king, twin, full, california king
    for size in ('queen', 'king', 'twin', 'full', 'california king'):
        if size in t:
            tokens.add(size.replace(' ', ''))

    return tokens


def size_token_match_score(title1: str, title2: str) -> float:
    """
    Compare size tokens extracted from two product titles.

    Return values:
    - 1.0  : tokens match exactly (same sizes)
    - 0.5  : no size info available in either title (neutral)
    - 0.4  : one title has size tokens, the other doesn't (mild uncertainty)
    - 0.0  : both have size tokens but they conflict (definitive size variant signal)

    A score of 0.0 from this signal (weight=0.10) subtracts 0.10 from the
    total duplicate_score. Combined with any other signal that isn't 1.0,
    this reliably pushes confirmed size-variants below the 0.85 AUTO threshold.

    This catches: "72 inch" vs "60 inch" table, "5x8" vs "8x10" rug.
    """
    s1 = extract_size_tokens(title1)
    s2 = extract_size_tokens(title2)

    if not s1 and not s2:
        return 0.5  # no size info in either title

    if s1 == s2:
        return 1.0  # perfect size match

    if not s1 or not s2:
        # One has size tokens, the other doesn't: mild penalty (missing info)
        return 0.4

    # Both have size tokens but they differ: definitive size variant
    intersection = s1 & s2
    if not intersection:
        # No common size tokens at all -> clearly different sizes
        return 0.0

    # Partial overlap: Jaccard similarity (scaled down — still a mismatch)
    jaccard = len(intersection) / len(s1 | s2)
    return float(jaccard) * 0.6


def compute_duplicate_score(
    row1: pd.Series,
    row2: pd.Series,
    text_similarity: float,
) -> Tuple[float, Dict[str, float]]:
    """
    Compute a weighted duplicate_score for a candidate pair.

    Returns:
        (duplicate_score, individual_scores_dict)
    """
    scores = {
        'text_similarity':    text_similarity,
        'brand_match':        brand_match_score(row1.get('std_brand', ''), row2.get('std_brand', '')),
        'category_match':     category_match_score(row1.get('std_category', ''), row2.get('std_category', '')),
        'color_match':        color_match_score(row1.get('std_color', ''), row2.get('std_color', '')),
        'price_similarity':   price_similarity_score(float(row1.get('price', 0)), float(row2.get('price', 0))),
        'dimension_similarity': dimension_similarity_score(
            row1.get('parsed_dims', {}),
            row2.get('parsed_dims', {}),
        ),
        'size_token_match':   size_token_match_score(
            str(row1.get('title', '')),
            str(row2.get('title', '')),
        ),
    }

    duplicate_score = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
    return float(duplicate_score), scores
