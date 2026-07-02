"""
Decision layer: converts duplicate_score into an actionable label.

Thresholds are intentionally conservative (high precision over high recall).

Rationale:
  At large catalog scale (tens of millions of SKUs), a FALSE POSITIVE
  (merging two distinct products) harms customers immediately:
    - A valid listing disappears from search results
    - A customer looking for product B is shown product A
    - Supplier trust is damaged when their listing is wrongly removed

  A FALSE NEGATIVE (missing a real duplicate) is less immediately harmful:
    - The duplicate stays in the catalog
    - Customers see slightly redundant options
    - The system can catch it in the next pipeline run

  Therefore: HIGH bar for AUTO_DUPLICATE. Ambiguous pairs go to HUMAN_REVIEW.
  The Review layer (human + GenAI) handles the HUMAN_REVIEW queue.
"""


AUTO_DUPLICATE_THRESHOLD = 0.85   # Very high confidence required for auto-action
HUMAN_REVIEW_THRESHOLD = 0.65     # Below this: not worth human time


def make_decision(
    score: float,
    high_threshold: float = AUTO_DUPLICATE_THRESHOLD,
    review_threshold: float = HUMAN_REVIEW_THRESHOLD,
) -> str:
    """
    Assign a decision label to a candidate pair based on duplicate_score.

    Labels:
        AUTO_DUPLICATE  -> Score >= high_threshold. Confident enough to auto-resolve.
        HUMAN_REVIEW    -> Score in [review_threshold, high_threshold). Send to reviewer queue.
        NOT_DUPLICATE   -> Score < review_threshold. Discard as non-duplicate.
    """
    if score >= high_threshold:
        return 'AUTO_DUPLICATE'
    elif score >= review_threshold:
        return 'HUMAN_REVIEW'
    else:
        return 'NOT_DUPLICATE'
