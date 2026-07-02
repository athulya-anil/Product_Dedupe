# Product Catalog Semantic Deduplication Pipeline

A production-inspired MVP for detecting and resolving duplicate product listings in a large-scale e-commerce catalog, using semantic embeddings, ANN search, multi-signal scoring, graph clustering, and a precision-first decision framework.

Built as a production-grade reference implementation for large-scale e-commerce catalog deduplication.

---

## Table of Contents

1. [Problem Statement](#1-problem-statement)
2. [Why Deduplication Matters](#2-why-deduplication-matters)
3. [Types of Duplicates](#3-types-of-duplicates)
4. [System Design Overview](#4-system-design-overview)
5. [Stage 1 — Data Loading & Preprocessing](#5-stage-1--data-loading--preprocessing)
6. [Stage 2 — Embedding Generation](#6-stage-2--embedding-generation)
7. [Stage 3 — Candidate Generation via Blocking + ANN](#7-stage-3--candidate-generation-via-blocking--ann)
8. [Stage 4 — Pairwise Scoring](#8-stage-4--pairwise-scoring)
9. [Stage 5 — Decision Layer](#9-stage-5--decision-layer)
10. [Stage 6 — Graph Clustering](#10-stage-6--graph-clustering)
11. [Stage 7 — Evaluation](#11-stage-7--evaluation)
12. [Why Precision Over Recall](#12-why-precision-over-recall)
13. [TF-IDF vs Sentence Transformers — Results Comparison](#13-tf-idf-vs-sentence-transformers--results-comparison)
14. [Results on 100-Product Dataset](#14-results-on-100-product-dataset)
15. [Multimodal: How Images Would Be Used](#15-multimodal-how-images-would-be-used)
16. [How to Run](#16-how-to-run)
17. [Project Structure](#17-project-structure)
18. [Scaling to 40 Million Products](#18-scaling-to-40-million-products)
19. [What This MVP Does Not Cover (and Why)](#19-what-this-mvp-does-not-cover-and-why)

---

## 1. Problem Statement

An e-commerce catalog at scale contains tens of millions of SKUs contributed by thousands of suppliers. The same physical product — say, the Allform Ember 3-seat sofa in gray — can appear multiple times with:

- Different titles written by different copywriters ("Ember 3-Seat Sofa in Gray" vs "Ember Three Seat Sofa – Grey Fabric")
- Different description lengths and phrasings
- Different image sets (hero angle, lifestyle photo, white background)
- Different attribute formats (dimensions in inches vs feet, color listed as "charcoal" vs "dark gray")
- Different prices if submitted by two competing resellers

Traditional deduplication approaches fail here because:

- **Exact string match** misses any paraphrasing ("3-Seat" ≠ "Three Seat")
- **Fuzzy string match (edit distance)** has no semantic understanding ("Heathered Charcoal" and "Gray" have low token overlap but mean the same color)
- **Rule-based matching** on UPC/EAN works only when suppliers provide clean structured identifiers, which they often do not

The core challenge: find when two product records represent the same real-world item, without access to a canonical identifier, while simultaneously **not** confusing true duplicates with near-duplicates that are legitimately distinct:

| Pair | Should merge? | Why |
|---|---|---|
| "Ember Sofa Gray" vs "Ember Sofa Grey" | YES | Same product, different spelling of same color |
| "Ember Sofa Gray" vs "Ember Sofa Navy Blue" | NO | Color variant — different SKU |
| "Parsons Table 72 inch" vs "Parsons Table 60 inch" | NO | Size variant — different SKU |
| "HON Ignition Pro Chair" vs "HON Prominence 2 Chair" | NO | Different product from same brand |
| "Ember Sofa Gray" vs "Article Timber Sofa Charcoal" | NO | Competitor product, different brand |

---

## 2. Why Deduplication Matters

### Customer Experience

When duplicates proliferate, customers see the same product listed multiple times in search results with potentially different prices, photos, or missing attributes. This creates decision paralysis and erodes trust. A customer who clicks the listing with incomplete specs may receive an unexpected product and initiate a return — a costly failure mode.

### Supplier Trust

Suppliers submit catalog feeds expecting their listings to appear correctly and uniquely. When a duplicate is incorrectly identified and one supplier's listing is suppressed in favor of another's (a false positive), the aggrieved supplier escalates. This requires manual reversal, damages the supplier relationship, and may trigger platform churn. False positives in deduplication directly translate to supplier support tickets.

### Operational Efficiency

Duplicates inflate catalog size, which increases cost at every downstream stage:
- Search indexing over 40M products instead of 30M
- Recommendation model training on redundant data
- Attribute aggregation becomes fragmented (reviews split across listings instead of consolidated)
- Warehouse management systems see ghost inventory

### Revenue Impact

A canonical, deduplicated catalog enables product page consolidation: reviews, ratings, Q&A, and inventory signals from all duplicate records merge onto one canonical SKU. This single record benefits from consolidated social proof, improves search ranking (consolidated reviews signal popularity), and gives customers the most complete information — all of which increase conversion rates.

---

## 3. Types of Duplicates

Understanding the taxonomy is critical for designing the right system:

### Exact Duplicates
The same product submitted twice with identical or near-identical metadata. Often a supplier re-submission or ingestion bug. These should be **auto-resolved** — confidence is high.

### Near-Duplicates
Same physical product, different text. Slight title variation, description rewritten by a different copywriter, color spelled differently. The semantic content is the same even if the tokens differ. These are the **core problem** this pipeline is designed to solve.

### Option Variants
Same product line, different color or size. "Ember Sofa Gray" and "Ember Sofa Navy Blue" are from the same manufacturer, same model, but are distinct purchasable SKUs. At the product detail page level, they should be grouped under one parent listing as swatches — but they are **not duplicates** and must not be merged. Incorrectly merging them removes a valid option from the catalog.

### Transitive Duplicates
Product A is a duplicate of B, and B is a duplicate of C, but A and C were never directly compared. Without graph clustering, A and C remain in separate "groups" even though they should all be one family {A, B, C}. This is the problem Stage 6 (Union-Find) solves.

### Family Grouping (out of scope for this MVP)
Multiple products that are variants (color + size combinations) of the same base product, grouped under one parent. This is the "option variant" or "product family" problem — a layer above deduplication. This MVP focuses only on the duplicate detection layer.

---

## 4. System Design Overview

The pipeline implements the **Detect → Review → Resolve → Learn** loop, which is the industry-standard architecture for human-in-the-loop ML systems operating on high-stakes catalog data.

```
  Raw Catalog
  (CSV / Kafka stream)
         |
         v
  ┌──────────────────────┐
  │  Stage 1: PREPROCESS  │
  │  • Normalize text     │
  │  • Standardize color  │
  │  • Parse dimensions   │
  │  • Build combined text│
  └──────────┬───────────┘
             |
             v
  ┌──────────────────────┐
  │   Stage 2: EMBED      │
  │  • all-MiniLM-L6-v2  │
  │  • (TF-IDF fallback) │
  │  • L2-normalize       │
  └──────────┬───────────┘
             |
             v
  ┌───────────────────────┐
  │  Stage 3: CANDIDATES  │
  │  • Block by category  │
  │  • hnswlib HNSW ANN   │
  │  • Top-k per product  │
  │  • Deduplicate pairs  │
  └──────────┬────────────┘
             |
             v
  ┌──────────────────────┐
  │   Stage 4: SCORE      │
  │  • text_similarity    │
  │  • brand_match        │
  │  • color_match        │
  │  • size_token_match   │
  │  • price_similarity   │
  │  • dimension_sim      │
  │  → duplicate_score    │
  └──────────┬───────────┘
             |
      ┌──────┴────────────┐
      |                   |
      v                   v
 score >= 0.85      0.65 <= score < 0.85
      |                   |
      v                   v
 AUTO_DUPLICATE      HUMAN_REVIEW
      |                   |
      v                   v
 ┌─────────┐      ┌───────────────────┐
 │Stage 6: │      │      REVIEW       │
 │ CLUSTER │      │ Human + GenAI     │
 │Union-   │      │ side-by-side UI   │
 │Find     │      │ LLM explanation   │
 └────┬────┘      └────────┬──────────┘
      |                    |
      └──────────┬─────────┘
                 |
                 v
          ┌─────────────┐
          │    LEARN    │
          │ Log labels  │
          │ Retrain     │
          │ Calibrate   │
          │ thresholds  │
          └─────────────┘

   score < 0.65 → NOT_DUPLICATE → discarded
```

### Why this 4-phase loop?

**Detect** is fully automated. It runs continuously on new catalog ingestion events and on nightly batch jobs over the full catalog. The goal is to generate high-quality candidates with no false positives — not to catch every duplicate.

**Review** is the human-in-the-loop safety valve. Ambiguous pairs (score 0.65–0.85) are too risky to auto-resolve but too expensive to ignore. Human reviewers with GenAI assistance review these in a prioritized queue, making the final call.

**Resolve** executes the merge: selecting the canonical title, aggregating reviews, redirecting suppressed SKU traffic to the winner, and notifying affected suppliers. This is a separate service with its own transactional guarantees.

**Learn** is the flywheel. Every human decision in the Review layer gets logged as a labeled pair. Periodically (weekly or monthly), the model retrains on this growing dataset, and thresholds are recalibrated. Over time, the AUTO_DUPLICATE threshold can safely be lowered as the model improves, reducing human review volume.

---

## 5. Stage 1 — Data Loading & Preprocessing

**File:** `src/preprocessor.py`

### What it does

Raw product data arrives with inconsistent formatting from thousands of suppliers. Preprocessing normalizes everything into a consistent representation before any ML work begins.

```python
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df['std_brand']    = df['brand'].apply(standardize_brand)
    df['std_color']    = df['color'].apply(standardize_color)
    df['std_category'] = df['category'].str.strip().str.title()
    df['parsed_dims']  = df['dimensions'].apply(parse_dimensions)
    df['combined_text'] = df.apply(build_combined_text, axis=1)
    return df
```

Five operations are applied:

1. **Text normalization** — Lowercase, remove punctuation, collapse whitespace
2. **Color standardization** — A synonym map normalizes color variants to canonical forms
3. **Brand standardization** — `.title()` normalization handles "IKEA" vs "Ikea" vs "ikea"
4. **Dimension parsing** — Regex extracts numeric dicts from free-text like `"87"W x 38"D x 33"H"`
5. **Combined text field** — Title + description + brand + category → one string for embedding

### The Color Synonym Map — why it exists

```python
COLOR_SYNONYMS = {
    "grey":         "gray",
    "charcoal":     "dark gray",
    "navy blue":    "navy",
    "espresso":     "dark brown",
    "walnut":       "brown",
    "brushed nickel": "silver",
    "matte black":  "black",
    "white lacquer": "white",
    ...
}
```

Color is used downstream in the scorer as a **structural variant rejection signal**. If "Grey" and "Gray" are not resolved to the same canonical form before scoring, the `color_match` function returns 0.0 — treating a gray-vs-grey sofa as a color variant and wrongly penalizing it. The synonym map is deterministic and auditable; no threshold to tune.

**Why not fuzzy matching on color?** Fuzzy matching introduces a similarity threshold that needs calibration. A deterministic map is cheaper, more explainable to reviewers, and less likely to drift. The map is also easy to extend: when a new color name appears in supplier feeds, you add one line.

### Dimension parsing — why not keep it as text?

```python
def parse_dimensions(dim_str: str) -> dict:
    # "87"W x 38"D x 33"H"  →  {width: 87.0, depth: 38.0, height: 33.0}
    # "5'x8'"               →  {width: 5.0, height: 8.0}
    # "36"Dia x 16"H"       →  {width: 36.0, height: 16.0}
```

The raw string `"87"W x 38"D x 33"H"` cannot be meaningfully compared to `"87W x 38D x 33H"` or `"87 x 38 x 33 inches"` using text similarity. Parsing into `{width: 87, depth: 38, height: 33}` enables a ratio comparison: two products within 5% of each other score near 1.0; a 72-inch table vs a 60-inch table scores 0.83. The numeric comparison is **meaningful**; the string comparison is not.

### Why combine title + description + brand + category into one embedding field?

The embedding model needs the **full semantic context** of a product:
- Title alone: "Ember Sofa" could match dozens of sofas
- Description adds distinguishing details absent from short titles
- Brand anchors identity (Allform Ember ≠ Article Ember)
- Category provides domain context (furniture vocabulary weighted differently from electronics)

**What is deliberately excluded from the combined text: color, dimensions, price.** These are kept as structured signals for the scorer because embedding them would teach the model to treat color differences as product differences, reducing recall for near-duplicates written with different color language. Structured signals with known semantics are better handled by explicit feature engineering.

---

## 6. Stage 2 — Embedding Generation

**File:** `src/embedder.py`

### What it does

The combined text for each product is encoded into a dense vector. Products with the same semantic meaning land close together in this space, regardless of exact words used.

```python
class Embedder:
    def __init__(self, use_sentence_transformers: bool = True):
        self._load(use_sentence_transformers)

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.method == 'sentence_transformers':
            # normalize_embeddings=True → L2-normalized output
            return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        else:
            vectors = self.vectorizer.transform(texts).toarray()
            return normalize(vectors, norm='l2')  # L2-normalize TF-IDF too
```

**Primary: `all-MiniLM-L6-v2` (sentence-transformers)**
- 6-layer transformer fine-tuned on 1 billion sentence pairs using contrastive learning
- Produces 384-dimensional vectors
- Understands paraphrases: "3-Seat" ≈ "Three Seat", "Grey" ≈ "Gray", "Modular Sofa" ≈ "Sectional Sofa"
- Runs on CPU in ~3s for 100 products

**Fallback: TF-IDF with bigrams**
- Bag-of-words; no semantic understanding
- Bigrams capture phrases like "brushed nickel" or "mesh chair"
- `sublinear_tf=True` dampens high-frequency terms
- Runs with no downloads, no GPU

### Why L2-normalize the output vectors?

Without normalization, cosine similarity between vectors u and v requires computing `u·v / (|u|·|v|)` — two norm calculations plus a dot product. After L2 normalization, `|u| = |v| = 1`, so cosine similarity collapses to `u·v` — a pure dot product.

This matters for three reasons:

1. **FAISS compatibility.** FAISS's `IndexFlatIP` (inner product) is the fastest exact search mode and assumes normalized vectors. Designing for this from day one means the MVP is directly portable to FAISS at scale — no code changes needed in the similarity layer.

2. **hnswlib compatibility.** hnswlib's `space='cosine'` also operates on the assumption that distances are computed on L2-normalized vectors for the inner product to equal cosine similarity.

3. **Consistent semantics.** When you normalize, all vectors lie on the unit hypersphere. Distance in this space = angle between vectors = semantic dissimilarity. A similarity of 0.95 always means the same thing regardless of the original vector magnitude.

### Why `all-MiniLM-L6-v2` and not a larger model?

`all-mpnet-base-v2` produces 768-dim vectors (2× storage) and is ~3× slower with ~2–3% better recall. For 40M products, 2× storage is ~120GB vs ~60GB — a meaningful infrastructure cost for marginal gain. The gap closes further with domain fine-tuning. LLMs like GPT-4o produce superior embeddings but at 100× the cost — right for the Review layer, not for bulk embedding.

A production system would replace `all-MiniLM-L6-v2` with a domain-tuned model fine-tuned on catalog-specific product pairs. Domain fine-tuning teaches furniture-specific semantics ("settee" ≈ "loveseat", "credenza" ≈ "sideboard") and typically adds 5–15 F1 points.

---

## 7. Stage 3 — Candidate Generation via Blocking + ANN

**File:** `src/candidate_generator.py`

### The scale problem

Comparing every product pair is O(n²). At 40M products, that is 8×10¹⁴ comparisons — computationally infeasible. Candidate generation reduces this to a tractable number using a two-step approach: **blocking** followed by **Approximate Nearest Neighbor (ANN) search**.

### Step 1: Blocking by category

```python
for block_val, group in df.groupby('std_category'):
    indices = group.index.tolist()
    block_embeddings = embeddings[indices]
    raw_pairs = search_fn(block_embeddings, top_k, min_text_similarity)
```

Products are grouped by `std_category`. Only products in the same category block are compared. A sofa is only checked against other sofas, never against dining tables.

**Why block on category (not brand)?**

Category is the most reliable blocking key because:
- Duplicates always share the same category — structural guarantee
- Category is always populated; brand is often missing or inconsistent
- Brand blocking would miss duplicates where two resellers list the same product under different brand names (e.g., the manufacturer brand vs the distributor brand)

Category blocking cuts the comparison space by a factor of `n / avg_block_size`. With 23 categories across 100 products (~4.3 avg block size), the reduction is ~95%.

### Step 2: ANN search within each block — hnswlib HNSW

For each block, we use **hnswlib** (Hierarchical Navigable Small World graphs) for ANN search:

```python
def _search_block_hnsw(embeddings, top_k, min_similarity):
    n, dim = embeddings.shape
    k = min(top_k + 1, n)  # +1 because self is always nearest neighbor

    index = hnswlib.Index(space='cosine', dim=dim)
    index.init_index(max_elements=n, ef_construction=200, M=16)
    index.add_items(embeddings.astype('float32'), list(range(n)))
    index.set_ef(50)

    # hnswlib returns (indices, distances) where distance = 1 - cosine_similarity
    neighbor_indices, distances = index.knn_query(embeddings.astype('float32'), k=k)

    for i in range(n):
        for rank in range(k):
            j = int(neighbor_indices[i][rank])
            sim = float(1.0 - distances[i][rank])  # convert distance → similarity
            if j != i and sim >= min_similarity:
                pairs.append((i, j, sim))
```

**What is HNSW?**

HNSW builds a multi-layer proximity graph at index time. Each node (product) connects to M=16 nearest neighbors per layer. Layers form a hierarchy: the top layer has few nodes with long-range connections; the bottom layer has all nodes with short-range connections.

At query time, the algorithm navigates this graph greedily from the top layer down, following edges toward the query vector, achieving **sublinear search time**. This is the same algorithm used inside Weaviate, Pinecone, and Milvus in production.

**Key hnswlib parameters:**
- `ef_construction=200` — candidate list size during graph construction. Higher = better recall, slower build.
- `M=16` — bidirectional links per node. Higher = better recall, more memory. Standard production value.
- `ef=50` — candidate list size during search. Higher = better recall, slower query.
- `space='cosine'` — returns distances where `distance = 1 - cosine_similarity`, so we convert back: `sim = 1.0 - distance`.

**Why hnswlib over FAISS on this machine?**

`faiss-cpu` was tried but produced segfaults on macOS x86_64 at the versions compatible with Python 3.10. hnswlib installed cleanly, provides the same HNSW algorithm, and the interface is nearly identical. In production on Linux GPU servers, FAISS `IndexIVFPQ` would be used instead (PQ compression handles 40M embeddings in GPU VRAM).

**Fallback for small blocks or when hnswlib is not installed:**

```python
def _search_block_sklearn(embeddings, top_k, min_similarity):
    from sklearn.metrics.pairwise import cosine_similarity
    sim_matrix = cosine_similarity(embeddings)
    # full O(n²) computation within this block
```

The fallback computes the exact similarity matrix within the block. This is fine for small blocks (< 1000 products) but infeasible for large ones.

### Why top-k neighbors instead of a hard similarity threshold at this stage?

A hard threshold (e.g., "only keep pairs with text_similarity > 0.7") would miss real duplicates where a key product detail is missing from one title, producing moderate text similarity. Top-k keeps the k most similar neighbors regardless of absolute score, ensuring the pairwise scorer (with more signals) gets a chance to evaluate them. The `min_text_similarity=0.3` floor prevents completely unrelated products from flowing through.

### Pair deduplication

Without deduplication, product A → B and product B → A would both be generated when iterating. A pair is scored once:

```python
pair_key = (min(global_i, global_j), max(global_i, global_j))
if pair_key not in seen_pairs:
    seen_pairs.add(pair_key)
    candidates.append({...})
```

---

## 8. Stage 4 — Pairwise Scoring

**File:** `src/scorer.py`

### What it does

For each candidate pair, seven signals are computed and combined into a single `duplicate_score` in [0, 1]:

```python
WEIGHTS = {
    'text_similarity':      0.30,  # Semantic content (primary but not dominant)
    'brand_match':          0.18,  # Same brand = strong evidence
    'color_match':          0.18,  # Different colors = definitive variant signal
    'size_token_match':     0.12,  # Explicit size numbers in titles
    'price_similarity':     0.10,  # Price within ~10% is normal for duplicates
    'category_match':       0.07,  # Sanity check after blocking
    'dimension_similarity': 0.05,  # Structural numeric check
}

duplicate_score = sum(WEIGHTS[k] * scores[k] for k in WEIGHTS)
```

All signals are normalized to [0, 1]. All weights sum to exactly 1.0 (enforced by an assertion at load time).

### Signal-by-signal breakdown

**`text_similarity` (0.30) — the primary signal, but deliberately not dominant**

Cosine similarity between the two L2-normalized embedding vectors. Captures semantic meaning: "Three Seat" and "3-Seat" produce nearly identical embeddings; "Gray" and "Grey" produce nearly identical embeddings.

Weight capped at 0.30 by design. If raised above ~0.45, text similarity alone can push color variants (gray sofa vs navy sofa, text_sim ≈ 0.91) above the AUTO_DUPLICATE threshold. At 0.30, a structural mismatch like `color_match=0.0` (weight 0.18) has enough leverage to pull the total score below 0.85.

**`brand_match` (0.18) — same brand is strong evidence**

```python
def brand_match_score(b1: str, b2: str) -> float:
    if not b1 or not b2:
        return 0.5  # neutral if missing
    return 1.0 if b1.lower() == b2.lower() else 0.0
```

Binary: 1.0 if brands match, 0.0 if not, 0.5 if either is missing. Weighted at 0.18 because different-brand pairs are almost never duplicates — they are either competitor products or supplier data errors.

**`color_match` (0.18) — the primary variant rejection signal**

```python
def color_match_score(col1: str, col2: str) -> float:
    if not col1 or not col2:
        return 0.5   # neutral
    if col1 == col2:
        return 1.0   # perfect match
    if col1 in col2 or col2 in col1:
        return 0.7   # partial: "dark gray" contains "gray"
    return 0.0       # different colors = variant signal
```

This is the most important guard against variant mis-merges. A gray sofa and a navy sofa have text similarity ~0.91 but `color_match=0.0`. With weight 0.18, that subtracts 0.18 from the total score, pulling it well below the 0.85 threshold.

Color normalization in Stage 1 is what makes this work: "grey" and "gray" are both resolved to "gray" before this function runs, so the `col1 == col2` branch fires correctly.

**`size_token_match` (0.12) — catches what embeddings miss**

```python
def extract_size_tokens(title: str) -> Set[str]:
    # "CB2 Parsons Dining Table 72 inch"  → {"72in"}
    # "CB2 Parsons Dining Table 60 inch"  → {"60in"}
    # "Safavieh Evoke Rug 5x8"            → {"5x8"}
    # "IKEA MALM Queen Bed Frame"         → {"queen"}
    # "Sauder 5-Shelf Bookcase"           → {"5shelf"}
```

Semantic embeddings do not reliably distinguish size variants. "Parsons Table 72 inch" and "Parsons Table 60 inch" have text similarity ~0.95 — the only difference is a number, and transformers treat numbers inconsistently. Size tokens extract explicit numeric quantities with units from titles via regex.

Scoring logic:
- Both have tokens, they match → 1.0
- Neither has tokens → 0.5 (no information, neutral)
- One has tokens, other doesn't → 0.4 (mild uncertainty)
- Both have tokens, none in common → 0.0 (definitive size variant)
- Partial overlap → Jaccard × 0.6

**`price_similarity` (0.10) — corroboration, not primary evidence**

```python
def price_similarity_score(p1, p2):
    if p1 <= 0 or p2 <= 0:
        return 0.5
    return min(p1, p2) / max(p1, p2)
```

True duplicates are almost always the same price (same MSRP). But price alone is unreliable: two different resellers may price the same product ±15% apart. Weighted at 0.10 — enough to boost confidence for exact-price pairs and add mild penalty for large gaps, but cannot make or break a decision alone.

**`category_match` (0.07) — blocking sanity check**

After blocking by category, all pairs should share a category (this is always 1.0 in practice). Included as a diagnostic: a `category_match=0.0` result would indicate a bug in the blocking logic.

**`dimension_similarity` (0.05) — structural corroboration when present**

```python
def dimension_similarity_score(d1: dict, d2: dict) -> float:
    # {width:87, depth:38, height:33} vs {width:87, depth:38, height:33} → 1.0
    # {width:72} vs {width:60}                                           → 0.83
    common_keys = set(d1.keys()) & set(d2.keys())
    return mean([min(d1[k], d2[k]) / max(d1[k], d2[k]) for k in common_keys])
```

Lowest weight (0.05) because dimension data is frequently missing or inconsistently formatted in supplier feeds. Useful when present; neutral (0.5) when absent.

### Why a weighted linear combination and not a ML model?

For an MVP with labeled data in the hundreds, a weighted linear combination is:

- **Auditable:** Every score is explainable — "scored 0.87 because text=0.91, brands matched, colors matched, but price differed 8%"
- **Adjustable:** Weights can be tuned based on business feedback without retraining
- **Reviewable by non-engineers:** Human reviewers in the queue can understand and trust the breakdown
- **Foundation for future ML:** At scale with thousands of labeled pairs, replace the hand-tuned weights with logistic regression or XGBoost on these same 7 features — the feature engineering remains identical

---

## 9. Stage 5 — Decision Layer

**File:** `src/decision.py`

### What it does

Maps `duplicate_score` to one of three actionable labels:

```python
AUTO_DUPLICATE_THRESHOLD = 0.85
HUMAN_REVIEW_THRESHOLD   = 0.65

def make_decision(score, high_threshold=0.85, review_threshold=0.65) -> str:
    if score >= high_threshold:
        return 'AUTO_DUPLICATE'
    elif score >= review_threshold:
        return 'HUMAN_REVIEW'
    else:
        return 'NOT_DUPLICATE'
```

### Why three labels?

A binary "duplicate / not duplicate" system forces action on uncertain cases. Three labels create a **confidence-gated** architecture: act automatically only when confident, route uncertainty to humans, discard clear non-duplicates. This is standard in production ML systems where mistakes have asymmetric costs.

### Why 0.85 for AUTO_DUPLICATE?

Derived from the asymmetric cost analysis in Section 12. It is the score above which, in the sample dataset, all true duplicates cluster and no false positives appear. In production, this threshold would be calibrated empirically: sample 1% of auto-resolved pairs monthly for human review, plot precision vs threshold, set the threshold where precision ≥ 0.97.

### Why 0.65 for HUMAN_REVIEW?

Below 0.65, pairs tend to be genuinely distinct products that happen to share a category and vocabulary (two sofas from the same brand but different models). Routing these to human review wastes reviewer time on obvious non-duplicates. The 0.65 floor keeps the review queue focused on genuinely ambiguous cases.

---

## 10. Stage 6 — Graph Clustering

**File:** `src/graph_clusterer.py`

### The transitive closure problem

Pairwise detection gives us edges: A↔B (duplicate), B↔C (duplicate). But A and C may never have been directly compared — they weren't each other's top-k neighbor. Without graph reasoning, they remain in separate groups. But logically, if A=B and B=C, then A, B, and C are all the same product and belong in one family.

This is the **transitive closure** problem. The solution is to build a graph from all confirmed duplicate pairs and find its **connected components** — each component is a product family.

### Union-Find (Disjoint Set Union)

```python
class UnionFind:
    def __init__(self, elements):
        self.parent = {e: e for e in elements}  # each element is its own root
        self.rank   = {e: 0 for e in elements}

    def find(self, x):
        """Find root with path compression."""
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])  # flatten tree
        return self.parent[x]

    def union(self, x, y):
        """Union by rank: attach smaller tree under larger root."""
        rx, ry = self.find(x), self.find(y)
        if rx == ry:
            return  # already in same component
        if self.rank[rx] < self.rank[ry]:
            rx, ry = ry, rx
        self.parent[ry] = rx
        if self.rank[rx] == self.rank[ry]:
            self.rank[rx] += 1
```

For every AUTO_DUPLICATE pair, we call `uf.union(product_id_1, product_id_2)`. Every product starts as its own singleton. After all edges are added, connected components are extracted: each component is a product family.

```python
def build_families(df, results_df, confirmed_label='AUTO_DUPLICATE'):
    all_products = df['product_id'].astype(str).tolist()
    uf = UnionFind(all_products)

    confirmed_pairs = results_df[results_df['decision'] == confirmed_label]
    for _, row in confirmed_pairs.iterrows():
        uf.union(str(row['product_id_1']), str(row['product_id_2']))

    components = uf.get_components()
    # canonical member = lowest product_id alphabetically (deterministic)
    canonical_pid = min(members)
```

**Path compression:** On `find()`, the tree is flattened so all nodes point directly to the root. Future `find()` calls are O(1).

**Union by rank:** Always attach the shorter tree under the root of the taller tree. Keeps tree height at O(log n).

Together these give **O(α(n))** time per operation — practically O(1) for any realistic n (α is the inverse Ackermann function, never exceeds 4 for any dataset that fits in the universe).

### Why not K-means?

K-means is the wrong tool for this problem for three reasons:

**1. K is unknown.** K-means requires specifying how many clusters to find. In a 40M product catalog, you don't know how many duplicate families exist. Union-Find discovers this automatically — the number of multi-member components is the answer.

**2. K-means assigns every product to a cluster.** In reality, most products are singletons (no duplicate exists). K-means would force-assign every product to one of K groups, creating millions of false families.

**3. K-means assumes spherical, density-based clusters.** Duplicate families are not spherical density regions in embedding space — they are small, tight connected components in a sparse similarity graph. The graph structure captures transitive relationships that embedding-space density cannot.

### Why not HDBSCAN on embeddings directly?

HDBSCAN clusters based on embedding density, bypassing the structured scoring signals (color, size, brand) entirely. A gray sofa and a navy sofa are close in embedding space; HDBSCAN might cluster them together. Union-Find only connects products that passed all 7 scoring signals above 0.85 — it inherits the precision guarantees of the scoring layer.

### Output: families DataFrame

```
Family [P081] — 3 members
  [P081] Lifestyle Solutions Sectional Sofa L-Shape Reversible Gray  ← canonical  [gt: GROUP_SEC_TRIPLE]
  [P082] Lifestyle Solutions L-Shape Gray Sectional with Reversible Chaise         [gt: GROUP_SEC_TRIPLE]
  [P083] Gray Reversible L-Shaped Sectional Sofa by Lifestyle Solutions            [gt: GROUP_SEC_TRIPLE]
```

The canonical member (for the Resolve layer to use as the target listing) is the alphabetically lowest product_id — a deterministic, reproducible choice that does not depend on processing order.

### Cluster quality evaluation

Two metrics measure family-level quality against ground truth:

**Cluster Precision:** Of all predicted multi-member families, what fraction are "pure" — all members belong to the same ground-truth duplicate group? An impure family means two distinct products were merged into one family (over-merge).

**Cluster Recall:** Of all true duplicate groups in ground truth, what fraction were fully recovered as a single predicted family? A missed true group means it was split across two or more predicted families (under-merge).

On the 100-product dataset:
- Cluster Precision: **1.000** (23/23 families are pure)
- Cluster Recall: **1.000** (23/23 true groups recovered)

---

## 11. Stage 7 — Evaluation

**File:** `src/evaluator.py`

### What it does

Ground truth is derived from `duplicate_group_id` in the dataset. Products sharing a group ID are true duplicates. The evaluator:

1. Builds the set of all true duplicate pairs from ground-truth labels
2. Builds the set of all predicted duplicate pairs (AUTO_DUPLICATE decisions)
3. Computes TP, FP, FN
4. Prints Precision, Recall, F1
5. Reports FP and FN details for threshold debugging

```python
def build_ground_truth_pairs(df) -> Set[Tuple[str, str]]:
    true_pairs = set()
    for gid, group in df.groupby('duplicate_group_id'):
        pids = group['product_id'].tolist()
        if len(pids) > 1:
            for p1, p2 in combinations(sorted(pids), 2):
                true_pairs.add((p1, p2))
    return true_pairs
```

Note: for a triple group {A, B, C}, this generates 3 pairs: (A,B), (A,C), (B,C). The evaluation checks whether all 3 are detected.

### Why evaluate only AUTO_DUPLICATE?

AUTO_DUPLICATE is the only label that triggers automatic action without human oversight. This measures the most important property: "of the pairs we acted on without human review, how often were we right?" HUMAN_REVIEW pairs are resolved by humans — their recall contribution is counted as part of the overall system recall, not this automated pipeline's recall alone.

---

## 12. Why Precision Over Recall

This is the most important architectural decision. Every component of the pipeline reflects it.

### The cost asymmetry

**Cost of a False Positive (wrong merge) — HIGH:**
1. A valid product listing is suppressed from the catalog and search
2. Customers searching for that product see nothing or a different product
3. In-flight orders may hit fulfillment disruption
4. The supplier sees their listing disappear and contacts support
5. Manual reversal requires identifying the error, reversing the merge, re-indexing the SKU, supplier communication, and sometimes credit
6. Estimated cost: hours of engineering and operations time plus supplier trust damage

**Cost of a False Negative (missed duplicate) — LOW:**
1. A duplicate listing remains in the catalog
2. Customers see two slightly redundant listings — mildly confusing, not harmful
3. Reviews and ratings remain split instead of consolidated — minor conversion impact
4. The pipeline catches it on the next run
5. No immediate customer harm; no supplier trust damage; no reversal required

**The math:** One false positive costs 10–50× the operational damage of one false negative. Therefore: maximize precision, accept lower recall, route uncertain cases to humans.

### How this shapes every design decision

| Decision | How it reflects precision-first |
|---|---|
| AUTO threshold at 0.85 | Only act when very confident |
| 7 scoring signals not 1 | Structural mismatches (color, size) override high text similarity |
| Color and size weights at 0.18 and 0.12 | Primary mechanisms for rejecting variant pairs |
| 0.5 neutral for missing data | Missing brand/color/dimension should not penalize a potentially valid pair |
| HUMAN_REVIEW band 0.65–0.85 | Ambiguous cases get human judgment, not auto-action |

---

## 13. TF-IDF vs Sentence Transformers — Results Comparison

Running the pipeline with both embedding strategies on the 44-product dataset reveals the fundamental difference between keyword matching and semantic understanding:

| Metric | TF-IDF (fallback) | all-MiniLM-L6-v2 |
|---|---|---|
| **Precision** | 1.000 | 1.000 |
| **Recall** | 0.091 | 1.000 |
| **F1** | 0.167 | 1.000 |
| AUTO_DUPLICATE | 1 / 11 | 11 / 11 |
| HUMAN_REVIEW | 18 pairs | 12 pairs |
| Embedding dimension | ~2,192 (sparse) | 384 (dense) |
| Runtime | 0.1s | 8.5s |

### Why TF-IDF recall is so low

TF-IDF represents text as bags of tokens. Two texts are similar only if they share many of the same words. Duplicate pairs are intentionally written with paraphrased language:

- "Ember 3-Seat Sofa" vs "Ember Three Seat Sofa" → TF-IDF: "3-seat" ≠ "three seat"
- "Brushed Nickel" vs "Brushed Nickel Finish" → slight overlap but penalty for extra token
- "5-Shelf Bookcase Espresso" vs "5 Shelf Bookcase in Espresso Brown" → partial overlap

Result: TF-IDF text similarity for true duplicate pairs clusters around 0.40–0.55, pushing total weighted scores to 0.75–0.84 — all HUMAN_REVIEW, not AUTO_DUPLICATE.

### Why semantic embeddings solve this

`all-MiniLM-L6-v2` was fine-tuned to place paraphrases close in embedding space. "3-Seat" and "Three Seat" produce nearly identical 384-dimensional vectors. Duplicate pair text similarity scores jump to 0.88–0.97, pushing all 11 true pairs cleanly above 0.85.

### Why precision is 1.000 for both

Precision holds for both because the structured signals do the variant rejection regardless of text similarity:
- Gray sofa vs Navy sofa: color_match=0.0 → total ~0.72 → HUMAN_REVIEW ✓
- 72-inch table vs 60-inch table: size_token=0.0 + price differs → total ~0.73 → HUMAN_REVIEW ✓
- HON Ignition vs HON Prominence: text_similarity ~0.45 → NOT_DUPLICATE ✓

**The lesson: semantic embeddings drive recall. Structured signals protect precision. Both are necessary.**

---

## 14. Results on 100-Product Dataset

The expanded dataset has 100 products across 23 categories with 29 true duplicate pairs, including 3 triple groups (each requiring transitive closure to resolve fully):

- `GROUP_SEC_TRIPLE`: P081 / P082 / P083 (Lifestyle Solutions sectional sofa)
- `GROUP_DR_TRIPLE`: P084 / P085 / P086 (Prepac 6-drawer dresser)
- `GROUP_RUG_TRIPLE`: P087 / P088 / P089 (Well Woven Moroccan rug)

**Pipeline output:**

```
[3/6] Generating candidates via blocking + cosine similarity...
  Search engine  : hnswlib (HNSW)
  Blocks searched: 23
  Candidate pairs: 180

[4/6] Scoring 180 candidate pairs...
  Decision summary:
    AUTO_DUPLICATE: 29
    HUMAN_REVIEW: 40
    NOT_DUPLICATE: 111

[5/6] Running graph clustering (Union-Find on confirmed pairs)...
  Union-Find: 29 confirmed edges processed.
  Found 23 duplicate families, 51 singletons.

  Cluster Precision  : 1.000  (23/23 families are pure)
  Cluster Recall     : 1.000  (23/23 true groups recovered)

[6/6] Evaluating pairwise detection against ground truth...
  Ground truth: 29 true duplicate pairs.
  True Positives  : 29
  False Positives : 0
  False Negatives : 0
  Precision : 1.000
  Recall    : 1.000
  F1 Score  : 1.000
Total runtime: 10.3s
```

**Notable results on tricky cases:**

The triple groups required the Union-Find to resolve transitivity. For `GROUP_SEC_TRIPLE`:
- P081↔P082 was detected as AUTO_DUPLICATE (both directly compared as top-k neighbors)
- P082↔P083 was detected as AUTO_DUPLICATE
- P081 and P083 were **never directly compared** — they were not in each other's top-5 neighbors
- Union-Find resolved the transitive chain: `union(P081, P082)` + `union(P082, P083)` → family {P081, P082, P083}

Tricky negatives were correctly rejected:
- P079 (Homelegance gray sectional) and P080 (Dorel Living gray sectional) — similar gray sectionals from different brands — stayed as singletons. `brand_match=0.0` (weight 0.18) provided sufficient penalty.

---

## 15. Multimodal: How Images Would Be Used

The current pipeline uses only text. A production system would add image similarity as an 8th scoring signal. Here is how it would work and why.

### Why not compare images as bytes or Base64?

Base64 encodes the raw pixel bytes of an image as text. Two photos of the same sofa will have completely different Base64 strings if:
- One is 800×600, the other is 1200×900 (different resolution)
- One has a white background, the other is a lifestyle room scene
- One is JPEG (lossy), the other is PNG (lossless)
- One is slightly brighter (different camera exposure)

Base64 comparison gives **0% recall** on real catalog data. Supplier images of the same product taken at different times, angles, or settings never share the same bytes.

### pHash — fast pixel-structure comparison

pHash (perceptual hash) is smarter:
1. Shrink the image to 32×32 grayscale
2. Run a DCT (same math as JPEG compression)
3. Take the top-left 8×8 DCT coefficients (low-frequency = shape and structure)
4. Threshold each coefficient → 64-bit binary hash

Two photos of the same product with minor lighting or resize differences → Hamming distance < 10. Fast (microseconds) and works well for near-identical images.

pHash fails when the same product appears from a different angle, in a lifestyle vs studio setting, or in different colorways photographed separately. It compares pixel structure, not semantic content.

### CLIP embeddings — semantic image understanding

**CLIP** (Contrastive Language-Image Pretraining, OpenAI 2021) was trained on 400M (image, caption) pairs with a contrastive objective: pull matching image-text pairs together in embedding space, push non-matching pairs apart.

The result: image embeddings and text embeddings live in the **same vector space**.

```python
from PIL import Image
from transformers import CLIPProcessor, CLIPModel

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

image = Image.open("sofa.jpg")
inputs = processor(images=image, return_tensors="pt")
image_embedding = model.get_image_features(**inputs)  # shape: [1, 512]
```

Two photos of the same sofa from different angles → very close in CLIP embedding space. A sofa and a lamp → far apart. The embedding captures **what the object is**, not **what pixels it contains**.

### Why embed BOTH image and text? Why not just image?

Text and image are complementary signals — each catches what the other misses:

**Case: text is vague, image disambiguates**
```
Title A: "Safavieh Monaco Area Rug 5x8"
Title B: "Safavieh Monaco Collection Rug 5x8"
```
These titles look nearly identical. But if image A is a navy geometric pattern and image B is a cream floral, the image embeddings will be far apart → prevents false merge. Color in text fields is often missing or inconsistent; images don't lie.

**Case: image is ambiguous, text disambiguates**
```
Image A: lifestyle photo of a gray sofa in a bright living room
Image B: similar lifestyle photo of a different gray sofa
Image similarity: 0.78 (high, because the scenes look similar)
```
But:
```
Brand A: Article | Brand B: West Elm
```
Brand mismatch + different model name → scorer catches this as NOT_DUPLICATE. Images alone would false-merge.

### Scoring with images as the 8th signal

Adding image similarity to the pipeline:

```python
WEIGHTS = {
    'text_similarity':      0.25,  # reduced slightly from 0.30
    'brand_match':          0.18,
    'color_match':          0.15,  # reduced slightly from 0.18
    'size_token_match':     0.12,
    'image_similarity':     0.15,  # NEW — pHash or CLIP cosine sim
    'price_similarity':     0.10,
    'category_match':       0.03,
    'dimension_similarity': 0.02,
}
```

The implementation would use pHash as a fast pre-filter (microseconds, catches exact-image matches) and CLIP cosine similarity as the actual score when pHash is uncertain.

### How production systems handle this

1. **Offline pipeline:** Every supplier image gets embedded via a fine-tuned CLIP model. Embedding stored in a vector DB keyed by `(product_id, image_position)`.
2. **pHash as fast pre-filter:** If Hamming distance < 8, flag as near-identical image → strong duplicate signal.
3. **CLIP as scoring signal:** Image embedding cosine similarity added as a feature to the scoring layer.
4. **Fine-tuned CLIP:** Generic CLIP knows "sofa" vs "chair" but not "accent chair" vs "barrel chair" or "mocha" vs "dark espresso" finish. Fine-tuning on catalog-specific product image pairs teaches domain semantics.
5. **Cross-modal sanity check:** Text says "White dresser" but image embedding is close to brown furniture → flag for human review. Catches wrong images attached to listings.

---

## 16. How to Run

### Prerequisites

Python 3.10 is required for sentence-transformers. Python 3.14 is supported via the TF-IDF fallback only.

### Setup

```bash
# Create virtual environment with Python 3.10 for sentence-transformers
python3.10 -m venv .venv_st
source .venv_st/bin/activate

# Install dependencies
pip install pandas scikit-learn numpy \
    "sentence-transformers==2.7.0" "transformers<4.40" "numpy<2" \
    hnswlib
```

For TF-IDF fallback only (any Python version, no model download):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas scikit-learn numpy
```

### Run the pipeline

```bash
# Default: 44-product dataset, sentence-transformers, threshold=0.85
python main.py

# 100-product dataset
python main.py \
    --input data/products_100.csv \
    --output outputs/dedup_results_100.csv \
    --families-output outputs/families_100.csv

# Strict mode (higher precision bar)
python main.py --threshold 0.90 --review-threshold 0.72

# More aggressive auto-resolution (higher recall, watch for false positives)
python main.py --threshold 0.78 --review-threshold 0.60

# Force TF-IDF fallback (no sentence-transformers)
python main.py --no-sentence-transformers

# Wider candidate net
python main.py --top-k 10
```

### Expected output (100-product dataset, sentence-transformers)

```
[1/6] Loading and preprocessing products...
  Loaded 100 products.
  Preprocessing complete.

[2/6] Generating embeddings...
  Loading sentence-transformers model (all-MiniLM-L6-v2)...
  Embedding shape: (100, 384)

[3/6] Generating candidates via blocking + cosine similarity...
  Search engine  : hnswlib (HNSW)
  Blocks searched: 23
  Candidate pairs: 180

[4/6] Scoring 180 candidate pairs...
  Decision summary:
    AUTO_DUPLICATE: 29
    HUMAN_REVIEW: 40
    NOT_DUPLICATE: 111

[5/6] Running graph clustering (Union-Find on confirmed pairs)...
  Union-Find: 29 confirmed edges processed.
  Found 23 duplicate families, 51 singletons.
  Cluster Precision  : 1.000  (23/23 families are pure)
  Cluster Recall     : 1.000  (23/23 true groups recovered)

[6/6] Evaluating pairwise detection against ground truth...
  Ground truth: 29 true duplicate pairs.
  Precision : 1.000 | Recall : 1.000 | F1 : 1.000

Total runtime: 10.3s
```

---

## 17. Project Structure

```
dedup/
├── data/
│   ├── sample_products.csv        # 44 products across 13 categories
│   │                              # 11 true duplicate pairs + tricky negatives
│   │                              # (color variants, size variants, competitor products)
│   └── products_100.csv           # 100 products across 23 categories
│                                  # 29 true duplicate pairs including 3 triple groups
│                                  # Used for the expanded evaluation in Section 14
│
├── outputs/
│   ├── dedup_results.csv          # Scored pairs: product_id_1, product_id_2, title_1,
│   │                              # title_2, duplicate_score, all 7 feature scores, decision
│   ├── families.csv               # Family assignments: product_id, family_id,
│   │                              # family_size, is_singleton, is_canonical + title/brand
│   ├── dedup_results_100.csv      # Same as above for 100-product run
│   └── families_100.csv           # Same as above for 100-product run
│
├── src/
│   ├── __init__.py
│   │
│   ├── preprocessor.py            # Stage 1: normalize_text(), standardize_color(),
│   │                              # standardize_brand(), parse_dimensions(),
│   │                              # build_combined_text(), preprocess()
│   │                              # Includes COLOR_SYNONYMS map
│   │
│   ├── embedder.py                # Stage 2: Embedder class
│   │                              # Primary: sentence-transformers all-MiniLM-L6-v2
│   │                              # Fallback: TF-IDF bigram vectorizer
│   │                              # Both paths L2-normalize output
│   │
│   ├── candidate_generator.py     # Stage 3: blocking by std_category
│   │                              # _search_block_hnsw(): hnswlib HNSW ANN
│   │                              # _search_block_sklearn(): exact cosine fallback
│   │                              # generate_candidates(): orchestrates blocks,
│   │                              # deduplicates pairs, returns candidates list
│   │
│   ├── scorer.py                  # Stage 4: 7-signal weighted scoring
│   │                              # brand_match_score(), color_match_score(),
│   │                              # price_similarity_score(), dimension_similarity_score()
│   │                              # extract_size_tokens(), size_token_match_score()
│   │                              # compute_duplicate_score() → (score, feature_dict)
│   │
│   ├── decision.py                # Stage 5: make_decision()
│   │                              # AUTO_DUPLICATE / HUMAN_REVIEW / NOT_DUPLICATE
│   │
│   ├── graph_clusterer.py         # Stage 6: UnionFind class (path compression + rank)
│   │                              # build_families() → product family DataFrame
│   │                              # evaluate_clusters() → cluster precision/recall
│   │                              # print_cluster_report() → tree-style family display
│   │
│   └── evaluator.py               # Stage 7: build_ground_truth_pairs()
│                                  # evaluate() → precision/recall/F1
│                                  # print_evaluation_report() with FP/FN details
│
├── main.py                        # 6-stage pipeline orchestrator + CLI
│                                  # --input, --output, --families-output
│                                  # --threshold, --review-threshold, --top-k
│                                  # --no-sentence-transformers
│
├── requirements.txt
└── README.md
```

### Key design decisions summary

| Decision | Rationale |
|---|---|
| Block by category | Reduces O(n²) to O(n × avg_block_size); duplicates always share category |
| hnswlib HNSW for ANN | Same algorithm as Weaviate/Pinecone; sublinear search; no FAISS build issues on macOS |
| L2-normalize vectors | Cosine sim = dot product; portable to FAISS IndexFlatIP at scale with no code changes |
| 7-signal scoring | Text embeddings conflate variants with duplicates; structured signals correct this |
| Color and size as high-weight structural signals | Primary failure mode of semantic dedup is variant mis-merge; these prevent it |
| 0.85 AUTO threshold | 10–50× cost asymmetry between FP and FN; operate in high-precision region |
| 0.65–0.85 HUMAN_REVIEW band | Route ambiguous cases to humans rather than auto-act on uncertain evidence |
| 0.5 neutral for missing data | Missing brand/color/dimension should not penalize a potentially valid pair |
| Union-Find for clustering | O(α(n)); no k needed; singletons stay singletons; handles transitivity naturally |
| Graph clustering over K-means | K is unknown; most products are singletons; K-means assigns everything to a cluster |
| Graph clustering over HDBSCAN | HDBSCAN ignores structured signals; Union-Find inherits precision guarantees from scorer |
| Canonical = lowest product_id | Deterministic, reproducible, auditable; no dependency on processing order |

---

## 18. Scaling to 40 Million Products

The MVP is architecturally isomorphic to the production system. The same stages exist at both scales — only the implementation of each stage changes.

### Stage 1 — Preprocessing at scale

- Move from pandas to **Apache Spark DataFrames** for distributed processing
- Run as a streaming job on Kafka ingestion events (new product → preprocess immediately)
- Color synonym map and dimension parsers are stateless functions — trivially parallelizable
- Store preprocessed records in a **Delta Lake** table (versioned, time-travel capable)

### Stage 2 — Embedding at scale

- Nightly Spark job on GPU nodes (A100/H100) re-embeds only products modified since last run
- 40M products × 384 dims × float32 = ~60GB for the full embedding matrix
- Cache embeddings in a **feature store** keyed by `product_id + version`
- Fine-tune `all-MiniLM-L6-v2` on labeled product pairs — typically adds 5–15 F1 points

### Stage 3 — ANN search at scale

Replace hnswlib with **FAISS IndexIVFPQ**:

- **IVF (Inverted File):** Partitions embedding space into `nlist` Voronoi cells. At query time, only search the `nprobe` nearest cells (recall vs speed tradeoff).
- **PQ (Product Quantization):** Compresses 384-dim float32 to ~32 bytes (12× smaller). 40M embeddings fit in ~1.2GB GPU VRAM per category shard.
- **Query latency:** Top-100 ANN per product: ~2ms on A100 GPU.
- **Full catalog refresh:** 40M × 2ms = ~22 hours single GPU → ~3 hours on 8 GPUs.

Alternative managed solutions: **Pinecone**, **Weaviate**, **Milvus**.

### Stage 4 — Scoring at scale

- Run as a **Spark UDF** applied to the candidate pairs table
- Add image similarity as 8th signal (pHash + CLIP cosine sim)
- Add UPC/GTIN exact match (if UPC matches → score → 1.0 regardless of other signals)
- Replace hand-tuned weights with **calibrated logistic regression** trained on Review queue labels
- Eventually replace with **XGBoost** on 200+ features

### Stage 5 — Decision at scale

- 1% of AUTO_DUPLICATE pairs sampled and routed to human review for precision monitoring
- Precision tracked in Grafana; PagerDuty alert if it drops below 0.95
- Threshold automatically adjusted weekly using Platt scaling on held-out labeled set

### Stage 6 — Graph clustering at scale

- Union-Find runs on the full candidate pairs table as a Spark aggregation job
- At 40M products, the number of confirmed pairs is sparse (most products are singletons)
- The algorithm is O(α(n)) — it scales to 40M products trivially
- Family assignments stored in the catalog data store keyed by `product_id`

### Stage 7 — Review and Learn loop

**Review queue:**
- Side-by-side product cards with images, full attributes, and score breakdown
- **GenAI assistant:** Claude or GPT-4o receives both product records and feature scores, generates a plain-English explanation and recommendation
- Prioritized by `duplicate_score` descending and by business impact (high-traffic categories first)
- SLA tracking: <24 hours for high-confidence review, <72 hours for complex cases

**Learn loop:**
- All human decisions logged to a training data table with feature scores and labels
- Weekly retraining: fine-tune scorer on latest labeled pairs
- Monthly: evaluate whether to fine-tune embedding model on new labeled pairs
- **Active learning:** Sample ambiguous pairs (score near 0.75) preferentially — these provide the most model-improvement signal per annotation
- Threshold recalibration: after retraining, run precision-recall analysis and update thresholds

### Production architecture summary

```
New Product Ingestion
      │
      ▼
Kafka / Pub-Sub topic
      │
      ▼
Spark Streaming: Preprocess + Embed (GPU)
      │
      ▼
Feature Store: product_id → embedding + structured features
      │
      ▼
FAISS IVF-PQ Index (per category shard, GPU)
      │
      ▼
Nightly Batch: ANN search → candidate pairs table (Snowflake)
      │
      ▼
Spark Scoring Job: 7+ signals → duplicate_score
      │
      ▼
Decision Layer: threshold → AUTO / REVIEW / DISCARD
      │                │
      ▼                ▼
Union-Find        Review Queue
(families)        + GenAI Assistant
      │                │
      └────────┬────────┘
               ▼
       Training Data Store
               │
               ▼
       Weekly Retraining
       (Scorer + Thresholds)
```

### Component mapping: MVP → Production

| Component | MVP | Production |
|---|---|---|
| Preprocessing | pandas, CPU | Spark, streaming, Delta Lake |
| Embedding model | all-MiniLM-L6-v2, CPU | Domain-tuned model, GPU cluster |
| ANN search | hnswlib HNSW, CPU | FAISS IVF-PQ, GPU shards |
| Scoring | Python weighted sum | Spark UDF, XGBoost |
| Decision | Hard thresholds | Calibrated Platt scaling |
| Graph clustering | Union-Find, in-memory | Union-Find, Spark aggregation |
| Review | Evaluation report only | Retool tool + GenAI assistant |
| Monitoring | None | Grafana + PagerDuty |
| Retraining | Manual | Weekly automated pipeline |
| Orchestration | CLI | Airflow / Prefect DAG |
| Storage | Local CSV | Snowflake + Delta Lake |

---

## 19. What This MVP Does Not Cover (and Why)

**No image similarity.** Product images are strong duplicate signals. Excluded because the dataset uses placeholder URLs and image infrastructure (downloading, pHash/CLIP embedding) would significantly increase setup complexity without adding to the architectural demonstration. The design is documented in Section 15.

**No UPC/GTIN matching.** Exact barcode matching is near-certain evidence of a duplicate. Excluded because real supplier UPC data is often missing, wrong, or shared across product variants — the ML pipeline must work regardless of whether UPCs are present.

**No resolve service.** Executing a merge (selecting canonical attributes, redirecting traffic, notifying suppliers) requires integration with catalog data stores, search indexing, and supplier communication tools — infrastructure well beyond MVP scope.

**No real-time inference path.** The MVP runs as a batch pipeline over a static CSV. A production system also needs a real-time path: when a supplier uploads a new product, check it against the existing catalog immediately and block ingestion if it is a duplicate.

**No supplier deconfliction logic.** When two legitimate suppliers sell the same product, the resolve decision is not "delete one" — the business decides which listing becomes canonical (based on content quality, supplier tier, price competitiveness) and how to handle the suppressed listing's traffic.

**No GenAI review assistant.** HUMAN_REVIEW pairs in production are routed to a GenAI-assisted review tool where Claude or GPT-4o generates a plain-English explanation and recommendation. This layer is architecturally documented but not implemented in the MVP.

**No active learning.** The learn loop sends labeled pairs from the review queue back to retrain the scorer. In the MVP, the scorer weights are hand-tuned. At scale, this loop is the primary mechanism for continuous improvement.

These limitations are documented because a production ML system design interview is as much about knowing what you left out and why as it is about what you built.
