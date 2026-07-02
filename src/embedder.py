"""
Embedder module: generates vector representations of product text.

Primary: sentence-transformers (all-MiniLM-L6-v2) — semantic understanding
Fallback: TF-IDF with bigrams — runs without any model downloads

The fallback ensures the MVP runs locally even without internet access.
"""

import numpy as np
from typing import List


class Embedder:
    def __init__(self, use_sentence_transformers: bool = True):
        """
        Try to load sentence-transformers first.
        Fall back to TF-IDF if not installed or model unavailable.
        """
        self.method = None
        self.model = None
        self.vectorizer = None
        self._load(use_sentence_transformers)

    def _load(self, use_sentence_transformers: bool):
        if use_sentence_transformers:
            try:
                from sentence_transformers import SentenceTransformer
                print("Loading sentence-transformers model (all-MiniLM-L6-v2)...")
                self.model = SentenceTransformer('all-MiniLM-L6-v2')
                self.method = 'sentence_transformers'
                print("Using sentence-transformers for semantic embeddings.")
                return
            except Exception as e:
                print(f"sentence-transformers not available ({e}). Falling back to TF-IDF.")

        from sklearn.feature_extraction.text import TfidfVectorizer
        # Bigrams capture phrases like "brushed nickel" or "mesh chair"
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,  # dampen high-frequency terms
        )
        self.method = 'tfidf'
        print("Using TF-IDF vectorizer (fallback mode).")

    def fit(self, texts: List[str]):
        """Fit TF-IDF on corpus. No-op for sentence-transformers."""
        if self.method == 'tfidf':
            self.vectorizer.fit(texts)

    def encode(self, texts: List[str]) -> np.ndarray:
        """
        Encode texts into L2-normalized vectors.
        With normalized vectors, dot product == cosine similarity.
        """
        if self.method == 'sentence_transformers':
            return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
        else:
            from sklearn.preprocessing import normalize
            vectors = self.vectorizer.transform(texts).toarray()
            return normalize(vectors, norm='l2')
