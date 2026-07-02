"""
Preprocessing module: normalizes text, standardizes fields, parses dimensions,
and builds the combined text field used for embedding.
"""

import re
import pandas as pd
import numpy as np
from typing import Optional

# Color synonym map: normalize variant spellings to canonical form
COLOR_SYNONYMS = {
    "grey": "gray",
    "charcoal": "dark gray",
    "navy blue": "navy",
    "espresso": "dark brown",
    "espresso brown": "dark brown",
    "black-brown": "dark brown",
    "walnut": "brown",
    "natural walnut": "brown",
    "antique bronze": "bronze",
    "brushed nickel": "silver",
    "matte black": "black",
    "pure white": "white",
    "white lacquer": "white",
    "gray oak": "gray",
    "light gray": "gray",
    "beige linen": "beige",
    "teal velvet": "teal",
    "navy ivory": "navy",
}

# Brand normalization: handle common alternate capitalizations
def standardize_brand(brand: str) -> str:
    if not isinstance(brand, str):
        return ""
    return brand.strip().title()

def standardize_color(color: str) -> str:
    """Normalize color to canonical form using synonym map."""
    if not isinstance(color, str):
        return ""
    c = color.lower().strip()
    return COLOR_SYNONYMS.get(c, c)

def normalize_text(text: str) -> str:
    """Lowercase, remove punctuation, collapse whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_dimensions(dim_str: str) -> dict:
    """
    Parse dimension strings into a dict of floats. Handles multiple formats:
      - '87"W x 38"D x 33"H'     -> {width:87, depth:38, height:33}
      - '5\'x8\''                  -> {width:5, height:8}   (rug format: feet)
      - '36"Dia x 16"H'           -> {width:36, height:16}
      - '20"Dia x 22"H'           -> {width:20, height:22}
    Returns empty dict if parsing fails.
    """
    if not isinstance(dim_str, str) or not dim_str.strip():
        return {}

    dims = {}

    # Rug format: 5'x8' or 8'x10' (feet dimensions, no labels)
    rug_match = re.match(r"^(\d+)'x(\d+)'$", dim_str.strip())
    if rug_match:
        dims['width'] = float(rug_match.group(1))
        dims['height'] = float(rug_match.group(2))
        return dims

    # Labeled dimension patterns: 87"W, 38"D, 33"H, 36"Dia, etc.
    patterns = [
        (r'([\d.]+)["\']?\s*(?:Dia|dia)', 'width'),   # diameter -> width
        (r'([\d.]+)["\']?\s*W\b', 'width'),
        (r'([\d.]+)["\']?\s*D\b', 'depth'),
        (r'([\d.]+)["\']?\s*H\b', 'height'),
        (r'([\d.]+)["\']?\s*L\b', 'length'),
    ]
    for pattern, key in patterns:
        m = re.search(pattern, dim_str, re.IGNORECASE)
        if m:
            dims[key] = float(m.group(1))
    return dims

def build_combined_text(row: pd.Series) -> str:
    """
    Combine title + description + brand + category into a single text field.
    This is the primary signal for embedding-based similarity.
    Normalized to lowercase.
    """
    parts = [
        str(row.get('title', '')),
        str(row.get('description', '')),
        str(row.get('brand', '')),
        str(row.get('category', '')),
    ]
    combined = ' '.join(p for p in parts if p and p != 'nan')
    return normalize_text(combined)

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full preprocessing pipeline:
    1. Normalize text fields
    2. Standardize brand/color
    3. Parse dimensions
    4. Build combined text field
    """
    df = df.copy()

    # Ensure string types
    for col in ['title', 'description', 'brand', 'category', 'color', 'dimensions']:
        df[col] = df[col].fillna('').astype(str)

    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0.0)

    # Standardize
    df['std_brand'] = df['brand'].apply(standardize_brand)
    df['std_color'] = df['color'].apply(standardize_color)
    df['std_category'] = df['category'].str.strip().str.title()

    # Parse dimensions
    df['parsed_dims'] = df['dimensions'].apply(parse_dimensions)

    # Combined text for embedding
    df['combined_text'] = df.apply(build_combined_text, axis=1)

    return df
