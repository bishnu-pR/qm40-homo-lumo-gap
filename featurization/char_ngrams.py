"""
Character n-gram featurization.
Treats the SMILES string as plain text and extracts overlapping
character n-grams of length 2-4, counted into a fixed-width vector
using a vocabulary built from the full dataset.
Result is cached to featurization/char_ngrams.csv to avoid recomputation.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import CountVectorizer

CACHE = Path("featurization/char_ngrams.csv")


def featurize(smiles_list: list, ngram_range: tuple = (2, 4),
              max_features: int = 1000) -> tuple:
    """
    Compute character n-gram counts for a list of SMILES strings.
    Uses a CSV cache to avoid recomputation on subsequent runs.

    Args:
        smiles_list : list of SMILES strings
        ngram_range : (min_n, max_n) character n-gram sizes
        max_features: vocabulary size cap (most frequent n-grams kept)

    Returns:
        X          : np.ndarray of shape (n_molecules, n_features)
        feat_names : list of n-gram strings (column names)
    """
    if CACHE.exists():
        print(f"Loading cached char n-grams from {CACHE} …")
        df = pd.read_csv(CACHE)
        return df.values.astype(np.float64), df.columns.tolist()

    print(f"Computing char n-grams ({ngram_range[0]}–{ngram_range[1]}, "
          f"top {max_features}) for {len(smiles_list):,} molecules …")
    vec = CountVectorizer(
        analyzer="char",
        ngram_range=ngram_range,
        max_features=max_features,
    )
    X = vec.fit_transform(smiles_list).toarray().astype(np.float64)
    feat_names = vec.get_feature_names_out().tolist()

    df = pd.DataFrame(X, columns=feat_names)
    CACHE.parent.mkdir(exist_ok=True)
    df.to_csv(CACHE, index=False)
    print(f"Saved to {CACHE}  ({df.shape[1]} n-gram features)")

    return X, feat_names
