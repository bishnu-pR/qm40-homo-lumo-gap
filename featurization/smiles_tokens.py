"""
SMILES token-count featurization.
Converts a SMILES string into a fixed-length count vector of 28 tokens
plus 3 structural summary features (31 total).
"""

import re
import numpy as np
import pandas as pd

# 28 unique tokens found in QM40 — two-char atoms first to avoid mis-splitting
TOKENS = [
    "Cl",                                # two-char halogen
    "C", "c",                            # carbon: aliphatic / aromatic
    "N", "n",                            # nitrogen
    "O", "o",                            # oxygen
    "S", "s",                            # sulfur
    "F",                                 # halogen
    "H",                                 # explicit hydrogen
    "=", "#",                            # double / triple bond
    "/", "\\",                           # stereo bonds
    "1", "2", "3", "4", "5", "6",        # ring closure digits
    "(", ")",                            # branch open / close
    "[", "]",                            # bracket atoms
    "+", "-",                            # charges
    "@",                                 # chirality
]

_PATTERN = re.compile("|".join(re.escape(t) for t in TOKENS))


def tokenize(smiles: str) -> list:
    """Split a SMILES string into a list of tokens."""
    return _PATTERN.findall(smiles)


def smiles_to_counts(smiles: str) -> dict:
    """
    Convert a single SMILES string into a token-count feature dict.
    Returns 28 token counts + 3 structural summaries = 31 features.
    """
    counts = {f"cnt_{t}": 0 for t in TOKENS}
    for token in tokenize(smiles):
        counts[f"cnt_{token}"] += 1

    counts["n_chars"] = len(smiles)
    return counts


def featurize(smiles_list: list) -> tuple:
    """
    Convert a list of SMILES strings to a 2-D feature matrix.

    Returns:
        X          : np.ndarray of shape (n_molecules, 31)
        feat_names : list of 31 feature names
    """
    rows = [smiles_to_counts(smi) for smi in smiles_list]
    df = pd.DataFrame(rows).fillna(0)
    return df.values.astype(np.float64), df.columns.tolist()
