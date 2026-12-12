"""
MACCS keys featurization.
Each molecule is encoded as a fixed 167-bit binary fingerprint where
each bit flags the presence/absence of a predefined chemical substructure.
Result is cached to featurization/maccs.csv to avoid recomputation.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import MACCSkeys

CACHE = Path("featurization/maccs.csv")
FEAT_NAMES = [f"maccs_{i}" for i in range(167)]


def featurize(smiles_list: list) -> tuple:
    """
    Compute MACCS keys fingerprints for a list of SMILES strings.
    Invalid SMILES are represented as all-zero vectors.
    Uses a CSV cache to avoid recomputation on subsequent runs.

    Returns:
        X          : np.ndarray of shape (n_molecules, 167), dtype float64
        feat_names : list of strings 'maccs_0' … 'maccs_166'
    """
    if CACHE.exists():
        print(f"Loading cached MACCS keys from {CACHE} …")
        df = pd.read_csv(CACHE)
        return df.values.astype(np.float64), df.columns.tolist()

    print(f"Computing MACCS keys for {len(smiles_list):,} molecules …")
    n = len(smiles_list)
    X = np.zeros((n, 167), dtype=np.float64)
    for i, smi in enumerate(smiles_list):
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            fp = MACCSkeys.GenMACCSKeys(mol)
            X[i] = np.array(fp, dtype=np.float64)

    df = pd.DataFrame(X, columns=FEAT_NAMES)
    CACHE.parent.mkdir(exist_ok=True)
    df.to_csv(CACHE, index=False)
    print(f"Saved to {CACHE}  ({df.shape[1]} bits)")

    return X, FEAT_NAMES
