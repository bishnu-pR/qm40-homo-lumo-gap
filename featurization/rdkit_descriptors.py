"""
RDKit 2D physicochemical descriptor featurization.
Computes ~200 descriptors per molecule (MW, logP, PSA, ring counts, etc.),
drops constant and high-NaN columns, and caches the result to disk.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from multiprocessing import Pool, cpu_count
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.ML.Descriptors import MoleculeDescriptors

CACHE = Path("featurization/rdkit.csv")
_NAMES = [name for name, _ in Descriptors.descList]
_CALC  = MoleculeDescriptors.MolecularDescriptorCalculator(_NAMES)


def _calc_one(smi: str) -> list:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return [np.nan] * len(_NAMES)
    try:
        return list(_CALC.CalcDescriptors(mol))
    except Exception:
        return [np.nan] * len(_NAMES)


def featurize(smiles_list: list) -> tuple:
    """
    Compute RDKit 2D descriptors for a list of SMILES.
    Uses a parquet cache to avoid recomputation.

    Returns:
        X          : np.ndarray of shape (n_molecules, n_features)
        feat_names : list of feature names
    """
    if CACHE.exists():
        print(f"Loading cached descriptors from {CACHE} …")
        df = pd.read_csv(CACHE)
    else:
        print(f"Computing RDKit descriptors for {len(smiles_list):,} molecules "
              f"on {cpu_count()} cores …")
        with Pool(cpu_count()) as pool:
            rows = pool.map(_calc_one, smiles_list)
        df = pd.DataFrame(rows, columns=_NAMES)
        df = df.loc[:, df.nunique() > 1]
        df = df.loc[:, df.isna().mean() < 0.5]
        CACHE.parent.mkdir(exist_ok=True)
        df.to_csv(CACHE, index=False)
        print(f"Saved to {CACHE}  ({df.shape[1]} descriptors kept)")

    return df.values.astype(np.float64), df.columns.tolist()
