"""
ChemBERTa embedding featurization.
Loads pre-computed 768-dim CLS embeddings from featurization/chemberta.csv.

The CSV is generated on Google Colab (GPU) using chemberta_colab.ipynb.
Steps:
  1. Run chemberta_colab.ipynb on Colab with a T4 GPU
  2. Download the output chemberta.csv
  3. Place it at featurization/chemberta.csv
  4. Call featurize() here — it reads the CSV, no model inference needed
"""

import numpy as np
import pandas as pd
from pathlib import Path

CACHE = Path("featurization/chemberta.csv")
EMBED_DIM = 768


def featurize(smiles_list: list) -> tuple:
    """
    Load ChemBERTa CLS embeddings from the pre-computed CSV cache.

    Returns:
        X          : np.ndarray of shape (n_molecules, 768)
        feat_names : list of strings 'chemberta_0' … 'chemberta_767'
    """
    if not CACHE.exists():
        raise FileNotFoundError(
            f"{CACHE} not found.\n"
            "Run chemberta_colab.ipynb on Google Colab (GPU) to generate it,\n"
            "then download and place the file at featurization/chemberta.csv"
        )

    print(f"Loading cached ChemBERTa embeddings from {CACHE} …")
    df = pd.read_csv(CACHE)

    if df.shape[0] != len(smiles_list):
        raise ValueError(
            f"Row count mismatch: CSV has {df.shape[0]} rows "
            f"but smiles_list has {len(smiles_list)} entries."
        )

    return df.values.astype(np.float64), df.columns.tolist()
