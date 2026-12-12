# QM40 HOMO–LUMO Gap Prediction

Systematic comparison of five molecular featurizations and three model families for predicting the HOMO–LUMO gap on the [QM40 dataset](https://www.nature.com/articles/s41597-024-04206-y) of 162,954 drug-like molecules.

## Results

| Featurization | Linear | MLP | XGBoost |
|---|---|---|---|
| SMILES tokens | 0.503 | 0.361 | 0.367 |
| RDKit 2D | 0.354 | 0.632† | **0.244** |
| MACCS keys | 0.411 | 0.294 | 0.306 |
| Char n-grams | 0.432 | 0.279 | 0.343 |
| ChemBERTa | 0.476 | 0.375 | 0.445 |

*MAE in eV. Median baseline: 0.800 eV. † numerically unstable training run.*

**Best:** RDKit 2D + XGBoost — MAE 0.244 eV, R² 0.898 (70% reduction from baseline).

![MAE comparison](report/mae_comparison.png)

## Repository structure

```
├── featurization/
│   ├── smiles_tokens.py        # 29-dim token count vector
│   ├── rdkit_descriptors.py    # 207 RDKit physicochemical descriptors
│   ├── maccs_keys.py           # 167-bit MACCS binary fingerprint
│   ├── char_ngrams.py          # top-1000 character n-grams (2–4)
│   └── chemberta_embeddings.py # 768-dim CLS embedding loader
├── models/
│   ├── linear.py               # LinearRegression pipeline
│   ├── mlp.py                  # PyTorch feed-forward network
│   └── gradient_boosting.py    # XGBoost pipeline
├── main.ipynb                  # Full 15-combination benchmark
├── chemberta_colab.ipynb       # ChemBERTa embedding + fine-tuning (Colab/GPU)
├── environment.yml             # Conda environment
└── report/
    └── mae_comparison.pdf      # MAE bar chart
```

## Setup

```bash
conda env create -f environment.yml
conda activate qm40
jupyter notebook main.ipynb
```

The QM40 dataset (`QM40_main.csv`) must be placed in a `QM40_dataset/` folder at the project root. Download from the [QM40 Figshare repository](https://doi.org/10.6084/m9.figshare.25993060).  
*The data file exists in the repository now.* 

Feature caches (RDKit, MACCS, n-grams) are computed automatically on first run and saved to `featurization/`. ChemBERTa embeddings require a GPU — use `chemberta_colab.ipynb` on Google Colab and download the resulting `chemberta.csv` to `featurization/`. 

## Notes 
- Featurization *csv* files are too big to upload on this repo. I can provide the chemberta.csv upon request.
- The Programm requires a lot of memory to process the huge dataset.
- With XGboost one can face issue running it on Mac. Jupyter process on MacOS has comptibility issue with XGboost. `os.environ["OMP_NUM_THREADS"] = "1"` solves that. 

## Citation

```bibtex
@article{madushanka2024qm40,
  author  = {Madushanka, A. and Moura Jr, R. T. and Kraka, E.},
  title   = {QM40, Realistic Quantum Mechanical Dataset for Machine Learning in Molecular Science},
  journal = {Scientific Data},
  volume  = {11},
  pages   = {1376},
  year    = {2024}
}
```
