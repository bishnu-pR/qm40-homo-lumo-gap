import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# All 15 results from main.ipynb
results = [
    ("SMILES tokens",  "Linear",   0.5031),
    ("SMILES tokens",  "MLP",      0.3609),
    ("SMILES tokens",  "XGBoost",  0.3668),
    ("RDKit 2D",       "Linear",   0.3535),
    ("RDKit 2D",       "MLP",      0.6319),  # unstable
    ("RDKit 2D",       "XGBoost",  0.2435),
    ("MACCS keys",     "Linear",   0.4106),
    ("MACCS keys",     "MLP",      0.2942),
    ("MACCS keys",     "XGBoost",  0.3062),
    ("Char n-grams",   "Linear",   0.4317),
    ("Char n-grams",   "MLP",      0.2786),
    ("Char n-grams",   "XGBoost",  0.3428),
    ("ChemBERTa",      "Linear",   0.4755),
    ("ChemBERTa",      "MLP",      0.3750),
    ("ChemBERTa",      "XGBoost",  0.4452),
]

featurizations = ["SMILES tokens", "RDKit 2D", "MACCS keys", "Char n-grams", "ChemBERTa"]
models         = ["Linear", "MLP", "XGBoost"]

feat_colors = {
    "SMILES tokens": "#4C72B0",
    "RDKit 2D":      "#DD8452",
    "MACCS keys":    "#55A868",
    "Char n-grams":  "#C44E52",
    "ChemBERTa":     "#8172B2",
}

# Build lookup
mae = {(f, m): v for f, m, v in results}

x       = np.arange(len(models))
width   = 0.14
offsets = np.linspace(-2 * width, 2 * width, len(featurizations))

fig, ax = plt.subplots(figsize=(9, 4.5))

for feat, offset in zip(featurizations, offsets):
    values   = [mae[(feat, model)] for model in models]
    unstable = [(feat == "RDKit 2D" and model == "MLP") for model in models]
    bars = ax.bar(x + offset, values, width, label=feat,
                  color=feat_colors[feat], zorder=3)
    for bar, is_unstable in zip(bars, unstable):
        if is_unstable:
            bar.set_hatch("//")
            bar.set_edgecolor("black")
            bar.set_linewidth(0.8)

# Reference lines
ax.axhline(0.800, color="black", linewidth=1.2, linestyle="--", zorder=2)
ax.text(0.01, 0.815, "Median baseline (0.800 eV)",
        ha="left", va="bottom", fontsize=8, color="black", transform=ax.get_yaxis_transform())

ax.axhline(0.100, color="dimgray", linewidth=1.2, linestyle=":", zorder=2)
ax.text(0.01, 0.112, "Target accuracy (0.100 eV)",
        ha="left", va="bottom", fontsize=8, color="dimgray", transform=ax.get_yaxis_transform())

ax.set_xticks(x)
ax.set_xticklabels(models, fontsize=10)
ax.set_ylabel("MAE (eV)", fontsize=10)
ax.set_ylim(0, 0.90)
ax.yaxis.grid(True, linestyle="--", linewidth=0.5, alpha=0.7, zorder=0)
ax.set_axisbelow(True)

legend_handles = [mpatches.Patch(color=feat_colors[f], label=f) for f in featurizations]
unstable_patch = mpatches.Patch(facecolor=feat_colors["RDKit 2D"], hatch="//",
                                edgecolor="black", label="RDKit 2D + MLP (unstable)")
ax.legend(handles=legend_handles + [unstable_patch],
          fontsize=8, loc="upper right")

plt.tight_layout()
plt.savefig("report/mae_comparison.pdf", bbox_inches="tight")
plt.savefig("report/mae_comparison.png", dpi=150, bbox_inches="tight")
print("Saved report/mae_comparison.pdf and report/mae_comparison.png")
plt.show()
