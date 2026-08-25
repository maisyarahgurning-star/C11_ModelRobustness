from pathlib import Path
import numpy as np
import pandas as pd

from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

VIF_OUTPUT = Path(
    "results/feature_vif.csv"
)

CORR_OUTPUT = Path(
    "results/feature_correlation_matrix.csv"
)

PAIR_OUTPUT = Path(
    "results/high_feature_correlations.csv"
)

FEATURES = [
    "MKI67",
    "MDM2",
    "NFE2L2",
    "NAMPT",
    "BCL2",
    "TP53",
    "GPX4",
    "BAX",
    "ACSL4",
    "ABCB1",
    "MYC",
]

df = pd.read_csv(INPUT)

train = (
    df[df["Dataset"] == "Train"]
    .copy()
    .reset_index(drop=True)
)

X = train[FEATURES].copy()

# Correlation matrix
corr = X.corr(method="pearson")
corr.to_csv(CORR_OUTPUT)

pairs = []

for i, gene1 in enumerate(FEATURES):
    for j in range(i + 1, len(FEATURES)):

        gene2 = FEATURES[j]
        r = corr.loc[gene1, gene2]

        pairs.append({
            "Gene1": gene1,
            "Gene2": gene2,
            "Correlation": r,
            "AbsoluteCorrelation": abs(r),
        })

pairs = pd.DataFrame(pairs)

pairs = pairs.sort_values(
    "AbsoluteCorrelation",
    ascending=False
).reset_index(drop=True)

pairs.to_csv(
    PAIR_OUTPUT,
    index=False
)

# VIF on standardized expression
X_z = StandardScaler().fit_transform(X)

vif_rows = []

for i, gene in enumerate(FEATURES):

    vif_rows.append({
        "Gene": gene,
        "VIF": variance_inflation_factor(
            X_z,
            i
        )
    })

vif = pd.DataFrame(vif_rows)

vif = vif.sort_values(
    "VIF",
    ascending=False
).reset_index(drop=True)

vif.to_csv(
    VIF_OUTPUT,
    index=False
)

print("===== Multicollinearity Diagnostics =====")

print("\nVIF:")
print(
    vif.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nTop 10 absolute gene correlations:")
print(
    pairs.head(10).to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nReference:")
print("VIF < 5: usually limited/moderate multicollinearity")
print("VIF 5-10: potentially problematic")
print("VIF > 10: strong multicollinearity")
print("|r| >= 0.7: strong pairwise correlation")

print("\nTCGA Train only: YES")
print("TCGA InternalTest used: NO")
print("METABRIC used: NO")

print("\nSaved:")
print(VIF_OUTPUT)
print(CORR_OUTPUT)
print(PAIR_OUTPUT)
