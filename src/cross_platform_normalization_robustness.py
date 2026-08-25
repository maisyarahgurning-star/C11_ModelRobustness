from pathlib import Path
import numpy as np
import pandas as pd

from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)

TCGA_FILE = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

METABRIC_FILE = Path(
    "../C09_ExternalValidation/data/processed/"
    "metabric_13gene_clinical.csv"
)

OUTPUT = Path(
    "results/cross_platform_normalization_robustness.csv"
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

tcga = pd.read_csv(TCGA_FILE)

train = (
    tcga[tcga["Dataset"] == "Train"]
    .copy()
    .reset_index(drop=True)
)

meta = pd.read_csv(METABRIC_FILE)

meta = meta[
    meta["ER_STATUS"].isin(["Positive", "Negative"])
    & meta["PR_STATUS"].isin(["Positive", "Negative"])
    & meta["HER2_STATUS"].isin(["Positive", "Negative"])
].copy()

meta["TNBC"] = (
    meta["ER_STATUS"].eq("Negative")
    & meta["PR_STATUS"].eq("Negative")
    & meta["HER2_STATUS"].eq("Negative")
).astype(int)

meta = meta.reset_index(drop=True)

y_train = train["TNBC"].astype(int)
y_meta = meta["TNBC"].astype(int)


def zscore(df):
    mean = df[FEATURES].mean()
    sd = df[FEATURES].std(ddof=1).replace(0, 1)

    return (
        df[FEATURES] - mean
    ) / sd


def robust_scale(df):
    median = df[FEATURES].median()

    q1 = df[FEATURES].quantile(0.25)
    q3 = df[FEATURES].quantile(0.75)

    iqr = (
        q3 - q1
    ).replace(0, 1)

    return (
        df[FEATURES] - median
    ) / iqr


def rank_gaussian(df):
    transformed = pd.DataFrame(
        index=df.index
    )

    n = len(df)

    for gene in FEATURES:

        ranks = df[gene].rank(
            method="average"
        )

        quantiles = (
            ranks - 0.5
        ) / n

        transformed[gene] = norm.ppf(
            quantiles
        )

    return transformed


methods = {
    "ZScore": (
        zscore(train),
        zscore(meta),
    ),

    "RobustMedianIQR": (
        robust_scale(train),
        robust_scale(meta),
    ),

    "RankGaussian": (
        rank_gaussian(train),
        rank_gaussian(meta),
    ),
}

rows = []

for method, (X_train, X_meta) in methods.items():

    model = LogisticRegression(
        C=1.0,
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    prob = model.predict_proba(
        X_meta
    )[:, 1]

    rows.append({
        "Normalization": method,
        "ROC_AUC": roc_auc_score(
            y_meta,
            prob
        ),
        "PR_AUC": average_precision_score(
            y_meta,
            prob
        ),
    })

result = pd.DataFrame(rows)

baseline = result[
    result["Normalization"] == "ZScore"
].iloc[0]

result["Delta_ROC_AUC_vs_ZScore"] = (
    result["ROC_AUC"]
    - baseline["ROC_AUC"]
)

result["Delta_PR_AUC_vs_ZScore"] = (
    result["PR_AUC"]
    - baseline["PR_AUC"]
)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT,
    index=False
)

print(
    "===== Cross-Platform Normalization Robustness ====="
)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nMethods:")
print("ZScore = cohort-level mean/SD")
print("RobustMedianIQR = cohort-level median/IQR")
print("RankGaussian = cohort-level rank-to-normal transformation")

print("\nMETABRIC labels used for transformation: NO")
print("METABRIC labels used for model training: NO")
print("External results used to modify C10 model: NO")
print("Sensitivity analysis only: YES")
print("Output:", OUTPUT)
