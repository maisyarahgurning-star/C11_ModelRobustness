from pathlib import Path
import pandas as pd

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
    "results/external_leave_one_gene_out.csv"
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


def evaluate(feature_list):

    # TCGA training scaling parameters
    train_mean = train[feature_list].mean()
    train_sd = (
        train[feature_list]
        .std(ddof=1)
        .replace(0, 1)
    )

    X_train = (
        train[feature_list] - train_mean
    ) / train_sd

    # METABRIC unsupervised cohort-level scaling
    # No outcome labels are used here.
    meta_mean = meta[feature_list].mean()
    meta_sd = (
        meta[feature_list]
        .std(ddof=1)
        .replace(0, 1)
    )

    X_meta = (
        meta[feature_list] - meta_mean
    ) / meta_sd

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

    return {
        "ROC_AUC": roc_auc_score(
            y_meta,
            prob
        ),
        "PR_AUC": average_precision_score(
            y_meta,
            prob
        ),
    }


rows = []

# Full model
full = evaluate(FEATURES)

rows.append({
    "RemovedGene": "NONE",
    "N_Features": 11,
    **full,
})

# Remove one gene at a time
for gene in FEATURES:

    reduced = [
        g for g in FEATURES
        if g != gene
    ]

    performance = evaluate(reduced)

    rows.append({
        "RemovedGene": gene,
        "N_Features": len(reduced),
        **performance,
    })


result = pd.DataFrame(rows)

baseline = result[
    result["RemovedGene"] == "NONE"
].iloc[0]

result["Delta_ROC_AUC"] = (
    result["ROC_AUC"]
    - baseline["ROC_AUC"]
)

result["Delta_PR_AUC"] = (
    result["PR_AUC"]
    - baseline["PR_AUC"]
)

result = result.sort_values(
    "Delta_ROC_AUC"
).reset_index(drop=True)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT,
    index=False
)

print(
    "===== METABRIC External Leave-One-Gene-Out ====="
)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nInterpretation:")
print("Negative delta = external discrimination decreased after gene removal.")
print("Large negative delta = stronger dependence on that gene.")

print("\nTCGA model training cohort only: YES")
print("METABRIC labels used for training: NO")
print("METABRIC labels used for scaling: NO")
print("External threshold tuning performed: NO")
print("Metrics evaluated: ROC-AUC and PR-AUC only")
print("Output:", OUTPUT)
