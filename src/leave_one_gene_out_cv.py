from pathlib import Path
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

OUTPUT = Path(
    "results/leave_one_gene_out_cv.csv"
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

train = df[
    df["Dataset"] == "Train"
].copy()

y = train["TNBC"].astype(int)

cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

scoring = {
    "ROC_AUC": "roc_auc",
    "PR_AUC": "average_precision",
    "BalancedAccuracy": "balanced_accuracy",
}


def evaluate(feature_list):

    X = train[feature_list]

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        )
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    return {
        "ROC_AUC": scores["test_ROC_AUC"].mean(),
        "PR_AUC": scores["test_PR_AUC"].mean(),
        "BalancedAccuracy":
            scores["test_BalancedAccuracy"].mean(),
    }


rows = []

# Full 11-gene model
full = evaluate(FEATURES)

rows.append({
    "RemovedGene": "NONE",
    "N_Features": len(FEATURES),
    **full,
})

# Remove one gene at a time
for gene in FEATURES:

    reduced_features = [
        g for g in FEATURES
        if g != gene
    ]

    result = evaluate(
        reduced_features
    )

    rows.append({
        "RemovedGene": gene,
        "N_Features": len(reduced_features),
        **result,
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

result["Delta_BalancedAccuracy"] = (
    result["BalancedAccuracy"]
    - baseline["BalancedAccuracy"]
)

result.to_csv(
    OUTPUT,
    index=False
)

print(
    "===== Leave-One-Gene-Out Robustness ====="
)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nInterpretation:")
print("Negative delta = performance decreased after removing that gene.")
print("Larger negative delta = stronger dependence on that gene.")

print("\nTCGA InternalTest used: NO")
print("METABRIC used: NO")
print("Validation: 5-fold x 10 repeats")
print("Output:", OUTPUT)
