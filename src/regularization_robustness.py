from pathlib import Path
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
)

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

OUTPUT = Path(
    "results/regularization_robustness.csv"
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

C_VALUES = [
    0.01,
    0.1,
    1.0,
    10.0,
    100.0,
]

df = pd.read_csv(INPUT)

train = df[
    df["Dataset"] == "Train"
].copy()

X = train[FEATURES]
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

rows = []

for c_value in C_VALUES:

    model = Pipeline([
        (
            "scaler",
            StandardScaler()
        ),
        (
            "classifier",
            LogisticRegression(
                C=c_value,
                penalty="l2",
                class_weight="balanced",
                max_iter=5000,
                random_state=42
            )
        ),
    ])

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1
    )

    rows.append({
        "C": c_value,

        "ROC_AUC_Mean":
            scores["test_ROC_AUC"].mean(),

        "ROC_AUC_SD":
            scores["test_ROC_AUC"].std(ddof=1),

        "PR_AUC_Mean":
            scores["test_PR_AUC"].mean(),

        "PR_AUC_SD":
            scores["test_PR_AUC"].std(ddof=1),

        "BalancedAccuracy_Mean":
            scores[
                "test_BalancedAccuracy"
            ].mean(),

        "BalancedAccuracy_SD":
            scores[
                "test_BalancedAccuracy"
            ].std(ddof=1),

        "ValidationRuns":
            len(scores["test_ROC_AUC"]),
    })

result = pd.DataFrame(rows)

baseline = result[
    result["C"] == 1.0
].iloc[0]

result["Delta_ROC_AUC_vs_C1"] = (
    result["ROC_AUC_Mean"]
    - baseline["ROC_AUC_Mean"]
)

result["Delta_PR_AUC_vs_C1"] = (
    result["PR_AUC_Mean"]
    - baseline["PR_AUC_Mean"]
)

result[
    "Delta_BalancedAccuracy_vs_C1"
] = (
    result["BalancedAccuracy_Mean"]
    - baseline["BalancedAccuracy_Mean"]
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
    "===== Regularization Robustness ====="
)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nInterpretation:")
print("Smaller C = stronger L2 regularization.")
print("Larger C = weaker L2 regularization.")
print("C=1.0 is the predefined C10 model.")

print("\nValidation: 5-fold x 10 repeats")
print("TCGA InternalTest used: NO")
print("METABRIC used: NO")
print("Sensitivity analysis only: YES")
print("Output:", OUTPUT)
