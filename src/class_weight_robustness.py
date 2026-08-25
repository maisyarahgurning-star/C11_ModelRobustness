from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_val_predict,
)
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    recall_score,
)

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

OUTPUT = Path(
    "results/class_weight_robustness.csv"
)

SUMMARY_OUTPUT = Path(
    "results/class_weight_robustness_summary.csv"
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

WEIGHT_SETTINGS = {
    "None": None,
    "PositiveWeight2": {0: 1, 1: 2},
    "PositiveWeight4": {0: 1, 1: 4},
    "Balanced": "balanced",
}

df = pd.read_csv(INPUT)

train = (
    df[df["Dataset"] == "Train"]
    .copy()
    .reset_index(drop=True)
)

X = train[FEATURES]
y = train["TNBC"].astype(int)

outer_cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=10,
    random_state=42
)

outer_splits = list(
    outer_cv.split(X, y)
)

rows = []

for weight_name, weight_value in WEIGHT_SETTINGS.items():

    for split_id, (train_idx, test_idx) in enumerate(
        outer_splits,
        start=1
    ):

        X_outer_train = X.iloc[train_idx]
        y_outer_train = y.iloc[train_idx]

        X_outer_test = X.iloc[test_idx]
        y_outer_test = y.iloc[test_idx]

        model = Pipeline([
            (
                "scaler",
                StandardScaler()
            ),
            (
                "classifier",
                LogisticRegression(
                    C=1.0,
                    class_weight=weight_value,
                    max_iter=5000,
                    random_state=42
                )
            ),
        ])

        # Threshold selection inside outer training data only.
        inner_cv = StratifiedKFold(
            n_splits=5,
            shuffle=True,
            random_state=1000 + split_id
        )

        oof_prob = cross_val_predict(
            model,
            X_outer_train,
            y_outer_train,
            cv=inner_cv,
            method="predict_proba",
            n_jobs=-1
        )[:, 1]

        best_threshold = None
        best_score = -np.inf

        for threshold in np.arange(
            0.05,
            0.951,
            0.01
        ):

            oof_pred = (
                oof_prob >= threshold
            ).astype(int)

            score = balanced_accuracy_score(
                y_outer_train,
                oof_pred
            )

            if score > best_score:
                best_score = score
                best_threshold = threshold

        # Fit on outer training data, then evaluate untouched outer test.
        model.fit(
            X_outer_train,
            y_outer_train
        )

        prob = model.predict_proba(
            X_outer_test
        )[:, 1]

        pred = (
            prob >= best_threshold
        ).astype(int)

        rows.append({
            "ClassWeight": weight_name,
            "Split": split_id,
            "SelectedThreshold": best_threshold,
            "ROC_AUC": roc_auc_score(
                y_outer_test,
                prob
            ),
            "PR_AUC": average_precision_score(
                y_outer_test,
                prob
            ),
            "BalancedAccuracy":
                balanced_accuracy_score(
                    y_outer_test,
                    pred
                ),
            "Sensitivity": recall_score(
                y_outer_test,
                pred,
                pos_label=1
            ),
            "Specificity": recall_score(
                y_outer_test,
                pred,
                pos_label=0
            ),
        })

result = pd.DataFrame(rows)

result.to_csv(
    OUTPUT,
    index=False
)

summary = (
    result
    .groupby("ClassWeight")
    .agg(
        ROC_AUC_Mean=("ROC_AUC", "mean"),
        ROC_AUC_SD=("ROC_AUC", "std"),

        PR_AUC_Mean=("PR_AUC", "mean"),
        PR_AUC_SD=("PR_AUC", "std"),

        BalancedAccuracy_Mean=(
            "BalancedAccuracy",
            "mean"
        ),
        BalancedAccuracy_SD=(
            "BalancedAccuracy",
            "std"
        ),

        Sensitivity_Mean=(
            "Sensitivity",
            "mean"
        ),

        Specificity_Mean=(
            "Specificity",
            "mean"
        ),

        Threshold_Mean=(
            "SelectedThreshold",
            "mean"
        ),

        Threshold_SD=(
            "SelectedThreshold",
            "std"
        ),
    )
    .reset_index()
)

SUMMARY_OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

summary.to_csv(
    SUMMARY_OUTPUT,
    index=False
)

print(
    "===== Class-Weight Robustness ====="
)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nOuter validation runs per setting: 50")
print("Threshold selected inside outer training folds only: YES")
print("Outer validation labels used for threshold selection: NO")
print("TCGA InternalTest used: NO")
print("METABRIC used: NO")
print("C10 predefined setting: Balanced")
print("Sensitivity analysis only: YES")

print("\nSaved:")
print(OUTPUT)
print(SUMMARY_OUTPUT)
