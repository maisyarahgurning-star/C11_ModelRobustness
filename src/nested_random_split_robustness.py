from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    train_test_split,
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
    "tcga_tnbc_modeling_cohort.csv"
)

OUTPUT = Path(
    "results/nested_random_split_robustness.csv"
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

N_OUTER_SPLITS = 50
TEST_SIZE = 0.20

df = pd.read_csv(INPUT)

X = df[FEATURES]
y = df["TNBC"].astype(int)

rows = []

for seed in range(N_OUTER_SPLITS):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y
    )

    pipeline = Pipeline([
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

    # Inner CV: threshold selection uses OUTER TRAIN only.
    inner_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=seed
    )

    oof_prob = cross_val_predict(
        pipeline,
        X_train,
        y_train,
        cv=inner_cv,
        method="predict_proba",
        n_jobs=-1
    )[:, 1]

    best_threshold = None
    best_balanced_accuracy = -np.inf

    for threshold in np.arange(
        0.05,
        0.951,
        0.01
    ):
        oof_pred = (
            oof_prob >= threshold
        ).astype(int)

        score = balanced_accuracy_score(
            y_train,
            oof_pred
        )

        if score > best_balanced_accuracy:
            best_balanced_accuracy = score
            best_threshold = threshold

    # Final model fit on outer training set only.
    pipeline.fit(
        X_train,
        y_train
    )

    test_prob = pipeline.predict_proba(
        X_test
    )[:, 1]

    test_pred = (
        test_prob >= best_threshold
    ).astype(int)

    rows.append({
        "Seed": seed,
        "Train_N": len(X_train),
        "Test_N": len(X_test),
        "Test_TNBC": int(y_test.sum()),
        "SelectedThreshold": best_threshold,
        "ROC_AUC": roc_auc_score(
            y_test,
            test_prob
        ),
        "PR_AUC": average_precision_score(
            y_test,
            test_prob
        ),
        "BalancedAccuracy":
            balanced_accuracy_score(
                y_test,
                test_pred
            ),
        "Sensitivity": recall_score(
            y_test,
            test_pred,
            pos_label=1
        ),
        "Specificity": recall_score(
            y_test,
            test_pred,
            pos_label=0
        ),
    })

result = pd.DataFrame(rows)

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

result.to_csv(
    OUTPUT,
    index=False
)

print(
    "===== Nested Random-Split Robustness ====="
)

for metric in [
    "ROC_AUC",
    "PR_AUC",
    "BalancedAccuracy",
    "Sensitivity",
    "Specificity",
]:
    print(
        f"{metric}: "
        f"{result[metric].mean():.3f} "
        f"+/- {result[metric].std(ddof=1):.3f} "
        f"[{result[metric].min():.3f}, "
        f"{result[metric].max():.3f}]"
    )

print(
    "\nSelected threshold:",
    f"{result['SelectedThreshold'].mean():.3f}",
    "+/-",
    f"{result['SelectedThreshold'].std(ddof=1):.3f}"
)

print(
    "Threshold range:",
    f"{result['SelectedThreshold'].min():.3f}",
    "-",
    f"{result['SelectedThreshold'].max():.3f}"
)

print("\nOriginal seed 42:")
print(
    result[
        result["Seed"] == 42
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nOuter test used for threshold selection: NO")
print("Threshold selected within outer training data only: YES")
print("METABRIC used: NO")
print("Output:", OUTPUT)
