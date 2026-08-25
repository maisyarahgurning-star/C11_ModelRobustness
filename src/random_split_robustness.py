from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
)

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_cohort.csv"
)

OUTPUT = Path(
    "results/random_split_robustness.csv"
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

TEST_SIZE = 0.20
N_SEEDS = 50

df = pd.read_csv(INPUT)

X = df[FEATURES]
y = df["TNBC"].astype(int)

rows = []

for seed in range(N_SEEDS):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y
    )

    scaler = StandardScaler()

    X_train_z = scaler.fit_transform(X_train)
    X_test_z = scaler.transform(X_test)

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

    model.fit(
        X_train_z,
        y_train
    )

    prob = model.predict_proba(
        X_test_z
    )[:, 1]

    pred = (
        prob >= 0.620
    ).astype(int)

    rows.append({
        "Seed": seed,
        "Train_N": len(X_train),
        "Test_N": len(X_test),
        "Test_TNBC": int(y_test.sum()),
        "ROC_AUC": roc_auc_score(
            y_test,
            prob
        ),
        "PR_AUC": average_precision_score(
            y_test,
            prob
        ),
        "BalancedAccuracy": balanced_accuracy_score(
            y_test,
            pred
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
    "===== Random-Split Robustness ====="
)

for metric in [
    "ROC_AUC",
    "PR_AUC",
    "BalancedAccuracy",
]:
    print(
        f"{metric}: "
        f"{result[metric].mean():.3f} "
        f"+/- {result[metric].std(ddof=1):.3f} "
        f"[{result[metric].min():.3f}, "
        f"{result[metric].max():.3f}]"
    )

print("\nOriginal C10 seed 42:")
print(
    result[
        result["Seed"] == 42
    ].to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nSplits evaluated:", N_SEEDS)
print("Each split stratified: YES")
print("METABRIC used: NO")
print("Output:", OUTPUT)
