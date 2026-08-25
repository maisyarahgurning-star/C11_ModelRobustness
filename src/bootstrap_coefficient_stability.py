from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

INPUT = Path(
    "../C10_PredictiveModeling/data/processed/"
    "tcga_tnbc_modeling_split.csv"
)

OUTPUT = Path(
    "results/bootstrap_coefficient_stability.csv"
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

N_BOOT = 1000
RANDOM_STATE = 42

df = pd.read_csv(INPUT)

train = (
    df[df["Dataset"] == "Train"]
    .copy()
    .reset_index(drop=True)
)

X = train[FEATURES]
y = train["TNBC"].astype(int).to_numpy()

rng = np.random.default_rng(RANDOM_STATE)

coef_matrix = []

for _ in range(N_BOOT):

    while True:
        idx = rng.integers(
            0,
            len(train),
            size=len(train)
        )

        y_b = y[idx]

        if len(np.unique(y_b)) == 2:
            break

    X_b = X.iloc[idx].reset_index(drop=True)

    means = X_b.mean()
    sds = X_b.std(ddof=1).replace(0, 1)

    X_b_z = (
        X_b - means
    ) / sds

    model = LogisticRegression(
        class_weight="balanced",
        max_iter=5000,
        random_state=42
    )

    model.fit(
        X_b_z,
        y_b
    )

    coef_matrix.append(
        model.coef_[0]
    )

coef_matrix = np.asarray(
    coef_matrix
)

rows = []

for i, gene in enumerate(FEATURES):

    values = coef_matrix[:, i]

    positive_fraction = (
        values > 0
    ).mean()

    negative_fraction = (
        values < 0
    ).mean()

    rows.append({
        "Gene": gene,
        "BootstrapMedian": np.median(values),
        "BootstrapMean": np.mean(values),
        "CI95_Lower": np.percentile(values, 2.5),
        "CI95_Upper": np.percentile(values, 97.5),
        "PositiveFraction": positive_fraction,
        "NegativeFraction": negative_fraction,
        "SignStability": max(
            positive_fraction,
            negative_fraction
        ),
        "BootstrapSamples": N_BOOT,
    })

result = pd.DataFrame(rows)

result = result.sort_values(
    "SignStability",
    ascending=False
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
    "===== Bootstrap Coefficient Stability ====="
)

print(
    result.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print("\nInterpretation:")
print("SignStability near 1.0 = coefficient direction is highly stable.")
print("95% CI excluding 0 = stronger evidence of stable coefficient direction.")

print("\nBootstrap samples:", N_BOOT)
print("TCGA InternalTest used: NO")
print("METABRIC used: NO")
print("Output:", OUTPUT)
