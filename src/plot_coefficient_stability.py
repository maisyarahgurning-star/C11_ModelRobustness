from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

INPUT = Path(
    "results/bootstrap_coefficient_stability.csv"
)

OUTPUT = Path(
    "figures/bootstrap_coefficient_stability.png"
)

df = pd.read_csv(INPUT).copy()

# Arrange by bootstrap median coefficient
df = df.sort_values(
    "BootstrapMedian",
    ascending=True
).reset_index(drop=True)

y = range(len(df))

lower_error = (
    df["BootstrapMedian"]
    - df["CI95_Lower"]
)

upper_error = (
    df["CI95_Upper"]
    - df["BootstrapMedian"]
)

fig, ax = plt.subplots(
    figsize=(9, 6.5)
)

ax.errorbar(
    df["BootstrapMedian"],
    y,
    xerr=[
        lower_error,
        upper_error
    ],
    fmt="o",
    capsize=4
)

ax.axvline(
    0,
    linestyle="--",
    linewidth=1.2
)

ax.set_yticks(
    list(y)
)

ax.set_yticklabels(
    df["Gene"]
)

ax.set_xlabel(
    "Bootstrap Logistic Regression Coefficient"
)

ax.set_ylabel(
    "Gene"
)

ax.set_title(
    "C11 Bootstrap Stability of Model Coefficients"
)

# Add sign-stability values
for i, row in df.iterrows():

    ax.text(
        row["CI95_Upper"] + 0.04,
        i,
        f"{row['SignStability']:.1%}",
        va="center",
        fontsize=9
    )

ax.text(
    0.5,
    -0.12,
    "Points = bootstrap median; error bars = 95% bootstrap interval; labels = sign stability",
    transform=ax.transAxes,
    ha="center",
    fontsize=9
)

fig.tight_layout()

OUTPUT.parent.mkdir(
    parents=True,
    exist_ok=True
)

fig.savefig(
    OUTPUT,
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print(
    "===== Bootstrap Coefficient Stability Figure ====="
)

for gene in [
    "BCL2",
    "MYC",
    "GPX4",
    "NAMPT"
]:
    row = df[
        df["Gene"] == gene
    ].iloc[0]

    print(
        f"{gene}: "
        f"median={row['BootstrapMedian']:.3f}, "
        f"95% CI={row['CI95_Lower']:.3f} to "
        f"{row['CI95_Upper']:.3f}, "
        f"sign stability={row['SignStability']:.1%}"
    )

print(
    "\nOutput:",
    OUTPUT
)
