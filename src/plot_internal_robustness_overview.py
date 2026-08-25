from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUTPUT = Path(
    "figures/internal_robustness_overview.png"
)

# -------------------------
# Read robustness results
# -------------------------

logo = pd.read_csv(
    "results/leave_one_gene_out_cv.csv"
)

split = pd.read_csv(
    "results/nested_random_split_robustness.csv"
)

scaling = pd.read_csv(
    "results/scaling_method_robustness.csv"
)

reg = pd.read_csv(
    "results/regularization_robustness.csv"
)

cw = pd.read_csv(
    "results/class_weight_robustness_summary.csv"
)

# C10 predefined repeated-CV baseline
BASELINE = 0.894

rows = [
    {
        "Analysis": "Leave-one-gene-out",
        "Center": logo["ROC_AUC"].mean(),
        "Lower": logo["ROC_AUC"].min(),
        "Upper": logo["ROC_AUC"].max(),
    },
    {
        "Analysis": "50 nested random splits",
        "Center": split["ROC_AUC"].mean(),
        "Lower": split["ROC_AUC"].min(),
        "Upper": split["ROC_AUC"].max(),
    },
    {
        "Analysis": "Scaling methods",
        "Center": scaling["ROC_AUC_Mean"].mean(),
        "Lower": scaling["ROC_AUC_Mean"].min(),
        "Upper": scaling["ROC_AUC_Mean"].max(),
    },
    {
        "Analysis": "L2 regularization",
        "Center": reg["ROC_AUC_Mean"].mean(),
        "Lower": reg["ROC_AUC_Mean"].min(),
        "Upper": reg["ROC_AUC_Mean"].max(),
    },
    {
        "Analysis": "Class weighting",
        "Center": cw["ROC_AUC_Mean"].mean(),
        "Lower": cw["ROC_AUC_Mean"].min(),
        "Upper": cw["ROC_AUC_Mean"].max(),
    },
]

summary = pd.DataFrame(rows)

# -------------------------
# Plot
# -------------------------

fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

y = range(len(summary))

for i, row in summary.iterrows():

    ax.plot(
        [row["Lower"], row["Upper"]],
        [i, i],
        linewidth=3
    )

    ax.scatter(
        row["Center"],
        i,
        s=60
    )

ax.axvline(
    BASELINE,
    linestyle="--",
    linewidth=1.5,
    label="C10 baseline ROC-AUC = 0.894"
)

ax.set_yticks(
    list(y)
)

ax.set_yticklabels(
    summary["Analysis"]
)

ax.set_xlabel(
    "ROC-AUC"
)

ax.set_title(
    "C11 Internal Robustness of the 11-Gene TNBC Model"
)

ax.set_xlim(
    0.75,
    0.93
)

ax.invert_yaxis()

ax.legend()

ax.text(
    0.5,
    -0.17,
    "Points = mean performance; horizontal ranges = observed minimum to maximum",
    transform=ax.transAxes,
    ha="center"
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
    "===== Internal Robustness Overview Figure ====="
)

print(
    summary.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print(
    "\nC10 baseline ROC-AUC:",
    f"{BASELINE:.3f}"
)

print(
    "Output:",
    OUTPUT
)
