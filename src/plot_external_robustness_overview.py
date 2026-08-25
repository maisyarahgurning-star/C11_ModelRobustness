from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

LOO_FILE = Path(
    "results/external_leave_one_gene_out.csv"
)

NORM_FILE = Path(
    "results/cross_platform_normalization_robustness.csv"
)

OUTPUT = Path(
    "figures/external_robustness_overview.png"
)

BASELINE = 0.908

loo = pd.read_csv(LOO_FILE)

loo = loo[
    loo["RemovedGene"] != "NONE"
].copy()

loo["Scenario"] = (
    "Remove " + loo["RemovedGene"]
)

loo["Category"] = "Gene removal"

loo = loo[
    ["Scenario", "Category", "ROC_AUC"]
]

norm = pd.read_csv(NORM_FILE)

norm = norm[
    norm["Normalization"] != "ZScore"
].copy()

norm["Scenario"] = (
    "Normalize: " + norm["Normalization"]
)

norm["Category"] = "Normalization"

norm = norm[
    ["Scenario", "Category", "ROC_AUC"]
]

plot_df = pd.concat(
    [loo, norm],
    ignore_index=True
)

plot_df = plot_df.sort_values(
    "ROC_AUC",
    ascending=True
).reset_index(drop=True)

fig, ax = plt.subplots(
    figsize=(9, 7)
)

bars = ax.barh(
    plot_df["Scenario"],
    plot_df["ROC_AUC"]
)

ax.axvline(
    BASELINE,
    linestyle="--",
    linewidth=1.5,
    label="C10 METABRIC baseline = 0.908"
)

for bar, value in zip(
    bars,
    plot_df["ROC_AUC"]
):
    ax.text(
        value + 0.002,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.3f}",
        va="center",
        ha="left",
        fontsize=9
    )

ax.set_xlim(
    0.80,
    0.93
)

ax.set_xlabel(
    "METABRIC ROC-AUC"
)

ax.set_ylabel(
    "Sensitivity-analysis scenario"
)

ax.set_title(
    "C11 External Robustness of the 11-Gene TNBC Model"
)

ax.legend(
    loc="lower right"
)

ax.text(
    0.5,
    -0.10,
    "All sensitivity analyses preserve the original C10 model as the predefined primary analysis",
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
    "===== External Robustness Overview Figure ====="
)

print(
    plot_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.3f}"
    )
)

print(
    "\nBaseline METABRIC ROC-AUC:",
    f"{BASELINE:.3f}"
)

print(
    "Worst sensitivity-analysis ROC-AUC:",
    f"{plot_df['ROC_AUC'].min():.3f}"
)

print(
    "Best sensitivity-analysis ROC-AUC:",
    f"{plot_df['ROC_AUC'].max():.3f}"
)

print(
    "\nOutput:",
    OUTPUT
)
