from pathlib import Path
import pandas as pd

OUTPUT = Path(
    "results/model_robustness_summary.csv"
)

rows = []

# 1. Leave-one-gene-out
logo = pd.read_csv(
    "results/leave_one_gene_out_cv.csv"
)

rows.append({
    "Domain": "Feature dependence",
    "Analysis": "Leave-one-gene-out CV",
    "KeyResult": (
        "Largest internal ROC-AUC drop after removing BCL2: "
        f"{logo.loc[logo['RemovedGene']=='BCL2','Delta_ROC_AUC'].iloc[0]:.3f}"
    ),
    "Interpretation": (
        "Model is generally redundant but shows meaningful dependence on BCL2."
    )
})

# 2. External leave-one-gene-out
ext = pd.read_csv(
    "results/external_leave_one_gene_out.csv"
)

rows.append({
    "Domain": "External feature dependence",
    "Analysis": "METABRIC leave-one-gene-out",
    "KeyResult": (
        "Largest external ROC-AUC drop after removing BCL2: "
        f"{ext.loc[ext['RemovedGene']=='BCL2','Delta_ROC_AUC'].iloc[0]:.3f}"
    ),
    "Interpretation": (
        "BCL2 contributes most strongly to cross-cohort discrimination."
    )
})

# 3. Coefficient stability
coef = pd.read_csv(
    "results/bootstrap_coefficient_stability.csv"
)

gpx4 = coef[coef["Gene"] == "GPX4"].iloc[0]
nampt = coef[coef["Gene"] == "NAMPT"].iloc[0]

rows.append({
    "Domain": "Coefficient stability",
    "Analysis": "1000-bootstrap coefficient stability",
    "KeyResult": (
        f"GPX4 sign stability={gpx4['SignStability']:.3f}; "
        f"NAMPT={nampt['SignStability']:.3f}"
    ),
    "Interpretation": (
        "GPX4 direction is relatively stable; NAMPT direction is moderately stable."
    )
})

# 4. Random split robustness
split = pd.read_csv(
    "results/nested_random_split_robustness.csv"
)

rows.append({
    "Domain": "Data split robustness",
    "Analysis": "50 nested random train/test splits",
    "KeyResult": (
        f"ROC-AUC mean={split['ROC_AUC'].mean():.3f} "
        f"SD={split['ROC_AUC'].std(ddof=1):.3f}"
    ),
    "Interpretation": (
        "Model discrimination is not dependent on the original random split."
    )
})

# 5. Scaling robustness
scaling = pd.read_csv(
    "results/scaling_method_robustness.csv"
)

rows.append({
    "Domain": "Internal preprocessing robustness",
    "Analysis": "Scaler sensitivity",
    "KeyResult": (
        f"ROC-AUC range="
        f"{scaling['ROC_AUC_Mean'].min():.3f}-"
        f"{scaling['ROC_AUC_Mean'].max():.3f}"
    ),
    "Interpretation": (
        "Internal discrimination is insensitive to scaler choice."
    )
})

# 6. Regularization robustness
reg = pd.read_csv(
    "results/regularization_robustness.csv"
)

rows.append({
    "Domain": "Hyperparameter robustness",
    "Analysis": "L2 regularization sensitivity",
    "KeyResult": (
        f"ROC-AUC range="
        f"{reg['ROC_AUC_Mean'].min():.3f}-"
        f"{reg['ROC_AUC_Mean'].max():.3f}"
    ),
    "Interpretation": (
        "Performance is stable across a wide range of regularization strengths."
    )
})

# 7. Class-weight robustness
cw = pd.read_csv(
    "results/class_weight_robustness_summary.csv"
)

rows.append({
    "Domain": "Class-imbalance robustness",
    "Analysis": "Class-weight sensitivity",
    "KeyResult": (
        f"ROC-AUC range="
        f"{cw['ROC_AUC_Mean'].min():.3f}-"
        f"{cw['ROC_AUC_Mean'].max():.3f}"
    ),
    "Interpretation": (
        "Class weighting changes probability scale and threshold more than ranking performance."
    )
})

# 8. Multicollinearity
vif = pd.read_csv(
    "results/feature_vif.csv"
)

rows.append({
    "Domain": "Multicollinearity",
    "Analysis": "VIF diagnostics",
    "KeyResult": (
        f"Maximum VIF={vif['VIF'].max():.3f}"
    ),
    "Interpretation": (
        "No evidence of problematic multicollinearity among the 11 genes."
    )
})

# 9. Cross-platform normalization
norm = pd.read_csv(
    "results/cross_platform_normalization_robustness.csv"
)

rows.append({
    "Domain": "Cross-platform robustness",
    "Analysis": "Normalization sensitivity",
    "KeyResult": (
        f"External ROC-AUC range="
        f"{norm['ROC_AUC'].min():.3f}-"
        f"{norm['ROC_AUC'].max():.3f}"
    ),
    "Interpretation": (
        "External discrimination is robust to reasonable cohort-level normalization choices."
    )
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

print("===== C11 Model Robustness Summary =====")
print(result.to_string(index=False))
print("\nOutput:", OUTPUT)
