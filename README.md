# C11 Model Robustness

A systematic robustness and sensitivity-analysis extension of the C10 11-gene TNBC prediction model.

## Objective

C10 established an externally validated 11-gene Logistic Regression model for predicting receptor-defined triple-negative breast cancer (TNBC).

C11 evaluates whether that predictive performance depends excessively on:

- a single gene
- a specific random train/test split
- a particular scaling method
- a specific regularization strength
- class-weight configuration
- multicollinearity
- a specific cross-platform normalization method

The purpose is not to re-optimize C10, but to assess the stability of the already frozen C10 model design.

## Base Model

The predefined C10 model contains 11 genes:

- MKI67
- MDM2
- NFE2L2
- NAMPT
- BCL2
- TP53
- GPX4
- BAX
- ACSL4
- ABCB1
- MYC

Primary classifier:

- Logistic Regression
- class_weight = balanced
- StandardScaler
- C = 1.0

C10 repeated-CV baseline:

- ROC-AUC = 0.894
- PR-AUC = 0.698
- Balanced Accuracy = 0.849

METABRIC external baseline:

- ROC-AUC = 0.908
- PR-AUC = 0.673

## 1. Leave-One-Gene-Out Robustness

Each gene was removed individually and the remaining 10-gene model was evaluated using repeated stratified cross-validation.

Largest internal ROC-AUC reduction:

- Remove BCL2: ΔROC-AUC = -0.019

Selected findings:

- Remove GPX4: ΔROC-AUC = +0.001
- Remove NAMPT: ΔROC-AUC = +0.002
- Remove MYC: ΔROC-AUC = -0.010

Interpretation:

The model shows substantial feature redundancy and does not depend on GPX4 or NAMPT individually for maintaining internal discrimination.

BCL2 produces the largest internal performance loss when removed.

## 2. METABRIC External Leave-One-Gene-Out Analysis

The same leave-one-gene-out strategy was applied to independent METABRIC external validation.

Full 11-gene model:

- ROC-AUC = 0.908
- PR-AUC = 0.673

Selected gene-removal results:

- Remove BCL2: ROC-AUC = 0.838, Δ = -0.070
- Remove MYC: ROC-AUC = 0.892, Δ = -0.016
- Remove GPX4: ROC-AUC = 0.903, Δ = -0.005
- Remove NAMPT: ROC-AUC = 0.907, Δ = -0.001

Interpretation:

External discrimination is generally robust to single-gene removal, but BCL2 is an important contributor to cross-cohort prediction.

GPX4 provides a modest incremental contribution, whereas NAMPT contributes relatively little independent predictive information in this multivariable model.

## 3. Bootstrap Coefficient Stability

The TCGA training cohort was resampled 1000 times.

Each bootstrap replicate independently re-standardized the features and refitted the Logistic Regression model.

Selected results:

### BCL2

- Median coefficient = -1.183
- 95% bootstrap interval = -1.671 to -0.726
- Sign stability = 100.0%

### MYC

- Median coefficient = +0.716
- 95% bootstrap interval = +0.412 to +1.072
- Sign stability = 100.0%

### GPX4

- Median coefficient = -0.288
- 95% bootstrap interval = -0.635 to +0.030
- Sign stability = 96.5%

### NAMPT

- Median coefficient = +0.164
- 95% bootstrap interval = -0.217 to +0.556
- Sign stability = 80.1%

Interpretation:

BCL2 and MYC show highly stable coefficient directions.

GPX4 shows strong directional stability but its bootstrap interval slightly crosses zero.

NAMPT shows a moderate positive directional tendency, but its coefficient is less stable.

These findings describe predictive-model stability and must not be interpreted as causal biological effects.

## 4. Random-Split Robustness

Fifty different stratified 80/20 train/test splits were evaluated.

A nested design was used:

- outer train/test split
- inner 5-fold cross-validation for threshold selection
- outer test set remained untouched during threshold optimization

Mean performance across 50 outer tests:

- ROC-AUC = 0.894 ± 0.042
- PR-AUC = 0.709 ± 0.072
- Balanced Accuracy = 0.850 ± 0.041
- Sensitivity = 0.826 ± 0.083
- Specificity = 0.874 ± 0.037

ROC-AUC range:

- 0.778–0.955

The original C10 seed 42 result:

- ROC-AUC = 0.899
- PR-AUC = 0.726

Interpretation:

The original C10 split is close to the overall average and does not appear to represent an unusually favorable random split.

## 5. Threshold Stability

Across the 50 nested random splits:

- mean selected threshold = 0.548 ± 0.059
- threshold range = 0.370–0.640

Interpretation:

Model discrimination is more stable than the exact classification cutoff.

The C10 threshold should therefore be considered a predefined research threshold rather than a universal clinical cutoff.

## 6. Scaling-Method Robustness

Three internal preprocessing approaches were compared:

- StandardScaler
- RobustScaler
- NoScaler

Repeated-CV ROC-AUC:

- StandardScaler = 0.894
- RobustScaler = 0.894
- NoScaler = 0.894

Interpretation:

Internal predictive discrimination is essentially insensitive to the choice of these scaling approaches.

## 7. Regularization Robustness

L2 regularization strength was varied over a 10,000-fold range.

C values tested:

- 0.01
- 0.1
- 1
- 10
- 100

ROC-AUC range:

- 0.893–0.901

The strongest regularization setting, C = 0.01, produced slightly higher mean performance, but C11 treats this only as a sensitivity analysis and does not modify the frozen C10 model.

## 8. Class-Weight Robustness

Class-weight configurations tested:

- None
- positive-class weight = 2
- positive-class weight = 4
- balanced

ROC-AUC range:

- 0.894–0.895

Balanced Accuracy range:

- 0.844–0.849

Mean optimized thresholds changed substantially:

- None: 0.211
- PositiveWeight2: 0.336
- PositiveWeight4: 0.499
- Balanced: 0.529

Interpretation:

Class weighting primarily changes probability scale and the optimal classification threshold rather than underlying ranking performance.

## 9. Multicollinearity Diagnostics

Maximum variance inflation factor:

- VIF = 1.932

Highest pairwise absolute correlation:

- MDM2 vs BCL2: |r| = 0.466

No pairwise correlation exceeded:

- |r| = 0.7

Interpretation:

There is no evidence of problematic multicollinearity among the 11 model genes.

The instability of weaker coefficients such as NAMPT therefore cannot be attributed simply to severe collinearity.

## 10. Cross-Platform Normalization Robustness

METABRIC external validation was repeated with three unsupervised cohort-level transformations:

### Z-score

- ROC-AUC = 0.908
- PR-AUC = 0.673

### Robust median/IQR

- ROC-AUC = 0.907
- PR-AUC = 0.669

### Rank-Gaussian

- ROC-AUC = 0.895
- PR-AUC = 0.640

Interpretation:

External discrimination is highly stable between Z-score and robust median/IQR normalization.

A more aggressive rank-Gaussian transformation produces some performance loss, but ROC-AUC remains high.

## Overall Interpretation

The C10 11-gene TNBC model demonstrates substantial robustness across:

- random data partitioning
- feature removal
- scaling methods
- regularization strength
- class weighting
- cross-platform normalization choices

The strongest sensitivity is observed for BCL2 removal, particularly in METABRIC external validation.

The model therefore exhibits meaningful feature redundancy, but BCL2 remains an important contributor to cross-cohort discrimination.

GPX4 and NAMPT are components of the multivariable predictive signature, but the model does not depend strongly on either gene individually.

## Scientific Boundary

C11 is a robustness and sensitivity-analysis study.

It does not establish:

- causal gene function
- therapeutic mechanism
- clinical utility
- prospective validation
- regulatory-grade biomarker validity
- universal clinical classification thresholds

Sensitivity analyses were not used to retrospectively modify the frozen C10 primary model.

## Key Deliverables

Core outputs are collected in:

`deliverables/C11_model_robustness/`

Including:

- internal robustness overview
- METABRIC external robustness overview
- bootstrap coefficient-stability figure
- model robustness summary
- internal and external leave-one-gene-out results
- random-split robustness
- scaling sensitivity
- regularization sensitivity
- class-weight sensitivity
- multicollinearity diagnostics
- cross-platform normalization sensitivity
