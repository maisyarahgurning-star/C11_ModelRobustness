import unittest
from pathlib import Path

import pandas as pd


class TestC11ModelRobustness(unittest.TestCase):

    def test_01_robustness_summary(self):
        df = pd.read_csv(
            "results/model_robustness_summary.csv"
        )

        self.assertEqual(len(df), 9)

        expected_domains = {
            "Feature dependence",
            "External feature dependence",
            "Coefficient stability",
            "Data split robustness",
            "Internal preprocessing robustness",
            "Hyperparameter robustness",
            "Class-imbalance robustness",
            "Multicollinearity",
            "Cross-platform robustness",
        }

        self.assertEqual(
            set(df["Domain"]),
            expected_domains
        )

    def test_02_leave_one_gene_out(self):
        df = pd.read_csv(
            "results/leave_one_gene_out_cv.csv"
        )

        baseline = df[
            df["RemovedGene"] == "NONE"
        ].iloc[0]

        bcl2 = df[
            df["RemovedGene"] == "BCL2"
        ].iloc[0]

        self.assertAlmostEqual(
            baseline["ROC_AUC"],
            0.894,
            delta=0.002
        )

        self.assertLess(
            bcl2["Delta_ROC_AUC"],
            -0.015
        )

    def test_03_external_gene_dependence(self):
        df = pd.read_csv(
            "results/external_leave_one_gene_out.csv"
        )

        baseline = df[
            df["RemovedGene"] == "NONE"
        ].iloc[0]

        bcl2 = df[
            df["RemovedGene"] == "BCL2"
        ].iloc[0]

        gpx4 = df[
            df["RemovedGene"] == "GPX4"
        ].iloc[0]

        nampt = df[
            df["RemovedGene"] == "NAMPT"
        ].iloc[0]

        self.assertAlmostEqual(
            baseline["ROC_AUC"],
            0.908,
            delta=0.002
        )

        self.assertLess(
            bcl2["Delta_ROC_AUC"],
            -0.06
        )

        self.assertGreater(
            gpx4["ROC_AUC"],
            0.90
        )

        self.assertGreater(
            nampt["ROC_AUC"],
            0.90
        )

    def test_04_coefficient_stability(self):
        df = pd.read_csv(
            "results/bootstrap_coefficient_stability.csv"
        )

        bcl2 = df[df["Gene"] == "BCL2"].iloc[0]
        myc = df[df["Gene"] == "MYC"].iloc[0]
        gpx4 = df[df["Gene"] == "GPX4"].iloc[0]
        nampt = df[df["Gene"] == "NAMPT"].iloc[0]

        self.assertEqual(
            bcl2["SignStability"],
            1.0
        )

        self.assertEqual(
            myc["SignStability"],
            1.0
        )

        self.assertGreater(
            gpx4["SignStability"],
            0.95
        )

        self.assertGreater(
            nampt["SignStability"],
            0.79
        )

    def test_05_nested_split_robustness(self):
        df = pd.read_csv(
            "results/nested_random_split_robustness.csv"
        )

        self.assertEqual(len(df), 50)

        self.assertAlmostEqual(
            df["ROC_AUC"].mean(),
            0.894,
            delta=0.003
        )

        self.assertGreater(
            df["ROC_AUC"].min(),
            0.75
        )

        self.assertTrue(
            df["SelectedThreshold"]
            .between(0.30, 0.70)
            .all()
        )

    def test_06_method_robustness(self):
        scaling = pd.read_csv(
            "results/scaling_method_robustness.csv"
        )

        regularization = pd.read_csv(
            "results/regularization_robustness.csv"
        )

        class_weight = pd.read_csv(
            "results/class_weight_robustness_summary.csv"
        )

        self.assertLess(
            scaling["ROC_AUC_Mean"].max()
            - scaling["ROC_AUC_Mean"].min(),
            0.005
        )

        self.assertLess(
            regularization["ROC_AUC_Mean"].max()
            - regularization["ROC_AUC_Mean"].min(),
            0.02
        )

        self.assertLess(
            class_weight["ROC_AUC_Mean"].max()
            - class_weight["ROC_AUC_Mean"].min(),
            0.005
        )

    def test_07_multicollinearity(self):
        vif = pd.read_csv(
            "results/feature_vif.csv"
        )

        corr = pd.read_csv(
            "results/high_feature_correlations.csv"
        )

        self.assertLess(
            vif["VIF"].max(),
            5
        )

        self.assertLess(
            corr["AbsoluteCorrelation"].max(),
            0.7
        )

    def test_08_cross_platform_normalization(self):
        df = pd.read_csv(
            "results/cross_platform_normalization_robustness.csv"
        )

        zscore = df[
            df["Normalization"] == "ZScore"
        ].iloc[0]

        robust = df[
            df["Normalization"] == "RobustMedianIQR"
        ].iloc[0]

        rank = df[
            df["Normalization"] == "RankGaussian"
        ].iloc[0]

        self.assertAlmostEqual(
            zscore["ROC_AUC"],
            0.908,
            delta=0.002
        )

        self.assertGreater(
            robust["ROC_AUC"],
            0.90
        )

        self.assertGreater(
            rank["ROC_AUC"],
            0.89
        )

    def test_09_core_figures_exist(self):
        figures = [
            "figures/internal_robustness_overview.png",
            "figures/external_robustness_overview.png",
            "figures/bootstrap_coefficient_stability.png",
        ]

        for f in figures:
            path = Path(f)

            self.assertTrue(
                path.exists(),
                msg=f"Missing figure: {f}"
            )

            self.assertGreater(
                path.stat().st_size,
                0
            )


if __name__ == "__main__":
    unittest.main()
