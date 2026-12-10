"""
Generate Standalone Charts for UCI Diabetes & eICU Demo + Cross-Dataset Comparison
Reads:
- 'uci_model_evaluation_results.csv' (falls back to 'model_evaluation_results.csv')
- 'eicu_evaluation_results.csv'

Outputs:
1. 'uci_individual_metrics.png'   -> Standalone UCI Diabetes metrics
2. 'eicu_individual_metrics.png'  -> Standalone eICU Demo metrics
3. 'uci_vs_eicu_comparison.png'   -> 2x2 side-by-side comparison across both datasets
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_results():
    """Loads the saved evaluation CSVs for UCI Diabetes and eICU Demo."""
    if os.path.exists("uci_model_evaluation_results.csv"):
        uci_df = pd.read_csv("uci_model_evaluation_results.csv")
    elif os.path.exists("model_evaluation_results.csv"):
        uci_df = pd.read_csv("model_evaluation_results.csv")
    else:
        raise FileNotFoundError(
            "Could not find 'uci_model_evaluation_results.csv' or 'model_evaluation_results.csv'."
        )

    if not os.path.exists("eicu_evaluation_results.csv"):
        raise FileNotFoundError("Could not find 'eicu_evaluation_results.csv'.")

    eicu_df = pd.read_csv("eicu_evaluation_results.csv")

    rename_map = {
        "Test ROC-AUC": "ROC-AUC",
        "Sensitivity (Recall)": "Sensitivity",
    }
    uci_df = uci_df.rename(columns=rename_map)
    eicu_df = eicu_df.rename(columns=rename_map)

    return uci_df, eicu_df


def plot_individual_metrics(df, dataset_label, output_filename):
    """Creates standalone two-panel bar charts for a single dataset."""
    models = df["Model"].tolist()
    x = np.arange(len(models))
    width = 0.26

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17, 6))

    # Left Subplot: Discrimination & Calibration Metrics
    rects1 = ax1.bar(x - width, df["ROC-AUC"], width, label="ROC-AUC", color="#2b5c8f")
    rects2 = ax1.bar(x, df["PR-AUC"], width, label="PR-AUC", color="#388e3c")
    if "Brier Score" in df.columns:
        rects3 = ax1.bar(
            x + width,
            df["Brier Score"],
            width,
            label="Brier Score (Lower=Better)",
            color="#d95f02",
        )
        bar_groups_1 = [rects1, rects2, rects3]
    else:
        bar_groups_1 = [rects1, rects2]

    ax1.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Random ROC Baseline (0.50)")
    ax1.set_title(f"{dataset_label}: Discrimination & Calibration Metrics", fontsize=12, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(models, rotation=18, ha="right")
    ax1.set_ylim(0, 0.85)
    ax1.set_ylabel("Score")
    ax1.legend(loc="upper right", fontsize=9)
    ax1.grid(axis="y", alpha=0.3)

    for group in bar_groups_1:
        for bar in group:
            h = bar.get_height()
            ax1.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    # Right Subplot: Clinical Operating Point (Sensitivity vs. Specificity at 0.5 Threshold)
    w2 = 0.35
    r_sens = ax2.bar(x - w2 / 2, df["Sensitivity"], w2, label="Sensitivity (Recall)", color="#e7298a")
    r_spec = ax2.bar(x + w2 / 2, df["Specificity"], w2, label="Specificity", color="#7570b3")

    ax2.set_title(
        f"{dataset_label}: Sensitivity vs. Specificity (Threshold = 0.50)",
        fontsize=12,
        fontweight="bold",
    )
    ax2.set_xticks(x)
    ax2.set_xticklabels(models, rotation=18, ha="right")
    ax2.set_ylim(0, 1.12)
    ax2.set_ylabel("Rate")
    ax2.legend(loc="upper left", fontsize=9)
    ax2.grid(axis="y", alpha=0.3)

    for group in [r_sens, r_spec]:
        for bar in group:
            h = bar.get_height()
            ax2.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    plt.savefig(output_filename, dpi=300)
    print(f"Saved standalone {dataset_label} chart to '{output_filename}'")


def plot_uci_vs_eicu(uci_df, eicu_df):
    """Creates a 2x2 grouped bar comparison chart between UCI Diabetes and eICU Demo."""
    merged = pd.merge(uci_df, eicu_df, on="Model", suffixes=("_UCI", "_eICU"))
    models = merged["Model"].tolist()
    x = np.arange(len(models))
    width = 0.36

    metrics = [
        ("ROC-AUC", "Test ROC-AUC Comparison", (0, 0.80)),
        ("PR-AUC", "Precision-Recall AUC (PR-AUC) Comparison", (0, 0.60)),
        ("Sensitivity", "Sensitivity (Recall) Comparison", (0, 0.75)),
        ("Specificity", "Specificity Comparison", (0, 1.12)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(16, 11))
    axes = axes.flatten()

    for ax, (metric, title, ylim) in zip(axes, metrics):
        uci_vals = merged[f"{metric}_UCI"]
        eicu_vals = merged[f"{metric}_eICU"]

        bars_uci = ax.bar(x - width / 2, uci_vals, width, label="UCI Diabetes (N=101,766)", color="#1f78b4")
        bars_eicu = ax.bar(x + width / 2, eicu_vals, width, label="eICU Demo (Multi-Center ICU)", color="#ff7f00")

        if metric == "ROC-AUC":
            ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="Random Chance (0.50)")

        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=15, ha="right")
        ax.set_ylim(*ylim)
        ax.set_ylabel(metric)
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(axis="y", alpha=0.3)

        for bars in [bars_uci, bars_eicu]:
            for bar in bars:
                h = bar.get_height()
                ax.annotate(
                    f"{h:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                )

    fig.suptitle(
        "Cross-Dataset Model Performance: UCI Diabetes 130-US vs. eICU Demo",
        fontsize=15,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig("uci_vs_eicu_comparison.png", dpi=300)
    print("Saved cross-dataset comparison chart to 'uci_vs_eicu_comparison.png'")


if __name__ == "__main__":
    uci_results, eicu_results = load_results()
    plot_individual_metrics(uci_results, "UCI Diabetes", "uci_individual_metrics.png")
    plot_individual_metrics(eicu_results, "eICU Demo", "eicu_individual_metrics.png")
    plot_uci_vs_eicu(uci_results, eicu_results)