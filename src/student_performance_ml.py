"""
Student Academic Performance Prediction Using Supervised Machine Learning
=========================================================================
End-to-end supervised classification pipeline using the official UCI Student
Performance Dataset (Mathematics course: student-mat.csv).

Target Definition:
    PASS (1): Final grade G3 >= 10
    FAIL (0): Final grade G3 < 10

Prediction Timing:
    Designed as a pre-final early-warning model executed after Period 1 (G1)
    and Period 2 (G2) grades are available, before the final exam (G3).
    G3 is strictly excluded from model inputs to prevent target leakage.
"""

from __future__ import annotations

import io
import json
import os
import warnings
import zipfile
from pathlib import Path
from typing import Any

warnings.filterwarnings("ignore", category=FutureWarning)

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for clean file generation
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier


# ---------------------------------------------------------------------------
# Configuration & Reproducibility
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20
UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_FILE = DATA_DIR / "student-mat.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"

# Feature selection: 14 academic, study-habit, attendance, and support features.
# G3 is excluded (target leakage). Sensitive/demographic/family-background features
# (school, sex, age, address, famsize, Pstatus, Medu, Fedu, Mjob, Fjob, reason,
# guardian, nursery, romantic, famrel, Dalc, Walc, health) are excluded to reduce
# socioeconomic and demographic bias.
NUMERICAL_FEATURES = [
    "G1",
    "G2",
    "studytime",
    "failures",
    "absences",
    "traveltime",
    "freetime",
    "goout",
]

CATEGORICAL_FEATURES = [
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "higher",
    "internet",
]

SELECTED_FEATURES = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

SENSITIVE_OR_EXCLUDED_FEATURES = [
    "school", "sex", "age", "address", "famsize", "Pstatus",
    "Medu", "Fedu", "Mjob", "Fjob", "reason", "guardian",
    "nursery", "romantic", "famrel", "Dalc", "Walc", "health",
]

# Consistent plotting style
sns.set_theme(style="whitegrid", context="notebook", palette="Set2")
plt.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 150,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
})


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def ensure_dataset(data_file: Path = DATA_FILE) -> Path:
    """Ensure the official UCI student-mat.csv file is present locally."""
    data_file.parent.mkdir(parents=True, exist_ok=True)
    if data_file.exists():
        return data_file

    print(f"Downloading UCI Student Performance dataset from {UCI_DATASET_URL} ...")
    response = requests.get(UCI_DATASET_URL, timeout=30)
    response.raise_for_status()

    with zipfile.ZipFile(io.BytesIO(response.content)) as outer_zip:
        if "student.zip" in outer_zip.namelist():
            with zipfile.ZipFile(io.BytesIO(outer_zip.read("student.zip"))) as inner_zip:
                for member in ["student-mat.csv", "student.txt"]:
                    if member in inner_zip.namelist():
                        (data_file.parent / member).write_bytes(inner_zip.read(member))
        elif "student-mat.csv" in outer_zip.namelist():
            data_file.write_bytes(outer_zip.read("student-mat.csv"))
        else:
            raise FileNotFoundError("student-mat.csv was not found in the UCI zip archive.")

    return data_file


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Create a leak-free Scikit-learn ColumnTransformer for numeric & categorical data."""
    if scale_numeric:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
    else:
        numeric_transformer = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERICAL_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def compute_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute comprehensive binary classification metrics (PASS=1, FAIL=0)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_pass": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_pass": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_pass": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_fail": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_fail": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_fail": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": cm.tolist(),
        "tn_fail_correct": int(tn),
        "fp_fail_predicted_pass": int(fp),
        "fn_pass_predicted_fail": int(fn),
        "tp_pass_correct": int(tp),
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if y_prob is not None else None,
    }
    return metrics


def get_feature_names_from_pipeline(pipeline: Pipeline) -> list[str]:
    """Extract readable feature names after ColumnTransformer encoding."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    cat_encoder: OneHotEncoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_names = list(cat_encoder.get_feature_names_out(CATEGORICAL_FEATURES))
    return list(NUMERICAL_FEATURES) + cat_names


# ---------------------------------------------------------------------------
# Visualization Functions
# ---------------------------------------------------------------------------
def create_eda_visualizations(df: pd.DataFrame, figures_dir: Path) -> None:
    """Generate and save all Exploratory Data Analysis visualizations."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    # 1. Target Distribution (PASS vs FAIL)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    counts = df["result_label"].value_counts().reindex(["PASS", "FAIL"])
    colors = ["#2a9d8f", "#e76f51"]
    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="black", width=0.55)
    total = len(df)
    for bar, count in zip(bars, counts.values):
        pct = 100.0 * count / total
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 4,
            f"{count} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontweight="bold",
        )
    ax.set_title("Target Variable Distribution: PASS (G3 >= 10) vs FAIL (G3 < 10)")
    ax.set_xlabel("Final Academic Outcome")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(counts.values) * 1.16)
    plt.tight_layout()
    fig.savefig(figures_dir / "01_target_distribution.png")
    plt.close(fig)

    # 2. Study Time Distribution
    fig, ax = plt.subplots(figsize=(7, 4.5))
    study_labels = {1: "1: <2 hrs", 2: "2: 2-5 hrs", 3: "3: 5-10 hrs", 4: "4: >10 hrs"}
    study_counts = df["studytime"].value_counts().sort_index()
    bars = ax.bar(
        [study_labels[k] for k in study_counts.index],
        study_counts.values,
        color="#457b9d",
        edgecolor="black",
        width=0.6,
    )
    for bar, count in zip(bars, study_counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 3,
            f"{count} ({100*count/total:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )
    ax.set_title("Weekly Study Time Distribution")
    ax.set_xlabel("Weekly Study Time Category")
    ax.set_ylabel("Number of Students")
    ax.set_ylim(0, max(study_counts.values) * 1.15)
    plt.tight_layout()
    fig.savefig(figures_dir / "02_studytime_distribution.png")
    plt.close(fig)

    # 3. Previous Grades Distribution (G1 & G2)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
    sns.histplot(df["G1"], bins=18, kde=True, color="#264653", ax=axes[0])
    axes[0].axvline(10, color="#e76f51", linestyle="--", linewidth=1.8, label="Passing Threshold (10)")
    axes[0].set_title("First Period Grade (G1) Distribution")
    axes[0].set_xlabel("G1 Grade (0 - 20)")
    axes[0].set_ylabel("Number of Students")
    axes[0].legend()

    sns.histplot(df["G2"], bins=18, kde=True, color="#2a9d8f", ax=axes[1])
    axes[1].axvline(10, color="#e76f51", linestyle="--", linewidth=1.8, label="Passing Threshold (10)")
    axes[1].set_title("Second Period Grade (G2) Distribution")
    axes[1].set_xlabel("G2 Grade (0 - 20)")
    axes[1].legend()

    plt.tight_layout()
    fig.savefig(figures_dir / "03_previous_grades_distribution.png")
    plt.close(fig)

    # 4. Absences Distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.histplot(df["absences"], bins=25, kde=True, color="#e9c46a", edgecolor="black", ax=axes[0])
    axes[0].set_title("Distribution of School Absences")
    axes[0].set_xlabel("Number of Absences")
    axes[0].set_ylabel("Number of Students")

    sns.boxplot(x=df["absences"], color="#f4a261", ax=axes[1])
    axes[1].set_title("Boxplot of School Absences (Outlier Check)")
    axes[1].set_xlabel("Number of Absences")

    plt.tight_layout()
    fig.savefig(figures_dir / "04_absences_distribution.png")
    plt.close(fig)

    # 5. Features vs Target (G2 boxplot, Past Failures vs PASS/FAIL, Absences vs PASS/FAIL)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6))
    sns.boxplot(
        data=df,
        x="result_label",
        y="G2",
        order=["FAIL", "PASS"],
        hue="result_label",
        palette={"FAIL": "#e76f51", "PASS": "#2a9d8f"},
        legend=False,
        ax=axes[0],
    )
    axes[0].axhline(10, color="gray", linestyle="--", linewidth=1.2)
    axes[0].set_title("Second Period Grade (G2) vs Outcome")
    axes[0].set_xlabel("Final Outcome")
    axes[0].set_ylabel("G2 Grade (0 - 20)")

    fail_ct = pd.crosstab(df["failures"], df["result_label"], normalize="index") * 100
    fail_ct = fail_ct[["PASS", "FAIL"]]
    fail_ct.plot(
        kind="bar",
        stacked=True,
        color=["#2a9d8f", "#e76f51"],
        edgecolor="black",
        ax=axes[1],
    )
    axes[1].set_title("PASS vs FAIL Rate by Past Failures")
    axes[1].set_xlabel("Number of Past Class Failures")
    axes[1].set_ylabel("Percentage of Students (%)")
    axes[1].tick_params(axis="x", rotation=0)
    axes[1].legend(title="Outcome", loc="lower left")

    sns.boxplot(
        data=df,
        x="result_label",
        y="absences",
        order=["FAIL", "PASS"],
        hue="result_label",
        palette={"FAIL": "#e76f51", "PASS": "#2a9d8f"},
        legend=False,
        ax=axes[2],
    )
    axes[2].set_title("School Absences vs Final Outcome")
    axes[2].set_xlabel("Final Outcome")
    axes[2].set_ylabel("Number of Absences")

    plt.tight_layout()
    fig.savefig(figures_dir / "05_features_vs_target.png")
    plt.close(fig)

    # 6. Correlation Heatmap (Numerical Features + Target)
    corr_cols = NUMERICAL_FEATURES + ["G3", "target"]
    corr_matrix = df[corr_cols].corr()
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Selected Numerical Features, G3, and PASS Target)")
    plt.tight_layout()
    fig.savefig(figures_dir / "06_correlation_heatmap.png")
    plt.close(fig)


def create_model_evaluation_charts(
    baseline_results: dict[str, Any],
    model_results: dict[str, dict[str, Any]],
    y_test: pd.Series,
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]],
    figures_dir: Path,
) -> None:
    """Create model comparison, confusion matrices, ROC curves, and overfitting charts."""
    # 7. Model Performance Comparison Chart (Baseline + 3 Models)
    names = ["Dummy Baseline", "Logistic Regression", "Decision Tree", "KNN (k=5)"]
    all_entries = [baseline_results] + [
        model_results["Logistic Regression"],
        model_results["Decision Tree"],
        model_results["KNN"],
    ]

    acc_vals = [e["test_metrics"]["accuracy"] for e in all_entries]
    f1_macro_vals = [e["test_metrics"]["f1_macro"] for e in all_entries]
    recall_fail_vals = [e["test_metrics"]["recall_fail"] for e in all_entries]
    cv_f1_vals = [e["cv_f1_macro_mean"] for e in all_entries]

    x = np.arange(len(names))
    width = 0.20

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    b1 = ax.bar(x - 1.5 * width, cv_f1_vals, width, label="5-Fold CV Macro-F1 (Train)", color="#264653")
    b2 = ax.bar(x - 0.5 * width, acc_vals, width, label="Test Accuracy", color="#2a9d8f")
    b3 = ax.bar(x + 0.5 * width, f1_macro_vals, width, label="Test Macro-F1", color="#e9c46a")
    b4 = ax.bar(x + 1.5 * width, recall_fail_vals, width, label="Test FAIL Recall (At-Risk)", color="#e76f51")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.015,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_title("Model Performance Comparison (Baseline vs. Supervised Classifiers)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Score (0.0 - 1.0)")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    fig.savefig(figures_dir / "07_model_comparison.png")
    plt.close(fig)

    # 8. Confusion Matrix Heatmaps (3 models side-by-side)
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3))
    for ax, model_name in zip(axes, ["Logistic Regression", "Decision Tree", "KNN"]):
        cm = np.array(model_results[model_name]["test_metrics"]["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred FAIL", "Pred PASS"],
            yticklabels=["Actual FAIL", "Actual PASS"],
            annot_kws={"size": 13, "weight": "bold"},
            ax=ax,
        )
        acc = model_results[model_name]["test_metrics"]["accuracy"]
        fail_rec = model_results[model_name]["test_metrics"]["recall_fail"]
        ax.set_title(f"{model_name}\nAcc: {acc:.1%} | FAIL Recall: {fail_rec:.1%}")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("Actual Label")

    plt.tight_layout()
    fig.savefig(figures_dir / "08_confusion_matrices.png")
    plt.close(fig)

    # 9. ROC Curves
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    palette = {
        "Logistic Regression": "#264653",
        "Decision Tree": "#e76f51",
        "KNN": "#2a9d8f",
    }
    for model_name, (fpr, tpr, auc_score) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2.2, color=palette[model_name], label=f"{model_name} (AUC = {auc_score:.3f})")

    ax.plot([0, 1], [0, 1], "k--", linewidth=1.3, label="Random / Baseline (AUC = 0.500)")
    ax.set_title("ROC Curves on Unseen Test Set")
    ax.set_xlabel("False Positive Rate (1 - FAIL Recall)")
    ax.set_ylabel("True Positive Rate (PASS Recall)")
    ax.legend(loc="lower right")
    plt.tight_layout()
    fig.savefig(figures_dir / "09_roc_curves.png")
    plt.close(fig)

    # 10. Overfitting & Underfitting Analysis (Train vs Test Accuracy & Macro-F1)
    model_names = ["Logistic Regression", "Decision Tree", "KNN"]
    train_acc = [model_results[m]["train_metrics"]["accuracy"] for m in model_names]
    test_acc = [model_results[m]["test_metrics"]["accuracy"] for m in model_names]
    train_f1 = [model_results[m]["train_metrics"]["f1_macro"] for m in model_names]
    test_f1 = [model_results[m]["test_metrics"]["f1_macro"] for m in model_names]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    x = np.arange(len(model_names))
    w = 0.34

    for ax, tr_vals, te_vals, title in [
        (axes[0], train_acc, test_acc, "Training vs. Test Accuracy"),
        (axes[1], train_f1, test_f1, "Training vs. Test Macro-F1 Score"),
    ]:
        b_tr = ax.bar(x - w / 2, tr_vals, w, label="Training Set", color="#457b9d")
        b_te = ax.bar(x + w / 2, te_vals, w, label="Test Set (Unseen)", color="#e76f51")
        for bars in [b_tr, b_te]:
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.015,
                    f"{h:.3f}",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(model_names)
        ax.set_ylim(0, 1.14)
        ax.set_ylabel("Score")
        ax.legend(loc="lower right")

    plt.tight_layout()
    fig.savefig(figures_dir / "10_overfitting_analysis.png")
    plt.close(fig)


def create_feature_importance_chart(
    lr_coefs: pd.DataFrame,
    dt_importances: pd.DataFrame,
    figures_dir: Path,
) -> None:
    """Create side-by-side feature importance chart for Logistic Regression and Decision Tree."""
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.5))

    # Top 10 by absolute coefficient for Logistic Regression
    top_lr = lr_coefs.reindex(lr_coefs["Coefficient"].abs().sort_values(ascending=False).index).head(10)
    top_lr = top_lr.sort_values("Coefficient")
    bar_colors = ["#e76f51" if c < 0 else "#2a9d8f" for c in top_lr["Coefficient"]]
    axes[0].barh(top_lr["Feature"], top_lr["Coefficient"], color=bar_colors, edgecolor="black")
    axes[0].axvline(0, color="black", linewidth=1.0)
    axes[0].set_title("Logistic Regression: Top 10 Coefficients\n(+ increases PASS odds, - increases FAIL odds)")
    axes[0].set_xlabel("Standardized Coefficient (Log-Odds)")

    # Top 10 Decision Tree feature importances
    top_dt = dt_importances.head(10).sort_values("Importance")
    axes[1].barh(top_dt["Feature"], top_dt["Importance"], color="#457b9d", edgecolor="black")
    axes[1].set_title("Decision Tree: Top 10 Feature Importances (Gini)")
    axes[1].set_xlabel("Relative Importance")

    plt.tight_layout()
    fig.savefig(figures_dir / "11_feature_importance.png")
    plt.close(fig)


def create_improvement_chart(
    original_results: dict[str, dict[str, Any]],
    tuned_results: dict[str, dict[str, Any]],
    final_model_name: str,
    final_cm: np.ndarray,
    figures_dir: Path,
) -> None:
    """Plot original vs improved model CV & Test Macro-F1 and final model confusion matrix."""
    models = ["Logistic Regression", "Decision Tree", "KNN"]
    orig_cv = [original_results[m]["cv_f1_macro_mean"] for m in models]
    tuned_cv = [tuned_results[m]["cv_f1_macro_mean"] for m in models]
    orig_test = [original_results[m]["test_metrics"]["f1_macro"] for m in models]
    tuned_test = [tuned_results[m]["test_metrics"]["f1_macro"] for m in models]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    x = np.arange(len(models))
    w = 0.20

    b1 = axes[0].bar(x - 1.5 * w, orig_cv, w, label="Original CV Macro-F1", color="#a8dadc")
    b2 = axes[0].bar(x - 0.5 * w, tuned_cv, w, label="Tuned CV Macro-F1", color="#457b9d")
    b3 = axes[0].bar(x + 0.5 * w, orig_test, w, label="Original Test Macro-F1", color="#f4a261")
    b4 = axes[0].bar(x + 1.5 * w, tuned_test, w, label="Tuned Test Macro-F1", color="#e76f51")

    for bars in [b1, b2, b3, b4]:
        for bar in bars:
            h = bar.get_height()
            axes[0].text(
                bar.get_x() + bar.get_width() / 2,
                h + 0.012,
                f"{h:.2f}",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    axes[0].set_title("Original vs. Hyperparameter-Tuned Models (Macro-F1)")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(models)
    axes[0].set_ylim(0, 1.14)
    axes[0].set_ylabel("Macro-F1 Score")
    axes[0].legend(loc="lower right", fontsize=8)

    sns.heatmap(
        final_cm,
        annot=True,
        fmt="d",
        cmap="Greens",
        cbar=False,
        xticklabels=["Pred FAIL", "Pred PASS"],
        yticklabels=["Actual FAIL", "Actual PASS"],
        annot_kws={"size": 14, "weight": "bold"},
        ax=axes[1],
    )
    axes[1].set_title(f"Final Selected Model Confusion Matrix\n({final_model_name})")
    axes[1].set_xlabel("Predicted Label")
    axes[1].set_ylabel("Actual Label")

    plt.tight_layout()
    fig.savefig(figures_dir / "12_improvement_comparison.png")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main End-to-End Pipeline
# ---------------------------------------------------------------------------
def run_project() -> dict[str, Any]:
    """Execute the full end-to-end supervised ML pipeline and save artifacts."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Load real UCI dataset
    csv_path = ensure_dataset()
    df = pd.read_csv(csv_path, sep=";")
    raw_num_cols = int(df.shape[1])

    print("=" * 72)
    print("STUDENT ACADEMIC PERFORMANCE PREDICTION - END-TO-END ML PIPELINE")
    print("=" * 72)
    print(f"Dataset loaded from: {csv_path}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isnull().sum().sum())}")
    print(f"Duplicate rows: {int(df.duplicated().sum())}")

    # 2. Target creation (PASS = 1 if G3 >= 10 else FAIL = 0)
    df["target"] = (df["G3"] >= 10).astype(int)
    df["result_label"] = df["target"].map({1: "PASS", 0: "FAIL"})

    pass_count = int((df["target"] == 1).sum())
    fail_count = int((df["target"] == 0).sum())
    print(f"Target distribution -> PASS: {pass_count} ({pass_count/len(df):.2%}), "
          f"FAIL: {fail_count} ({fail_count/len(df):.2%})")

    # 3. EDA Visualizations
    create_eda_visualizations(df, FIGURES_DIR)
    print(f"EDA visualizations saved to: {FIGURES_DIR}")

    # 4. Feature Selection & Train/Test Split (80/20 stratified, before fitting any preprocessing)
    X = df[SELECTED_FEATURES].copy()
    y = df["target"].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"Train set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

    # 5. Cross-validation setup on training data ONLY
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "accuracy": "accuracy",
        "f1_macro": "f1_macro",
        "recall_fail": make_scorer(recall_score, pos_label=0, zero_division=0),
        "precision_fail": make_scorer(precision_score, pos_label=0, zero_division=0),
        "f1_fail": make_scorer(f1_score, pos_label=0, zero_division=0),
    }

    # 6. Baseline Model (DummyClassifier - Most Frequent)
    baseline_pipe = Pipeline(steps=[
        ("preprocessor", build_preprocessor(scale_numeric=True)),
        ("classifier", DummyClassifier(strategy="most_frequent")),
    ])
    base_cv = cross_validate(baseline_pipe, X_train, y_train, cv=cv, scoring=scoring)
    baseline_pipe.fit(X_train, y_train)
    base_train_pred = baseline_pipe.predict(X_train)
    base_test_pred = baseline_pipe.predict(X_test)
    base_test_prob = baseline_pipe.predict_proba(X_test)[:, 1]

    baseline_summary = {
        "cv_accuracy_mean": float(base_cv["test_accuracy"].mean()),
        "cv_accuracy_std": float(base_cv["test_accuracy"].std()),
        "cv_f1_macro_mean": float(base_cv["test_f1_macro"].mean()),
        "cv_f1_macro_std": float(base_cv["test_f1_macro"].std()),
        "cv_recall_fail_mean": float(base_cv["test_recall_fail"].mean()),
        "train_metrics": compute_metrics(y_train, base_train_pred),
        "test_metrics": compute_metrics(y_test, base_test_pred, base_test_prob),
    }

    # 7. Define and Train Three Classification Models
    models_spec = {
        "Logistic Regression": Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]),
        "Decision Tree": Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        "KNN": Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
    }

    fitted_models: dict[str, Pipeline] = {}
    model_results: dict[str, dict[str, Any]] = {}
    roc_data: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}

    for name, pipe in models_spec.items():
        cv_scores = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring)
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        train_pred = pipe.predict(X_train)
        test_pred = pipe.predict(X_test)
        test_prob = pipe.predict_proba(X_test)[:, 1]

        train_m = compute_metrics(y_train, train_pred, pipe.predict_proba(X_train)[:, 1])
        test_m = compute_metrics(y_test, test_pred, test_prob)

        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_data[name] = (fpr, tpr, test_m["roc_auc"])

        model_results[name] = {
            "cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
            "cv_accuracy_std": float(cv_scores["test_accuracy"].std()),
            "cv_f1_macro_mean": float(cv_scores["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(cv_scores["test_f1_macro"].std()),
            "cv_recall_fail_mean": float(cv_scores["test_recall_fail"].mean()),
            "cv_recall_fail_std": float(cv_scores["test_recall_fail"].std()),
            "cv_f1_fail_mean": float(cv_scores["test_f1_fail"].mean()),
            "train_metrics": train_m,
            "test_metrics": test_m,
            "classification_report": classification_report(
                y_test, test_pred, target_names=["FAIL", "PASS"]
            ),
        }

    # Select best initial model STRICTLY using training CV Macro-F1 (not test accuracy!)
    initial_selected_name = max(
        model_results.keys(),
        key=lambda m: model_results[m]["cv_f1_macro_mean"],
    )
    print(f"\nBest Initial Model (selected via 5-Fold Training CV Macro-F1): {initial_selected_name}")

    # Create evaluation charts
    create_model_evaluation_charts(baseline_summary, model_results, y_test, roc_data, FIGURES_DIR)

    # 8. Predictions Table & Error Analysis (using initial selected model)
    selected_pipe = fitted_models[initial_selected_name]
    test_preds = selected_pipe.predict(X_test)
    test_probs = selected_pipe.predict_proba(X_test)[:, 1]

    pred_df = pd.DataFrame({
        "Student_Index": X_test.index,
        "G1": X_test["G1"].values,
        "G2": X_test["G2"].values,
        "Actual_G3": df.loc[X_test.index, "G3"].values,
        "Absences": X_test["absences"].values,
        "Failures": X_test["failures"].values,
        "Actual": np.where(y_test.values == 1, "PASS", "FAIL"),
        "Predicted": np.where(test_preds == 1, "PASS", "FAIL"),
        "Correct": y_test.values == test_preds,
        "Prob_PASS": np.round(test_probs, 4),
        "Prob_FAIL": np.round(1.0 - test_probs, 4),
    })

    wrong_df = pred_df[~pred_df["Correct"]].copy()
    print(f"\nInitial Selected Model ({initial_selected_name}) Errors on Test Set: "
          f"{len(wrong_df)} / {len(pred_df)}")

    # Hypothetical Student Examples (clearly labeled as hypothetical, valid dataset values)
    hypothetical_students = pd.DataFrame([
        {
            "G1": 8, "G2": 8, "studytime": 1, "failures": 1, "absences": 14,
            "traveltime": 2, "freetime": 4, "goout": 4,
            "schoolsup": "no", "famsup": "no", "paid": "no",
            "activities": "no", "higher": "yes", "internet": "yes",
        },
        {
            "G1": 14, "G2": 15, "studytime": 3, "failures": 0, "absences": 2,
            "traveltime": 1, "freetime": 3, "goout": 2,
            "schoolsup": "no", "famsup": "yes", "paid": "no",
            "activities": "yes", "higher": "yes", "internet": "yes",
        },
    ])

    # 9. Feature Importance & Coefficients
    lr_pipe = fitted_models["Logistic Regression"]
    lr_feature_names = get_feature_names_from_pipeline(lr_pipe)
    lr_coefs = pd.DataFrame({
        "Feature": lr_feature_names,
        "Coefficient": lr_pipe.named_steps["classifier"].coef_[0],
    }).sort_values("Coefficient", ascending=False)

    dt_pipe = fitted_models["Decision Tree"]
    dt_feature_names = get_feature_names_from_pipeline(dt_pipe)
    dt_importances = pd.DataFrame({
        "Feature": dt_feature_names,
        "Importance": dt_pipe.named_steps["classifier"].feature_importances_,
    }).sort_values("Importance", ascending=False)

    perm_imp = permutation_importance(
        selected_pipe,
        X_train,
        y_train,
        n_repeats=20,
        random_state=RANDOM_STATE,
        scoring="f1_macro",
    )
    perm_df = pd.DataFrame({
        "Feature": SELECTED_FEATURES,
        "Importance_Mean": perm_imp.importances_mean,
        "Importance_Std": perm_imp.importances_std,
    }).sort_values("Importance_Mean", ascending=False)

    create_feature_importance_chart(lr_coefs, dt_importances, FIGURES_DIR)

    # 10. Model Improvements (GridSearchCV on Training Set ONLY + Feature Subset Experiment)
    print("\nRunning Model Improvements (5-Fold Stratified GridSearchCV on Training Data Only)...")

    # Improvement 1: Logistic Regression Hyperparameter & Class Weight Tuning
    lr_grid = GridSearchCV(
        estimator=Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]),
        param_grid={
            "classifier__C": [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0],
            "classifier__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1_macro",
        refit=True,
    )
    lr_grid.fit(X_train, y_train)

    # Improvement 2: Decision Tree Pruning / Depth Control + Class Weight Tuning
    dt_grid = GridSearchCV(
        estimator=Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=False)),
            ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
        ]),
        param_grid={
            "classifier__max_depth": [2, 3, 4, 5, 6],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1_macro",
        refit=True,
    )
    dt_grid.fit(X_train, y_train)

    # Improvement 3: KNN Neighbor, Weight, and Distance Metric Tuning
    knn_grid = GridSearchCV(
        estimator=Pipeline(steps=[
            ("preprocessor", build_preprocessor(scale_numeric=True)),
            ("classifier", KNeighborsClassifier()),
        ]),
        param_grid={
            "classifier__n_neighbors": [3, 5, 7, 9, 11, 15, 19, 25],
            "classifier__weights": ["uniform", "distance"],
            "classifier__metric": ["euclidean", "manhattan"],
        },
        cv=cv,
        scoring="f1_macro",
        refit=True,
    )
    knn_grid.fit(X_train, y_train)

    # Improvement 4: Compact Feature Selection Experiment (Top Academic Features Only: G1, G2, failures, absences, studytime)
    compact_features = ["G1", "G2", "failures", "absences", "studytime"]
    compact_lr_grid = GridSearchCV(
        estimator=Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(random_state=RANDOM_STATE, max_iter=1000)),
        ]),
        param_grid={
            "classifier__C": [0.1, 0.25, 0.5, 1.0, 2.0, 5.0],
            "classifier__class_weight": [None, "balanced"],
        },
        cv=cv,
        scoring="f1_macro",
        refit=True,
    )
    compact_lr_grid.fit(X_train[compact_features], y_train)

    tuned_grids = {
        "Logistic Regression": lr_grid,
        "Decision Tree": dt_grid,
        "KNN": knn_grid,
    }

    tuned_results: dict[str, dict[str, Any]] = {}
    for name, grid in tuned_grids.items():
        best_est = grid.best_estimator_
        cv_scores = cross_validate(best_est, X_train, y_train, cv=cv, scoring=scoring)
        train_pred = best_est.predict(X_train)
        test_pred = best_est.predict(X_test)
        test_prob = best_est.predict_proba(X_test)[:, 1]
        tuned_results[name] = {
            "best_params": grid.best_params_,
            "cv_accuracy_mean": float(cv_scores["test_accuracy"].mean()),
            "cv_f1_macro_mean": float(cv_scores["test_f1_macro"].mean()),
            "cv_f1_macro_std": float(cv_scores["test_f1_macro"].std()),
            "cv_recall_fail_mean": float(cv_scores["test_recall_fail"].mean()),
            "train_metrics": compute_metrics(y_train, train_pred, best_est.predict_proba(X_train)[:, 1]),
            "test_metrics": compute_metrics(y_test, test_pred, test_prob),
            "classification_report": classification_report(
                y_test, test_pred, target_names=["FAIL", "PASS"]
            ),
        }

    # Compact feature subset evaluation
    compact_est = compact_lr_grid.best_estimator_
    compact_cv = cross_validate(compact_est, X_train[compact_features], y_train, cv=cv, scoring=scoring)
    compact_train_pred = compact_est.predict(X_train[compact_features])
    compact_test_pred = compact_est.predict(X_test[compact_features])
    compact_test_prob = compact_est.predict_proba(X_test[compact_features])[:, 1]
    compact_lr_summary = {
        "features": compact_features,
        "best_params": compact_lr_grid.best_params_,
        "cv_accuracy_mean": float(compact_cv["test_accuracy"].mean()),
        "cv_f1_macro_mean": float(compact_cv["test_f1_macro"].mean()),
        "cv_f1_macro_std": float(compact_cv["test_f1_macro"].std()),
        "cv_recall_fail_mean": float(compact_cv["test_recall_fail"].mean()),
        "train_metrics": compute_metrics(
            y_train, compact_train_pred, compact_est.predict_proba(X_train[compact_features])[:, 1]
        ),
        "test_metrics": compute_metrics(y_test, compact_test_pred, compact_test_prob),
    }

    # Pick final winning model strictly on Training CV Macro-F1 across all candidates
    candidates_cv = {
        f"Tuned {name}": res["cv_f1_macro_mean"] for name, res in tuned_results.items()
    }
    candidates_cv["Compact Logistic Regression (Top 5 Academic Features)"] = compact_lr_summary["cv_f1_macro_mean"]

    final_winner_label = max(candidates_cv, key=candidates_cv.get)
    if final_winner_label == "Compact Logistic Regression (Top 5 Academic Features)":
        final_model = compact_est
        final_metrics = compact_lr_summary["test_metrics"]
        final_cv_f1 = compact_lr_summary["cv_f1_macro_mean"]
        final_cm = np.array(final_metrics["confusion_matrix"])
        hyp_input = hypothetical_students[compact_features]
    else:
        base_name = final_winner_label.replace("Tuned ", "")
        final_model = tuned_grids[base_name].best_estimator_
        final_metrics = tuned_results[base_name]["test_metrics"]
        final_cv_f1 = tuned_results[base_name]["cv_f1_macro_mean"]
        final_cm = np.array(final_metrics["confusion_matrix"])
        hyp_input = hypothetical_students

    create_improvement_chart(model_results, tuned_results, final_winner_label, final_cm, FIGURES_DIR)

    # Hypothetical predictions using BOTH the initial selected model and final selected model
    hyp_init_pred = selected_pipe.predict(hypothetical_students)
    hyp_init_prob = selected_pipe.predict_proba(hypothetical_students)[:, 1]
    hyp_final_pred = final_model.predict(hyp_input)
    hyp_final_prob = final_model.predict_proba(hyp_input)[:, 1]

    hypothetical_outputs = []
    for idx in range(len(hypothetical_students)):
        hypothetical_outputs.append({
            "case": "At-Risk Student (Hypothetical)" if idx == 0 else "Strong Student (Hypothetical)",
            "inputs": hypothetical_students.iloc[idx].to_dict(),
            "initial_model": initial_selected_name,
            "initial_predicted": "PASS" if hyp_init_pred[idx] == 1 else "FAIL",
            "initial_prob_pass": float(round(hyp_init_prob[idx], 4)),
            "final_model": final_winner_label,
            "final_predicted": "PASS" if hyp_final_pred[idx] == 1 else "FAIL",
            "final_prob_pass": float(round(hyp_final_prob[idx], 4)),
        })

    # Compile complete JSON summary for exact verification across all deliverables
    summary: dict[str, Any] = {
        "dataset": {
            "source": "UCI Machine Learning Repository - Student Performance (student-mat.csv)",
            "url": "https://archive.ics.uci.edu/dataset/320/student+performance",
            "rows": int(df.shape[0]),
            "columns": raw_num_cols,
            "missing_values": int(df.isnull().sum().sum()),
            "duplicate_rows": int(df.duplicated().sum()),
            "numerical_cols_raw": list(df.drop(columns=["target", "result_label"]).select_dtypes(include="number").columns),
            "categorical_cols_raw": list(df.drop(columns=["target", "result_label"]).select_dtypes(exclude="number").columns),
            "pass_count": pass_count,
            "fail_count": fail_count,
            "pass_pct": round(100.0 * pass_count / len(df), 2),
            "fail_pct": round(100.0 * fail_count / len(df), 2),
            "g1_mean": round(float(df["G1"].mean()), 2),
            "g2_mean": round(float(df["G2"].mean()), 2),
            "g3_mean": round(float(df["G3"].mean()), 2),
            "absences_mean": round(float(df["absences"].mean()), 2),
            "absences_median": round(float(df["absences"].median()), 2),
            "absences_max": int(df["absences"].max()),
            "corr_g2_target": round(float(df["G2"].corr(df["target"])), 3),
            "corr_g1_target": round(float(df["G1"].corr(df["target"])), 3),
            "corr_failures_target": round(float(df["failures"].corr(df["target"])), 3),
            "corr_absences_target": round(float(df["absences"].corr(df["target"])), 3),
        },
        "feature_selection": {
            "selected_numerical": NUMERICAL_FEATURES,
            "selected_categorical": CATEGORICAL_FEATURES,
            "total_selected": len(SELECTED_FEATURES),
            "excluded_sensitive_or_demographic": SENSITIVE_OR_EXCLUDED_FEATURES,
            "excluded_target_leakage": ["G3"],
        },
        "split": {
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_pass": int((y_train == 1).sum()),
            "train_fail": int((y_train == 0).sum()),
            "test_pass": int((y_test == 1).sum()),
            "test_fail": int((y_test == 0).sum()),
            "random_state": RANDOM_STATE,
        },
        "baseline": baseline_summary,
        "initial_models": model_results,
        "initial_selected_model": initial_selected_name,
        "sample_predictions_first_15": pred_df.head(15).to_dict(orient="records"),
        "misclassified_test_records": wrong_df.to_dict(orient="records"),
        "hypothetical_predictions": hypothetical_outputs,
        "feature_importance": {
            "logistic_regression_coefficients": lr_coefs.to_dict(orient="records"),
            "decision_tree_importances": dt_importances.to_dict(orient="records"),
            "permutation_importance_selected": perm_df.to_dict(orient="records"),
        },
        "tuned_models": tuned_results,
        "compact_feature_experiment": compact_lr_summary,
        "final_selected_model": {
            "name": final_winner_label,
            "cv_f1_macro_mean": final_cv_f1,
            "test_metrics": final_metrics,
        },
    }

    summary_path = OUTPUT_DIR / "results_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Print clean console summary table
    print("\n" + "=" * 72)
    print("SUMMARY OF RESULTS (5-FOLD TRAINING CV vs. UNSEEN TEST SET)")
    print("=" * 72)
    header = f"{'Model':<46} {'CV F1-M':>8} {'Test Acc':>9} {'FAIL Rec':>9} {'Test F1-M':>10}"
    print(header)
    print("-" * len(header))
    print(f"{'Dummy Baseline (Most Frequent)':<46} {baseline_summary['cv_f1_macro_mean']:>8.3f} "
          f"{baseline_summary['test_metrics']['accuracy']:>9.3f} "
          f"{baseline_summary['test_metrics']['recall_fail']:>9.3f} "
          f"{baseline_summary['test_metrics']['f1_macro']:>10.3f}")
    for m_name, res in model_results.items():
        print(f"{m_name + ' (Default)':<46} {res['cv_f1_macro_mean']:>8.3f} "
              f"{res['test_metrics']['accuracy']:>9.3f} "
              f"{res['test_metrics']['recall_fail']:>9.3f} "
              f"{res['test_metrics']['f1_macro']:>10.3f}")
    for m_name, res in tuned_results.items():
        print(f"{'Tuned ' + m_name:<46} {res['cv_f1_macro_mean']:>8.3f} "
              f"{res['test_metrics']['accuracy']:>9.3f} "
              f"{res['test_metrics']['recall_fail']:>9.3f} "
              f"{res['test_metrics']['f1_macro']:>10.3f}")
    print(f"{'Compact LR (Top 5 Academic Features)':<46} {compact_lr_summary['cv_f1_macro_mean']:>8.3f} "
          f"{compact_lr_summary['test_metrics']['accuracy']:>9.3f} "
          f"{compact_lr_summary['test_metrics']['recall_fail']:>9.3f} "
          f"{compact_lr_summary['test_metrics']['f1_macro']:>10.3f}")

    print(f"\nFinal Selected Model (by Training CV Macro-F1): {final_winner_label}")
    print(f"Results JSON saved to: {summary_path}")
    print(f"Charts saved to: {FIGURES_DIR}")
    return summary


if __name__ == "__main__":
    run_project()
