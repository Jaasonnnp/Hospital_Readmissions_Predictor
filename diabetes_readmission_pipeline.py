"""
Complete Diabetes 30-Day Readmission Prediction Pipeline (All 5 Models)
Dataset: UCI Diabetes 130-US Hospitals for Years 1999-2008 (ID: 296)

Pipeline Steps:
1. Data Ingestion & Binary Target Conversion ('<30' -> 1, others -> 0)
2. Stratified Train-Test Split (80/20) prior to fitting to prevent data leakage
3. Preprocessing:
   - Replace '?' with NaN
   - Numerical: KNN Imputation with Feature Masking (add_indicator=True) + StandardScaler
   - Categorical: Constant Imputation ('Missing') + One-Hot Encoding (rare code grouping)
4. Class Imbalance Handling: SMOTE applied strictly to the training set
5. Model Training: Logistic Regression, Random Forest, XGBoost, MLP Neural Network, SVM
6. Evaluation: 5-Fold Stratified CV AUC, Test ROC-AUC, PR-AUC, Sensitivity, Specificity,
   Brier Score + Comparative ROC, PR, and Calibration Curves
"""

import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    roc_curve,
    precision_recall_curve
)
from imblearn.over_sampling import SMOTE
from xgboost import XGBClassifier

warnings.filterwarnings('ignore')


def load_and_clean_data():
    """Fetches dataset, cleans missing markers, and converts target to binary."""
    print("Step 1: Downloading UCI Diabetes Dataset (ID: 296)...")
    diabetes_data = fetch_ucirepo(id=296)
    X = diabetes_data.data.features
    y = diabetes_data.data.targets

    print("Step 2: Replacing '?' with NaN and converting target to binary...")
    X_clean = X.replace('?', np.nan).copy()

    # Binary target: 1 if readmitted in <30 days, 0 otherwise (>30 or NO)
    y_col = y.columns[0] if isinstance(y, pd.DataFrame) else y.name
    y_binary = y[y_col].apply(lambda val: 1 if val == '<30' else 0)

    # Convert integer-coded categorical IDs to strings so they are One-Hot Encoded
    id_categorical_cols = [
        'admission_type_id',
        'discharge_disposition_id',
        'admission_source_id'
    ]
    for col in id_categorical_cols:
        if col in X_clean.columns:
            X_clean[col] = X_clean[col].astype(str)

    return X_clean, y_binary


def build_preprocessor(X_train_raw):
    """Builds the ColumnTransformer for numerical and categorical features."""
    num_cols = X_train_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    print(f"Detected {len(num_cols)} numerical columns and {len(cat_cols)} categorical columns.")

    # Numerical pipeline: KNN Imputation with feature masking + Standard Scaling
    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5, add_indicator=True)),
        ('scaler', StandardScaler())
    ])

    # Categorical pipeline: Constant 'Missing' imputation + One-Hot Encoding
    # min_frequency=100 groups rare ICD-9 diagnosis codes to keep RAM usage low
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False,
            min_frequency=100,
            dtype=np.float32
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ]
    )


def evaluate_models(models, X_train_raw, y_train, X_train_smote, y_train_smote, X_test, y_test):
    """Runs 5-Fold Stratified CV, fits on SMOTE data, computes metrics, and plots ROC/PR/Calibration."""
    results = []
    fig, (ax_roc, ax_pr, ax_cal) = plt.subplots(1, 3, figsize=(20, 6))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\nEvaluating {name}...")

        # 5-Fold Stratified CV on processed training data (sequential folds to avoid RAM spikes)
        cv_scores = cross_val_score(model, X_train_raw, y_train, cv=skf, scoring='roc_auc')
        mean_cv_auc = cv_scores.mean()

        # Fit on SMOTE-balanced training set
        model.fit(X_train_smote, y_train_smote)

        # Predictions and probabilities on the untouched test set
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        # Clinical evaluation metrics
        roc_auc = roc_auc_score(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        brier = brier_score_loss(y_test, y_prob)
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()

        sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        results.append({
            'Model': name,
            '5-Fold CV AUC': mean_cv_auc,
            'Test ROC-AUC': roc_auc,
            'PR-AUC': pr_auc,
            'Sensitivity': sensitivity,
            'Specificity': specificity,
            'Brier Score': brier
        })

        print(f"  -> CV AUC: {mean_cv_auc:.4f} | Test ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f} | "
              f"Sens: {sensitivity:.4f} | Spec: {specificity:.4f} | Brier: {brier:.4f}")

        # Plot 1: ROC Curve
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

        # Plot 2: Precision-Recall Curve
        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(recall, precision, lw=2, label=f"{name} (PR = {pr_auc:.3f})")

        # Plot 3: Calibration Curve
        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=10)
        ax_cal.plot(prob_pred, prob_true, marker='o', lw=1.5, label=f"{name} (Brier = {brier:.3f})")

    # Format ROC Plot
    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Random Chance')
    ax_roc.set_title('UCI Diabetes: Comparative ROC Curves', fontsize=12, fontweight='bold')
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)')
    ax_roc.set_ylabel('True Positive Rate (Sensitivity)')
    ax_roc.legend(loc='lower right', fontsize=9)
    ax_roc.grid(alpha=0.3)

    # Format PR Plot
    baseline_pr = y_test.mean()
    ax_pr.axhline(y=baseline_pr, color='gray', linestyle='--', lw=1.5, label=f'Baseline ({baseline_pr:.3f})')
    ax_pr.set_title('UCI Diabetes: Comparative PR Curves', fontsize=12, fontweight='bold')
    ax_pr.set_xlabel('Recall (Sensitivity)')
    ax_pr.set_ylabel('Precision (Positive Predictive Value)')
    ax_pr.legend(loc='upper right', fontsize=9)
    ax_pr.grid(alpha=0.3)

    # Format Calibration Plot
    ax_cal.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Perfectly Calibrated')
    ax_cal.set_title('UCI Diabetes: Probability Calibration Curves', fontsize=12, fontweight='bold')
    ax_cal.set_xlabel('Mean Predicted Probability')
    ax_cal.set_ylabel('Fraction of Positives')
    ax_cal.legend(loc='upper left', fontsize=9)
    ax_cal.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('uci_model_comparison_curves.png', dpi=300)
    print("\nSaved ROC, PR, and Calibration plots to 'uci_model_comparison_curves.png'")

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("=" * 75)
    print("UCI DIABETES 30-DAY READMISSION PIPELINE (ALL 5 MODELS)")
    print("=" * 75)

    # 1. Load Data
    X_clean, y_binary = load_and_clean_data()

    # 2. Stratified Train-Test Split (80% Train, 20% Test) BEFORE fitting preprocessor
    print("\nStep 3: Performing stratified train-test split (80/20)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_clean, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    # 3. Fit and Transform Preprocessing Pipeline
    print("\nStep 4: Fitting preprocessing pipeline on training data...")
    preprocessor = build_preprocessor(X_train_raw)
    X_train_processed = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_test_processed = preprocessor.transform(X_test_raw).astype(np.float32)

    print(f"Processed Training Matrix Shape: {X_train_processed.shape}")
    print(f"Processed Test Matrix Shape:     {X_test_processed.shape}")

    with open('preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)

    # 4. Handle Class Imbalance with SMOTE (Training Set Only)
    print("\nStep 5: Applying SMOTE to training set...")
    print(f"Class counts BEFORE SMOTE:\n{y_train.value_counts().to_string()}")

    smote = SMOTE(random_state=42)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

    print(f"\nClass counts AFTER SMOTE:\n{y_train_smote.value_counts().to_string()}")

    # 5. Define All 5 Models (Matching eICU Pipeline)
    print("\nStep 6: Initializing all 5 models (including SVM)...")
    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1
        ),
        "MLP Neural Network": MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=30,
            early_stopping=True,
            random_state=42
        ),
        "Support Vector Machine": CalibratedClassifierCV(
            LinearSVC(max_iter=1000, random_state=42),
            cv=3
        )
    }

    # 6. Train, Evaluate, and Plot
    results_df = evaluate_models(
        models, X_train_processed, y_train, X_train_smote, y_train_smote, X_test_processed, y_test
    )

    print("\n" + "=" * 75)
    print("FINAL UCI MODEL EVALUATION SUMMARY")
    print("=" * 75)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    # Export metrics table to the filename plot_results.py checks first
    results_df.to_csv('uci_model_evaluation_results.csv', index=False)
    print("\nSaved evaluation table to 'uci_model_evaluation_results.csv'")