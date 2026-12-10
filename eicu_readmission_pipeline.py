"""
Complete eICU Demo 30-Day Readmission Prediction Pipeline
Dataset: eICU Collaborative Research Database Demo (v2.0.1) via PhysioNet

Pipeline Steps:
1. Data Ingestion & Relational Merging (patient, apachePatientResult, lab, medication, vitalPeriodic)
   + Readmission Target Engineering & Clinical Feature Aggregation
2. Stratified Train-Test Split (80/20) prior to fitting to prevent data leakage
3. Preprocessing:
   - Numerical: KNN Imputation with Feature Masking (add_indicator=True) + StandardScaler
   - Categorical: Constant Imputation ('Missing') + One-Hot Encoding
4. Class Imbalance Handling: SMOTE applied strictly to the training set
5. Model Training: Logistic Regression, Random Forest, XGBoost, MLP Neural Network, SVM
6. Evaluation: Stratified CV AUC, Test ROC-AUC, PR-AUC, Sensitivity, Specificity, Brier Score
   + Comparative ROC, PR, and Calibration Curves
"""

import warnings
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

BASE_URL = "https://physionet.org/files/eicu-crd-demo/2.0.1/"


def parse_eicu_age(age_series):
    """Converts eICU age strings (including '> 89') into numeric values."""
    cleaned = age_series.astype(str).str.replace('> 89', '91', regex=False)
    return pd.to_numeric(cleaned, errors='coerce')


def load_and_engineer_eicu_data():
    """Streams eICU Demo tables, engineers readmission target and clinical features."""
    print("Step 1: Streaming eICU Demo v2.0.1 tables from PhysioNet...")
    pat = pd.read_csv(BASE_URL + "patient.csv.gz")
    apache = pd.read_csv(BASE_URL + "apachePatientResult.csv.gz")
    labs = pd.read_csv(
        BASE_URL + "lab.csv.gz",
        usecols=['patientunitstayid', 'labname', 'labresult']
    )
    meds = pd.read_csv(
        BASE_URL + "medication.csv.gz",
        usecols=['patientunitstayid', 'drugname']
    )
    vitals = pd.read_csv(
        BASE_URL + "vitalPeriodic.csv.gz",
        usecols=['patientunitstayid', 'heartrate', 'systemicmean', 'respiration', 'sao2']
    )

    print("Step 2: Engineering readmission target and ICU clinical features...")

    # Exclude stays where the patient died in hospital or unit (cannot be readmitted)
    valid_pat = pat[
        (pat['unitdischargestatus'].fillna('').str.lower() != 'expired') &
        (pat['hospitaldischargestatus'].fillna('').str.lower() != 'expired')
    ].copy()

    valid_pat['age_num'] = parse_eicu_age(valid_pat['age'])
    valid_pat['prior_unit_stays'] = valid_pat['unitvisitnumber'].fillna(1) - 1

    # Estimate time gap (in days) to next unit stay for the same patient when available
    valid_pat = valid_pat.sort_values(['uniquepid', 'patienthealthsystemstayid', 'unitvisitnumber']).reset_index(drop=True)
    next_los_days = valid_pat.groupby('uniquepid')['unitdischargeoffset'].shift(-1) / (24.0 * 60.0)
    same_patient_next = valid_pat['uniquepid'] == valid_pat['uniquepid'].shift(-1)

    # Flag subsequent readmission within 30 days (when offset gap is positive and <= 30 days,
    # or when a subsequent unit visit exists within the same health system stay)
    same_hosp_next = (
        same_patient_next &
        (valid_pat['patienthealthsystemstayid'] == valid_pat['patienthealthsystemstayid'].shift(-1))
    )
    valid_pat['readmitted_30d'] = (
        same_hosp_next |
        (same_patient_next & (next_los_days > 0) & (next_los_days <= 30.0))
    ).astype(int)

    # APACHE severity scores (keep first/highest score per stay)
    apache_clean = apache.dropna(subset=['apachescore']).sort_values('apachescore', ascending=False)
    apache_agg = apache_clean.groupby('patientunitstayid', as_index=False).first()[
        ['patientunitstayid', 'apachescore', 'acutephysiologyscore', 'predictedicumortality']
    ]

    # Lab summary per unit stay
    lab_agg = labs.groupby('patientunitstayid').agg(
        num_lab_records=('labresult', 'count'),
        mean_lab_value=('labresult', 'mean')
    ).reset_index()

    # Medication count per unit stay
    med_agg = meds.groupby('patientunitstayid')['drugname'].nunique().rename('num_unique_meds').reset_index()

    # Periodic vital signs summary per unit stay
    vital_agg = vitals.groupby('patientunitstayid').agg(
        mean_hr=('heartrate', 'mean'),
        mean_map=('systemicmean', 'mean'),
        mean_rr=('respiration', 'mean'),
        mean_spo2=('sao2', 'mean')
    ).reset_index()

    df = (
        valid_pat
        .merge(apache_agg, on='patientunitstayid', how='left')
        .merge(lab_agg, on='patientunitstayid', how='left')
        .merge(med_agg, on='patientunitstayid', how='left')
        .merge(vital_agg, on='patientunitstayid', how='left')
    )

    df['num_lab_records'] = df['num_lab_records'].fillna(0)
    df['num_unique_meds'] = df['num_unique_meds'].fillna(0)

    feature_cols = [
        'age_num', 'admissionweight', 'admissionheight', 'prior_unit_stays',
        'apachescore', 'acutephysiologyscore', 'predictedicumortality',
        'num_lab_records', 'mean_lab_value', 'num_unique_meds',
        'mean_hr', 'mean_map', 'mean_rr', 'mean_spo2',
        'gender', 'ethnicity', 'unittype', 'admissiondx',
        'hospitaladmitsource', 'unitdischargeoffset'
    ]
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df['readmitted_30d'].copy()

    print(f"Total valid eICU unit stays processed: {len(X)} with {X.shape[1]} clinical features.")
    return X, y


def build_preprocessor(X_train_raw):
    """Builds ColumnTransformer with KNN Imputation + Feature Masking and One-Hot Encoding."""
    num_cols = X_train_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(include=['object', 'category', 'string']).columns.tolist()

    print(f"Detected {len(num_cols)} numerical columns and {len(cat_cols)} categorical columns.")

    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5, add_indicator=True)),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(
            handle_unknown='ignore',
            sparse_output=False,
            min_frequency=15,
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
    """Runs Stratified CV, fits on SMOTE data, computes metrics, and plots ROC, PR, and Calibration."""
    results = []
    fig, (ax_roc, ax_pr, ax_cal) = plt.subplots(1, 3, figsize=(20, 6))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        cv_scores = cross_val_score(model, X_train_raw, y_train, cv=skf, scoring='roc_auc', n_jobs=-1)
        mean_cv_auc = cv_scores.mean()

        model.fit(X_train_smote, y_train_smote)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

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

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        ax_roc.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

        precision, recall, _ = precision_recall_curve(y_test, y_prob)
        ax_pr.plot(recall, precision, lw=2, label=f"{name} (PR = {pr_auc:.3f})")

        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=8)
        ax_cal.plot(prob_pred, prob_true, marker='o', lw=1.5, label=f"{name} (Brier = {brier:.3f})")

    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Random Chance')
    ax_roc.set_title('eICU Demo: Comparative ROC Curves', fontsize=12, fontweight='bold')
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)')
    ax_roc.set_ylabel('True Positive Rate (Sensitivity)')
    ax_roc.legend(loc='lower right', fontsize=9)
    ax_roc.grid(alpha=0.3)

    baseline_pr = y_test.mean()
    ax_pr.axhline(y=baseline_pr, color='gray', linestyle='--', lw=1.5, label=f'Baseline ({baseline_pr:.3f})')
    ax_pr.set_title('eICU Demo: Comparative PR Curves', fontsize=12, fontweight='bold')
    ax_pr.set_xlabel('Recall (Sensitivity)')
    ax_pr.set_ylabel('Precision (Positive Predictive Value)')
    ax_pr.legend(loc='upper right', fontsize=9)
    ax_pr.grid(alpha=0.3)

    ax_cal.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Perfectly Calibrated')
    ax_cal.set_title('eICU Demo: Probability Calibration Curves', fontsize=12, fontweight='bold')
    ax_cal.set_xlabel('Mean Predicted Probability')
    ax_cal.set_ylabel('Fraction of Positives')
    ax_cal.legend(loc='upper left', fontsize=9)
    ax_cal.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('eicu_model_comparison_curves.png', dpi=300)
    print("\nSaved ROC, PR, and Calibration plots to 'eicu_model_comparison_curves.png'")

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("=" * 75)
    print("eICU DEMO 30-DAY READMISSION PIPELINE")
    print("=" * 75)

    X_clean, y_binary = load_and_engineer_eicu_data()

    print("\nStep 3: Performing stratified train-test split (80/20)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_clean, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    print("\nStep 4: Fitting preprocessing pipeline on training data...")
    preprocessor = build_preprocessor(X_train_raw)
    X_train_processed = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_test_processed = preprocessor.transform(X_test_raw).astype(np.float32)

    print(f"Processed Training Matrix Shape: {X_train_processed.shape}")
    print(f"Processed Test Matrix Shape:     {X_test_processed.shape}")

    with open('eicu_preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)

    print("\nStep 5: Applying SMOTE to training set...")
    print(f"Class counts BEFORE SMOTE:\n{y_train.value_counts().to_string()}")

    minority_count = y_train.sum()
    k_neighbors = min(5, max(1, minority_count - 1))
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

    print(f"\nClass counts AFTER SMOTE:\n{y_train_smote.value_counts().to_string()}")

    print("\nStep 6: Initializing all 5 models (including SVM)...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.05,
            eval_metric='logloss',
            random_state=42,
            n_jobs=-1
        ),
        "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50, early_stopping=True, random_state=42),
        "Support Vector Machine": CalibratedClassifierCV(LinearSVC(max_iter=1000, random_state=42), cv=3)
    }

    results_df = evaluate_models(
        models, X_train_processed, y_train, X_train_smote, y_train_smote, X_test_processed, y_test
    )

    print("\n" + "=" * 75)
    print("FINAL eICU DEMO MODEL EVALUATION SUMMARY")
    print("=" * 75)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    results_df.to_csv('eicu_evaluation_results.csv', index=False)
    print("\nSaved evaluation table to 'eicu_evaluation_results.csv'")