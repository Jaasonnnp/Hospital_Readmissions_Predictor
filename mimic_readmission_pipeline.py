"""
Complete MIMIC-IV Demo 30-Day Readmission Prediction Pipeline
Fully compliant with CS 3793 Midterm Presentation & Project Proposal:
- Features: Admission history, Demographics, Lab values, Vital signs (chartevents), Medications
- Models: Logistic Regression, Random Forest, XGBoost, MLP Neural Network, SVM
- Mitigations: KNN Imputation + Feature Masking, SMOTE, 5-Fold Stratified Cross-Validation
- Metrics: ROC-AUC, PR-AUC, Sensitivity, Specificity, Brier Score + Calibration Curves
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

BASE_URL = "https://physionet.org/files/mimic-iv-demo/2.2/"


def load_and_engineer_mimic_data():
    """Streams MIMIC-IV Demo tables (including ICU vital signs) and builds the <30d target."""
    print("Step 1: Streaming MIMIC-IV Demo tables (admissions, labs, vitals, meds)...")
    adm = pd.read_csv(BASE_URL + "hosp/admissions.csv.gz")
    pat = pd.read_csv(BASE_URL + "hosp/patients.csv.gz")
    diag = pd.read_csv(BASE_URL + "hosp/diagnoses_icd.csv.gz")
    labs = pd.read_csv(BASE_URL + "hosp/labevents.csv.gz", usecols=['hadm_id', 'labevent_id', 'flag'])
    presc = pd.read_csv(BASE_URL + "hosp/prescriptions.csv.gz", usecols=['hadm_id', 'drug'])
    icu = pd.read_csv(BASE_URL + "icu/icustays.csv.gz", usecols=['hadm_id', 'stay_id', 'los'])
    
    # Stream ICU Vital Signs from chartevents (Slide 7 requirement)
    # ItemIDs: 220045 (Heart Rate), 220179 (Sys BP), 220210 (Resp Rate), 220277 (SpO2), 223761 (Temp F)
    vital_ids = [220045, 220179, 220210, 220277, 223761]
    charts = pd.read_csv(
        BASE_URL + "icu/chartevents.csv.gz",
        usecols=['hadm_id', 'itemid', 'valuenum']
    )
    charts = charts[charts['itemid'].isin(vital_ids)]

    print("Step 2: Engineering 30-day readmission target, clinical history, and vital signs...")
    adm['admittime'] = pd.to_datetime(adm['admittime'])
    adm['dischtime'] = pd.to_datetime(adm['dischtime'])
    adm['edregtime'] = pd.to_datetime(adm['edregtime'])
    adm['edouttime'] = pd.to_datetime(adm['edouttime'])

    adm = adm.sort_values(['subject_id', 'admittime']).reset_index(drop=True)
    adm['prior_inpatient_visits'] = adm.groupby('subject_id').cumcount()
    adm['next_admittime'] = adm.groupby('subject_id')['admittime'].shift(-1)
    adm['next_admission_type'] = adm.groupby('subject_id')['admission_type'].shift(-1)

    days_to_readmit = (adm['next_admittime'] - adm['dischtime']).dt.total_seconds() / (24 * 3600)

    adm['readmitted_30d'] = (
        (days_to_readmit >= 0) &
        (days_to_readmit <= 30) &
        (~adm['next_admission_type'].isin(['ELECTIVE', 'SURGICAL SAME DAY ADMISSION']))
    ).astype(int)

    adm = adm[adm['hospital_expire_flag'] == 0].copy()
    adm['los_days'] = (adm['dischtime'] - adm['admittime']).dt.total_seconds() / (24 * 3600)
    adm['ed_duration_hours'] = (adm['edouttime'] - adm['edregtime']).dt.total_seconds() / 3600.0

    df = adm.merge(pat[['subject_id', 'gender', 'anchor_age']], on='subject_id', how='left')

    # Diagnoses
    diag_counts = diag.groupby('hadm_id').size().rename('num_diagnoses')
    primary_diag = diag[diag['seq_num'] == 1][['hadm_id', 'icd_code']].copy()
    primary_diag['primary_icd_prefix'] = primary_diag['icd_code'].astype(str).str[:3]
    df = df.merge(diag_counts, on='hadm_id', how='left')
    df = df.merge(primary_diag[['hadm_id', 'primary_icd_prefix']], on='hadm_id', how='left')

    # Labs
    lab_counts = labs.groupby('hadm_id').size().rename('num_lab_procedures')
    abn_labs = labs[labs['flag'] == 'abnormal'].groupby('hadm_id').size().rename('abnormal_lab_count')
    df = df.merge(lab_counts, on='hadm_id', how='left')
    df = df.merge(abn_labs, on='hadm_id', how='left')

    # Medications
    med_counts = presc.groupby('hadm_id')['drug'].nunique().rename('num_medications')
    df = df.merge(med_counts, on='hadm_id', how='left')

    # ICU Stay Summary
    icu_summary = icu.groupby('hadm_id').agg(
        icu_stay_count=('stay_id', 'count'),
        icu_los_days=('los', 'sum')
    ).reset_index()
    df = df.merge(icu_summary, on='hadm_id', how='left')
    df['icu_stay_count'] = df['icu_stay_count'].fillna(0)

    # Vital Signs Pivot (Mean per admission)
    vitals_pivot = charts.groupby(['hadm_id', 'itemid'])['valuenum'].mean().unstack()
    vital_Map = {
        220045: 'vital_heart_rate',
        220179: 'vital_sys_bp',
        220210: 'vital_resp_rate',
        220277: 'vital_spo2',
        223761: 'vital_temp_f'
    }
    vitals_pivot = vitals_pivot.rename(columns=vital_Map).reset_index()
    df = df.merge(vitals_pivot, on='hadm_id', how='left')

    feature_cols = [
        'anchor_age', 'los_days', 'ed_duration_hours', 'prior_inpatient_visits',
        'num_diagnoses', 'num_lab_procedures', 'abnormal_lab_count',
        'num_medications', 'icu_stay_count', 'icu_los_days',
        'vital_heart_rate', 'vital_sys_bp', 'vital_resp_rate', 'vital_spo2', 'vital_temp_f',
        'gender', 'admission_type', 'admission_location', 'discharge_location',
        'insurance', 'marital_status', 'race', 'primary_icd_prefix'
    ]
    # Keep only columns that exist in the merged dataframe
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].copy()
    y = df['readmitted_30d'].copy()

    print(f"Total valid hospital encounters processed: {len(X)} with {X.shape[1]} clinical features.")
    return X, y


def build_preprocessor(X_train_raw):
    """Builds ColumnTransformer with KNN Imputation + Feature Masking and One-Hot Encoding."""
    num_cols = X_train_raw.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X_train_raw.select_dtypes(include=['object', 'category']).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ('imputer', KNNImputer(n_neighbors=5, add_indicator=True)),
        ('scaler', StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, dtype=np.float32))
    ])

    return ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, num_cols),
            ('cat', categorical_transformer, cat_cols)
        ]
    )


def evaluate_models(models, X_train_raw, y_train, X_train_smote, y_train_smote, X_test, y_test):
    """Runs 5-Fold Stratified CV, fits on SMOTE data, computes all metrics, and plots 3 curves."""
    results = []
    fig, (ax_roc, ax_pr, ax_cal) = plt.subplots(1, 3, figsize=(20, 6))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, model in models.items():
        print(f"\nEvaluating {name}...")
        cv_scores = cross_val_score(model, X_train_raw, y_train, cv=skf, scoring='roc_auc')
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

        prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=5)
        ax_cal.plot(prob_pred, prob_true, marker='o', lw=1.5, label=f"{name} (Brier = {brier:.3f})")

    ax_roc.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Random Chance')
    ax_roc.set_title('MIMIC-IV Demo: ROC Curves', fontsize=12, fontweight='bold')
    ax_roc.set_xlabel('False Positive Rate (1 - Specificity)')
    ax_roc.set_ylabel('True Positive Rate (Sensitivity)')
    ax_roc.legend(loc='lower right', fontsize=9)
    ax_roc.grid(alpha=0.3)

    baseline_pr = y_test.mean()
    ax_pr.axhline(y=baseline_pr, color='gray', linestyle='--', lw=1.5, label=f'Baseline ({baseline_pr:.3f})')
    ax_pr.set_title('MIMIC-IV Demo: PR Curves', fontsize=12, fontweight='bold')
    ax_pr.set_xlabel('Recall (Sensitivity)')
    ax_pr.set_ylabel('Precision (Positive Predictive Value)')
    ax_pr.legend(loc='upper right', fontsize=9)
    ax_pr.grid(alpha=0.3)

    ax_cal.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1.5, label='Perfectly Calibrated')
    ax_cal.set_title('MIMIC-IV Demo: Calibration Curves', fontsize=12, fontweight='bold')
    ax_cal.set_xlabel('Mean Predicted Probability')
    ax_cal.set_ylabel('Fraction of Positives')
    ax_cal.legend(loc='upper left', fontsize=9)
    ax_cal.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig('mimic_model_comparison_curves.png', dpi=300)
    print("\nSaved ROC, PR, and Calibration plots to 'mimic_model_comparison_curves.png'")

    return pd.DataFrame(results)


if __name__ == "__main__":
    print("=" * 75)
    print("MIMIC-IV DEMO 30-DAY READMISSION PIPELINE")
    print("=" * 75)

    X_clean, y_binary = load_and_engineer_mimic_data()

    print("\nStep 3: Performing stratified train-test split (80/20)...")
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_clean, y_binary, test_size=0.2, random_state=42, stratify=y_binary
    )

    print("\nStep 4: Fitting preprocessing pipeline on training data...")
    preprocessor = build_preprocessor(X_train_raw)
    X_train_processed = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_test_processed = preprocessor.transform(X_test_raw).astype(np.float32)

    print("\nStep 5: Applying SMOTE to training set...")
    minority_count = y_train.sum()
    k_neighbors = min(5, max(1, minority_count - 1))
    smote = SMOTE(random_state=42, k_neighbors=k_neighbors)
    X_train_smote, y_train_smote = smote.fit_resample(X_train_processed, y_train)

    print("\nStep 6: Initializing all 5 models (including SVM)...")
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, eval_metric='logloss', random_state=42, n_jobs=-1),
        "MLP Neural Network": MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=100, early_stopping=True, random_state=42),
        "Support Vector Machine": CalibratedClassifierCV(LinearSVC(max_iter=1000, random_state=42), cv=3)
    }

    results_df = evaluate_models(
        models, X_train_processed, y_train, X_train_smote, y_train_smote, X_test_processed, y_test
    )

    print("\n" + "=" * 75)
    print("FINAL MIMIC-IV EVALUATION SUMMARY")
    print("=" * 75)
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    results_df.to_csv('mimic_evaluation_results.csv', index=False)