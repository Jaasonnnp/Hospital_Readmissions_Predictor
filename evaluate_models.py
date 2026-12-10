"""Evaluate trained classification models and generate comparative visualizations."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings("ignore")

def evaluate_models(y_test, model_dict, feature_cols):
    """
    Evaluate multiple classification models on the test set.

    Parameters:
    -----------
    y_test : array-like
        True labels from the test set
    model_dict : dict
        Dictionary mapping model names to trained model instances
    feature_cols : list or None
        Feature column names for creating probability predictions

    Returns:
    --------
    results_df : pandas.DataFrame
        Comparative metrics DataFrame
    """
    metrics = []

    # Define metric functions
    from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, confusion_matrix, classification_report

    for model_name, model in model_dict.items():
        try:
            # Generate predictions and probabilities
            if hasattr(model, 'feature_columns') and feature_cols is not None:
                proba = model.predict_proba(
                    model.transform(X=X_test if 'X' in dir() else None,
                                    features=feature_cols)
                )[:, 1]
            else:
                # Standard case where model accepts X directly
                proba = model.predict_proba(X_test)[:, 1]

            pred = (proba >= 0.5).astype(int)

            # Calculate metrics
            sensitivity = np.mean(y_test[pred == 1]) if len(pred) > 0 else 0

            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
            sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0

            # ROC-AUC (handle edge cases)
            try:
                roc_auc = roc_auc_score(y_test, proba)
            except ValueError:
                roc_auc = np.nan

            # PR-AUC
            precision, recall, _ = precision_recall_curve(y_test, proba)
            pr_auc = auc(recall, precision)

            metrics.append({
                'Model': model_name,
                'ROC-AUC': roc_auc,
                'PR-AUC': pr_auc,
                'Sensitivity (Recall)': sensitivity,
                'Specificity': specificity
            })

        except Exception as e:
            print(f"Error evaluating {model_name}: {str(e)}")

    # Create results DataFrame
    if metrics:
        results_df = pd.DataFrame(metrics).sort_values('ROC-AUC', ascending=False)
    else:
        results_df = pd.DataFrame(columns=['Model', 'ROC-AUC', 'PR-AUC',
                                          'Sensitivity (Recall)', 'Specificity'])

    return results_df


def plot_rocur_prcur(y_test, model_dict, feature_cols=None):
    """
    Generate side-by-side ROC and PR curves for all models.

    Parameters:
    -----------
    y_test : array-like
        True labels from the test set
    model_dict : dict
        Dictionary mapping model names to trained model instances
    feature_cols : list or None
        Feature column names (if models don't use standard X input)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEA4']
    alpha_values = [0.8] * len(model_dict)

    # ROC Curve (left plot)
    ax = axes[0]
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_title('Receiver Operating Characteristic (ROC) Curves', fontsize=14)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')

    # PR Curve (right plot)
    pr_ax = axes[1]
    precision, recall, _ = precision_recall_curve(y_test, proba)
    pr_auc = auc(recall, precision)
    pr_ax.plot(recall, precision, color=colors[-1], label='MLP', alpha=0.8)
    pr_ax.set_xlim(0, 1)
    pr_ax.set_ylim(0, 1.1)
    pr_ax.set_title('Precision-Recall Curves', fontsize=14)
    pr_ax.set_xlabel('Recall')
    pr_ax.set_ylabel('Precision')


    for idx, (model_name, model) in enumerate(model_dict.items()):
        color = colors[idx % len(colors)]

        # Get probabilities
        try:
            if hasattr(model, 'feature_columns') and feature_cols is not None:
                proba = model.predict_proba(
                    model.transform(features=feature_cols)
                )[:, 1]
            else:
                proba = model.predict_proba(X_test)[:, 1]

            pred = (proba >= 0.5).astype(int)
            tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
            sensitivity = np.mean(y_test[pred == 1])
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

            # ROC Curve
            fpr, tpr, _ = roc_curve(y_test, proba)
            auc_score = auc(fpr, tpr)

            # PR Curve
            precision, recall, thresholds = precision_recall_curve(y_test, proba)
            pr_auc = auc(recall, precision)

            # Plot ROC curve
            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'{model_name} (AUC = {auc_score:.3f})')
            ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.3)

            # Plot PR curve
            pr_ax.plot(recall, precision, color=color, lw=2, label=model_name, alpha=0.8)

            # Add AUC text
            ax.text(fpr[-1], tpr[-1], f'\n{auc_score:.3f}',
                    color=color, fontsize=9, alpha=0.6)
            pr_ax.set_xlim(0, 1)
            pr_ax.set_ylim(0, 1.1)
            pr_ax.set_title('Precision-Recall Curves', fontsize=14)

            # Plot metrics text
            ax_text = f"Sensitivity: {sensitivity:.3f}\nSpecificity: {specificity:.3f}"

            # Add legend
            axes[0].legend(loc='lower right', fontsize='small')
            pr_ax.legend(loc='lower right', fontsize='small')

        except Exception as e:
            print(f"Error plotting {model_name}: {str(e)}")

    plt.tight_layout()
    plt.show()


def create_comparative_analysis(y_test, model_dict):
    """
    Create a comprehensive evaluation with multiple visualizations.

    This function generates:
    1. Results DataFrame with all metrics
    2. ROC curves comparison
    3. PR curves comparison

    Parameters:
    -----------
    y_test : array-like
        True labels from the test set
    model_dict : dict
        Dictionary mapping model names to trained model instances
    """


    results_df = evaluate_models(y_test, model_dict)
    print("\n" + "="*70)
    print("MODEL COMPARATIVE RESULTS")
    print("="*70)
    print(results_df.to_string())
    print("\n" + "="*70)

    return results_df


# Usage example:
if __name__ == "__main__":
    import pickle

    # Load trained models from the project directory
    model_dict = {
        'Logistic Regression': None,  # Replace with actual loaded model
        'Random Forest': None,        # Replace with actual loaded model
        'XGBoost': None,              # Replace with actual loaded model
        'MLP Neural Network': None     # Replace with actual loaded model
    }

    # Example: If models are in a 'models.pkl' file
    # with open('models.pkl', 'rb') as f:
    #     model_dict = pickle.load(f)

    # Load test set (update paths as needed)
    # X_test, y_test = load_test_data()

    print("Ready to evaluate models...")