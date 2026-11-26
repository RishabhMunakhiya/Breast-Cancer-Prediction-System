"""
train_model.py
Breast Cancer Prediction System
Trains Logistic Regression model preserving the exact architecture, hyperparameters, and random states from Breast_cancer_logistic_regression_model.ipynb.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)

def train_and_save():
    cancer = load_breast_cancer()
    X = cancer.data
    y = cancer.target

    # Feature lists
    feature_names = list(cancer.feature_names)
    target_names = list(cancer.target_names) # ['malignant', 'benign']

    # Exact split from notebook
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=4
    )

    # Exact model from notebook
    model = LogisticRegression(class_weight='balanced', max_iter=10000, random_state=4)
    model.fit(X_train, y_train)

    # Evaluation
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average='macro'))
    rec_macro = float(recall_score(y_test, y_pred, average='macro'))
    f1_macro = float(f1_score(y_test, y_pred, average='macro'))

    prec_weighted = float(precision_score(y_test, y_pred, average='weighted'))
    rec_weighted = float(recall_score(y_test, y_pred, average='weighted'))
    f1_weighted = float(f1_score(y_test, y_pred, average='weighted'))

    # Per-class metrics
    prec_per_class = precision_score(y_test, y_pred, average=None)
    rec_per_class = recall_score(y_test, y_pred, average=None)
    f1_per_class = f1_score(y_test, y_pred, average=None)

    cm = confusion_matrix(y_test, y_pred)
    # cm: [[TN, FP], [FN, TP]] where 0 is malignant, 1 is benign
    # Row 0: Actual malignant [Pred malignant (51), Pred benign (3)]
    # Row 1: Actual benign [Pred malignant (9), Pred benign (108)]

    # Prepare feature groups
    mean_features = [
        {"id": "radius_mean", "name": "Mean Radius", "orig": "mean radius", "unit": "μm", "min": 6.0, "max": 30.0, "step": 0.01, "desc": "Mean of distances from center to points on perimeter"},
        {"id": "texture_mean", "name": "Mean Texture", "orig": "mean texture", "unit": "", "min": 9.0, "max": 40.0, "step": 0.01, "desc": "Standard deviation of gray-scale values"},
        {"id": "perimeter_mean", "name": "Mean Perimeter", "orig": "mean perimeter", "unit": "μm", "min": 40.0, "max": 190.0, "step": 0.01, "desc": "Mean size of the core tumor perimeter"},
        {"id": "area_mean", "name": "Mean Area", "orig": "mean area", "unit": "μm²", "min": 140.0, "max": 2600.0, "step": 0.1, "desc": "Mean area of the cell nuclei"},
        {"id": "smoothness_mean", "name": "Mean Smoothness", "orig": "mean smoothness", "unit": "", "min": 0.05, "max": 0.20, "step": 0.0001, "desc": "Mean of local variation in radius lengths"},
        {"id": "compactness_mean", "name": "Mean Compactness", "orig": "mean compactness", "unit": "", "min": 0.01, "max": 0.40, "step": 0.0001, "desc": "(Perimeter² / Area - 1.0)"},
        {"id": "concavity_mean", "name": "Mean Concavity", "orig": "mean concavity", "unit": "", "min": 0.0, "max": 0.50, "step": 0.0001, "desc": "Severity of concave portions of the contour"},
        {"id": "concave_points_mean", "name": "Mean Concave Points", "orig": "mean concave points", "unit": "", "min": 0.0, "max": 0.25, "step": 0.0001, "desc": "Number of concave portions of the contour"},
        {"id": "symmetry_mean", "name": "Mean Symmetry", "orig": "mean symmetry", "unit": "", "min": 0.10, "max": 0.35, "step": 0.0001, "desc": "Mean symmetry of cell nuclei"},
        {"id": "fractal_dimension_mean", "name": "Mean Fractal Dimension", "orig": "mean fractal dimension", "unit": "", "min": 0.04, "max": 0.10, "step": 0.0001, "desc": "'Coastline approximation' - 1"}
    ]

    se_features = [
        {"id": "radius_se", "name": "Radius SE", "orig": "radius error", "unit": "", "min": 0.1, "max": 3.0, "step": 0.001, "desc": "Standard error for the mean of distances from center"},
        {"id": "texture_se", "name": "Texture SE", "orig": "texture error", "unit": "", "min": 0.3, "max": 5.0, "step": 0.001, "desc": "Standard error for standard deviation of gray-scale values"},
        {"id": "perimeter_se", "name": "Perimeter SE", "orig": "perimeter error", "unit": "", "min": 0.7, "max": 22.0, "step": 0.01, "desc": "Standard error for perimeter"},
        {"id": "area_se", "name": "Area SE", "orig": "area error", "unit": "", "min": 6.0, "max": 550.0, "step": 0.1, "desc": "Standard error for area"},
        {"id": "smoothness_se", "name": "Smoothness SE", "orig": "smoothness error", "unit": "", "min": 0.001, "max": 0.04, "step": 0.0001, "desc": "Standard error for smoothness"},
        {"id": "compactness_se", "name": "Compactness SE", "orig": "compactness error", "unit": "", "min": 0.002, "max": 0.15, "step": 0.0001, "desc": "Standard error for compactness"},
        {"id": "concavity_se", "name": "Concavity SE", "orig": "concavity error", "unit": "", "min": 0.0, "max": 0.4, "step": 0.0001, "desc": "Standard error for concavity"},
        {"id": "concave_points_se", "name": "Concave Points SE", "orig": "concave points error", "unit": "", "min": 0.0, "max": 0.06, "step": 0.0001, "desc": "Standard error for concave points"},
        {"id": "symmetry_se", "name": "Symmetry SE", "orig": "symmetry error", "unit": "", "min": 0.007, "max": 0.08, "step": 0.0001, "desc": "Standard error for symmetry"},
        {"id": "fractal_dimension_se", "name": "Fractal Dimension SE", "orig": "fractal dimension error", "unit": "", "min": 0.0008, "max": 0.03, "step": 0.0001, "desc": "Standard error for fractal dimension"}
    ]

    worst_features = [
        {"id": "radius_worst", "name": "Worst Radius", "orig": "worst radius", "unit": "μm", "min": 7.0, "max": 40.0, "step": 0.01, "desc": "'Worst' or largest mean value for radius"},
        {"id": "texture_worst", "name": "Worst Texture", "orig": "worst texture", "unit": "", "min": 12.0, "max": 50.0, "step": 0.01, "desc": "'Worst' or largest mean value for texture"},
        {"id": "perimeter_worst", "name": "Worst Perimeter", "orig": "worst perimeter", "unit": "μm", "min": 50.0, "max": 260.0, "step": 0.01, "desc": "'Worst' or largest mean value for perimeter"},
        {"id": "area_worst", "name": "Worst Area", "orig": "worst area", "unit": "μm²", "min": 180.0, "max": 4300.0, "step": 0.1, "desc": "'Worst' or largest mean value for area"},
        {"id": "smoothness_worst", "name": "Worst Smoothness", "orig": "worst smoothness", "unit": "", "min": 0.07, "max": 0.25, "step": 0.0001, "desc": "'Worst' or largest mean value for smoothness"},
        {"id": "compactness_worst", "name": "Worst Compactness", "orig": "worst compactness", "unit": "", "min": 0.02, "max": 1.10, "step": 0.0001, "desc": "'Worst' or largest mean value for compactness"},
        {"id": "concavity_worst", "name": "Worst Concavity", "orig": "worst concavity", "unit": "", "min": 0.0, "max": 1.30, "step": 0.0001, "desc": "'Worst' or largest mean value for concavity"},
        {"id": "concave_points_worst", "name": "Worst Concave Points", "orig": "worst concave points", "unit": "", "min": 0.0, "max": 0.30, "step": 0.0001, "desc": "'Worst' or largest mean value for concave points"},
        {"id": "symmetry_worst", "name": "Worst Symmetry", "orig": "worst symmetry", "unit": "", "min": 0.15, "max": 0.70, "step": 0.0001, "desc": "'Worst' or largest mean value for symmetry"},
        {"id": "fractal_dimension_worst", "name": "Worst Fractal Dimension", "orig": "worst fractal dimension", "unit": "", "min": 0.05, "max": 0.21, "step": 0.0001, "desc": "'Worst' or largest mean value for fractal dimension"}
    ]

    all_features = mean_features + se_features + worst_features

    # Find typical sample cases for Malignant (class 0) and Benign (class 1)
    # Pick confident samples from test set
    mal_indices = np.where((y_test == 0) & (y_pred == 0))[0]
    ben_indices = np.where((y_test == 1) & (y_pred == 1))[0]

    sample_malignant = X_test[mal_indices[0]].tolist()
    sample_benign = X_test[ben_indices[0]].tolist()

    # Generate styled confusion matrix image for dashboard
    os.makedirs('static/images', exist_ok=True)
    plt.figure(figsize=(7, 5.5), facecolor='#0B132B')
    ax = plt.subplot(111)
    ax.set_facecolor('#0B132B')

    # Custom styling
    sns.heatmap(
        cm, annot=True, fmt='d', cmap='Blues',
        xticklabels=['Malignant', 'Benign'],
        yticklabels=['Malignant', 'Benign'],
        cbar=True, annot_kws={'size': 16, 'weight': 'bold', 'color': '#0B132B'}
    )

    plt.title('Breast Cancer Logistic Regression - Confusion Matrix', fontsize=14, color='#E0E6ED', pad=15, weight='bold')
    plt.ylabel('Actual Condition', fontsize=12, color='#A0AEC0', labelpad=10)
    plt.xlabel('Predicted Condition', fontsize=12, color='#A0AEC0', labelpad=10)
    plt.tick_params(colors='#E0E6ED', which='both', labelsize=11)
    plt.tight_layout()
    plt.savefig('static/images/confusion_matrix.png', dpi=200, facecolor='#0B132B')
    plt.close()

    metrics = {
        'total_samples': int(len(cancer.data)),
        'total_features': int(len(feature_names)),
        'train_samples': int(len(X_train)),
        'test_samples': int(len(X_test)),
        'accuracy': acc,
        'accuracy_pct': round(acc * 100, 2),
        'precision_macro': prec_macro,
        'recall_macro': rec_macro,
        'f1_macro': f1_macro,
        'precision_weighted': prec_weighted,
        'recall_weighted': rec_weighted,
        'f1_weighted': f1_weighted,
        'confusion_matrix': cm.tolist(),
        'per_class': {
            'malignant': {
                'label': 'Malignant (Class 0)',
                'precision': float(prec_per_class[0]),
                'recall': float(rec_per_class[0]),
                'f1': float(f1_per_class[0]),
                'support': int((y_test == 0).sum())
            },
            'benign': {
                'label': 'Benign (Class 1)',
                'precision': float(prec_per_class[1]),
                'recall': float(rec_per_class[1]),
                'f1': float(f1_per_class[1]),
                'support': int((y_test == 1).sum())
            }
        },
        'coefficients': model.coef_[0].tolist(),
        'intercept': float(model.intercept_[0]),
        'feature_names': feature_names,
        'target_names': target_names,
        'mean_features': mean_features,
        'se_features': se_features,
        'worst_features': worst_features,
        'all_features': all_features,
        'sample_malignant': sample_malignant,
        'sample_benign': sample_benign
    }

    # Save model and metadata
    bundle = {
        'model': model,
        'metrics': metrics,
        'feature_names': feature_names,
        'target_names': target_names,
        'mean_features': mean_features,
        'se_features': se_features,
        'worst_features': worst_features,
        'all_features': all_features,
        'sample_malignant': sample_malignant,
        'sample_benign': sample_benign
    }

    joblib.dump(bundle, 'model.pkl')
    print("SUCCESS: model.pkl successfully trained and saved!")
    print(f"Accuracy: {acc*100:.2f}% | Precision (Malignant): {prec_per_class[0]*100:.2f}% | Recall (Malignant): {rec_per_class[0]*100:.2f}%")
    return bundle

if __name__ == '__main__':
    train_and_save()
