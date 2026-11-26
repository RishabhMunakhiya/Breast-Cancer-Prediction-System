"""
app.py
Breast Cancer Prediction System
Flask Backend Application
"""

import os
import joblib
import numpy as np
from flask import Flask, render_template, request, jsonify, redirect, url_for, flash

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "breast-cancer-ai-secret-key-2026")

# Load model and metadata at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')

if not os.path.exists(MODEL_PATH):
    # Train if not found
    from train_model import train_and_save
    bundle = train_and_save()
else:
    bundle = joblib.load(MODEL_PATH)

model = bundle['model']
metrics = bundle['metrics']
feature_names = bundle['feature_names']
mean_features = bundle['mean_features']
se_features = bundle['se_features']
worst_features = bundle['worst_features']
all_features = bundle['all_features']
sample_malignant = bundle['sample_malignant']
sample_benign = bundle['sample_benign']

# Feature IDs ordered list matching dataset exactly
FEATURE_IDS = [f['id'] for f in all_features]


@app.route('/')
def index():
    return render_template(
        'index.html',
        metrics=metrics,
        total_samples=metrics['total_samples'],
        total_features=metrics['total_features'],
        accuracy_pct=metrics['accuracy_pct']
    )


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if request.method == 'GET':
        return render_template(
            'predict.html',
            mean_features=mean_features,
            se_features=se_features,
            worst_features=worst_features,
            all_features=all_features
        )

    # Process POST form submission
    try:
        input_values = []
        errors = []
        form_data = {}

        for feat in all_features:
            fid = feat['id']
            fname = feat['name']
            val_str = request.form.get(fid, '').strip()
            form_data[fid] = val_str

            if not val_str:
                errors.append(f"Missing required field: '{fname}'")
                continue

            try:
                val = float(val_str)
                if np.isnan(val) or np.isinf(val):
                    errors.append(f"Invalid numerical value in '{fname}'")
                elif val < 0:
                    errors.append(f"'{fname}' cannot be negative")
                else:
                    input_values.append(val)
            except ValueError:
                errors.append(f"'{fname}' must be a valid number (received '{val_str}')")

        if errors:
            return render_template(
                'predict.html',
                mean_features=mean_features,
                se_features=se_features,
                worst_features=worst_features,
                all_features=all_features,
                errors=errors,
                form_data=form_data
            ), 400

        # Construct input array for model
        input_array = np.array(input_values, dtype=float).reshape(1, -1)

        # Scikit-learn Logistic Regression prediction
        raw_pred = model.predict(input_array)[0] # 0 = malignant, 1 = benign
        probabilities = model.predict_proba(input_array)[0] # [P(malignant), P(benign)]

        prob_malignant = float(probabilities[0])
        prob_benign = float(probabilities[1])

        # Prediction mapping: 0 -> Malignant, 1 -> Benign
        if raw_pred == 0:
            prediction_label = "Malignant"
            prediction_class = "danger"
            confidence = prob_malignant * 100
            status_desc = "Cancerous Tumor Detected"
            clinical_summary = (
                "The mathematical model identified morphological patterns and nuclear atypia "
                "strongly consistent with malignant breast neoplasm. Immediate follow-up with "
                "histopathological biopsy, oncological staging, and comprehensive clinical evaluation is advised."
            )
            badge_color = "#E63946"
        else:
            prediction_label = "Benign"
            prediction_class = "success"
            confidence = prob_benign * 100
            status_desc = "Non-Cancerous Tumor"
            clinical_summary = (
                "The quantitative cellular metrics fall within boundaries characteristic of benign "
                "fibroadenoma or non-cancerous tissue. Routine mammographic screening and periodic "
                "monitoring in alignment with clinical protocol are recommended."
            )
            badge_color = "#2EC4B6"

        # Pair input features with values for display in results breakdown
        feature_breakdown = []
        for i, feat in enumerate(all_features):
            feature_breakdown.append({
                "name": feat['name'],
                "value": input_values[i],
                "unit": feat['unit']
            })

        result_data = {
            "label": prediction_label,
            "raw_class": int(raw_pred),
            "status_desc": status_desc,
            "confidence": round(confidence, 2),
            "prob_malignant": round(prob_malignant * 100, 2),
            "prob_benign": round(prob_benign * 100, 2),
            "clinical_summary": clinical_summary,
            "prediction_class": prediction_class,
            "badge_color": badge_color,
            "feature_breakdown": feature_breakdown
        }

        return render_template('result.html', result=result_data)

    except Exception as e:
        return render_template(
            'predict.html',
            mean_features=mean_features,
            se_features=se_features,
            worst_features=worst_features,
            all_features=all_features,
            errors=[f"Prediction processing error: {str(e)}"],
            form_data=request.form
        ), 500


@app.route('/dashboard')
def dashboard():
    return render_template(
        'dashboard.html',
        metrics=metrics
    )


# REST API endpoints for modern asynchronous UI and external integrations
@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json(force=True, silent=True)
        if not data:
            return jsonify({"status": "error", "message": "No JSON payload provided"}), 400

        input_values = []
        # Support either list of 30 values or key-value object
        if "features" in data and isinstance(data["features"], list):
            if len(data["features"]) != 30:
                return jsonify({
                    "status": "error",
                    "message": f"Expected exactly 30 features, received {len(data['features'])}"
                }), 400
            input_values = [float(x) for x in data["features"]]
        else:
            for feat in all_features:
                fid = feat['id']
                if fid not in data:
                    return jsonify({"status": "error", "message": f"Missing key: {fid}"}), 400
                input_values.append(float(data[fid]))

        input_array = np.array(input_values, dtype=float).reshape(1, -1)
        raw_pred = int(model.predict(input_array)[0])
        probabilities = model.predict_proba(input_array)[0]

        prob_malignant = float(probabilities[0])
        prob_benign = float(probabilities[1])

        label = "Malignant" if raw_pred == 0 else "Benign"
        confidence = prob_malignant if raw_pred == 0 else prob_benign

        return jsonify({
            "status": "success",
            "prediction": label,
            "raw_class": raw_pred,
            "confidence_percentage": round(confidence * 100, 2),
            "probabilities": {
                "malignant": round(prob_malignant * 100, 2),
                "benign": round(prob_benign * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route('/api/samples', methods=['GET'])
def api_samples():
    """Return pre-extracted representative benign and malignant vectors for instant form auto-fill."""
    sample_type = request.args.get('type', 'benign').lower()
    values = sample_malignant if sample_type == 'malignant' else sample_benign
    data = {all_features[i]['id']: values[i] for i in range(len(all_features))}
    return jsonify({
        "status": "success",
        "type": sample_type,
        "features": data
    })


@app.route('/api/metrics', methods=['GET'])
def api_metrics():
    return jsonify(metrics)


if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
