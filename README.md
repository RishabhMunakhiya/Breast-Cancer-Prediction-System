# Breast Cancer Prediction System (ONCOPREDICT.AI)

A production-grade, clinical oncology machine learning web application powered by **Python**, **Flask**, **Scikit-learn**, and **Logistic Regression**. The platform enables healthcare practitioners and researchers to analyze 30 quantitative fine needle aspirate (FNA) cell nuclei morphometry biomarkers and receive instantaneous, probabilistic diagnostic classifications.

---

## 🔬 Project Overview

- **Objective:** Classify breast tumor aspirates into **Benign (Non-Cancerous)** or **Malignant (Cancerous)**.
- **Dataset:** Scikit-learn Wisconsin Diagnostic Breast Cancer (WDBC) Dataset (569 specimens, 30 continuous numerical features).
- **Model:** Logistic Regression with `class_weight='balanced'` and `max_iter=10000`.
- **Validation:** 70/30 train-test split (`test_size=0.3`, `random_state=4`).
- **Target Mapping:** 
  - `0`: **Malignant** (Cancerous)
  - `1`: **Benign** (Non-cancerous)

---

## 📊 Model Performance Metrics (Test Set, N = 171)

Calculated on the independent test dataset:

| Metric | Score | Clinical Implication |
| :--- | :--- | :--- |
| **Overall Accuracy** | **92.98%** | 159 / 171 correctly classified specimens |
| **Malignant Recall (Sensitivity)** | **94.44%** | 51 of 54 true malignancies identified (minimizes false negatives) |
| **Malignant Precision** | **85.00%** | High positive predictive value for oncology referral |
| **Benign Precision** | **96.55%** | 108 of 111 predicted benign confirmed non-cancerous |
| **Benign Recall (Specificity)** | **92.31%** | 108 of 117 true benign specimens classified |
| **Macro F1-Score** | **92.11%** | Balanced harmonic mean across both classes |

### Confusion Matrix

| Actual \ Predicted | Predicted Malignant (0) | Predicted Benign (1) | Total Actual |
| :--- | :---: | :---: | :---: |
| **Actual Malignant (0)** | **51** (True Malignant) | **3** (False Benign) | 54 |
| **Actual Benign (1)** | **9** (False Malignant) | **108** (True Benign) | 117 |

---

## 🧬 Input Biomarkers (30 Features)

The model evaluates 30 numerical measurements structured into three clinical domains:

### Section A: Mean Nuclear Measurements (Features 1 – 10)
1. `radius_mean`: Mean distance from center to points on perimeter
2. `texture_mean`: Standard deviation of gray-scale values
3. `perimeter_mean`: Mean core tumor perimeter size
4. `area_mean`: Mean cell nucleus area
5. `smoothness_mean`: Local variation in radius lengths
6. `compactness_mean`: Perimeter² / Area - 1.0
7. `concavity_mean`: Severity of concave portions of contour
8. `concave_points_mean`: Number of concave contour points
9. `symmetry_mean`: Cell nucleus symmetry
10. `fractal_dimension_mean`: "Coastline approximation" - 1

### Section B: Standard Error Features (Features 11 – 20)
11. `radius_se`
12. `texture_se`
13. `perimeter_se`
14. `area_se`
15. `smoothness_se`
16. `compactness_se`
17. `concavity_se`
18. `concave_points_se`
19. `symmetry_se`
20. `fractal_dimension_se`

### Section C: Worst / Extreme Features (Features 21 – 30)
21. `radius_worst`: Mean of the 3 largest radius measurements
22. `texture_worst`: Mean of the 3 largest texture measurements
23. `perimeter_worst`: Mean of the 3 largest perimeter measurements
24. `area_worst`: Mean of the 3 largest area measurements
25. `smoothness_worst`: Mean of the 3 largest smoothness measurements
26. `compactness_worst`: Mean of the 3 largest compactness measurements
27. `concavity_worst`: Mean of the 3 largest concavity measurements
28. `concave_points_worst`: Mean of the 3 largest concave points measurements
29. `symmetry_worst`: Mean of the 3 largest symmetry measurements
30. `fractal_dimension_worst`: Mean of the 3 largest fractal dimension measurements

---

## 📁 Repository Structure

```
ML_model/
├── app.py                     # Flask application & prediction API routes
├── train_model.py             # Model training, validation & serialization script
├── model.pkl                  # Serialized trained model & metadata bundle
├── requirements.txt           # Production dependencies
├── Procfile                   # Process file for Render / Gunicorn
├── runtime.txt                # Python runtime specification (3.11.9)
├── render.yaml                # Render 1-click Blueprint configuration
├── README.md                  # Complete documentation
├── templates/
│   ├── base.html              # Core layout, navigation & footer
│   ├── index.html             # Healthcare AI landing page
│   ├── predict.html           # 30-biomarker diagnostic input form
│   ├── result.html            # Visual diagnosis card & probability meter
│   └── dashboard.html         # Performance metrics & confusion matrix
└── static/
    ├── css/
    │   └── style.css          # Futuristic dark navy & cyan healthcare styling
    ├── js/
    │   └── script.js          # Asynchronous preset data loader & validation
    └── images/
        └── confusion_matrix.png # High-res confusion matrix visualization
```

---

## 🚀 Local Installation & Execution

### 1. Clone or Open Project
```bash
cd ML_model
```

### 2. (Optional) Create Virtual Environment
```bash
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. (Optional) Retrain or Verify Model
```bash
python train_model.py
```

### 5. Launch Application
```bash
python app.py
```
Visit `http://localhost:5000` in your web browser.

---

## 🌐 Deploy to Render (Step-by-Step)

### Option 1: Automatic Blueprint (Recommended)
1. Push this project repository to **GitHub**:
   ```bash
   git init
   git add .
   git commit -m "Deploy Breast Cancer AI Prediction Platform"
   git branch -M main
   git remote add origin https://github.com/<your-username>/<repo-name>.git
   git push -u origin main
   ```
2. Log in to [Render.com](https://render.com).
3. Click **New +** > **Blueprint**.
4. Connect your GitHub repository. Render reads `render.yaml` automatically and provisions the service.

### Option 2: Manual Web Service
1. In Render Dashboard, click **New +** > **Web Service**.
2. Connect your GitHub repository.
3. Configure settings:
   - **Name:** `breast-cancer-prediction-ai`
   - **Language:** `Python 3`
   - **Build Command:** `pip install -r requirements.txt && python train_model.py`
   - **Start Command:** `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Instance Type:** `Free`
4. Click **Create Web Service**.
5. Once deployment succeeds, Render provides your public HTTPS URL:
   `https://breast-cancer-prediction-ai.onrender.com`

---

## 🧪 REST API Endpoints

### 1. Clinical Prediction
- **Endpoint:** `POST /api/predict`
- **Body:** JSON with either a 30-element `features` array or key-value object of all 30 feature IDs.
- **Example Response:**
  ```json
  {
    "status": "success",
    "prediction": "Benign",
    "raw_class": 1,
    "confidence_percentage": 97.42,
    "probabilities": {
      "malignant": 2.58,
      "benign": 97.42
    }
  }
  ```

### 2. Sample Presets
- **Endpoint:** `GET /api/samples?type=benign` or `GET /api/samples?type=malignant`
- **Returns:** Verified test set reference vectors for instant form autofill.

### 3. Performance Metrics
- **Endpoint:** `GET /api/metrics`
- **Returns:** Full accuracy, confusion matrix, and per-class precision/recall metrics.
