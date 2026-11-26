"""
test_app.py
Comprehensive automated test suite for the Breast Cancer Prediction Web Application.
"""

import unittest
import json
from app import app, bundle, all_features, sample_benign, sample_malignant

class TestBreastCancerApp(unittest.TestCase):

    def setUp(self):
        self.app = app
        self.app.config['TESTING'] = True
        self.client = self.app.test_client()

    def test_home_page(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Precision AI for', response.data)
        self.assertIn(b'92.98%', response.data)
        self.assertIn(b'569', response.data)

    def test_predict_page_get(self):
        response = self.client.get('/predict')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Section A: Mean Nuclear Characteristics', response.data)
        self.assertIn(b'Section B: Standard Error (SE) Features', response.data)
        self.assertIn(b'Section C: "Worst" / Largest Nuclear Features', response.data)
        self.assertIn(b'Compute Diagnostic Prediction', response.data)

    def test_dashboard_page(self):
        response = self.client.get('/dashboard')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Confusion Matrix Heatmap', response.data)
        self.assertIn(b'Malignant (0)', response.data)
        self.assertIn(b'Benign (1)', response.data)

    def test_api_metrics(self):
        response = self.client.get('/api/metrics')
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['accuracy_pct'], 92.98)
        self.assertEqual(data['total_samples'], 569)
        self.assertEqual(data['total_features'], 30)

    def test_api_samples(self):
        response_benign = self.client.get('/api/samples?type=benign')
        self.assertEqual(response_benign.status_code, 200)
        data_b = json.loads(response_benign.data)
        self.assertEqual(len(data_b['features']), 30)

        response_mal = self.client.get('/api/samples?type=malignant')
        self.assertEqual(response_mal.status_code, 200)
        data_m = json.loads(response_mal.data)
        self.assertEqual(len(data_m['features']), 30)

    def test_predict_benign_form_post(self):
        # Create form dict with sample benign values
        form_payload = {all_features[i]['id']: sample_benign[i] for i in range(30)}
        response = self.client.post('/predict', data=form_payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Benign', response.data)
        self.assertIn(b'Non-Cancerous Tumor', response.data)

    def test_predict_malignant_form_post(self):
        # Create form dict with sample malignant values
        form_payload = {all_features[i]['id']: sample_malignant[i] for i in range(30)}
        response = self.client.post('/predict', data=form_payload)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Malignant', response.data)
        self.assertIn(b'Cancerous Tumor Detected', response.data)

    def test_api_predict_json(self):
        response = self.client.post('/api/predict', json={"features": sample_benign})
        self.assertEqual(response.status_code, 200)
        data = json.loads(response.data)
        self.assertEqual(data['status'], 'success')
        self.assertEqual(data['prediction'], 'Benign')
        self.assertEqual(data['raw_class'], 1)

        response_m = self.client.post('/api/predict', json={"features": sample_malignant})
        self.assertEqual(response_m.status_code, 200)
        data_m = json.loads(response_m.data)
        self.assertEqual(data_m['prediction'], 'Malignant')
        self.assertEqual(data_m['raw_class'], 0)

    def test_missing_features_validation(self):
        # Only send partial features
        response = self.client.post('/predict', data={'radius_mean': '14.5'})
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'Missing required field', response.data)

    def test_invalid_negative_feature_validation(self):
        form_payload = {all_features[i]['id']: sample_benign[i] for i in range(30)}
        form_payload['radius_mean'] = '-5.0'
        response = self.client.post('/predict', data=form_payload)
        self.assertEqual(response.status_code, 400)
        self.assertIn(b'cannot be negative', response.data)

if __name__ == '__main__':
    unittest.main()
