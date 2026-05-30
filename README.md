# NIR Octane Prediction System (PCR vs PLSR)

A Python-based desktop application for NIR (Near Infrared) Spectroscopy data analysis and octane prediction using advanced chemometric techniques. The software compares Principal Component Regression (PCR) and Partial Least Squares Regression (PLSR) models for calibration, validation, and prediction of fuel quality parameters.

---

## Key Features

✔ Load NIR Spectral Datasets (CSV)

✔ Automated PCR & PLSR Model Training

✔ Cross-Validation Performance Analysis

✔ Optimal Component Selection

✔ Actual vs Predicted Comparison

✔ Residual Analysis

✔ Interactive Scientific Dashboard

✔ Unknown Sample Prediction

✔ Model Export (.pkl)

✔ Prediction Report Generation

✔ Dashboard Image Export

✔ Spectral Data Visualization

✔ Chemometric Model Development

---

## Technologies Used

- Python
- PyQt6
- NumPy
- Pandas
- Matplotlib
- Scikit-Learn
- Joblib

---

## Scientific Methods

### Principal Component Regression (PCR)

PCR combines Principal Component Analysis (PCA) with Linear Regression to reduce spectral dimensionality and improve model robustness.

### Partial Least Squares Regression (PLSR)

PLSR simultaneously models spectral data and target values, making it highly effective for spectroscopy-based quantitative prediction.

---

## Performance Metrics

The software automatically calculates:

- R² Calibration (R²C)
- RMSEC
- R² Cross Validation (R²CV)
- RMSECV
- R² Prediction (R²P)
- RMSEP
- SEP
- Bias

---

## Dashboard Modules

### Model Optimization

- RMSECV vs Components
- PCR vs PLSR Comparison
- Best Component Selection

### Prediction Analysis

- Actual vs Predicted Plot
- Model Performance Visualization
- Regression Diagnostics

### Residual Analysis

- Residual Distribution
- Error Visualization
- Model Validation

### Spectral Visualization

- NIR Spectrum Display
- Wavelength Analysis
- Sample Inspection

### Model Summary

- Calibration Statistics
- Validation Results
- Prediction Performance

---

## Application Workflow

Load Dataset
↓
Preprocess Spectral Data
↓
Train PCR & PLSR Models
↓
Cross Validation
↓
Optimize Components
↓
Evaluate Performance
↓
Predict Unknown Samples
↓
Export Results

---

## Applications

- Fuel Quality Analysis
- Octane Number Prediction
- NIR Spectroscopy Research
- Chemometric Analysis
- Scientific Instrumentation
- Process Analytical Technology (PAT)
- Calibration Model Development

---

## Skills Demonstrated

- Scientific Software Engineering
- Machine Learning
- Chemometrics
- Spectroscopy Data Analysis
- Desktop Application Development
- Data Visualization
- Statistical Modeling
- Predictive Analytics
- Scientific Instrumentation Software

---

## Installation

```bash
pip install -r requirements.txt
python main.py
