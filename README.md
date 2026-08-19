# Diabetes Prediction using Logistic Regression

A modular Python-based machine learning project to predict diabetes in patients. This project implements a full pipeline from data preprocessing and handling missing values to model training, evaluation, and interactive live prediction using **Logistic Regression**.

## Project Features
- **Modular Architecture**: Organized into specific modules (`preprocessing`, `model`, `evaluation`) for better maintainability and OOP practice.
- **Data Cleaning**: Handles biological zeros in medical data (Glucose, BMI, etc.) using median imputation to maintain data integrity.
- **Data Leakage Prevention**: Ensures feature scaling (StandardScaler) is fitted only on training data.
- **Optimized for Recall**: Uses a custom probability threshold (0.4) and balanced class weights to minimize false negatives in medical diagnosis.
- **Visual Analytics**: Automatically generates Confusion Matrix and Feature Importance plots.
- **Interactive Prediction**: Includes a live CLI tool for predicting diabetes status for new patient records.

## How It Works
1. **Preprocessing**: 
   - Loads the `diabetes.csv` dataset.
   - Replaces invalid zeros in specific columns with the median of the training set.
   - Scales features to a standard normal distribution.
2. **Modeling**:
   - Trains a `LogisticRegression` model with `class_weight='balanced'`.
   - Uses a custom threshold to decide the final class, prioritizing the detection of positive cases.
3. **Evaluation**:
   - Calculates Accuracy, Precision, Recall, and F1-Score.
   - Plots the importance of each medical feature (e.g., Glucose level, BMI) based on model coefficients.
4. **Interactive Diagnosis**:
   - The `main.py` script allows users to manually enter patient data to get an instant prediction.

## Project Structure
```text
diabetes-prediction/
├── data/
│   └── diabetes.csv
├── src/
│   ├── preprocessing.py
│   ├── logistic_regression.py
│   └── evaluation.py
├── main_logistic.py
└── README.md
