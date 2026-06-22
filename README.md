# CardioGuardian – Heart Disease Prediction System

A machine learning project that predicts cardiovascular disease risk using the UCI Heart Disease dataset. Trains and compares three classifiers — Decision Tree, Random Forest, and XGBoost — with systematic hyperparameter tuning and overfitting analysis.

## Overview

Heart disease is one of the leading causes of mortality worldwide. This project builds a binary classification pipeline on clinical patient data to predict the presence or absence of heart disease, with a focus on model selection through rigorous hyperparameter sweeping and train vs. validation curve analysis.

## Dataset

- **Source:** [UCI Heart Disease Dataset](https://www.kaggle.com/datasets/johnsmith88/heart-disease-dataset) via Kaggle
- **Features:** 13 clinical attributes including age, sex, chest pain type, resting blood pressure, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise-induced angina, ST depression, slope, number of vessels, and thalassemia
- **Target:** Binary — presence (1) or absence (0) of heart disease

## Tech Stack

- **Language:** Python
- **Libraries:** Scikit-learn, XGBoost, Pandas, NumPy, Matplotlib

## Approach

### Preprocessing
- Applied **one-hot encoding** to 5 categorical variables: `sex`, `cp`, `restecg`, `exang`, `slope`
- Used an **80/20 stratified train-validation split** (`random_state=55`) to ensure consistent class distribution

### Models & Hyperparameter Tuning

**Decision Tree**
- Swept `min_samples_split` ∈ {2, 10, 30, 50, 100, 200, 300, 700}
- Swept `max_depth` ∈ {1, 2, 3, 4, 8, 16, 32, 64, None}
- Best config: `min_samples_split=30`, `max_depth=8`

**Random Forest**
- Swept `min_samples_split` ∈ {2, 10, 30, 50, 100, 200, 300, 700}
- Swept `max_depth` ∈ {2, 4, 8, 16, 32, 64, None}
- Final model: `n_estimators=500`, `max_depth=16`, `min_samples_split=10`

**XGBoost**
- `n_estimators=500`, `learning_rate=0.1`
- Used early stopping with `patience=10` on a held-out eval set split from training data
- Automatically stops at the best iteration to prevent overfitting

### Overfitting Analysis
For each model and hyperparameter value, train vs. validation accuracy curves were plotted to visually diagnose overfitting and select the configuration where validation accuracy peaks before diverging from training accuracy.

## Results

| Model | Train Accuracy | Validation Accuracy |
|---|---|---|
| Decision Tree | — | — |
| Random Forest | — | — |
| XGBoost | — | — |

> Run the notebook to populate the results table with actual values.

## How to Run

1. Clone the repository
   ```bash
   git clone https://github.com/Lakshya759/CardioGuardian.git
   ```

2. Install dependencies
   ```bash
   pip install pandas numpy matplotlib scikit-learn xgboost kaggle
   ```

3. Set up Kaggle API credentials and place `kaggle.json` in the root directory

4. Open `CardioGuardian.ipynb` in Jupyter or Google Colab and run all cells

## Project Structure

```
CardioGuardian/
├── CardioGuardian.ipynb   # Main notebook with full pipeline
├── kaggle.json            # Kaggle API credentials (not committed)
└── README.md
```
