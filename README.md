# Credit Card Fraud Detection

A machine learning project that detects fraudulent credit card transactions using ensemble models, SMOTE for class imbalance, and SHAP for model explainability.

## Overview

Credit card fraud is a critical problem for banks and financial institutions — missing a fraudulent transaction means real financial loss for customers. This project builds a classification model that identifies fraud transactions with high accuracy, while also explaining **why** a transaction was flagged as fraudulent.

## Dataset

- **Source:** [Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Size:** 284,807 transactions, 31 features
- **Target:** `Class` (0 = Normal, 1 = Fraud)
- **Class imbalance:** Only 492 fraud cases (0.17%) — extreme imbalance
- **Features:** V1-V28 (PCA-transformed for privacy), Amount, Time

## Approach

1. **Data cleaning** — no missing values, scaled `Amount` and `Time` using StandardScaler (V1-V28 already scaled via PCA)
2. **Train-test split** — 80/20 split with `stratify=y` to maintain fraud ratio in both sets
3. **SMOTE** — applied to training data only to handle extreme class imbalance (fraud cases: 394 → 227,451)
4. **Model comparison** — trained 3 models in a loop on SMOTE-balanced data, evaluated on original test data
5. **SHAP analysis** — explained model predictions using TreeExplainer

## Why SMOTE?

With only 394 fraud cases in training data vs 227,451 normal transactions, any model would simply predict "Normal" for everything and achieve 99.8% accuracy — completely useless. SMOTE generates synthetic fraud samples by interpolating between existing fraud cases, giving the model enough examples to learn fraud patterns properly.

## Why recall over accuracy?

Missing a fraud (false negative) = customer loses money. A false alarm (false positive) = minor inconvenience (card temporarily blocked). Missing fraud is far more costly, so recall was prioritized in evaluation.

## Results

| Model | Fraud Precision | Fraud Recall | Fraud F1 | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.058 | 0.918 | 0.109 | 0.9698 |
| XGBoost | 0.683 | 0.857 | 0.760 | 0.9745 |
| **Random Forest** | **0.814** | **0.806** | **0.810** | 0.9688 |

**Random Forest** was selected as the best model — highest F1 score (0.810), best balance between precision and recall.

## Confusion Matrix (Random Forest)

| | Predicted Normal | Predicted Fraud |
|---|---|---|
| **Actual Normal** | 56,846 ✅ | 18 ❌ |
| **Actual Fraud** | 19 ❌ | 79 ✅ |

- 79 out of 98 frauds correctly caught (80.6% recall)
- Only 18 false alarms out of 56,864 normal transactions (0.03%)

## SHAP Analysis

SHAP (SHapley Additive exPlanations) was used to explain model predictions:

- **V14** — most important feature; low V14 values strongly indicate fraud
- **V12** — second most important; low values indicate fraud
- **V4** — high V4 values indicate fraud
- **V3, V10, V11** — also significant contributors

SHAP makes the model explainable — instead of just "this is fraud", it shows exactly which features pushed the prediction toward fraud and by how much.

## Note on Hyperparameter Tuning

RandomizedSearchCV was attempted but was computationally infeasible on 284k rows (454k after SMOTE). Domain knowledge based parameters were used instead — this is standard practice for large datasets where full grid search is not practical.

## Tech Stack

- Python, pandas, scikit-learn, XGBoost
- imbalanced-learn (SMOTE)
- SHAP (model explainability)
- Google Colab (model development)

## Project Structure

```
fraud-detection-ml/
├── fraud_detection.ipynb      # Main notebook
├── fraud_model.pkl            # Trained Random Forest model
├── fraud_model_columns.pkl    # Feature column order
├── requirements.txt           # Python dependencies
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
jupyter notebook fraud_detection.ipynb
```
