## Problem Statement

Direct telemarketing campaigns are a primary channel for banks to promote term deposits, but indiscriminately calling clients leads to high operational costs, low conversion rates, and customer outreach fatigue. Because only a small fraction of contacted clients actually subscribe to a term deposit, broad marketing campaigns waste valuable time and resources.

The goal of this project is to build a predictive machine learning model that identifies clients most likely to subscribe to a term deposit. By accurately forecasting client conversion, the bank can transition from blind outreach to targeted marketing—prioritizing high-probability leads, optimizing resource allocation, and improving campaign conversion rates. A central challenge of this project is managing severe class imbalance, ensuring the model identifies true potential subscribers without relying on trivial majority-class predictions.

---

## Dataset Description

The analysis uses the **Bank Marketing Dataset** (sourced from Kaggle Repository), which contains historical data from telemarketing campaigns conducted by a Portuguese banking institution. The dataset includes client demographics, past engagement history, current campaign contact metrics, and macroeconomic context.

* **Target Variable:**
  * `y` — Binary indicator (`yes` / `no`) showing whether the client subscribed to a term deposit.

* **Core Feature Groups:**
  * **Client Demographics:** Age, job, marital status, education level, credit default status, annual balance, and existing housing/personal loans.
  * **Campaign Contacts:** Contact communication type, day and month of contact, and last contact duration in seconds.
  * **Historical Interactions:** Number of contacts performed during the current campaign, days elapsed since previous campaign contact (`pdays`), number of prior contacts, and outcome of previous marketing campaigns.
  * **Economic Indicators:** Employment variation rate, consumer price index, consumer confidence index, 3-month Euribor rate, and number of employees *(included in the expanded version)*.

# Github Repository Link

https://github.com/prgmr1/ml-classification-models

# Models used

## Evaluation metrics comparison

| Model | Accuracy | Precision | Recall | F1-Score | MCC | AUC-ROC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **KNN** | 0.8883 | 0.5142 | 0.2898 | 0.3707 | 0.3303 | 0.7197 |
| **Logistic Regression** | **0.8968** | **0.6367** | 0.2118 | 0.3178 | 0.3267 | **0.7801** |
| **Decision Tree** | 0.8375 | 0.3050 | 0.3380 | 0.3206 | 0.2290 | 0.6230 |
| **Random Forest** | 0.8920 | 	0.5446 | 0.2941 | 0.3819 | **0.3473** | 0.7679 |
| **Gaussian Naive Bayes** | 0.8639 | 0.4064 | **0.4321** | **0.4189** | 0.3421 | 0.7594 |

## Observations on model performance

| ML Model Name | Observation about Model Performance |
| :--- | :--- |
| **KNN** | Achieves strong overall accuracy (88.83%), but suffers from low recall (28.98%), indicating it frequently misses the positive class. |
| **Logistic Regression** | Delivers the highest overall **Accuracy (89.68%)**, **Precision (63.67%)**, and **AUC-ROC (0.7801)**, but has the lowest recall (21.18%) across all models, making it heavily conservative. |
| **Decision Tree** | Performs poorest overall across almost all metrics, particularly suffering from a low AUC-ROC (0.6230) and MCC (0.2290), pointing to potential overfitting or high variance. |
| **Random Forest** | Offers balanced performance with the highest MCC (0.3473) and strong precision (54.46%), though recall remains relatively low (29.41%). |
| **Gaussian Naive Bayes** | Outperforms all other models in **Recall (43.21%)** and **F1-Score (0.4189)**, making it the most effective model for capturing positive cases despite moderate precision (40.64%). |
| **Overall Winner for your dataset?** | **Random Forest (Ensemble)** (with Naive Bayes as a runner-up for pure lead coverage).
Because the Bank Marketing dataset is heavily imbalanced (~89% non-subscribers), MCC (Matthews Correlation Coefficient) is the most reliable evaluation metric. Random Forest achieves the highest MCC (0.3473) and a strong AUC-ROC (0.7679), making it the most robust overall predictor — though it now edges out Naive Bayes (MCC 0.3421) by a narrower margin than before. However, if the business goal is strictly to maximize subscriber acquisition (Recall), Naive Bayes is the preferred choice. |