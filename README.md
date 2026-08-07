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

Include the GitHub repository link containing all required files.

# Models used

## Evaluation metrics comparison

| Model | Accuracy | Precision | Recall | F1-Score | MCC | AUC-ROC |
|---|---|---|---|---|---|---|
| **k-Nearest Neighbors (kNN)** | 0.8883 | 0.5142 | 0.2898 | 0.3707 | 0.3303 | 0.6274 |
| **Logistic Regression** | 0.8968 | 0.6367 | 0.2118 | 0.3178 | 0.3267 | 0.5981 |
| **Decision Tree** | 0.8384 | 0.3081 | 0.3401 | 0.3233 | 0.2322 | 0.6212 |
| **Random Forest** | 0.8922 | 0.5460 | 0.2984 | 0.3859 | 0.3506 | 0.6333 |
| **Gaussian Naive Bayes** | 0.8639 | 0.4064 | 0.4321 | 0.4189 | 0.3421 | 0.6756 |

## Observations on model performance

| ML Model Name | Observation about model performance |
|---|---|
| **k-Nearest Neighbors (kNN)** | Demonstrates strong overall accuracy (88.83%) and moderate precision (51.42%), but struggles significantly with class imbalance—failing to identify over 71% of positive instances (28.98% recall). |
| **Logistic Regression** | Achieves the highest accuracy (89.68%) and precision (63.67%), but exhibits a heavy bias toward the majority class. This results in the lowest recall across all models (21.18%), missing nearly four out of five positive cases. |
| **Decision Tree** | Underperforms across most key metrics, recording the lowest accuracy (83.84%), precision (30.81%), and MCC (0.2322). While it achieves slightly higher recall than Logistic Regression, it generates a high number of false positives. |
| **Random Forest** | Provides a substantial improvement over the standalone Decision Tree, delivering the highest overall MCC (0.3506) and strong accuracy (89.22%). However, recall remains constrained at 29.84% without class-weight adjustments or resampling. |
| **Gaussian Naive Bayes** | Most effective model for capturing the minority class, achieving the highest Recall (43.21%), F1-Score (0.4189), and AUC-ROC (0.6756). Although precision drops slightly, it provides the best overall balance for identifying positive cases. |