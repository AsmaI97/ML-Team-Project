# Shared Training and Evaluation Contract
## Purpose
This file defines the shared rules that every team member must follow when training and evaluating their assigned model.

The goal is to make sure all models are compared fairly using:
* the same processed data
* the same label meanings
* the same validation strategy
* the same evaluation metrics
---

## Official Data Files
All model notebooks must use only these files:
* `../../data/processed/train_processed.csv`
* `../../data/processed/test_processed.csv`
Old files such as `../../data/train.csv` and `../../data/test.csv` must not be used.

---

## Official Label Mapping

The labels must always be interpreted as:

* **0 = Baseline**
* **1 = Stress**
* **2 = Amusement**

This mapping must be used consistently in:

* plots
* confusion matrices
* classification reports
* written interpretations

---

## Train/Test Policy

The data has already been split by **subject**.

This means:

* the **training set** contains one group of subjects
* the **test set** contains different unseen subjects

The test set must remain untouched until the final evaluation stage.
No teammate is allowed to:

* tune models on the test set
* choose features based on the test set
* compare models using the test set during development

The test set is used only once at the end for final reporting.
---

## Feature Usage Rule
The processed CSV files still contain the `subject` column.
This is intentional.

* `subject` must **not** be used as a model input feature
* `subject` must be used only as the grouping variable for cross-validation

So in each model notebook:

* `X` = all columns except `label` and `subject`
* `y` = `label`
* `groups` = `subject`

!!!This prevents leakage while allowing subject-aware validation!!!
---
## Validation Strategy

All model comparison and tuning must be done using **subject-aware cross-validation** on the training set only.

This is important because many rows come from the same subject, and windows from the same person should not appear in both training and validation folds.

Recommended splitter:

* `StratifiedGroupKFold` if available
* otherwise `GroupKFold`

This ensures that validation results reflect performance on **unseen individuals**, not just unseen windows.

---
## Models Used

The team will evaluate the following models:
* Decision Tree
* Random Forest
* XGBoost
* SVM
Each teammate is responsible for one model notebook.
---
## Scaling Rule
* Decision Tree → no scaling required
* Random Forest → no scaling required
* XGBoost → no scaling required
* SVM → must use `StandardScaler` inside a pipeline

No one should manually scale the full dataset before splitting or before cross-validation.

---

## Primary Evaluation Metric
The main metric for comparing models is:
* **Macro F1-score**
Why?
Because the classes are imbalanced, and Macro F1 gives equal importance to all classes instead of favoring the majority class.
---
## Secondary Metrics
Each teammate must also report:
* Accuracy
* Weighted F1-score
* Per-class Recall
* Confusion Matrix
These help explain model behavior beyond one single score.

---

## Model Selection Rule

The best model will be chosen based on:

1. **Mean cross-validated Macro F1-score** on the training set
2. Stability across folds
3. Final performance on the untouched test set
---
## Required Output From Every Model Notebook
Each model notebook must include:
1. Model setup
2. Subject-aware cross-validation results
3. Hyperparameter tuning results
4. Final test-set evaluation
5. Confusion matrix
6. Classification report
7. Short explanation of strengths and weaknesses
---
## Final Comparison
After all individual model notebooks are completed, results will be summarized in:

* `05_model_comparison_and_final_selection.ipynb`

This final notebook will compare all models and identify the best final approach.
