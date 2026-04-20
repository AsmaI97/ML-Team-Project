# 🧠 Stress Detection using Physiological Signals  
Machine Learning Project – WESAD Dataset  

---

## 📌 Project Overview

This project aims to detect **stress states** using physiological signals such as EDA, BVP, respiration, and temperature.

Raw physiological signals are transformed into structured statistical features and used to train multiple machine learning models to classify:

- **0 → Baseline**
- **1 → Stress**
- **2 → Amusement**

The goal is to compare classical ML models fairly using a unified data split and shared evaluation protocol.

```

# 📂 Project Structure
├── data/
│ ├── processed/
│ ├── splits/
│
├── notebooks/
│ ├── 01_data_wrangling.ipynb
│ ├── 02_EDA.ipynb
│ ├── 03_feature_engineering.ipynb
│ ├── 04_SVM.ipynb
│ ├── 05_DecisionTree.ipynb
│ ├── 06_RandomForest.ipynb
│ ├── 07_XGBoost.ipynb
│
├── streamlit_app/
│
├── results/
│
└── README.md

```

# 🔬 Unified Experimental Protocol

To ensure fair comparison between models:

## ✅ Official Data Files

All models must use:

- `X_train.csv`
- `X_test.csv`
- `y_train.csv`
- `y_test.csv`

These splits are fixed and must not be modified.

---

## ✅ Evaluation Metrics

All models must report:

- Accuracy  
- Macro F1-score (Primary Metric)  
- Classification Report  
- Confusion Matrix  

The test set must remain untouched during hyperparameter tuning.

---

## ✅ Preprocessing Rules

- Cleaning must be applied before splitting.
- Scaling:
  - Required for **SVM**
  - Not required for **Decision Tree, Random Forest, XGBoost**
- Any class balancing must be applied on **training data only**.

---

# 👩‍💻 Work Distribution

## 🔹 Data Wrangling  
**Alanoud Alqahtani**

Responsibilities:
- Raw signal processing  
- Windowing  
- Statistical feature extraction  
- Label alignment  
- Exporting processed dataset  
- Creating official train/test split  

---

## 🔹 Exploratory Data Analysis (EDA)  
**Hanan Abdulqadir**

Responsibilities:
- Class distribution analysis  
- Univariate analysis  
- Bivariate analysis (feature vs target)  
- Correlation analysis  
- Multicollinearity detection  
- Data imbalance investigation  
- Visualization outputs  

---

## 🔹 Feature Engineering  
**Shamah Alshahrani + Hanan Abdulqadir**

Responsibilities:
- Feature selection  
- Statistical feature validation  
- Removing redundant features  
- Optional dimensionality reduction experiments  
- Final feature list documentation  

---

# 🤖 Models

Each model must follow the shared evaluation contract.

---

## 1️⃣ Support Vector Machine (SVM)  
**Asma Alarfaj**

- StandardScaler required  
- Hyperparameter tuning (C, kernel, gamma)  
- Cross-validation  
- Final evaluation on test set  

---

## 2️⃣ Decision Tree  
**Shamah Alshahrani**

- Hyperparameter tuning (max_depth, min_samples_split, etc.)  
- Compare pruned vs unpruned trees  
- Final evaluation on test set  

---

## 3️⃣ Random Forest  
**Hanan Abdulqadir**

- Hyperparameter tuning (n_estimators, max_depth, etc.)  
- Class weight handling  
- Feature importance analysis  
- Final evaluation on test set  

---

## 4️⃣ XGBoost  
**Alanoud Alqahtani**

- Hyperparameter tuning  
- Handling imbalance  
- Feature importance visualization  
- Final evaluation on test set  

---

# 🌐 Streamlit Deployment  
**Shamah Alshahrani**

Responsibilities:
- Build interactive UI  
- Model selection dropdown  
- Prediction interface  
- Feature importance visualization  
- Display confusion matrix & metrics  
- Deployment-ready structure  

---

# 📊 Final Comparison

After all models are trained:

- Compare results in a unified notebook
- Rank models based on Macro F1-score
- Discuss generalization performance
- Select best-performing model

---

# 🎯 Project Goal

To scientifically evaluate classical machine learning models for stress detection and determine which model generalizes best on unseen physiological data.
