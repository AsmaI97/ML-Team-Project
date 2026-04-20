import streamlit as st
import streamlit.components.v1 as components
from pathlib import Path
import json

st.set_page_config(page_title="StressGuard — Model Monitor", layout="wide")

# remove default padding like intro
st.markdown("""
<style>
.block-container { padding: 0rem; }
header { visibility: hidden; height: 0px; }
iframe { width: 100% !important; }
</style>
""", unsafe_allow_html=True)

APP_DIR = Path(__file__).parent.parent
HTML_PATH = APP_DIR / "assets" / "models.html"

# ===== REAL: Decision Tree (Shama) =====
DT = {
    "display_name": "Decision Tree",
    "tuning_method": "GridSearchCV",
    "cv_macro_f1": 0.7057,
    "test_accuracy": 0.5350,
    "test_macro_f1": 0.4345,
    "test_weighted_f1": 0.5177,
    "class_labels": ["0(Baseline)", "1(Stress)", "2(Amuse)"],
    "confusion_matrix": [
        [175, 58, 14],
        [74, 40, 2],
        [41, 10, 14]
    ],
    "best_params": {
        "criterion": "entropy",
        "max_depth": 10,
        "min_samples_leaf": 20,
        "min_samples_split": 2,
        "max_features": None
    },
    "class_report": {
        "0": {"precision":0.6034, "recall":0.7085, "f1":0.6518, "support":247},
        "1": {"precision":0.3704, "recall":0.3448, "f1":0.3571, "support":116},
        "2": {"precision":0.4667, "recall":0.2154, "f1":0.2947, "support":65},
    },
    "notes": [
        "<b>Overfitting:</b> Large CV→Test gap under subject-based split.",
        "<b>Majority bias:</b> Class 2 frequently misclassified as class 0.",
        "<b>Impact:</b> Macro-F1 drops heavily despite acceptable class-0 performance."
    ]
}

# ===== REAL: Random Forest (Hanan) =====
RF = {
    "display_name": "Random Forest",
    "tuning_method": "Optuna (80 trials)",
    "cv_macro_f1": 0.7157,
    "test_accuracy": 0.5654,
    "test_macro_f1": 0.4884,
    "test_weighted_f1": 0.5587,
    "class_labels": ["0(Baseline)", "1(Stress)", "2(Amuse)"],
    # placeholder CM until shared
    "confusion_matrix": [
        [167, 62, 18],
        [56, 54, 6],
        [35, 12, 18]
    ],
    "best_params": {
        "n_estimators": 200,
        "max_depth": 4,
        "min_samples_split": 9,
        "min_samples_leaf": 2,
        "max_features": "log2",
        "class_weight": "balanced"
    },
    "class_report": {
        "0": {"precision":0.6255, "recall":0.6761, "f1":0.6498, "support":247},
        "1": {"precision":0.5135, "recall":0.4914, "f1":0.5022, "support":116},
        "2": {"precision":0.3600, "recall":0.2769, "f1":0.3130, "support":65},
    },
    "notes": [
        "<b>Improvement:</b> Better class-1 and class-2 performance vs Decision Tree.",
        "<b>Still limited:</b> Minority recall remains low, and generalization is not solved.",
        "<b>Observation:</b> CV mean can look strong while test reveals subject drift."
    ]
}


# ===== SVM (Final Updated) =====
SVM = {
    "display_name": "SVM",
    "tuning_method": "HalvingRandomSearchCV + StandardScaler",
    "cv_macro_f1": 0.83,

    # Tuned test metrics
    "test_accuracy": 0.5724,
    "test_macro_f1": 0.5615,
    "test_weighted_f1": None,

    "class_labels": ["Baseline", "Stress", "Amusement"],

    # Confusion Matrix (Raw Counts) — FINAL
    "confusion_matrix": [
        [123, 66, 58],  # True Baseline (247)
        [24,  74, 18],  # True Stress (116)
        [17,   0, 48],  # True Amusement (65)
    ],

    "best_params": {
        "kernel": "rbf",
        "C": 1.7925,
        "gamma": 0.04468,
        "scaling": "StandardScaler",
        "smote": "No"
    },

    "notes": [
        "<b>Default SVM (Test):</b> Accuracy = 0.4953, Macro-F1 = 0.3654",
        "<b>Tuned SVM (Test):</b> Accuracy = 0.5724, Macro-F1 = 0.5615",
        "<b>Improvement After Tuning:</b> +0.0771 Accuracy, +0.1961 Macro-F1",
        "<b>Challenge:</b> Baseline & Stress share overlapping physiological patterns → hard separation even with RBF kernel."
    ],

    "class_report": {}
}

# ===== Alanoud: XGBoost =====
XGB = {
    "display_name": "XGBoost",
    "tuning_method": "RandomizedSearchCV (45 iterations, StratifiedGroupKFold-5)",
    "cv_macro_f1": 0.7531369701699735,
    "test_accuracy": 0.6425,
    "test_macro_f1": 0.5934,
    "test_weighted_f1": 0.6371,
    "class_labels": ["0 (Baseline)", "1 (Stress)", "2 (Amusement)"],
    "confusion_matrix": [
        [185, 41, 21],
        [57, 59, 0],
        [31, 3, 31]
    ],
    "best_params": {
        "subsample": 0.7,
        "reg_lambda": 3.0,
        "n_estimators": 300,
        "min_child_weight": 5,
        "max_depth": 4,
        "learning_rate": 0.07,
        "gamma": 0.5,
        "colsample_bytree": 1.0
    },
    "class_report": {
        "Baseline": {
            "precision": 0.6777,
            "recall": 0.7490,
            "f1-score": 0.7115,
            "support": 247
        },
        "Stress": {
            "precision": 0.5728,
            "recall": 0.5086,
            "f1-score": 0.5388,
            "support": 116
        },
        "Amusement": {
            "precision": 0.5962,
            "recall": 0.4769,
            "f1-score": 0.5299,
            "support": 65
        },
        "macro_avg": {
            "precision": 0.6155,
            "recall": 0.5782,
            "f1-score": 0.5934,
            "support": 428
        },
        "weighted_avg": {
            "precision": 0.6369,
            "recall": 0.6425,
            "f1-score": 0.6371,
            "support": 428
        }
    },
    "notes": [
    "<b>Strong CV:</b> Macro-F1 = 0.75 indicates effective pattern learning within training subjects.",
    "<b>Generalization gap:</b> Test Macro-F1 drops to 0.59, revealing cross-subject physiological variability.",
    "<b>Class behavior:</b> Baseline recall is strong (0.75), but Stress and Amusement remain partially absorbed by Baseline.",
    "<b>Minority challenge:</b> Stress recall (0.51) and Amusement recall (0.48) show boundary overlap rather than model collapse.",
    "<b>Key insight:</b> Performance reflects subject-level distribution shift more than model weakness."
]
}

MODELS = {"dt": DT, "rf": RF, "svm": SVM, "xgb": XGB}

# safe inject as string for JSON.parse(`...`)
models_json = json.dumps(MODELS, ensure_ascii=False)
models_json = models_json.replace("\\", "\\\\").replace("`", "\\`")

html = HTML_PATH.read_text(encoding="utf-8")
html = html.replace("{{MODELS_JSON}}", models_json)

components.html(html, height=950, scrolling=True)