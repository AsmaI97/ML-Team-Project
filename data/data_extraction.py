# note: to run this code you must pip install cvxopt and run cvxEDA locally.



import os
import pickle
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import scipy.signal as scisig
from scipy import stats

import cvxEDA  # keep as-is (your environment already uses it)

# ----------------------------
# Config
# ----------------------------
FS = {
    "ACC": 32,      # wrist
    "BVP": 64,      # wrist
    "EDA": 4,       # wrist
    "TEMP": 4,      # wrist
    "Resp": 700,    # chest (high frequency)
    "label": 700,   # label stream in WESAD
}

LABELS_INT_TO_NAME = {0: "amusement", 1: "baseline", 2: "stress"}
LABELS_NAME_TO_INT = {v: k for k, v in LABELS_INT_TO_NAME.items()}

WINDOW_SECONDS = 30

SAVE_DIR = "data"
SUBJECT_FEAT_DIR = os.path.join(SAVE_DIR, "subject_feats")


# ----------------------------
# Utilities: filtering & features
# ----------------------------
def butter_lowpass_filter(x: np.ndarray, cutoff_hz: float, fs_hz: float, order: int = 4) -> np.ndarray:
    nyq = 0.5 * fs_hz
    normal_cutoff = cutoff_hz / nyq
    b, a = scisig.butter(order, normal_cutoff, btype="low", analog=False)
    return scisig.lfilter(b, a, x)


def fir_smooth(x: np.ndarray, fs_hz: float, cutoff_hz: float = 0.4, numtaps: int = 64) -> np.ndarray:
    """
    Simple FIR lowpass smoothing. cutoff_hz is in Hz.
    """
    f = cutoff_hz / (fs_hz / 2.0)
    coeff = scisig.firwin(numtaps, f)
    return scisig.lfilter(coeff, 1.0, x)


def safe_zscore(x: np.ndarray) -> np.ndarray:
    s = np.std(x)
    if s == 0:
        return np.zeros_like(x)
    return (x - np.mean(x)) / s


def cvxeda_components(eda: np.ndarray, fs_hz: float) -> Dict[str, np.ndarray]:
    """
    Returns tonic/phasic-like components from cvxEDA.
    """
    yn = safe_zscore(eda.astype(float))
    r, p, t, l, d, e, obj = cvxEDA.cvxEDA(yn, 1.0 / fs_hz)
    return {
        "EDA_phasic": r,
        "EDA_smna": p,
        "EDA_tonic": t,
        # if you want more: l, d, e, obj
    }


def net_acc_from_axes(acc_xyz: np.ndarray) -> np.ndarray:
    # acc_xyz shape: (n, 3) columns [x,y,z]
    return np.sqrt((acc_xyz ** 2).sum(axis=1))


def peak_frequency(x: np.ndarray, fs_hz: float) -> float:
    """
    Frequency of maximum power in the periodogram.
    """
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return np.nan
    f, Pxx = scisig.periodogram(x, fs=fs_hz)
    if len(Pxx) == 0:
        return np.nan
    return float(f[np.argmax(Pxx)])


def slope(x: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan
    res = stats.linregress(np.arange(len(x)), x)
    return float(res.slope)


def window_stats(arr: np.ndarray) -> Dict[str, float]:
    arr = np.asarray(arr, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return {"mean": np.nan, "std": np.nan, "min": np.nan, "max": np.nan}
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


# ----------------------------
# Data access
# ----------------------------
@dataclass
class SubjectData:
    wesad_root: str
    subject_id: int

    def __post_init__(self):
        self.name = f"S{self.subject_id}"
        pkl_path = os.path.join(self.wesad_root, self.name, f"{self.name}.pkl")
        with open(pkl_path, "rb") as f:
            self.data = pickle.load(f, encoding="latin1")

        self.labels = self.data["label"].flatten()  # (n_label_samples,)

    def wrist_signals(self) -> Dict[str, np.ndarray]:
        w = self.data["signal"]["wrist"]
        return {
            "ACC": np.asarray(w["ACC"]),     # (n,3)
            "BVP": np.asarray(w["BVP"]).flatten(),
            "EDA": np.asarray(w["EDA"]).flatten(),
            "TEMP": np.asarray(w["TEMP"]).flatten(),
        }

    def resp_signal(self) -> np.ndarray:
        # chest Resp
        return np.asarray(self.data["signal"]["chest"]["Resp"]).flatten()


# ----------------------------
# Build time-indexed series for slicing by windows
# ----------------------------
def build_time_indexed_series(x: np.ndarray, fs_hz: float, colnames: Optional[List[str]] = None) -> pd.DataFrame:
    """
    Creates a DataFrame indexed by seconds (float), easier for window slicing.
    """
    n = len(x)
    t = np.arange(n) / fs_hz  # seconds
    if x.ndim == 1:
        df = pd.DataFrame({"value": x}, index=t)
        df.index.name = "t"
        return df

    # multivariate (e.g., ACC xyz)
    if colnames is None:
        colnames = [f"c{i}" for i in range(x.shape[1])]
    df = pd.DataFrame(x, columns=colnames, index=t)
    df.index.name = "t"
    return df


def preprocess_signals(raw: Dict[str, np.ndarray], resp: np.ndarray) -> Dict[str, pd.DataFrame]:
    """
    Returns time-indexed DataFrames for each modality, with preprocessing applied.
    """
    # Build time-indexed frames
    acc = build_time_indexed_series(raw["ACC"], FS["ACC"], ["ACC_x", "ACC_y", "ACC_z"])
    bvp = build_time_indexed_series(raw["BVP"], FS["BVP"]).rename(columns={"value": "BVP"})
    eda = build_time_indexed_series(raw["EDA"], FS["EDA"]).rename(columns={"value": "EDA"})
    temp = build_time_indexed_series(raw["TEMP"], FS["TEMP"]).rename(columns={"value": "TEMP"})
    resp_df = build_time_indexed_series(resp, FS["Resp"]).rename(columns={"value": "Resp"})

    # Filters
    eda["EDA"] = butter_lowpass_filter(eda["EDA"].values, cutoff_hz=1.0, fs_hz=FS["EDA"], order=6)

    # Smooth ACC (each axis)
    for c in ["ACC_x", "ACC_y", "ACC_z"]:
        acc[c] = fir_smooth(acc[c].values, fs_hz=FS["ACC"], cutoff_hz=0.4, numtaps=64)

    # cvxEDA derived components (same length as EDA)
    comps = cvxeda_components(eda["EDA"].values, FS["EDA"])
    for k, v in comps.items():
        eda[k] = v

    # Net acceleration magnitude
    acc["net_acc"] = net_acc_from_axes(acc[["ACC_x", "ACC_y", "ACC_z"]].values)

    return {"ACC": acc, "BVP": bvp, "EDA": eda, "TEMP": temp, "Resp": resp_df}


def labels_as_series(labels: np.ndarray) -> pd.DataFrame:
    """
    Time-indexed labels stream at FS['label'].
    """
    lab = build_time_indexed_series(labels, FS["label"]).rename(columns={"value": "label"})
    # WESAD labels should already be integers; ensure
    lab["label"] = lab["label"].astype(int)
    return lab


# ----------------------------
# Windowing + feature extraction (tabularization)
# ----------------------------
def majority_label(label_window: np.ndarray) -> int:
    label_window = label_window[np.isfinite(label_window)]
    if len(label_window) == 0:
        return -1
    # mode
    vals, counts = np.unique(label_window.astype(int), return_counts=True)
    return int(vals[np.argmax(counts)])


def extract_features_for_window(
    sigs: Dict[str, pd.DataFrame],
    labels_df: pd.DataFrame,
    t0: float,
    t1: float,
) -> Optional[Dict[str, float]]:
    """
    Extracts a single feature row for the interval [t0, t1).
    Returns None if label is invalid.
    """
    # labels within window
    lw = labels_df.loc[(labels_df.index >= t0) & (labels_df.index < t1), "label"].values
    y = majority_label(lw)
    if y not in (0, 1, 2):
        return None

    feat: Dict[str, float] = {}

    # EDA + components
    eda_w = sigs["EDA"].loc[(sigs["EDA"].index >= t0) & (sigs["EDA"].index < t1)]
    for col in ["EDA", "EDA_phasic", "EDA_smna", "EDA_tonic"]:
        stats_dict = window_stats(eda_w[col].values if col in eda_w.columns else np.array([]))
        for k, v in stats_dict.items():
            feat[f"{col}_{k}"] = v

    # BVP
    bvp_w = sigs["BVP"].loc[(sigs["BVP"].index >= t0) & (sigs["BVP"].index < t1), "BVP"].values
    for k, v in window_stats(bvp_w).items():
        feat[f"BVP_{k}"] = v
    feat["BVP_peak_freq"] = peak_frequency(bvp_w, FS["BVP"])

    # TEMP
    temp_w = sigs["TEMP"].loc[(sigs["TEMP"].index >= t0) & (sigs["TEMP"].index < t1), "TEMP"].values
    for k, v in window_stats(temp_w).items():
        feat[f"TEMP_{k}"] = v
    feat["TEMP_slope"] = slope(temp_w)

    # ACC (net_acc)
    acc_w = sigs["ACC"].loc[(sigs["ACC"].index >= t0) & (sigs["ACC"].index < t1), "net_acc"].values
    for k, v in window_stats(acc_w).items():
        feat[f"net_acc_{k}"] = v

    # Resp (optional; very dense, but we still summarize)
    resp_w = sigs["Resp"].loc[(sigs["Resp"].index >= t0) & (sigs["Resp"].index < t1), "Resp"].values
    for k, v in window_stats(resp_w).items():
        feat[f"Resp_{k}"] = v

    feat["label"] = y
    return feat


def time_series_to_tabular(
    sigs: Dict[str, pd.DataFrame],
    labels_df: pd.DataFrame,
    window_seconds: int = WINDOW_SECONDS,
    step_seconds: Optional[int] = None,
) -> pd.DataFrame:
    """
    Converts continuous signals into a tabular dataset:
    one row per window, engineered features + label.
    """
    if step_seconds is None:
        step_seconds = window_seconds  # non-overlapping by default

    # Determine common time span (intersection across signals + labels)
    t_start = max(df.index.min() for df in sigs.values())
    t_start = max(t_start, labels_df.index.min())
    t_end = min(df.index.max() for df in sigs.values())
    t_end = min(t_end, labels_df.index.max())

    rows: List[Dict[str, float]] = []
    t = float(t_start)

    while t + window_seconds <= t_end:
        row = extract_features_for_window(sigs, labels_df, t, t + window_seconds)
        if row is not None:
            rows.append(row)
        t += step_seconds

    return pd.DataFrame(rows)


# ----------------------------
# End-to-end: per subject + combine
# ----------------------------
def process_subject(wesad_root: str, subject_id: int) -> pd.DataFrame:
    subj = SubjectData(wesad_root=wesad_root, subject_id=subject_id)

    raw = subj.wrist_signals()
    resp = subj.resp_signal()
    sigs = preprocess_signals(raw, resp)
    labs = labels_as_series(subj.labels)

    tab = time_series_to_tabular(sigs, labs, window_seconds=WINDOW_SECONDS, step_seconds=WINDOW_SECONDS)
    tab["subject"] = subject_id
    return tab


def ensure_dirs():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(SUBJECT_FEAT_DIR, exist_ok=True)


def main():
    ensure_dirs()

    wesad_root = os.path.join(SAVE_DIR, "WESAD")
    subject_ids = [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17]

    all_df = []
    for sid in subject_ids:
        print(f"Processing S{sid}...")
        df = process_subject(wesad_root, sid)

        # Save per-subject
        df.to_csv(os.path.join(SUBJECT_FEAT_DIR, f"S{sid}_features.csv"), index=False)
        all_df.append(df)

    final_df = pd.concat(all_df, ignore_index=True)
    final_df.to_csv(os.path.join(SAVE_DIR, "wesad_tabular_features.csv"), index=False)

    print("\nDone.")
    print("Saved per-subject features in:", SUBJECT_FEAT_DIR)
    print("Saved combined dataset in:", os.path.join(SAVE_DIR, "wesad_tabular_features.csv"))
    print("\nSamples per class:")
    print(final_df["label"].value_counts().sort_index().rename(index=LABELS_INT_TO_NAME))


if __name__ == "__main__":
    main()