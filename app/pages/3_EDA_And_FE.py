import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(page_title="StressGuard — EDA & FE", layout="wide")

# =====================================================
# GLOBAL CHART STYLE (Balanced)
# =====================================================

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})

# =====================================================
# CUSTOM DARK + NEON STYLE
# =====================================================

st.markdown("""
<style>
.stApp { background-color: #050b14; color: #c8d8e8; }

section[data-testid="stSidebar"] {
    background-color: #070f1e;
    border-right: 1px solid #0e2040;
}

h1, h2, h3 {
    color: #00e5ff !important;
    text-shadow: 0 0 15px rgba(0,229,255,0.4);
}

hr {
    border: none;
    height: 1px;
    background: linear-gradient(90deg, transparent, #0e2040, transparent);
}

details {
    background-color: #070f1e;
    border: 1px solid #0e2040;
    border-radius: 6px;
    padding: 8px;
}

[data-testid="stMetric"] {
    background-color: #070f1e;
    padding: 15px;
    border-radius: 6px;
    border: 1px solid #0e2040;
}
</style>
""", unsafe_allow_html=True)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():
    return pd.read_csv("data/wesad_tabular_features.csv")

df = load_data()
# =====================================================
# 0️⃣ FROM TIME SERIES TO TABULAR DATA
# =====================================================

# =====================================================
# 0️⃣ FROM TIME SERIES TO TABULAR DATA
# =====================================================

st.header("From Raw Signals to Structured Data")

st.markdown("""
<div style='margin-top:20px; margin-bottom:40px; color:#4a7090; font-size:17px;'>

The original dataset consisted of continuous high-frequency physiological time-series signals.  
Machine learning models require structured numerical inputs.

</div>
""", unsafe_allow_html=True)


# ---------- TWO COLUMN LAYOUT ----------
col1, col2 = st.columns(2)

with col1:
    st.markdown("""
    <div style='background-color:#070f1e; padding:25px; border-radius:8px; border:1px solid #0e2040;'>

    <h3 style='color:#00e5ff;'>The Challenge</h3>

    Raw physiological signals:
    • Are sampled continuously  
    • Vary every millisecond  
    • Cannot be directly used by classical ML models  

    Time-series data must be transformed into fixed-length representations.

    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div style='background-color:#070f1e; padding:25px; border-radius:8px; border:1px solid #0e2040;'>

    <h3 style='color:#00e5ff;'>Our Solution — 30 Second Windowing</h3>

    Each subject’s signal was segmented into fixed 30-second windows.

    For each window we computed:

    • Mean  
    • Standard Deviation  
    • Minimum  
    • Maximum  
    • Signal-specific derived metrics  

    </div>
    """, unsafe_allow_html=True)


st.markdown("""
<div style='margin-top:35px; padding:20px; background-color:#070f1e; border-radius:8px; border:1px solid #0e2040;'>

<h3 style='color:#00e5ff;'>Why 30 Seconds?</h3>

A 30-second window balances:

• Physiological responsiveness  
• Statistical stability  
• Emotional state resolution  

It is long enough to capture autonomic responses,
yet short enough to preserve state transitions.

</div>
""", unsafe_allow_html=True)


st.markdown("""
<hr style='margin-top:50px; margin-bottom:50px; border: none; height:1px; background: linear-gradient(90deg, transparent, #0e2040, transparent);'>
""", unsafe_allow_html=True)
# =====================================================
# TITLE
# =====================================================

st.title("Exploratory Data Analysis")

# =====================================================
# 1️⃣ DATASET STRUCTURE
# =====================================================

st.header("1. Dataset Structure")

col1, col2, col3 = st.columns(3)
col1.metric("Samples", "2,233")
col2.metric("Total Columns", "36")
col3.metric("Physiological Features", "34")

st.markdown("""
Each row represents a **30-second physiological window**, converted from raw signals into statistical summaries suitable for machine learning.

This preserves short-term physiological dynamics while enabling structured modeling.
""")

st.divider()

# =====================================================
# 2️⃣ CLASS DISTRIBUTION
# =====================================================

st.header("2. Class Distribution")

fig, ax = plt.subplots(figsize=(6,4))
df["label"].value_counts().sort_index().plot(
    kind="bar",
    ax=ax,
    color=["#00e5ff","#ff4f4f","#69ff47"]
)

ax.set_xticklabels(["Baseline","Stress","Amusement"], rotation=0)
ax.set_facecolor("#050b14")
fig.patch.set_facecolor("#050b14")

ax.tick_params(colors="#c8d8e8")
ax.xaxis.label.set_color("#c8d8e8")
ax.yaxis.label.set_color("#c8d8e8")
for spine in ax.spines.values():
    spine.set_edgecolor("#4a7090")

st.pyplot(fig)

st.markdown("""
Baseline dominates (~59%), followed by Stress (~26%) and Amusement (~15%).

This imbalance may bias model predictions and reinforces the need for careful validation and subject-based splitting.
""")

st.divider()

# =====================================================
# 3️⃣ FEATURE FAMILIES
# =====================================================

st.header("3. Physiological Feature Families")

with st.expander("Electrodermal Activity (EDA)"):
    st.markdown("""
EDA reflects **sympathetic nervous system activation**.

• Phasic → rapid arousal bursts  
• Tonic → baseline activation  

It is the strongest direct indicator of emotional intensity.
""")

with st.expander("Blood Volume Pulse (BVP)"):
    st.markdown("""
BVP reflects cardiovascular dynamics.

Stress increases heart rate and vascular activation, captured through BVP features.
""")

with st.expander("Skin Temperature (TEMP)"):
    st.markdown("""
Temperature reflects peripheral blood flow regulation under autonomic control.
""")

with st.expander("Respiration (RESP)"):
    st.markdown("""
Respiratory variability changes during stress and emotional shifts.
""")

with st.expander("Movement (ACC)"):
    st.markdown("""
Movement intensity helps contextualize physiological changes.
""")

st.divider()

# =====================================================
# 4️⃣ DISTRIBUTION & SKEWNESS
# =====================================================

st.header("4. Distribution & Skewness")

fig, ax = plt.subplots(figsize=(6,4))
sns.histplot(df["EDA_smna_max"], bins=50, color="#00e5ff", ax=ax)

ax.set_facecolor("#050b14")
fig.patch.set_facecolor("#050b14")
ax.tick_params(colors="#c8d8e8")
ax.xaxis.label.set_color("#c8d8e8")
ax.yaxis.label.set_color("#c8d8e8")
for spine in ax.spines.values():
    spine.set_edgecolor("#4a7090")

st.pyplot(fig)

skew_values = df.skew(numeric_only=True).sort_values(ascending=False).head(8)
st.dataframe(skew_values)

st.markdown("""
Multiple EDA features show extreme positive skew (>20).

Physiologically, sympathetic activation is **burst-driven**:
most windows show low activity, while few contain sharp peaks.

This heavy right-tail behavior is biologically meaningful, not statistical noise.
""")

st.divider()


# =====================================================
# MAXIMIZED SKEWNESS VISUALIZATION
# =====================================================

st.subheader("Maximized Skewness Visualization")

col1, col2 = st.columns(2)

# --- Normal Scale ---
with col1:
    fig1, ax1 = plt.subplots(figsize=(5,4))
    sns.histplot(df["EDA_smna_max"], bins=50, color="#00e5ff", ax=ax1)

    ax1.set_title("Normal Scale")
    ax1.set_facecolor("#050b14")
    fig1.patch.set_facecolor("#050b14")

    ax1.tick_params(colors="#c8d8e8")
    ax1.xaxis.label.set_color("#c8d8e8")
    ax1.yaxis.label.set_color("#c8d8e8")
    ax1.title.set_color("#00e5ff")

    for spine in ax1.spines.values():
        spine.set_edgecolor("#4a7090")

    st.pyplot(fig1)


# --- Log Scale ---
with col2:
    fig2, ax2 = plt.subplots(figsize=(5,4))
    sns.histplot(df["EDA_smna_max"], bins=50, color="#ff4f4f", ax=ax2)

    ax2.set_yscale("log")
    ax2.set_title("Log Scale (Reveals Extreme Tail)")
    ax2.set_facecolor("#050b14")
    fig2.patch.set_facecolor("#050b14")

    ax2.tick_params(colors="#c8d8e8")
    ax2.xaxis.label.set_color("#c8d8e8")
    ax2.yaxis.label.set_color("#c8d8e8")
    ax2.title.set_color("#00e5ff")

    for spine in ax2.spines.values():
        spine.set_edgecolor("#4a7090")

    st.pyplot(fig2)

st.markdown("""
The log-scale visualization reveals how few extreme sympathetic bursts dominate the right tail.

This confirms that EDA behavior is **burst-driven**, producing rare but powerful spikes — 
a physiologically realistic pattern of autonomic activation.
""")
# =====================================================
# 5️⃣ CORRELATION ANALYSIS
# =====================================================
# =====================================================
# 5️⃣ CORRELATION ANALYSIS
# =====================================================

st.header("5. Correlation Analysis")

fig, ax = plt.subplots(figsize=(8,6))

heatmap = sns.heatmap(
    df.corr(numeric_only=True),
    cmap="coolwarm",
    ax=ax,
    cbar_kws={"shrink": 0.6},
    linewidths=0.2,
    linecolor="#0e2040"
)

# Dark theme fixes
ax.set_facecolor("#050b14")
fig.patch.set_facecolor("#050b14")

# Make tick labels visible
ax.tick_params(colors="#c8d8e8", labelsize=7)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right", color="#c8d8e8")
ax.set_yticklabels(ax.get_yticklabels(), rotation=0, color="#c8d8e8")

# Style spines
for spine in ax.spines.values():
    spine.set_edgecolor("#4a7090")

# Fix colorbar text visibility
cbar = heatmap.collections[0].colorbar
cbar.ax.yaxis.set_tick_params(color="#c8d8e8")
plt.setp(cbar.ax.get_yticklabels(), color="#c8d8e8")
cbar.outline.set_edgecolor("#4a7090")

st.pyplot(fig)

st.markdown("""
Strong correlation clusters are visible among EDA-derived features, 
indicating multiple statistical summaries of the same sympathetic activation process.

Removing highly correlated features reduces redundancy and improves model generalization.
""")

# =====================================================
# 6️⃣ FEATURE BEHAVIOR BY CLASS (INTERACTIVE)
# =====================================================
# =====================================================
# 6️⃣ FEATURE BEHAVIOR BY CLASS
# =====================================================

st.header("6. Feature Behavior by Class")

feature_groups = {
    "Electrodermal Activity (EDA)": [
        "EDA_mean","EDA_std","EDA_min","EDA_max",
        "EDA_phasic_mean","EDA_phasic_std","EDA_phasic_min","EDA_phasic_max",
        "EDA_smna_mean","EDA_smna_std","EDA_smna_min","EDA_smna_max",
        "EDA_tonic_mean","EDA_tonic_std","EDA_tonic_min","EDA_tonic_max"
    ],
    "Blood Volume Pulse (BVP)": [
        "BVP_mean","BVP_std","BVP_min","BVP_max","BVP_peak_freq"
    ],
    "Skin Temperature (TEMP)": [
        "TEMP_mean","TEMP_std","TEMP_min","TEMP_max","TEMP_slope"
    ],
    "Respiration (RESP)": [
        "Resp_mean","Resp_std","Resp_min","Resp_max"
    ],
    "Movement (ACC)": [
        "net_acc_mean","net_acc_std","net_acc_min","net_acc_max"
    ]
}

selected_group = st.selectbox(
    "Select Physiological Feature Family:",
    list(feature_groups.keys())
)

features = feature_groups[selected_group]

cols = 2
rows = (len(features) + 1) // 2

fig, axes = plt.subplots(rows, cols, figsize=(10, rows * 3))
fig.patch.set_facecolor("#050b14")

axes = axes.flatten()

for i, col in enumerate(features):
    ax = axes[i]
    
    sns.boxplot(
        x="label",
        y=col,
        data=df,
        ax=ax,
        width=0.5,
        fliersize=2,
        boxprops=dict(facecolor="#00e5ff", alpha=0.6),
        medianprops=dict(color="#ff4f4f"),
        whiskerprops=dict(color="#c8d8e8"),
        capprops=dict(color="#c8d8e8")
    )

    ax.set_facecolor("#050b14")
    ax.set_title(col, color="#00e5ff", fontsize=9)

    ax.tick_params(colors="#c8d8e8")
    ax.xaxis.label.set_color("#c8d8e8")
    ax.yaxis.label.set_color("#c8d8e8")

    for spine in ax.spines.values():
        spine.set_edgecolor("#4a7090")

    ax.grid(alpha=0.12, color="#00e5ff")

# Remove unused axes if odd number
for j in range(len(features), len(axes)):
    fig.delaxes(axes[j])

plt.tight_layout()
st.pyplot(fig)

st.markdown("""
Patterns vary across modalities.

EDA features show strongest variability across classes.  
BVP reflects cardiovascular differentiation.  
Temperature and respiration show moderate separation.  
Movement contributes minimally.

Stress detection depends on multi-modal interaction rather than a single dominant signal.
""")
# =====================================================
# 7️⃣ OVERALL MEDICAL INSIGHT
# =====================================================

st.header("7. Overall Medical Insight")

st.markdown("""
This dataset does not show stress as the highest electrodermal state.
Instead:
            
•⁠  ⁠Amusement produces the strongest electrodermal bursts.
            
•⁠  ⁠Stress produces the strongest cardiovascular response.
            
•⁠  ⁠Physiological stress response in this protocol is multi-modal.
            
Therefore, classification requires:
            
•⁠  ⁠Integration of EDA and cardiovascular features.
            
•⁠  ⁠Nonlinear modeling to capture interactions.
            
The EDA reveals that stress detection is not based on a single dominant feature but on combined physiological dynamics.
""")

st.divider()

# =====================================================
# 8️⃣ FEATURE ENGINEERING
# =====================================================

st.header("8. Feature Engineering")

st.markdown("""
<div style='text-align:center; margin-top:30px; margin-bottom:30px;'>

<h3 style='color:#00e5ff;'>Goal</h3>
<p style='font-size:18px;'>
Prevent subject leakage and reduce model overfitting.
</p>

</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; font-size:16px;'>

1️⃣ Detect multicollinearity  
2️⃣ Remove highly correlated features  
3️⃣ Apply subject-based train/test split  
4️⃣ Move scaling into individual model pipelines  
5️⃣ Prepare final dataset  

</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style='text-align:center; margin-top:20px; color:#4a7090;'>

These steps ensure the model learns physiological patterns
rather than memorizing subject-specific signatures.

</div>
""", unsafe_allow_html=True)