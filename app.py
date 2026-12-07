"""
AI-Based Water Pollution and Quality Detection System — Web App
================================================================
Umair — BS Software Engineering

Run it (one step at a time):
  1. pip install -r requirements.txt
  2. streamlit run app.py
  3. Open the localhost link shown in the terminal
     (usually http://localhost:8501)

No internet and no Kaggle login are needed to run it — the CSV files
are already in datasets/. The app trains the same Random Forest models
as water_pollution_detection.py (same data, same cleaning, same
features, same 80/20 split, seed 42) and shows the real results
from results.csv. Nothing here is guessed.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))

from water_pollution_detection import (  # noqa: E402
    RANDOM_STATE,
    WQI_BINS,
    WQI_LABELS,
    compute_wqi,
    load_domain_a,
    load_domain_b,
    prepare_domain_a,
    prepare_domain_b,
)

# ---------------------------------------------------------------------------
# Train the models once, then keep them in memory (fast after first load)
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Training the models — please wait a few seconds...")
def train_models():
    # Domain A — drinking water safety
    df_a = load_domain_a()
    xa, ya = prepare_domain_a(df_a.copy())
    xa_train, _, ya_train, _ = train_test_split(
        xa, ya, test_size=0.20, random_state=RANDOM_STATE, stratify=ya
    )
    rf_a = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200, random_state=RANDOM_STATE,
                    class_weight="balanced", n_jobs=-1,
                ),
            ),
        ]
    )
    rf_a.fit(xa_train, ya_train)

    # Domain B — river water / WQI
    df_b = load_domain_b()
    xb, yb, wqi_b, classes_b = prepare_domain_b(df_b.copy())
    xb_train, _, yb_train, _ = train_test_split(
        xb, yb, test_size=0.20, random_state=RANDOM_STATE, stratify=yb
    )
    rf_b = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestClassifier(
                    n_estimators=200, random_state=RANDOM_STATE,
                    class_weight="balanced", n_jobs=-1,
                ),
            ),
        ]
    )
    rf_b.fit(xb_train, yb_train)
    _, _, wqi_train, _ = train_test_split(
        xb, wqi_b, test_size=0.20, random_state=RANDOM_STATE
    )
    rf_b_reg = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
                ),
            ),
        ]
    )
    rf_b_reg.fit(xb_train, wqi_train)

    results = pd.read_csv(BASE / "results.csv")
    return {
        "xa": xa, "ya": ya, "rf_a": rf_a,
        "xb": xb, "yb": yb, "rf_b": rf_b, "rf_b_reg": rf_b_reg,
        "classes_b": classes_b, "results": results,
    }


# Raw Domain A columns (the 20 measurements a user can type in).
# The 3 engineered features are calculated by the app itself.
A_RAW = [
    "aluminium", "ammonia", "arsenic", "barium", "cadmium", "chloramine",
    "chromium", "copper", "flouride", "bacteria", "viruses", "lead",
    "nitrates", "nitrites", "mercury", "perchlorate", "radium",
    "selenium", "silver", "uranium",
]
A_LABELS = {
    "aluminium": "Aluminium", "ammonia": "Ammonia", "arsenic": "Arsenic",
    "barium": "Barium", "cadmium": "Cadmium", "chloramine": "Chloramine",
    "chromium": "Chromium", "copper": "Copper", "flouride": "Fluoride",
    "bacteria": "Bacteria", "viruses": "Viruses", "lead": "Lead",
    "nitrates": "Nitrates", "nitrites": "Nitrites", "mercury": "Mercury",
    "perchlorate": "Perchlorate", "radium": "Radium",
    "selenium": "Selenium", "silver": "Silver", "uranium": "Uranium",
}
# Domain B inputs shown to the user (YEAR is fixed at the median, 2011).
B_INPUTS = ["TEMP", "DO", "PH", "COND", "BOD", "NITRATE", "FECAL", "TOTAL_COLIFORM"]
B_LABELS = {
    "TEMP": "Water temperature (°C)",
    "DO": "Dissolved oxygen — DO (mg/L)",
    "PH": "pH",
    "COND": "Conductivity (µmhos/cm)",
    "BOD": "BOD — biochemical oxygen demand (mg/L)",
    "NITRATE": "Nitrate + Nitrite (mg/L)",
    "FECAL": "Fecal coliform (MPN/100 ml)",
    "TOTAL_COLIFORM": "Total coliform (MPN/100 ml)",
}
WQI_COLOUR = {
    "Excellent": "green", "Good": "blue", "Poor": "orange",
    "Very Poor": "red", "Unfit": "red",
}
# Gradient (start, end) for each WQI class card.
WQI_GRADIENT = {
    "Excellent": ("#059669", "#22c55e"),
    "Good": ("#0b5fa5", "#00b4a2"),
    "Poor": ("#d97706", "#f97316"),
    "Very Poor": ("#b91c1c", "#ef4444"),
    "Unfit": ("#7f1d1d", "#dc2626"),
}


def wqi_class_from_value(value):
    """Same bins as the main program: <50 Excellent, 50-100 Good,
    100-200 Poor, 200-300 Very Poor, over 300 Unfit."""
    for label, lo, hi in zip(
        WQI_LABELS, WQI_BINS[:-1], WQI_BINS[1:]
    ):
        if lo < value <= hi:
            return label
    return "Unfit"


def build_a_row(models, values):
    """Turn the 20 typed values into the 23 features the model expects."""
    row = dict(values)
    row["heavy_metals_total"] = (
        row["lead"] + row["mercury"] + row["cadmium"] + row["arsenic"]
    )
    row["nitrogen_total"] = row["nitrates"] + row["nitrites"]
    row["germs_total"] = row["bacteria"] + row["viruses"]
    xa = models["xa"]
    df = pd.DataFrame([row])[list(xa.columns)]
    # Clip to the range the model was trained on, so one wild number
    # cannot break the prediction.
    for col in df.columns:
        df[col] = df[col].clip(xa[col].min(), xa[col].max())
    return df


def build_b_row(models, values):
    """Turn the 8 typed values into the 12 features the model expects."""
    row = dict(values)
    row["YEAR"] = 2011.0  # median year in the data; not a water measurement
    row["fecal_log"] = np.log1p(max(row["FECAL"], 0))
    row["total_coliform_log"] = np.log1p(max(row["TOTAL_COLIFORM"], 0))
    row["bod_do_ratio"] = (
        row["BOD"] / row["DO"] if row["DO"] > 0 else 0.0
    )
    xb = models["xb"]
    df = pd.DataFrame([row])[list(xb.columns)]
    for col in df.columns:
        df[col] = df[col].clip(xb[col].min(), xb[col].max())
    return df


def show_image(name, caption):
    path = BASE / "figures" / name
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.info(f"Graph not found: {name}")


# ---------------------------------------------------------------------------
# VIP design — custom CSS (design only, no model or number changes)
# ---------------------------------------------------------------------------

VIP_CSS = """
<style>
/* Page background + font */
.stApp {
    background: linear-gradient(180deg, #eef6fb 0%, #f8fbfc 45%, #ffffff 100%);
    font-family: 'Segoe UI', Arial, Helvetica, sans-serif;
}
[data-testid="stSidebar"] { display: none; }
[data-testid="collapsedControl"] { display: none; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.2rem; max-width: 1100px; }

/* Hero banner */
.hero {
    background: linear-gradient(135deg, #0b3b6e 0%, #0b5fa5 45%, #00b4a2 100%);
    border-radius: 22px;
    padding: 30px 32px 26px 32px;
    color: #ffffff;
    box-shadow: 0 12px 30px rgba(11, 95, 165, 0.35);
    margin-bottom: 18px;
}
.hero h1 { color: #ffffff; font-size: 2.1rem; line-height: 1.2; margin: 0 0 8px 0; }
.hero p { color: #d9f2ef; font-size: 1.05rem; margin: 0; }
.hero .badge {
    display: inline-block; background: rgba(255,255,255,0.18);
    border: 1px solid rgba(255,255,255,0.45); color: #ffffff;
    border-radius: 999px; padding: 4px 12px; font-size: 0.82rem;
    font-weight: 700; margin-bottom: 12px;
}
.hero .gold { color: #ffd166; }

/* Stat cards */
.stat-card {
    background: #ffffff; border-radius: 16px; padding: 18px 14px;
    text-align: center; box-shadow: 0 6px 18px rgba(11, 59, 110, 0.10);
    border-top: 5px solid #00b4a2; border-left: 1px solid #e6eef5;
    border-right: 1px solid #e6eef5; border-bottom: 1px solid #e6eef5;
}
.stat-card.gold { border-top-color: #f59e0b; }
.stat-value { font-size: 2rem; font-weight: 800; color: #0b5fa5; line-height: 1.1; }
.stat-label { font-size: 0.9rem; color: #5b6b7a; font-weight: 600; margin-top: 4px; }

/* Current page pill */
.page-pill {
    display: inline-block;
    background: linear-gradient(135deg, #f59e0b, #f97316);
    color: #ffffff; font-weight: 800; border-radius: 999px;
    padding: 6px 18px; margin: 6px 0 14px 0;
    box-shadow: 0 4px 12px rgba(245, 158, 11, 0.45);
}

/* Section headings */
.vip-h2 {
    color: #0b3b6e; font-size: 1.5rem; font-weight: 800;
    border-left: 6px solid #00b4a2; padding-left: 12px; margin: 10px 0 8px 0;
}
.vip-h3 { color: #0b5fa5; font-size: 1.15rem; font-weight: 700; margin: 14px 0 6px 0; }
.vip-note { color: #5b6b7a; font-size: 0.95rem; }

/* VIP pill buttons — every Streamlit button becomes a pill */
div[data-testid="stButton"] > button {
    border-radius: 999px !important;
    padding: 12px 18px !important;
    font-weight: 800 !important;
    font-size: 0.98rem !important;
    border: 2px solid #0b5fa5 !important;
    background: #ffffff !important;
    color: #0b5fa5 !important;
    box-shadow: 0 4px 12px rgba(11, 95, 165, 0.15) !important;
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}
div[data-testid="stButton"] > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 18px rgba(11, 95, 165, 0.28) !important;
    background: #e0f2fe !important;
}
/* Active / primary button = gradient blue-teal with gold glow */
div[data-testid="stButton"] > button[kind="primary"] {
    background: linear-gradient(135deg, #0b5fa5, #00b4a2) !important;
    color: #ffffff !important;
    border: 2px solid #f59e0b !important;
    box-shadow: 0 8px 20px rgba(0, 180, 162, 0.45) !important;
}
div[data-testid="stButton"] > button[kind="primary"]:hover {
    background: linear-gradient(135deg, #0b3b6e, #009688) !important;
}

/* Result cards */
.result-card {
    border-radius: 18px; padding: 24px 26px; color: #ffffff;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.20); margin: 14px 0;
    text-align: center;
}
.result-card.safe { background: linear-gradient(135deg, #059669, #22c55e); }
.result-card.danger { background: linear-gradient(135deg, #b91c1c, #ef4444); }
.result-card h2 { color: #ffffff; margin: 0 0 6px 0; font-size: 1.7rem; }
.result-card p { color: #f0fdf4; margin: 0; font-size: 1rem; }
.result-card .big { font-size: 2.4rem; font-weight: 800; }

/* Inputs + tables */
div[data-testid="stNumberInput"] input, div[data-testid="stTextInput"] input {
    border-radius: 10px !important;
}
div[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; }
</style>
"""

# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="AI-Based Water Pollution and Quality Detection System",
    layout="wide",
)
st.markdown(VIP_CSS, unsafe_allow_html=True)

if "page" not in st.session_state:
    st.session_state.page = "Home"

# Hero banner
st.markdown(
    """
    <div class="hero">
        <span class="badge">💧 AI PROJECT &nbsp;•&nbsp; KAGGLE DATA &nbsp;•&nbsp; PYTHON</span>
        <h1>AI-Based Water Pollution<br>and Quality Detection System</h1>
        <p>Machine learning checks water quality fast, from simple measurements.
        Two domains: drinking water safety, and river water quality (WQI).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Stat cards
sc1, sc2, sc3 = st.columns(3)
with sc1:
    st.markdown(
        '<div class="stat-card"><div class="stat-value">95.75%</div>'
        '<div class="stat-label">Domain A — Best Accuracy<br>Random Forest</div></div>',
        unsafe_allow_html=True,
    )
with sc2:
    st.markdown(
        '<div class="stat-card"><div class="stat-value">95.25%</div>'
        '<div class="stat-label">Domain B — Best Accuracy<br>Random Forest / MLP</div></div>',
        unsafe_allow_html=True,
    )
with sc3:
    st.markdown(
        '<div class="stat-card gold"><div class="stat-value">9,890</div>'
        '<div class="stat-label">Total Rows Used<br>7,996 + 1,894</div></div>',
        unsafe_allow_html=True,
    )

# --- VIP button navigation (replaces the plain tabs) -----------------------
st.markdown("### Choose a section", unsafe_allow_html=True)
nav_cols = st.columns(4)
NAV = [
    ("Home", "🏠 Home"),
    ("Domain A", "💧 Domain A — Drinking Water"),
    ("Domain B", "🌊 Domain B — River Water / WQI"),
    ("Results", "📊 Results & Graphs"),
]
for col, (page_name, label) in zip(nav_cols, NAV):
    with col:
        if st.button(
            label,
            key=f"nav_{page_name}",
            type="primary" if st.session_state.page == page_name else "secondary",
            use_container_width=True,
        ):
            st.session_state.page = page_name
            st.rerun()

st.markdown(
    f'<div class="page-pill">✦ You are here: {st.session_state.page} ✦</div>',
    unsafe_allow_html=True,
)

models = train_models()
xa, ya = models["xa"], models["ya"]
xb = models["xb"]
results = models["results"]
a_median = xa[A_RAW].median()
a_max = xa[A_RAW].quantile(0.99)
b_median = xb[B_INPUTS].median()

# Default values for the input boxes (medians from the real data).
for col in A_RAW:
    st.session_state.setdefault(f"a_{col}", float(a_median[col]))
for col in B_INPUTS:
    st.session_state.setdefault(f"b_{col}", float(b_median[col]))

page = st.session_state.page

# --- Home ------------------------------------------------------------------
if page == "Home":
    st.markdown('<div class="vip-h2">What this system does</div>', unsafe_allow_html=True)
    with st.container(border=True):
        st.write(
            "**Domain A — Drinking Water Safety:** 20 chemical measurements "
            "decide if a water sample is safe to drink (Safe / Not Safe). "
            "Data: Kaggle `mssmartypants/water-quality`, 7,996 usable rows. "
            "Only 11.4% of the samples are safe, so the model has to be careful."
        )
        st.write(
            "**Domain B — River Water Quality (WQI):** 8 river measurements "
            "give a Water Quality Index number and a class — Excellent, Good, "
            "Poor or Very Poor. Data: Kaggle `anbarivan/indian-water-quality-data` "
            "(Indian rivers, 2005–2014), 1,894 usable rows."
        )
        st.write(
            "**How to use it:** press the **Domain A** button to check drinking water, "
            "or the **Domain B** button to check river water. Change the values, press "
            "Predict, and read the result. The **Results & Graphs** button has every "
            "model's accuracy and all the graphs."
        )
    st.markdown('<div class="vip-h2">Workflow</div>', unsafe_allow_html=True)
    show_image("workflow.png", "Dataset → Preprocessing → Feature Engineering → Algorithms → Evaluation → Testing")
    st.markdown(
        '<div class="vip-h2">Accuracy summary (from results.csv — real run, not guessed)</div>',
        unsafe_allow_html=True,
    )
    summary = results[
        results["domain"].isin(["A_drinking_water", "B_river_pollution"])
    ][["domain", "model", "accuracy", "precision", "recall", "f1_score"]]
    st.dataframe(summary, use_container_width=True)

# --- Domain A ---------------------------------------------------------------
elif page == "Domain A":
    st.markdown(
        '<div class="vip-h2">Domain A — Is this drinking water safe?</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="vip-note">Type the chemical values below, then press Predict. '
        "The boxes start with the median values from the real data. "
        "You can also try a real sample from the dataset.</p>",
        unsafe_allow_html=True,
    )
    b1, b2, b3 = st.columns(3)
    if b1.button("Try a real SAFE sample"):
        row = xa[ya == 1].iloc[0]
        for col in A_RAW:
            st.session_state[f"a_{col}"] = float(row[col])
        st.rerun()
    if b2.button("Try a real NOT-SAFE sample"):
        row = xa[ya == 0].iloc[0]
        for col in A_RAW:
            st.session_state[f"a_{col}"] = float(row[col])
        st.rerun()
    if b3.button("Reset to median values"):
        for col in A_RAW:
            st.session_state[f"a_{col}"] = float(a_median[col])
        st.rerun()

    with st.container(border=True):
        col_left, col_right = st.columns(2)
        for i, col in enumerate(A_RAW):
            target = col_left if i % 2 == 0 else col_right
            top = float(a_max[col]) * 1.5 if a_max[col] > 0 else 1.0
            step = max(round(top / 100, 4), 0.001)
            target.number_input(
                A_LABELS[col], min_value=0.0, max_value=top,
                step=step, key=f"a_{col}",
                format="%.4f",
            )

    if st.button("Predict — is it safe?", key="predict_a", type="primary", use_container_width=True):
        values = {col: float(st.session_state[f"a_{col}"]) for col in A_RAW}
        try:
            row_df = build_a_row(models, values)
            pred = int(models["rf_a"].predict(row_df)[0])
            proba = models["rf_a"].predict_proba(row_df)[0]
            confidence = float(proba[pred]) * 100
            if pred == 1:
                st.markdown(
                    f'<div class="result-card safe"><h2>✅ SAFE to drink</h2>'
                    f'<p>The model says Safe (confidence {confidence:.1f}%).</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="result-card danger"><h2>❌ NOT SAFE to drink</h2>'
                    f'<p>The model says Not Safe (confidence {confidence:.1f}%).</p></div>',
                    unsafe_allow_html=True,
                )
            st.write(
                f"Model: Random Forest, accuracy 95.75% on the test set "
                f"(1,600 samples). Probability Safe: {proba[1] * 100:.1f}%, "
                f"Not Safe: {proba[0] * 100:.1f}%."
            )
            st.write(
                "Engineered features used by the model: "
                f"heavy metals total = {row_df['heavy_metals_total'].iloc[0]:.3f}, "
                f"nitrogen total = {row_df['nitrogen_total'].iloc[0]:.2f}, "
                f"germs total = {row_df['germs_total'].iloc[0]:.3f}."
            )
        except Exception as exc:  # never crash the page on a bad input
            st.error(f"Could not predict. Please check the values. ({exc})")

# --- Domain B ---------------------------------------------------------------
elif page == "Domain B":
    st.markdown(
        '<div class="vip-h2">Domain B — River water quality (WQI)</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="vip-note">Type the river measurements below, then press Predict. '
        "The app gives the WQI number and the class: Excellent, Good, "
        "Poor or Very Poor. The boxes start with the median river sample.</p>",
        unsafe_allow_html=True,
    )
    b1, b2 = st.columns(2)
    if b1.button("Try a real river sample (median)"):
        for col in B_INPUTS:
            st.session_state[f"b_{col}"] = float(b_median[col])
        st.rerun()
    if b2.button("Reset to median values", key="reset_b"):
        for col in B_INPUTS:
            st.session_state[f"b_{col}"] = float(b_median[col])
        st.rerun()

    with st.container(border=True):
        st.slider("pH", 0.0, 14.0, step=0.1, key="b_PH")
        st.slider("Dissolved oxygen — DO (mg/L)", 0.0, 15.0, step=0.1, key="b_DO")
        st.slider("Water temperature (°C)", 0.0, 40.0, step=0.5, key="b_TEMP")
        st.slider("BOD — biochemical oxygen demand (mg/L)", 0.0, 100.0,
                  step=0.5, key="b_BOD")
        st.number_input("Conductivity (µmhos/cm)", min_value=0.0,
                        max_value=50000.0, step=10.0, key="b_COND")
        st.number_input("Nitrate + Nitrite (mg/L)", min_value=0.0,
                        max_value=50.0, step=0.1, key="b_NITRATE")
        st.number_input("Fecal coliform (MPN/100 ml)", min_value=0.0,
                        max_value=1000000.0, step=10.0, key="b_FECAL")
        st.number_input("Total coliform (MPN/100 ml)", min_value=0.0,
                        max_value=1000000.0, step=10.0, key="b_TOTAL_COLIFORM")

    if st.button("Predict — WQI and class", key="predict_b", type="primary", use_container_width=True):
        values = {col: float(st.session_state[f"b_{col}"]) for col in B_INPUTS}
        try:
            # WQI number, by the standard formula used in the main program.
            wqi_df = pd.DataFrame([{
                "PH": values["PH"], "DO": values["DO"], "BOD": values["BOD"],
                "COND": values["COND"], "NITRATE": values["NITRATE"],
                "FECAL": values["FECAL"],
            }])
            wqi_value = float(compute_wqi(wqi_df).iloc[0])
            wqi_class = wqi_class_from_value(wqi_value)
            # AI model check, same models as the main program.
            row_df = build_b_row(models, values)
            ai_class = str(models["rf_b"].predict(row_df)[0])
            ai_wqi = float(models["rf_b_reg"].predict(row_df)[0])
            g1, g2 = WQI_GRADIENT.get(wqi_class, ("#0b5fa5", "#00b4a2"))
            st.markdown(
                f'<div class="result-card" style="background: linear-gradient(135deg, {g1}, {g2});">'
                f'<div class="big">WQI = {wqi_value:.1f}</div>'
                f'<h2>{wqi_class}</h2>'
                f'<p>Excellent &lt; 50 &nbsp;•&nbsp; Good 50–100 &nbsp;•&nbsp; Poor 100–200 '
                f'&nbsp;•&nbsp; Very Poor 200–300 &nbsp;•&nbsp; Unfit &gt; 300</p></div>',
                unsafe_allow_html=True,
            )
            st.write(
                f"AI model check: Random Forest classifier says **{ai_class}**, "
                f"and the Random Forest regressor predicts WQI {ai_wqi:.1f}. "
                f"(Classifier accuracy 95.25% on the test set, 379 samples; "
                f"regressor R² 0.9970.)"
            )
            if ai_class == wqi_class:
                st.success("The AI model agrees with the WQI formula.")
            else:
                st.warning(
                    "The AI model and the WQI formula disagree on this "
                    "sample — trust the WQI number above, it is calculated "
                    "directly from your values."
                )
        except Exception as exc:
            st.error(f"Could not predict. Please check the values. ({exc})")

# --- Results & Graphs --------------------------------------------------------
elif page == "Results":
    st.markdown('<div class="vip-h2">Results — both domains</div>', unsafe_allow_html=True)
    st.write("All numbers are from results.csv, the real run of the main program.")
    st.markdown('<div class="vip-h3">Domain A — Drinking water safety (test set: 1,600 samples)</div>', unsafe_allow_html=True)
    st.dataframe(
        results[results["domain"] == "A_drinking_water"][
            ["model", "accuracy", "precision", "recall", "f1_score"]
        ],
        use_container_width=True,
    )
    st.markdown('<div class="vip-h3">Domain B — River water / WQI class (test set: 379 samples)</div>', unsafe_allow_html=True)
    st.dataframe(
        results[results["domain"] == "B_river_pollution"][
            ["model", "accuracy", "precision", "recall", "f1_score"]
        ],
        use_container_width=True,
    )
    st.markdown('<div class="vip-h3">Domain B — WQI number (regression)</div>', unsafe_allow_html=True)
    st.dataframe(
        results[results["domain"] == "B_river_pollution_regression"][
            ["model", "r2", "rmse", "mae"]
        ],
        use_container_width=True,
    )
    st.markdown('<div class="vip-h2">Accuracy comparison</div>', unsafe_allow_html=True)
    show_image("accuracy_comparison_A.png", "Domain A — accuracy per model")
    show_image("accuracy_comparison_B.png", "Domain B — accuracy per model")
    st.markdown('<div class="vip-h2">Confusion matrices</div>', unsafe_allow_html=True)
    show_image("cm_A_drinking_water.png", "Domain A — confusion matrices, all models")
    show_image("cm_B_river_pollution.png", "Domain B — confusion matrices, all models")
    st.markdown('<div class="vip-h2">Most important features (Random Forest)</div>', unsafe_allow_html=True)
    show_image("rf_importance_A_drinking_water.png", "Domain A — top 10 features")
    show_image("rf_importance_B_river_pollution.png", "Domain B — top 10 features")
    st.markdown('<div class="vip-h2">EDA graphs</div>', unsafe_allow_html=True)
    with st.expander("Domain A — pie, box, scatter, bar"):
        show_image("eda_A_pie_is_safe.png", "Domain A — Safe vs Not Safe")
        show_image("eda_A_box_heavy_metals.png", "Domain A — heavy metals")
        show_image("eda_A_scatter_nitrates.png", "Domain A — nitrates vs nitrites")
        show_image("eda_A_bar_means.png", "Domain A — mean levels, safe vs not safe")
    with st.expander("Domain B — bar, pie, scatter, box"):
        show_image("eda_B_bar_wqi_class.png", "Domain B — samples per WQI class")
        show_image("eda_B_pie_state.png", "Domain B — samples per state")
        show_image("eda_B_scatter_do_bod.png", "Domain B — DO vs BOD")
        show_image("eda_B_box_wqi.png", "Domain B — WQI per class")
