"""
AI-Based Water Pollution and Quality Detection System
=====================================================
Umair — BS Software Engineering
University project following the whiteboard workflow:

    Dataset -> Preprocessing -> Feature Engineering -> Algorithms
              -> Evaluation -> Testing

TWO DOMAINS (Kaggle, each under the 15,000-row cap, 30,000 total):
  Domain A — Drinking Water Quality / Safety (tabular, binary)
      Kaggle: mssmartypants/water-quality
      https://www.kaggle.com/datasets/mssmartypants/water-quality
      File: datasets/water_quality_drinking.csv
      Rows: 7,999 raw -> 7,996 usable (3 '#NUM!' rows dropped)
      Target: is_safe  (1 = safe, 0 = not safe)
  Domain B — River Water Quality, India (tabular, WQI classes + WQI value)
      Kaggle: anbarivan/indian-water-quality-data
      https://www.kaggle.com/datasets/anbarivan/indian-water-quality-data
      File: datasets/indian_river_water_quality.csv
      Rows: 1,991 raw -> 1,894 usable (97 rows dropped: pH outside 0-14
      or missing — pH cannot be outside 0-14 in real water)
      Target: WQI class, computed with the standard weighted-arithmetic
      Water Quality Index (see compute_wqi below). Classes:
      Excellent (WQI<50), Good (50-100), Poor (100-200),
      Very Poor (200-300). No sample reached Unfit (>300).
      TOTAL usable rows: 7,996 + 1,894 = 9,890 (cap was 30,000).

Models run here (all on CPU, no GPU needed):
  ML: Logistic Regression, KNN, Naive Bayes, Decision Tree, Random Forest
  DL: MLP (a small feed-forward neural network — the CPU-friendly
      deep-learning model for tabular data)
  Regression (Domain B only): Linear Regression + Random Forest
      Regressor predicting the WQI value (R2 / RMSE / MAE).
  NOT run on tabular data, and why (see the report):
  LSTM / BiLSTM / RNN / GRNN need ordered sequences; these tables have
  no time sequence per sample. BERT / mBERT / XLM-RoBERTa are text
  transformers; water numbers are not text, so TF-IDF / Word2Vec /
  embeddings do not apply here. VGG16 / Vision Transformer belong to
  the image branch only — see image_branch.py.

HOW TO RUN (one step at a time):
  1. pip install -r requirements.txt
  2. python water_pollution_detection.py
  Results go to results.csv and figures/ in this same folder.
"""

import time
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # no screen needed — saves PNG files instead
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parent
DATA = BASE / "datasets"
FIG = BASE / "figures"
FIG.mkdir(exist_ok=True)
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# STEP 1 — LOAD DATASETS
# ---------------------------------------------------------------------------


def load_domain_a():
    """Drinking water safety. Real quirk found in the file: 3 rows contain
    the Excel error text '#NUM!' in the ammonia / is_safe columns."""
    path = DATA / "water_quality_drinking.csv"
    df = pd.read_csv(path)
    print(f"[A] raw shape: {df.shape}  (file: {path.name})")
    # Force every column to numeric; '#NUM!' becomes NaN.
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=["is_safe"]).copy()  # drops the 3 '#NUM!' rows
    df["is_safe"] = df["is_safe"].astype(int)
    print(f"[A] dropped {before - len(df)} bad '#NUM!' rows -> usable: {len(df)}")
    for col in df.columns:  # any other missing numbers -> median
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())
    return df


# --- Domain B: Water Quality Index (standard weighted-arithmetic method) ---
# Standards used (BIS 10500 / CPCB drinking-water limits, as in the
# published papers that use this same Kaggle dataset):
#   pH:        standard 8.5, ideal 7.0
#   DO:        standard 5 mg/L, ideal 14.6 mg/L (saturation)
#   BOD:       standard 5 mg/L, ideal 0
#   Conductivity: standard 1000 umhos/cm, ideal 0
#   Nitrate+Nitrite: standard 45 mg/L, ideal 0
#   Fecal Coliform: standard 100 MPN/100ml, ideal 0
# qi = 100 * (value - ideal) / (standard - ideal), clipped to 0..500
#      (clipping stops one wild coliform reading from making WQI = millions)
# weight wi = 1 / standard ;  WQI = sum(wi*qi) / sum(wi)
WQI_STANDARDS = {
    "PH": (8.5, 7.0),
    "DO": (5.0, 14.6),   # DO is "higher is better": qi uses (ideal - value)
    "BOD": (5.0, 0.0),
    "COND": (1000.0, 0.0),
    "NITRATE": (45.0, 0.0),
    "FECAL": (100.0, 0.0),
}
WQI_BINS = [-1e9, 50, 100, 200, 300, 1e9]
WQI_LABELS = ["Excellent", "Good", "Poor", "Very Poor", "Unfit"]


def compute_wqi(df):
    """df must have clean numeric PH, DO, BOD, COND, NITRATE, FECAL."""
    def qi(value, standard, ideal):
        return (100.0 * (value - ideal) / (standard - ideal)).clip(0, 500)

    qis = {
        "PH": qi(df["PH"], 8.5, 7.0),
        "DO": (100.0 * (14.6 - df["DO"]) / (14.6 - 5.0)).clip(0, 500),
        "BOD": qi(df["BOD"], 5.0, 0.0),
        "COND": qi(df["COND"], 1000.0, 0.0),
        "NITRATE": qi(df["NITRATE"], 45.0, 0.0),
        "FECAL": qi(df["FECAL"], 100.0, 0.0),
    }
    weights = {k: 1.0 / WQI_STANDARDS[k][0] for k in qis}
    total_w = sum(weights.values())
    wqi = sum(qis[k] * weights[k] for k in qis) / total_w
    return wqi


def load_domain_b():
    """Indian river water quality, 2005-2014 (CPCB data via Kaggle).
    The file has NO label column, so the label is the computed WQI class
    — the standard approach in the published papers on this dataset."""
    path = DATA / "indian_river_water_quality.csv"
    df = pd.read_csv(path, encoding="latin-1")
    df.columns = [c.strip() for c in df.columns]
    print(f"[B] raw shape: {df.shape}  (file: {path.name})")
    rename = {
        "D.O. (mg/l)": "DO", "PH": "PH",
        "CONDUCTIVITY (µmhos/cm)": "COND", "B.O.D. (mg/l)": "BOD",
        "NITRATENAN N+ NITRITENANN (mg/l)": "NITRATE",
        "FECAL COLIFORM (MPN/100ml)": "FECAL",
        "TOTAL COLIFORM (MPN/100ml)Mean": "TOTAL_COLIFORM",
        "Temp": "TEMP", "STATE": "STATE", "year": "YEAR",
    }
    df = df.rename(columns=rename)
    num = ["TEMP", "DO", "PH", "COND", "BOD", "NITRATE", "FECAL",
           "TOTAL_COLIFORM"]
    for c in num:  # the file stores missing values as the text 'NAN'
        df[c] = pd.to_numeric(df[c].replace(["NAN", "nan", ""], np.nan),
                              errors="coerce")
    print("[B] missing values before cleaning:",
          df[num].isna().sum().to_dict())
    before = len(df)
    # pH is physically 0-14. 89 rows have impossible pH (up to 67115 —
    # a data-entry error) and 8 rows have no pH at all: drop all 97.
    df = df[(df["PH"] >= 0) & (df["PH"] <= 14)].copy()
    print(f"[B] dropped {before - len(df)} rows with impossible/missing pH"
          f" -> usable: {len(df)}")
    for c in num:  # remaining missing values -> median
        df[c] = df[c].fillna(df[c].median())
    df["WQI"] = compute_wqi(df)
    df["WQI_class"] = pd.cut(df["WQI"], bins=WQI_BINS, labels=WQI_LABELS)
    print("[B] WQI:", df["WQI"].describe().round(1).to_dict())
    print("[B] WQI classes:", df["WQI_class"].value_counts().to_dict())
    return df


# ---------------------------------------------------------------------------
# STEP 2 — PREPROCESSING + FEATURE ENGINEERING
# ---------------------------------------------------------------------------


def clip_outliers(df, cols):
    """Clip extreme values to the 1st-99th percentile (simple, honest
    outlier handling — no rows are deleted for being extreme)."""
    for col in cols:
        lo, hi = df[col].quantile(0.01), df[col].quantile(0.99)
        df[col] = df[col].clip(lo, hi)
    return df


def prepare_domain_a(df):
    # Feature engineering (from the chemistry, not from text):
    # heavy metals together, nitrogen together, germs together.
    df["heavy_metals_total"] = df["lead"] + df["mercury"] + df["cadmium"] + df["arsenic"]
    df["nitrogen_total"] = df["nitrates"] + df["nitrites"]
    df["germs_total"] = df["bacteria"] + df["viruses"]
    features = [c for c in df.columns if c != "is_safe"]
    df = clip_outliers(df, features)
    X, y = df[features], df["is_safe"]
    print(f"[A] features ({len(features)}): {features}")
    print(f"[A] target balance: {y.value_counts().to_dict()}  "
          f"-> safe = {y.mean() * 100:.1f}%")
    return X, y


def prepare_domain_b(df):
    # Feature engineering: coliform counts span 0 to hundreds of millions,
    # so log1p keeps them usable; BOD/DO ratio captures organic load
    # relative to available oxygen.
    df["fecal_log"] = np.log1p(df["FECAL"])
    df["total_coliform_log"] = np.log1p(df["TOTAL_COLIFORM"])
    df["bod_do_ratio"] = df["BOD"] / df["DO"].replace(0, np.nan)
    df["bod_do_ratio"] = df["bod_do_ratio"].fillna(df["bod_do_ratio"].median())
    # STATE is NOT used as a feature: 761 of 1,991 rows say 'NAN' and
    # the column has 203 different values (many are place names, not
    # states). One-hot encoding it would add ~200 almost-empty columns.
    # Water quality should be decided by the chemistry, not the label.
    # LOCATIONS and STATION CODE are identifiers, not measurements.
    df = df.drop(columns=[c for c in ["STATE", "LOCATIONS", "STATION CODE"]
                          if c in df.columns])
    features = [c for c in df.columns
                if c not in ("WQI", "WQI_class")]
    X = df[features]
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    X = clip_outliers(X, numeric)
    classes = [c for c in WQI_LABELS if c in df["WQI_class"].unique()]
    y = df["WQI_class"]
    print(f"[B] features ({X.shape[1]}): numeric + 3 engineered")
    print(f"[B] classes present: {classes}")
    return X, y, df["WQI"], classes


# ---------------------------------------------------------------------------
# STEP 3 — EDA GRAPHS (bar, scatter, pie, box — as on the whiteboard)
# ---------------------------------------------------------------------------


def eda_domain_a(df):
    plt.figure(figsize=(7, 5))
    counts = df["is_safe"].value_counts()
    plt.pie(counts.values, labels=["Not safe (0)", "Safe (1)"],
            autopct="%1.1f%%", colors=["#d9534f", "#5cb85c"])
    plt.title("Domain A — Drinking water: Safe vs Not safe")
    plt.tight_layout(); plt.savefig(FIG / "eda_A_pie_is_safe.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df[["arsenic", "lead", "mercury", "cadmium"]])
    plt.title("Domain A — Box plot: heavy metals in water samples")
    plt.tight_layout(); plt.savefig(FIG / "eda_A_box_heavy_metals.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    sample = df.sample(n=min(1500, len(df)), random_state=RANDOM_STATE)
    sns.scatterplot(data=sample, x="nitrates", y="nitrites",
                    hue="is_safe", palette={0: "#d9534f", 1: "#5cb85c"}, alpha=0.6)
    plt.title("Domain A — Scatter: nitrates vs nitrites (colour = safe?)")
    plt.tight_layout(); plt.savefig(FIG / "eda_A_scatter_nitrates.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 5))
    means = df.groupby("is_safe")[["nitrates", "nitrites", "ammonia",
                                     "bacteria"]].mean().T
    means.plot(kind="bar", color=["#d9534f", "#5cb85c"])
    plt.title("Domain A — Bar: mean pollutant level, safe vs not safe")
    plt.ylabel("Mean value"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.savefig(FIG / "eda_A_bar_means.png", dpi=150); plt.close()


def eda_domain_b(df):
    order = ["Excellent", "Good", "Poor", "Very Poor"]
    plt.figure(figsize=(8, 5))
    df["WQI_class"].value_counts().reindex(order).plot(
        kind="bar", color="#337ab7")
    plt.title("Domain B — Bar: samples per WQI class (Indian rivers)")
    plt.ylabel("Samples"); plt.xticks(rotation=20)
    plt.tight_layout(); plt.savefig(FIG / "eda_B_bar_wqi_class.png", dpi=150); plt.close()

    plt.figure(figsize=(7, 5))
    top = df["STATE"].value_counts().head(8)
    plt.pie(top.values, labels=top.index, autopct="%1.0f%%")
    plt.title("Domain B — Pie: samples per state (top 8 states)")
    plt.tight_layout(); plt.savefig(FIG / "eda_B_pie_state.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    sample = df.sample(n=min(1500, len(df)), random_state=RANDOM_STATE)
    sns.scatterplot(data=sample, x="DO", y="BOD", hue="WQI_class",
                    hue_order=order, alpha=0.6)
    plt.title("Domain B — Scatter: dissolved oxygen vs BOD (colour = WQI class)")
    plt.tight_layout(); plt.savefig(FIG / "eda_B_scatter_do_bod.png", dpi=150); plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="WQI_class", y="WQI", order=order)
    plt.title("Domain B — Box: WQI value per WQI class")
    plt.tight_layout(); plt.savefig(FIG / "eda_B_box_wqi.png", dpi=150); plt.close()


# ---------------------------------------------------------------------------
# STEP 4 — TRAIN + EVALUATE EVERY MODEL
# ---------------------------------------------------------------------------

MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "Naive Bayes": GaussianNB(),
    "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE,
                                            class_weight="balanced"),
    "Random Forest": RandomForestClassifier(n_estimators=200,
                                            random_state=RANDOM_STATE,
                                            class_weight="balanced", n_jobs=-1),
    "MLP (Deep Learning)": MLPClassifier(hidden_layer_sizes=(100, 50),
                                          max_iter=300, early_stopping=True,
                                          random_state=RANDOM_STATE),
}


def plot_confusion_matrices(results, domain, class_names):
    n = len(results)
    cols = 3
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5 * rows))
    for ax, (name, r) in zip(axes.flat, results.items()):
        sns.heatmap(r["cm"], annot=True, fmt="d", cmap="Blues", ax=ax,
                    xticklabels=class_names, yticklabels=class_names)
        ax.set_title(f"{name}\nAcc={r['accuracy']:.3f}")
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    for ax in axes.flat[len(results):]:
        ax.set_visible(False)
    fig.suptitle(f"Confusion Matrices — {domain}", fontsize=14)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(FIG / f"cm_{domain}.png", dpi=150); plt.close()


def plot_feature_importance(model, features, domain):
    if not hasattr(model, "feature_importances_"):
        return
    imp = pd.Series(model.feature_importances_, index=features)
    imp = imp.sort_values(ascending=False).head(10)
    plt.figure(figsize=(9, 5))
    imp.sort_values().plot(kind="barh", color="#337ab7")
    plt.title(f"Random Forest — Top 10 features ({domain})")
    plt.tight_layout()
    plt.savefig(FIG / f"rf_importance_{domain}.png", dpi=150); plt.close()


def run_domain(domain, X, y, class_names):
    print(f"\n===== {domain}: train/test split 80/20 (stratified) =====")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y)
    print(f"Train: {len(X_train)}  Test: {len(X_test)}")
    results, rows = {}, []
    for name, model in MODELS.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        start = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - start
        y_pred = pipe.predict(X_test)
        r = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, average="weighted",
                                         zero_division=0),
            "recall": recall_score(y_test, y_pred, average="weighted",
                                   zero_division=0),
            "f1": f1_score(y_test, y_pred, average="weighted", zero_division=0),
            "cm": confusion_matrix(y_test, y_pred),
            "y_pred": y_pred,
        }
        results[name] = r
        rows.append({"domain": domain, "model": name,
                     "accuracy": round(r["accuracy"], 4),
                     "precision": round(r["precision"], 4),
                     "recall": round(r["recall"], 4),
                     "f1_score": round(r["f1"], 4),
                     "train_seconds": round(train_time, 2),
                     "test_rows": len(X_test)})
        print(f"  {name:22s} Acc={r['accuracy']:.4f}  "
              f"Prec={r['precision']:.4f}  Rec={r['recall']:.4f}  "
              f"F1={r['f1']:.4f}  ({train_time:.1f}s)")
        if name == "Random Forest":
            plot_feature_importance(pipe.named_steps["model"],
                                    list(X.columns), domain)
    best = max(results, key=lambda k: results[k]["f1"])
    print(f"\n--- {domain}: full report, best model ({best}) ---")
    print(classification_report(y_test, results[best]["y_pred"],
                                target_names=class_names, zero_division=0))
    plot_confusion_matrices(results, domain, class_names)
    return rows


def run_regression_b(X, wqi):
    """Domain B extra task: predict the WQI number itself (not just the
    class). Error / loss metrics: R2, RMSE, MAE."""
    print("\n===== B_river_pollution: WQI regression (predict the number) =====")
    X_train, X_test, y_train, y_test = train_test_split(
        X, wqi, test_size=0.20, random_state=RANDOM_STATE)
    rows = []
    for name, model in {
            "Linear Regression": LinearRegression(),
            "Random Forest Regressor": RandomForestRegressor(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
    }.items():
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        start = time.time()
        pipe.fit(X_train, y_train)
        train_time = time.time() - start
        pred = pipe.predict(X_test)
        r2 = r2_score(y_test, pred)
        rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
        mae = float(mean_absolute_error(y_test, pred))
        rows.append({"domain": "B_river_pollution_regression", "model": name,
                     "accuracy": "", "precision": "",
                     "recall": "", "f1_score": "",
                     "r2": round(r2, 4),
                     "train_seconds": round(train_time, 2),
                     "test_rows": len(X_test)})
        print(f"  {name:24s} R2={r2:.4f}  RMSE={rmse:.2f}  MAE={mae:.2f}"
              f"  ({train_time:.1f}s)")
        rows[-1]["rmse"] = round(rmse, 2)
        rows[-1]["mae"] = round(mae, 2)
    return rows


# ---------------------------------------------------------------------------
# STEP 5 — TESTING: predict on new samples
# ---------------------------------------------------------------------------


def testing_demo(Xa, ya, Xb, yb, wqi_b, classes_b):
    print("\n===== TESTING — new samples =====")
    rf_a = Pipeline([("s", StandardScaler()),
                     ("m", RandomForestClassifier(
                         n_estimators=200, random_state=RANDOM_STATE,
                         class_weight="balanced", n_jobs=-1))])
    rf_a.fit(Xa, ya)
    # NOTE: in this dataset "safe" does NOT mean "every pollutant is low"
    # (safe samples actually have higher aluminium / chloramine on
    # average), so a hand-made "clean" sample is misleading. Use two
    # real rows from the data instead — one safe, one not safe.
    safe_row = Xa[ya == 1].iloc[[0]]
    unsafe_row = Xa[ya == 0].iloc[[0]]
    print("Domain A — real safe row prediction (1=safe, 0=not safe):",
          rf_a.predict(safe_row)[0], "| true label: 1")
    print("Domain A — real not-safe row prediction (1=safe, 0=not safe):",
          rf_a.predict(unsafe_row)[0], "| true label: 0")

    rf_b = Pipeline([("s", StandardScaler()),
                     ("m", RandomForestClassifier(
                         n_estimators=200, random_state=RANDOM_STATE,
                         class_weight="balanced", n_jobs=-1))])
    rf_b.fit(Xb, yb)
    sample_b = pd.DataFrame([{c: Xb[c].median() for c in Xb.columns}])
    pred_b = rf_b.predict(sample_b)[0]
    print("Domain B — median river sample prediction:", pred_b)


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("AI-Based Water Pollution and Quality Detection System")
    print("Domains: A = drinking water safety, B = Indian river water (WQI)")
    df_a = load_domain_a()
    df_b = load_domain_b()

    eda_domain_a(df_a)
    eda_domain_b(df_b)
    print("EDA figures saved in figures/")

    Xa, ya = prepare_domain_a(df_a)
    Xb, yb, wqi_b, classes_b = prepare_domain_b(df_b)

    all_rows = []
    all_rows += run_domain("A_drinking_water", Xa, ya, ["Not safe", "Safe"])
    all_rows += run_domain("B_river_pollution", Xb, yb, classes_b)
    all_rows += run_regression_b(Xb, wqi_b)

    results = pd.DataFrame(all_rows)
    results.to_csv(BASE / "results.csv", index=False)
    print("\nSaved: results.csv")
    print(results.to_string(index=False))

    testing_demo(Xa, ya, Xb, yb, wqi_b, classes_b)
    print("\nDONE. Figures are in figures/  |  Metrics are in results.csv")


if __name__ == "__main__":
    main()
