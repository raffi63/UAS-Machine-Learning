# ==============================================================================
# APLIKASI STREAMLIT: PREDIKSI NILAI AKHIR SISWA (DATASET STUDENT PERFORMANCE - POR)
# Alur: Beranda -> EDA -> Preprocessing -> Modeling -> Evaluasi -> Prediksi (Deployment)
# ==============================================================================
import io
import os
import zipfile
import urllib.request

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Prediksi Nilai Siswa", page_icon="🎓", layout="wide")

TARGET = "G3"
PASS_MARK = 10          # nilai < 10 dianggap berisiko (skala 0-20)
SEED = 42
UCI_ZIP = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
LOCAL_CSV = "data/student-por.csv"


# ==============================================================================
# 1. LOAD DATA
# ==============================================================================
@st.cache_data(show_spinner="Memuat data...")
def load_data(file_bytes=None):
    """Prioritas: file upload -> data/student-por.csv -> unduh dari UCI."""
    if file_bytes is not None:
        return pd.read_csv(io.BytesIO(file_bytes), sep=None, engine="python")
    if os.path.exists(LOCAL_CSV):
        return pd.read_csv(LOCAL_CSV, sep=None, engine="python")
    try:
        with urllib.request.urlopen(UCI_ZIP, timeout=30) as r:
            z = zipfile.ZipFile(io.BytesIO(r.read()))
        with z.open("student-por.csv") as f:
            return pd.read_csv(f, sep=";")
    except Exception:
        return None


# ==============================================================================
# 2. PREPROCESSING + MODEL (pipeline, mencegah data leakage)
# ==============================================================================
def build_preprocessor(X):
    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")),
                         ("sc", StandardScaler())])
    cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                         ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num_pipe, num_cols), ("cat", cat_pipe, cat_cols)])


def get_models():
    return {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(random_state=SEED),
    }


def make_pipeline(X, model):
    return Pipeline([("prep", build_preprocessor(X)), ("model", model)])


def split_xy(df, use_g1g2):
    X = df.drop(columns=[TARGET])
    if not use_g1g2:
        X = X.drop(columns=["G1", "G2"], errors="ignore")
    return X, df[TARGET]


@st.cache_data(show_spinner="Menjalankan 5-fold cross validation...")
def run_cv(df, use_g1g2):
    X, y = split_xy(df, use_g1g2)
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, model in get_models().items():
        s = cross_validate(make_pipeline(X, model), X, y, cv=kf,
                           scoring=["neg_root_mean_squared_error",
                                    "neg_mean_absolute_error", "r2"])
        rows.append({"Model": name,
                     "RMSE (mean)": -s["test_neg_root_mean_squared_error"].mean(),
                     "RMSE (std)": s["test_neg_root_mean_squared_error"].std(),
                     "MAE (mean)": -s["test_neg_mean_absolute_error"].mean(),
                     "R2 (mean)": s["test_r2"].mean()})
    return pd.DataFrame(rows).sort_values("RMSE (mean)").reset_index(drop=True)


@st.cache_data(show_spinner="Melatih model & menghitung hasil uji...")
def run_holdout(df, use_g1g2, model_name):
    X, y = split_xy(df, use_g1g2)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    pipe = make_pipeline(Xtr, get_models()[model_name]).fit(Xtr, ytr)
    pred = np.clip(pipe.predict(Xte), 0, 20)
    metrics = {"RMSE": float(np.sqrt(mean_squared_error(yte, pred))),
               "MAE": float(mean_absolute_error(yte, pred)),
               "R2": float(r2_score(yte, pred))}
    imp = permutation_importance(pipe, Xte, yte, n_repeats=10, random_state=SEED,
                                 scoring="neg_root_mean_squared_error")
    imp_df = (pd.DataFrame({"Fitur": Xte.columns, "Pentingnya": imp.importances_mean})
              .sort_values("Pentingnya", ascending=False).reset_index(drop=True))
    # klasifikasi risiko (G3 < PASS_MARK) dari hasil regresi
    true_risk, pred_risk = (yte < PASS_MARK).astype(int), (pred < PASS_MARK).astype(int)
    tp = int(((true_risk == 1) & (pred_risk == 1)).sum())
    fn = int(((true_risk == 1) & (pred_risk == 0)).sum())
    fp = int(((true_risk == 0) & (pred_risk == 1)).sum())
    tn = int(((true_risk == 0) & (pred_risk == 0)).sum())
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    precision = tp / (tp + fp) if (tp + fp) else float("nan")
    return metrics, imp_df, yte.to_numpy(), pred, (tn, fp, fn, tp), recall, precision


@st.cache_resource(show_spinner="Melatih model final...")
def train_final(df, use_g1g2, model_name):
    X, y = split_xy(df, use_g1g2)
    return make_pipeline(X, get_models()[model_name]).fit(X, y), X


# ==============================================================================
# 3. SIDEBAR + DATA
# ==============================================================================
st.sidebar.title("🎓 Prediksi Nilai Siswa")
page = st.sidebar.radio("Navigasi", ["🏠 Beranda", "🔎 EDA", "🧹 Preprocessing",
                                     "🤖 Modeling", "📊 Evaluasi", "🚀 Prediksi"])
uploaded = st.sidebar.file_uploader("Upload CSV (opsional)", type=["csv"])
df = load_data(uploaded.getvalue() if uploaded else None)

if df is None or TARGET not in df.columns:
    st.error("Data tidak ditemukan. Letakkan `student-por.csv` di folder `data/` pada repo, "
             "atau upload lewat sidebar.")
    st.stop()

scenario = st.sidebar.radio("Skenario fitur",
                            ["Tanpa G1 & G2 (deteksi dini)", "Dengan G1 & G2"])
USE_G = scenario.startswith("Dengan")
st.sidebar.caption(f"Data: {df.shape[0]} baris, {df.shape[1]} kolom")


# ==============================================================================
# 4. HALAMAN
# ==============================================================================
if page == "🏠 Beranda":
    st.title("🎓 Prediksi Nilai Akhir Siswa (Student Performance - Portugis)")
    st.markdown(f"""
**Tujuan bisnis:** membantu sekolah mengidentifikasi siswa berisiko sejak dini agar bisa
diberi pendampingan tepat waktu.

**Target teknis:** memprediksi nilai akhir `G3` (skala 0-20) dengan regresi. Siswa dengan
prediksi **< {PASS_MARK}** ditandai *berisiko*.

**Alur CRISP-DM dalam aplikasi ini:** Business Understanding → Data Understanding (EDA) →
Data Preparation → Modeling → Evaluation → Deployment.

**Dua skenario:** *dengan* G1 & G2 (akurat tetapi hampir "mengintip" nilai akhir) dan
*tanpa* G1 & G2 (lebih realistis untuk deteksi dini). Ganti lewat sidebar.
""")
    c1, c2, c3 = st.columns(3)
    c1.metric("Jumlah siswa", f"{len(df):,}")
    c2.metric("Rata-rata G3", f"{df[TARGET].mean():.2f}")
    c3.metric(f"Siswa G3 < {PASS_MARK}", f"{(df[TARGET] < PASS_MARK).mean():.1%}")
    st.dataframe(df.head(10), width="stretch")

elif page == "🔎 EDA":
    st.title("🔎 Exploratory Data Analysis")
    t1, t2, t3, t4 = st.tabs(["Ringkasan", "Distribusi", "Korelasi", "Hubungan dengan G3"])

    with t1:
        st.write("**Tipe data & missing values**")
        info = pd.DataFrame({"Tipe": df.dtypes.astype(str), "Missing": df.isna().sum(),
                             "Unik": df.nunique()})
        st.dataframe(info, width="stretch")
        st.write("**Statistik deskriptif (numerik)**")
        st.dataframe(df.describe().T, width="stretch")
        st.write(f"Baris duplikat: **{df.duplicated().sum()}**")
        zero = int((df[TARGET] == 0).sum())
        st.warning(f"Anomali: ada **{zero}** siswa dengan G3 = 0 (kemungkinan tidak mengikuti ujian akhir).")

    with t2:
        col = st.selectbox("Pilih kolom numerik", df.select_dtypes("number").columns,
                           index=list(df.select_dtypes("number").columns).index(TARGET))
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.hist(df[col], bins=20, color="steelblue", edgecolor="white")
        ax.set_title(f"Distribusi {col}"); ax.set_xlabel(col); ax.set_ylabel("Frekuensi")
        st.pyplot(fig)
        cat = st.selectbox("Pilih kolom kategorikal", df.select_dtypes(exclude="number").columns)
        vc = df[cat].value_counts()
        fig, ax = plt.subplots(figsize=(7, 3.5))
        ax.bar(vc.index.astype(str), vc.values, color="darkorange")
        ax.set_title(f"Jumlah per kategori: {cat}"); ax.set_ylabel("Jumlah")
        plt.xticks(rotation=30, ha="right")
        st.pyplot(fig)

    with t3:
        corr = df.select_dtypes("number").corr()
        fig, ax = plt.subplots(figsize=(8, 6.5))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr))); ax.set_xticklabels(corr.columns, rotation=90, fontsize=8)
        ax.set_yticks(range(len(corr))); ax.set_yticklabels(corr.columns, fontsize=8)
        fig.colorbar(im, ax=ax, shrink=0.8); ax.set_title("Matriks Korelasi")
        st.pyplot(fig)
        st.write("**Korelasi dengan G3**")
        st.dataframe(corr[TARGET].drop(TARGET).sort_values(ascending=False).to_frame("Korelasi"),
                     width="stretch")
        st.info("G1 dan G2 sangat berkorelasi dengan G3 → risiko *data leakage* pada skenario 'Dengan G1 & G2'.")

    with t4:
        cat = st.selectbox("Bandingkan G3 berdasarkan", df.select_dtypes(exclude="number").columns, key="box")
        groups = [g[TARGET].values for _, g in df.groupby(cat)]
        fig, ax = plt.subplots(figsize=(7, 3.8))
        ax.boxplot(groups, tick_labels=sorted(df[cat].dropna().unique()))
        ax.set_title(f"G3 berdasarkan {cat}"); ax.set_xlabel(cat); ax.set_ylabel("G3")
        st.pyplot(fig)

elif page == "🧹 Preprocessing":
    st.title("🧹 Data Preparation")
    X, y = split_xy(df, USE_G)
    num_cols = X.select_dtypes("number").columns.tolist()
    cat_cols = X.select_dtypes(exclude="number").columns.tolist()
    st.markdown(f"""
Skenario aktif: **{scenario}**

| Langkah | Metode |
|---|---|
| Missing values | Median (numerik), modus (kategorikal) |
| Encoding | One-Hot Encoding ({len(cat_cols)} kolom kategorikal) |
| Scaling | StandardScaler ({len(num_cols)} kolom numerik) |
| Pembagian data | 80% latih / 20% uji + 5-fold cross validation |
| Pencegahan *data leakage* | Semua langkah di dalam **Pipeline** sehingga hanya belajar dari data latih tiap fold; skenario tanpa G1 & G2 |
""")
    prep = build_preprocessor(X).fit(X)
    st.write(f"Jumlah fitur sebelum: **{X.shape[1]}** → setelah encoding: "
             f"**{len(prep.get_feature_names_out())}**")
    st.write("**Fitur numerik:**", ", ".join(num_cols))
    st.write("**Fitur kategorikal:**", ", ".join(cat_cols))

elif page == "🤖 Modeling":
    st.title("🤖 Modeling & Cross Validation")
    st.write(f"Skenario: **{scenario}**. Tiga algoritma dibandingkan dengan pipeline dan 5-fold CV yang sama.")
    res = run_cv(df, USE_G)
    st.dataframe(res.style.format({c: "{:.3f}" for c in res.columns if c != "Model"}),
                 width="stretch")
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.bar(res["Model"], res["RMSE (mean)"], yerr=res["RMSE (std)"], color="seagreen", capsize=4)
    ax.set_title("Perbandingan RMSE (lebih kecil lebih baik)")
    ax.set_ylabel("RMSE"); ax.set_xlabel("Model")
    st.pyplot(fig)
    st.success(f"Model terbaik menurut RMSE: **{res.loc[0, 'Model']}**")

elif page == "📊 Evaluasi":
    st.title("📊 Evaluasi Model")
    cv = run_cv(df, USE_G)
    model_name = st.selectbox("Model", list(get_models()),
                              index=list(get_models()).index(cv.loc[0, "Model"]))
    metrics, imp_df, y_true, y_pred, cm, recall, precision = run_holdout(df, USE_G, model_name)

    c1, c2, c3 = st.columns(3)
    c1.metric("RMSE (data uji)", f"{metrics['RMSE']:.3f}")
    c2.metric("MAE (data uji)", f"{metrics['MAE']:.3f}")
    c3.metric("R²", f"{metrics['R2']:.3f}")

    a, b = st.columns(2)
    with a:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.scatter(y_true, y_pred, alpha=0.6, color="steelblue")
        ax.plot([0, 20], [0, 20], "r--")
        ax.set_title("Aktual vs Prediksi"); ax.set_xlabel("G3 aktual"); ax.set_ylabel("G3 prediksi")
        st.pyplot(fig)
    with b:
        fig, ax = plt.subplots(figsize=(5, 4.5))
        ax.hist(y_true - y_pred, bins=20, color="indianred", edgecolor="white")
        ax.set_title("Distribusi Residual"); ax.set_xlabel("Aktual - Prediksi"); ax.set_ylabel("Frekuensi")
        st.pyplot(fig)

    st.subheader(f"Deteksi siswa berisiko (G3 < {PASS_MARK})")
    tn, fp, fn, tp = cm
    st.dataframe(pd.DataFrame([[tn, fp], [fn, tp]], index=["Aktual aman", "Aktual berisiko"],
                              columns=["Prediksi aman", "Prediksi berisiko"]))
    r1, r2 = st.columns(2)
    r1.metric("Recall (berisiko)", "-" if np.isnan(recall) else f"{recall:.1%}")
    r2.metric("Precision (berisiko)", "-" if np.isnan(precision) else f"{precision:.1%}")
    st.caption("Recall diutamakan: kesalahan paling merugikan adalah siswa berisiko yang diprediksi aman.")

    st.subheader("Fitur paling berpengaruh (permutation importance)")
    top = imp_df.head(10).iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(top["Fitur"], top["Pentingnya"], color="purple")
    ax.set_title("Top 10 Fitur"); ax.set_xlabel("Kenaikan RMSE saat fitur diacak"); ax.set_ylabel("Fitur")
    st.pyplot(fig)

    st.subheader("Rekomendasi untuk manajemen")
    st.markdown("""
- **Pantau nilai awal semester** dan jadikan penurunan nilai sebagai sinyal peringatan dini.
- **Siswa dengan riwayat kegagalan atau absensi tinggi** perlu pendampingan/konseling.
- **Waktu belajar rendah** dapat ditindaklanjuti dengan bimbingan belajar atau kelas tambahan.
- Model adalah **alat bantu keputusan**, bukan penentu tunggal.
""")

else:  # Prediksi (deployment)
    st.title("🚀 Prediksi Nilai Siswa")
    cv = run_cv(df, USE_G)
    model_name = st.selectbox("Model", list(get_models()),
                              index=list(get_models()).index(cv.loc[0, "Model"]))
    pipe, X = train_final(df, USE_G, model_name)

    st.write("Isi data siswa:")
    vals = {}
    cols = st.columns(3)
    for i, c in enumerate(X.columns):
        with cols[i % 3]:
            if pd.api.types.is_numeric_dtype(X[c]):
                lo, hi, med = int(X[c].min()), int(X[c].max()), int(X[c].median())
                vals[c] = st.number_input(c, min_value=lo, max_value=hi, value=med)
            else:
                vals[c] = st.selectbox(c, sorted(X[c].dropna().unique()))

    if st.button("Prediksi", type="primary"):
        pred = float(np.clip(pipe.predict(pd.DataFrame([vals]))[0], 0, 20))
        st.metric("Prediksi nilai akhir (G3)", f"{pred:.1f} / 20")
        if pred < PASS_MARK:
            st.error("⚠️ Siswa berisiko. Disarankan pendampingan atau konseling.")
        else:
            st.success("✅ Siswa diprediksi aman.")

    buf = io.BytesIO(); joblib.dump(pipe, buf)
    st.download_button("⬇️ Unduh model (.joblib)", buf.getvalue(), file_name="model_student_por.joblib")
