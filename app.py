import io
import os
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from rf_model import (
    BULAN_LIST,
    BULAN_MAP,
    ManualRandomForestModel,
    build_features,
    compute_metrics,
    forecast_future,
    get_default_dataframe,
    next_month_year,
    split_train_test,
)

# =============================================================================
# KONFIGURASI HALAMAN & PATH PICKLE
# =============================================================================
st.set_page_config(
    page_title="Random Forest Regressor - Pengunjung Bandara Soekarno-Hatta",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model_rf.pkl")


def ensure_and_load_pickle() -> ManualRandomForestModel:
    """Muat model Random Forest dari file pickle; buat otomatis jika belum ada."""
    if not os.path.exists(MODEL_PATH):
        model = ManualRandomForestModel(mode="manual_exact")
        model.save_pickle(MODEL_PATH)
    return ManualRandomForestModel.load_pickle(MODEL_PATH)


def inject_custom_css():
    """Terapkan tema modern berbasis putih dan biru pada halaman utama & sidebar."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

        :root {
            --blue-900: #1E3A8A;
            --blue-700: #1D4ED8;
            --blue-600: #2563EB;
            --blue-500: #3B82F6;
            --blue-100: #DBEAFE;
            --blue-50: #EFF6FF;
            --slate-900: #0F172A;
            --slate-600: #475569;
            --slate-200: #E2E8F0;
        }

        html, body, [class*="css"], .stApp {
            font-family: 'Plus Jakarta Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: var(--slate-900);
        }

        .stApp {
            background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%);
        }

        /* Styling Sidebar Putih-Biru */
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #FFFFFF 0%, #F8FAFC 100%);
            border-right: 1px solid #DBEAFE;
        }
        .sidebar-header {
            background: linear-gradient(135deg, #1E3A8A 0%, #2563EB 100%);
            color: #FFFFFF;
            border-radius: 12px;
            padding: 0.9rem 1rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 4px 12px rgba(30, 58, 138, 0.16);
        }
        .sidebar-header-title {
            font-size: 0.96rem;
            font-weight: 800;
            margin: 0 0 0.2rem 0;
        }
        .sidebar-header-sub {
            font-size: 0.76rem;
            color: #DBEAFE;
            margin: 0;
            line-height: 1.35;
        }
        .sidebar-card {
            background: #FFFFFF;
            border: 1px solid #BFDBFE;
            border-left: 4px solid #2563EB;
            border-radius: 12px;
            padding: 0.8rem 0.9rem;
            margin: 0.55rem 0 0.75rem 0;
            box-shadow: 0 2px 8px rgba(30, 58, 138, 0.05);
        }
        .sidebar-badge {
            display: inline-block;
            background: #DBEAFE;
            color: #1E40AF;
            font-size: 0.7rem;
            font-weight: 700;
            padding: 0.18rem 0.55rem;
            border-radius: 999px;
            margin-bottom: 0.35rem;
        }
        .sidebar-badge-fc {
            background: #1D4ED8;
            color: #FFFFFF;
        }
        .sidebar-val-label {
            font-size: 0.75rem;
            color: #64748B;
            font-weight: 600;
            margin-top: 0.1rem;
        }
        .sidebar-val-big {
            font-size: 1.4rem;
            font-weight: 800;
            color: #1E3A8A;
            line-height: 1.2;
            margin-bottom: 0.35rem;
        }
        .sidebar-meta {
            font-size: 0.78rem;
            color: #334155;
            line-height: 1.5;
        }
        .sidebar-meta b {
            color: #0F172A;
        }

        .block-container {
            padding-top: 1.5rem !important;
            padding-bottom: 2.5rem !important;
            max-width: 1380px;
        }

        /* Hero Banner Utama */
        .hero-card {
            background: linear-gradient(135deg, #FFFFFF 0%, #EFF6FF 65%, #DBEAFE 100%);
            border: 1px solid #BFDBFE;
            border-left: 6px solid #1D4ED8;
            border-radius: 16px;
            padding: 1.4rem 1.75rem;
            margin-bottom: 1.15rem;
            box-shadow: 0 6px 20px rgba(29, 78, 216, 0.07);
        }
        .hero-badge {
            display: inline-block;
            background: #DBEAFE;
            color: #1E40AF;
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.28rem 0.7rem;
            border-radius: 999px;
            margin-bottom: 0.55rem;
        }
        .hero-title {
            font-size: 1.85rem;
            font-weight: 800;
            color: #0F172A;
            margin: 0 0 0.3rem 0;
            line-height: 1.2;
        }
        .hero-subtitle {
            font-size: 0.94rem;
            color: #475569;
            margin: 0 0 0.9rem 0;
        }
        .hero-pills {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .hero-pill {
            background: #FFFFFF;
            border: 1px solid #BFDBFE;
            color: #1E3A8A;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 0.32rem 0.78rem;
            border-radius: 999px;
            box-shadow: 0 1px 3px rgba(30, 58, 138, 0.05);
        }
        .hero-pill span {
            color: #64748B;
            font-weight: 500;
            margin-right: 0.25rem;
        }

        /* Section Header */
        .section-header {
            display: flex;
            align-items: center;
            gap: 0.65rem;
            margin: 1rem 0 0.65rem 0;
            padding-left: 0.75rem;
            border-left: 4px solid #2563EB;
        }
        .section-header h3 {
            margin: 0;
            font-size: 1.12rem;
            font-weight: 700;
            color: #0F172A;
        }
        .section-sub {
            font-size: 0.85rem;
            color: #64748B;
            margin: -0.3rem 0 0.85rem 0.95rem;
        }

        /* Kartu KPI Metrik */
        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-top: 4px solid #2563EB;
            border-radius: 14px;
            padding: 0.95rem 1.05rem;
            box-shadow: 0 4px 14px rgba(29, 78, 216, 0.06);
            transition: transform 0.15s ease, box-shadow 0.15s ease;
        }
        [data-testid="stMetric"]:hover {
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(29, 78, 216, 0.1);
        }
        [data-testid="stMetricLabel"] {
            color: #475569 !important;
            font-weight: 600 !important;
            font-size: 0.83rem !important;
        }
        [data-testid="stMetricValue"] {
            color: #1E3A8A !important;
            font-weight: 800 !important;
            font-size: 1.48rem !important;
        }

        /* Tabs Modern Putih-Biru */
        [data-testid="stTabs"] [role="tablist"] {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-radius: 12px;
            padding: 0.35rem;
            gap: 0.35rem;
            box-shadow: 0 2px 8px rgba(30, 58, 138, 0.04);
            margin-bottom: 0.75rem;
        }
        [data-testid="stTabs"] button[role="tab"] {
            border-radius: 8px !important;
            padding: 0.55rem 1rem !important;
            font-weight: 600 !important;
            color: #475569 !important;
            border: none !important;
            transition: all 0.15s ease;
        }
        [data-testid="stTabs"] button[role="tab"]:hover {
            background: #EFF6FF !important;
            color: #1D4ED8 !important;
        }
        [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%) !important;
            color: #FFFFFF !important;
            box-shadow: 0 3px 10px rgba(37, 99, 235, 0.25);
        }
        [data-testid="stTabs"] [data-baseweb="tab-highlight"],
        [data-testid="stTabs"] [data-baseweb="tab-border"] {
            display: none !important;
        }

        /* Container berbingkai putih */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: #FFFFFF;
            border-color: #DBEAFE !important;
            border-radius: 14px !important;
            box-shadow: 0 3px 12px rgba(30, 58, 138, 0.04);
        }

        /* Tombol & Download Button */
        .stButton > button,
        .stDownloadButton > button,
        [data-testid="stFormSubmitButton"] > button {
            background: linear-gradient(135deg, #1D4ED8 0%, #2563EB 100%);
            color: #FFFFFF !important;
            border: none;
            border-radius: 10px;
            font-weight: 600;
            padding: 0.5rem 1.1rem;
            box-shadow: 0 3px 10px rgba(29, 78, 216, 0.2);
            transition: all 0.15s ease;
        }
        .stButton > button:hover,
        .stDownloadButton > button:hover,
        [data-testid="stFormSubmitButton"] > button:hover {
            background: linear-gradient(135deg, #1E40AF 0%, #1D4ED8 100%);
            box-shadow: 0 5px 14px rgba(29, 78, 216, 0.28);
            transform: translateY(-1px);
        }

        [data-testid="stExpander"] {
            background: #FFFFFF;
            border: 1px solid #DBEAFE !important;
            border-radius: 12px !important;
        }

        /* Kartu Decision Path Pohon */
        .tree-path-card {
            background: #FFFFFF;
            border: 1px solid #DBEAFE;
            border-left: 4px solid #2563EB;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            margin-bottom: 0.55rem;
            box-shadow: 0 2px 6px rgba(30, 58, 138, 0.04);
        }
        .tree-path-title {
            font-size: 0.8rem;
            font-weight: 700;
            color: #1D4ED8;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.2rem;
        }
        .tree-path-body {
            font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
            font-size: 0.84rem;
            color: #0F172A;
            word-break: break-word;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_section_header(title: str, subtitle: str = ""):
    st.markdown(f'<div class="section-header"><h3>{title}</h3></div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(f'<p class="section-sub">{subtitle}</p>', unsafe_allow_html=True)


inject_custom_css()


# =============================================================================
# SESSION STATE: DATA & MODEL PICKLE
# =============================================================================
if "raw_df" not in st.session_state:
    st.session_state.raw_df = get_default_dataframe()

if "rf_model" not in st.session_state:
    st.session_state.rf_model = ensure_and_load_pickle()

if "last_uploaded_key" not in st.session_state:
    st.session_state.last_uploaded_key = None

active_model: ManualRandomForestModel = st.session_state.rf_model


# =============================================================================
# PEMBENTUKAN FITUR & SPLIT DATA (LATIH NO 25-72, UJI NO 73-80)
# =============================================================================
df_feat = build_features(st.session_state.raw_df)
if "Periode" not in df_feat.columns:
    df_feat["Periode"] = df_feat["Bulan"].astype(str) + " " + df_feat["Tahun"].astype(int).astype(str)

max_no = int(df_feat["No"].max())
train_start_no = 25 if max_no > 25 else 3
train_end_no = min(72, max_no - 1) if max_no > 3 else max_no
test_start_no = min(73, max_no) if max_no >= 73 else max(train_end_no + 1, max_no)
test_end_no = max_no

df_train, df_test = split_train_test(
    df_feat,
    train_start_no=train_start_no,
    train_end_no=train_end_no,
    test_start_no=test_start_no,
    test_end_no=test_end_no,
)


# =============================================================================
# EVALUASI MODEL & PREDIKSI LENGKAP 2021-2026 + FORECAST 1 BULAN KE DEPAN
# =============================================================================
def evaluate_subset(df_sub: pd.DataFrame, model: ManualRandomForestModel, label_split: str) -> pd.DataFrame:
    if len(df_sub) == 0:
        return pd.DataFrame()
    out = df_sub.dropna(subset=["X1", "X2", "X3"]).copy()
    if len(out) == 0:
        return pd.DataFrame()
    t1_list, t2_list, t3_list, rf_list = [], [], [], []
    for _, r in out.iterrows():
        rf_hat, t_preds, _ = model.predict_one_detailed(r["X1"], r["X2"], r["X3"])
        rf_list.append(rf_hat)
        t1_list.append(t_preds[0] if len(t_preds) >= 1 else np.nan)
        t2_list.append(t_preds[1] if len(t_preds) >= 2 else np.nan)
        t3_list.append(t_preds[2] if len(t_preds) >= 3 else np.nan)
    out["Prediksi_T1"] = t1_list
    out["Prediksi_T2"] = t2_list
    out["Prediksi_T3"] = t3_list
    out["Prediksi_RF"] = rf_list
    out["Error"] = out["Jumlah Pengunjung"] - out["Prediksi_RF"]
    out["Abs_Error"] = out["Error"].abs()
    out["Sq_Error"] = out["Error"] ** 2
    out["APE_Pct"] = np.where(
        out["Jumlah Pengunjung"] != 0,
        (out["Abs_Error"] / out["Jumlah Pengunjung"]) * 100.0,
        np.nan,
    )
    out["Split"] = label_split
    return out


# Evaluasi resmi sesuai pembagian perhitungan manual (Data Latih & Data Uji)
df_train_eval = evaluate_subset(df_train, active_model, "Data Latih")
df_test_eval = evaluate_subset(df_test, active_model, "Data Uji")
df_eval_all = pd.concat([df_train_eval, df_test_eval], ignore_index=True)

# Evaluasi tambahan untuk tahun 2021 (Pra-Latih) agar periode 2021-2026 lengkap di sidebar & tabel
df_pre_2021 = df_feat[(df_feat["Tahun"] == 2021) & (~df_feat["No"].isin(df_eval_all["No"]))].copy()
df_2021_eval = evaluate_subset(df_pre_2021, active_model, "Historis 2021")

df_eval_extended = pd.concat([df_2021_eval, df_train_eval, df_test_eval], ignore_index=True)
df_full = df_feat.merge(
    df_eval_extended[
        ["No", "Prediksi_T1", "Prediksi_T2", "Prediksi_T3", "Prediksi_RF", "Error", "Abs_Error", "Sq_Error", "APE_Pct", "Split"]
    ],
    on="No",
    how="left",
)

# Forecast tetap 1 bulan ke depan (September 2026 pada dataset default)
df_forecast = forecast_future(df_feat=df_feat, model=active_model, horizon=1)
fc_next = df_forecast.iloc[0]
fc_year, fc_month_num = next_month_year(int(df_feat["Tahun"].iloc[-1]), int(df_feat["X3"].iloc[-1]))
fc_month_name = BULAN_LIST[fc_month_num - 1]

# Gabungan khusus Sidebar Prediksi & Forecast 2021-2026
df_sidebar_hist = df_full[(df_full["Tahun"] >= 2021) & (df_full["Tahun"] <= 2026) & (df_full["Prediksi_RF"].notna())].copy()
df_sidebar_hist["Is_Forecast"] = False

fc_row_sidebar = pd.DataFrame([{
    "No": max_no + 1,
    "Tahun": fc_year,
    "Bulan": fc_month_name,
    "Periode": fc_next["Periode"],
    "Tanggal": fc_next["Tanggal"],
    "X1": float(fc_next["X1 (Lag-1)"]),
    "X2": float(fc_next["X2 (Lag-2)"]),
    "X3": int(round(float(fc_next["X3 (Bulan ke-)"]))),
    "Jumlah Pengunjung": np.nan,
    "Prediksi_T1": float(fc_next["Prediksi_T1"]),
    "Prediksi_T2": float(fc_next["Prediksi_T2"]),
    "Prediksi_T3": float(fc_next["Prediksi_T3"]),
    "Prediksi_RF": float(fc_next["Prediksi_RF"]),
    "Error": np.nan,
    "Abs_Error": np.nan,
    "Sq_Error": np.nan,
    "APE_Pct": np.nan,
    "Split": "Forecast (t+1)",
    "Is_Forecast": True,
}])

df_pred_2021_2026 = pd.concat([df_sidebar_hist, fc_row_sidebar], ignore_index=True)


# =============================================================================
# SIDEBAR KIRI: PREDIKSI & FORECAST PERIODE 2021–2026
# =============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-header">
            <div class="sidebar-header-title">✈️ Prediksi & Forecast 2021–2026</div>
            <p class="sidebar-header-sub">Cek hasil prediksi model Random Forest manual (<code>model_rf.pkl</code>) per bulan dari 2021 hingga forecast 2026.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    avail_years = sorted(df_pred_2021_2026["Tahun"].dropna().astype(int).unique().tolist())
    default_year_idx = len(avail_years) - 1  # Default ke tahun terbaru (2026)

    sel_year = st.selectbox(
        "Pilih Tahun (2021–2026)",
        options=avail_years,
        index=default_year_idx,
    )

    df_sel_year = df_pred_2021_2026[df_pred_2021_2026["Tahun"] == sel_year].copy()
    month_labels = [
        f"{r['Bulan']} (Forecast)" if r["Is_Forecast"] else str(r["Bulan"])
        for _, r in df_sel_year.iterrows()
    ]
    default_month_idx = len(month_labels) - 1  # Default ke bulan terakhir (Sep 2026 Forecast)

    sel_month_label = st.selectbox(
        "Pilih Bulan",
        options=month_labels,
        index=default_month_idx,
    )

    sel_row = df_sel_year.iloc[month_labels.index(sel_month_label)]
    is_fc = bool(sel_row["Is_Forecast"])
    badge_cls = "sidebar-badge sidebar-badge-fc" if is_fc else "sidebar-badge"

    # Detail baris terpilih di Sidebar
    if is_fc:
        prev_actual = float(df_full["Jumlah Pengunjung"].iloc[-1])
        prev_period = str(df_full["Periode"].iloc[-1])
        delta_fc = float(sel_row["Prediksi_RF"]) - prev_actual
        pct_fc = (delta_fc / prev_actual * 100.0) if prev_actual else 0.0
        comparison_html = (
            f"<b>Acuan ({prev_period}):</b> {prev_actual:,.0f}<br>"
            f"<b>Selisih vs Lalu:</b> {delta_fc:+,.2f} ({pct_fc:+.2f}%)"
        )
    else:
        comparison_html = (
            f"<b>Aktual:</b> {sel_row['Jumlah Pengunjung']:,.0f}<br>"
            f"<b>Galat (Error):</b> {sel_row['Error']:+,.2f}<br>"
            f"<b>APE:</b> {sel_row['APE_Pct']:,.2f}%"
        )

    st.markdown(
        f"""
        <div class="sidebar-card">
            <div class="{badge_cls}">{sel_row['Split']} • {sel_row['Periode']}</div>
            <div class="sidebar-val-label">Hasil Prediksi Random Forest</div>
            <div class="sidebar-val-big">{sel_row['Prediksi_RF']:,.2f}</div>
            <div class="sidebar-meta">
                {comparison_html}
                <hr style="margin: 0.45rem 0; border: none; border-top: 1px solid #E2E8F0;">
                <b>Fitur Input:</b> X1={sel_row['X1']:,.0f} • X2={sel_row['X2']:,.0f} • X3={int(sel_row['X3'])}<br>
                <b>Pohon:</b> T1={sel_row['Prediksi_T1']:,.0f} | T2={sel_row['Prediksi_T2']:,.0f} | T3={sel_row['Prediksi_T3']:,.0f}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Decision path untuk periode yang dipilih di sidebar
    _, _, sb_paths = active_model.predict_one_detailed(sel_row["X1"], sel_row["X2"], int(sel_row["X3"]))
    with st.expander(f"Jejak Keputusan • {sel_row['Periode']}", expanded=False):
        for p_i, p_txt in enumerate(sb_paths, start=1):
            st.caption(f"**T{p_i}:** {p_txt}")

    # Rekap bulanan pada tahun yang dipilih
    with st.expander(f"Rekap Bulanan Tahun {sel_year}", expanded=True):
        df_sb_table = df_sel_year[["Bulan", "Jumlah Pengunjung", "Prediksi_RF"]].rename(
            columns={"Jumlah Pengunjung": "Aktual", "Prediksi_RF": "Prediksi"}
        )
        st.dataframe(
            df_sb_table.style.format({"Aktual": "{:,.0f}", "Prediksi": "{:,.0f}"}, na_rep="Forecast"),
            width="stretch",
            hide_index=True,
            height=min(360, 42 + 35 * len(df_sb_table)),
        )

    st.divider()
    st.markdown("**Filter Rentang Tahun Grafik**")
    all_chart_years = sorted(
        list(set(df_full["Tahun"].dropna().astype(int).unique().tolist() + [fc_year]))
    )
    min_default_yr = 2021 if 2021 in all_chart_years else all_chart_years[0]
    max_default_yr = all_chart_years[-1]

    if len(all_chart_years) >= 2:
        chart_year_range = st.select_slider(
            "Rentang Tahun Tampil",
            options=all_chart_years,
            value=(min_default_yr, max_default_yr),
            label_visibility="collapsed",
        )
    else:
        chart_year_range = (all_chart_years[0], all_chart_years[0])

    highlight_selected = st.checkbox(
        f"Sorot {sel_row['Periode']} di grafik utama",
        value=True,
    )


# =============================================================================
# HERO SECTION (TANPA LABEL "MODE: PICKLE MANUAL EXACT")
# =============================================================================
st.markdown(
    f"""
    <div class="hero-card">
        <div class="hero-badge">✈️ Soekarno-Hatta International Airport • model_rf.pkl</div>
        <h1 class="hero-title">Prediksi Pengunjung Bandara Soekarno-Hatta</h1>
        <p class="hero-subtitle">Implementasi algoritma <b>Random Forest Regressor (CART - SSE Minimum)</b> sesuai perhitungan manual menggunakan model pickle (<code>model_rf.pkl</code>).</p>
        <div class="hero-pills">
            <div class="hero-pill"><span>Data Latih:</span>{len(df_train_eval)} bulan</div>
            <div class="hero-pill"><span>Data Uji:</span>{len(df_test_eval)} bulan</div>
            <div class="hero-pill"><span>Forecast:</span>{fc_next['Periode']} ({fc_next['Prediksi_RF']:,.2f})</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# TABS APLIKASI
# =============================================================================
tab1, tab2, tab3 = st.tabs([
    "Dashboard, Metrik & Grafik",
    "Input Nilai & Tambah Data",
    "Struktur Pohon, Evaluasi & Unduh",
])


# -----------------------------------------------------------------------------
# TAB 1: DASHBOARD, METRIK & GRAFIK
# -----------------------------------------------------------------------------
with tab1:
    ctrl1, ctrl2 = st.columns([2.2, 1.8])
    with ctrl1:
        eval_scope = st.selectbox(
            "Subset Evaluasi Metrik (TAHAP 9)",
            ["Data Uji (Jan–Agu 2026)", "Data Latih (Jan 2022–Des 2025)", "Gabungan (Latih + Uji)"],
            index=0,
        )
    with ctrl2:
        st.markdown("<div style='height: 1.85rem;'></div>", unsafe_allow_html=True)
        show_trees = st.checkbox("Tampilkan garis prediksi tiap pohon (T1, T2, T3)", value=False)

    if eval_scope.startswith("Data Uji"):
        df_metric_view = df_test_eval
    elif eval_scope.startswith("Data Latih"):
        df_metric_view = df_train_eval
    else:
        df_metric_view = df_eval_all

    if len(df_metric_view) > 0:
        metrics = compute_metrics(df_metric_view["Jumlah Pengunjung"].values, df_metric_view["Prediksi_RF"].values)
        m1, m2, m3, m4, m5 = st.columns(5)
        m1.metric("MAE", f"{metrics['MAE']:,.2f}", help="Mean Absolute Error (pengunjung)")
        m2.metric("RMSE", f"{metrics['RMSE']:,.2f}", help="Root Mean Squared Error (pengunjung)")
        m3.metric("MAPE", f"{metrics['MAPE']:,.2f}%", help="Mean Absolute Percentage Error")
        m4.metric("R² (Determinasi)", f"{metrics['R2']:,.2f}%", help="Koefisien Determinasi")
        m5.metric("MSE", f"{metrics['MSE']:,.0f}", help="Mean Squared Error")
    else:
        st.warning("Subset evaluasi kosong. Pastikan jumlah data mencukupi untuk pembagian Data Latih & Data Uji.")

    # Filter data grafik sesuai rentang tahun dari Sidebar
    yr_start, yr_end = chart_year_range
    df_full_chart = df_full[(df_full["Tahun"] >= yr_start) & (df_full["Tahun"] <= yr_end)]
    df_2021_chart = df_2021_eval[(df_2021_eval["Tahun"] >= yr_start) & (df_2021_eval["Tahun"] <= yr_end)] if len(df_2021_eval) > 0 else pd.DataFrame()
    df_train_chart = df_train_eval[(df_train_eval["Tahun"] >= yr_start) & (df_train_eval["Tahun"] <= yr_end)] if len(df_train_eval) > 0 else pd.DataFrame()
    df_test_chart = df_test_eval[(df_test_eval["Tahun"] >= yr_start) & (df_test_eval["Tahun"] <= yr_end)] if len(df_test_eval) > 0 else pd.DataFrame()
    df_ext_chart = df_eval_extended[(df_eval_extended["Tahun"] >= yr_start) & (df_eval_extended["Tahun"] <= yr_end)] if len(df_eval_extended) > 0 else pd.DataFrame()

    # Grafik Utama: Aktual vs Prediksi vs Forecast 1 Bulan
    render_section_header(
        f"Grafik Data Aktual, Prediksi Model, dan Forecast ({yr_start}–{yr_end})",
        f"Menampilkan data historis aktual, prediksi model pada rentang {yr_start}–{yr_end}, serta forecast 1 bulan ke depan ({fc_next['Periode']}).",
    )
    fig = go.Figure()

    if len(df_full_chart) > 0:
        fig.add_trace(go.Scatter(
            x=df_full_chart["Tanggal"],
            y=df_full_chart["Jumlah Pengunjung"],
            mode="lines+markers",
            name="Aktual (Y)",
            line=dict(color="#1E3A8A", width=2.8),
            marker=dict(size=5, color="#1E3A8A"),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.06)",
            hovertemplate="<b>%{x|%B %Y}</b><br>Aktual: %{y:,.0f}<extra></extra>",
        ))

    if len(df_2021_chart) > 0:
        fig.add_trace(go.Scatter(
            x=df_2021_chart["Tanggal"],
            y=df_2021_chart["Prediksi_RF"],
            mode="lines",
            name="Prediksi Historis 2021",
            line=dict(color="#94A3B8", width=2.0, dash="dot"),
            hovertemplate="<b>%{x|%B %Y}</b><br>Prediksi 2021: %{y:,.2f}<extra></extra>",
        ))

    if len(df_train_chart) > 0:
        fig.add_trace(go.Scatter(
            x=df_train_chart["Tanggal"],
            y=df_train_chart["Prediksi_RF"],
            mode="lines",
            name="Prediksi Data Latih",
            line=dict(color="#60A5FA", width=2.2, dash="dot"),
            hovertemplate="<b>%{x|%B %Y}</b><br>Prediksi Latih: %{y:,.2f}<extra></extra>",
        ))

    if len(df_test_chart) > 0:
        fig.add_trace(go.Scatter(
            x=df_test_chart["Tanggal"],
            y=df_test_chart["Prediksi_RF"],
            mode="lines+markers",
            name="Prediksi Data Uji (RF)",
            line=dict(color="#0EA5E9", width=2.8, dash="dash"),
            marker=dict(size=7, color="#0284C7"),
            hovertemplate="<b>%{x|%B %Y}</b><br>Prediksi Uji: %{y:,.2f}<extra></extra>",
        ))

    if show_trees and len(df_ext_chart) > 0:
        for col_t, label_t, clr in [
            ("Prediksi_T1", "Pohon 1 (T1)", "rgba(59,130,246,0.45)"),
            ("Prediksi_T2", "Pohon 2 (T2)", "rgba(99,102,241,0.45)"),
            ("Prediksi_T3", "Pohon 3 (T3)", "rgba(6,182,212,0.5)"),
        ]:
            fig.add_trace(go.Scatter(
                x=df_ext_chart["Tanggal"],
                y=df_ext_chart[col_t],
                mode="lines",
                name=label_t,
                line=dict(color=clr, width=1.6, dash="dot"),
            ))

    if yr_start <= fc_year <= yr_end:
        fc_x = [df_full["Tanggal"].iloc[-1], fc_next["Tanggal"]]
        fc_y = [df_full["Jumlah Pengunjung"].iloc[-1], fc_next["Prediksi_RF"]]
        fig.add_trace(go.Scatter(
            x=fc_x,
            y=fc_y,
            mode="lines+markers",
            name=f"Forecast ({fc_next['Periode']})",
            line=dict(color="#2563EB", width=3.2),
            marker=dict(size=10, symbol="diamond", color="#1D4ED8", line=dict(color="#FFFFFF", width=1.5)),
            hovertemplate="<b>%{x|%B %Y}</b><br>Forecast: %{y:,.2f}<extra></extra>",
        ))

    # Sorot bulan yang dipilih di Sidebar
    if highlight_selected and (yr_start <= int(sel_row["Tahun"]) <= yr_end):
        fig.add_trace(go.Scatter(
            x=[sel_row["Tanggal"]],
            y=[sel_row["Prediksi_RF"]],
            mode="markers",
            name=f"Pilihan Sidebar ({sel_row['Periode']})",
            marker=dict(size=14, symbol="star", color="#F59E0B", line=dict(color="#1E3A8A", width=1.5)),
            hovertemplate=f"<b>Pilihan Sidebar: {sel_row['Periode']}</b><br>Prediksi RF: %{{y:,.2f}}<extra></extra>",
        ))

    if len(df_test_chart) > 0 and len(df_full_chart) > 0:
        split_date = df_test_chart["Tanggal"].iloc[0]
        fig.add_vline(x=split_date, line_width=2, line_dash="dash", line_color="#1D4ED8")
        fig.add_annotation(
            x=split_date,
            y=df_full_chart["Jumlah Pengunjung"].max(),
            text="Mulai Data Uji",
            showarrow=False,
            yshift=10,
            font=dict(color="#1D4ED8", size=12),
        )

    fig.update_layout(
        template="plotly_white",
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
        xaxis=dict(title="Periode (Bulan & Tahun)", gridcolor="#E2E8F0", zeroline=False),
        yaxis=dict(title="Jumlah Pengunjung", gridcolor="#E2E8F0", zeroline=False),
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(255,255,255,0.85)"),
        height=470,
        margin=dict(l=20, r=20, t=45, b=20),
    )
    with st.container(border=True):
        st.plotly_chart(fig, width="stretch")

    # Hasil Forecast 1 Bulan (TAHAP 10)
    render_section_header(
        f"Hasil Forecast {fc_next['Periode']} (TAHAP 10)",
        "Prediksi 1 bulan ke depan sesuai perhitungan manual rata-rata 3 pohon CART.",
    )
    f1, f2, f3, f4 = st.columns(4)
    f1.metric("Pohon 1 (T1)", f"{fc_next['Prediksi_T1']:,.2f}")
    f2.metric("Pohon 2 (T2)", f"{fc_next['Prediksi_T2']:,.2f}")
    f3.metric("Pohon 3 (T3)", f"{fc_next['Prediksi_T3']:,.2f}")
    f4.metric(f"Forecast RF ({fc_next['Periode']})", f"{fc_next['Prediksi_RF']:,.2f}")

    with st.container(border=True):
        st.dataframe(
            df_forecast[["Langkah", "Periode", "X1 (Lag-1)", "X2 (Lag-2)", "X3 (Bulan ke-)", "Prediksi_T1", "Prediksi_T2", "Prediksi_T3", "Prediksi_RF"]].style.format({
                "X1 (Lag-1)": "{:,.2f}",
                "X2 (Lag-2)": "{:,.2f}",
                "X3 (Bulan ke-)": "{:.0f}",
                "Prediksi_T1": "{:,.2f}",
                "Prediksi_T2": "{:,.2f}",
                "Prediksi_T3": "{:,.2f}",
                "Prediksi_RF": "{:,.2f}",
            }),
            width="stretch",
            hide_index=True,
        )

    # Expander Decision Path untuk Forecast TAHAP 10
    _, fc_t_preds, fc_t_paths = active_model.predict_one_detailed(
        float(fc_next["X1 (Lag-1)"]),
        float(fc_next["X2 (Lag-2)"]),
        int(round(float(fc_next["X3 (Bulan ke-)"]))),
    )
    with st.expander(f"Lihat Jejak Perhitungan Manual Forecast ({fc_next['Periode']})", expanded=False):
        for p_idx, p_txt in enumerate(fc_t_paths, start=1):
            st.markdown(
                f"""
                <div class="tree-path-card">
                    <div class="tree-path-title">Pohon {p_idx} (T{p_idx}) = {fc_t_preds[p_idx - 1]:,.2f}</div>
                    <div class="tree-path-body">{p_txt}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Grafik Residual & APE
    if len(df_metric_view) > 0:
        render_section_header(f"Analisis Galat & APE (%) — {eval_scope}")
        col_g1, col_g2 = st.columns(2)
        with col_g1:
            fig_err = go.Figure()
            fig_err.add_trace(go.Bar(
                x=df_metric_view["Tanggal"],
                y=df_metric_view["Error"],
                name="Error (Y - Y_hat)",
                marker_color=["#2563EB" if v >= 0 else "#93C5FD" for v in df_metric_view["Error"]],
            ))
            fig_err.update_layout(
                template="plotly_white",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
                title=dict(text="Distribusi Galat (Error = Aktual - Prediksi)", font=dict(size=14, color="#1E3A8A")),
                xaxis=dict(title="Periode", gridcolor="#F1F5F9"),
                yaxis=dict(title="Galat (Pengunjung)", gridcolor="#E2E8F0"),
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            with st.container(border=True):
                st.plotly_chart(fig_err, width="stretch")

        with col_g2:
            fig_ape = go.Figure()
            fig_ape.add_trace(go.Scatter(
                x=df_metric_view["Tanggal"],
                y=df_metric_view["APE_Pct"],
                mode="lines+markers",
                name="APE (%)",
                line=dict(color="#1D4ED8", width=2.2),
                marker=dict(size=5, color="#1D4ED8"),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)",
            ))
            fig_ape.update_layout(
                template="plotly_white",
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                font=dict(family="Plus Jakarta Sans, sans-serif", color="#0F172A"),
                title=dict(text="Absolute Percentage Error (APE %) per Periode", font=dict(size=14, color="#1E3A8A")),
                xaxis=dict(title="Periode", gridcolor="#F1F5F9"),
                yaxis=dict(title="APE (%)", gridcolor="#E2E8F0"),
                height=340,
                margin=dict(l=20, r=20, t=45, b=20),
            )
            with st.container(border=True):
                st.plotly_chart(fig_ape, width="stretch")


# -----------------------------------------------------------------------------
# TAB 2: INPUT NILAI & TAMBAH DATA BARU
# -----------------------------------------------------------------------------
with tab2:
    render_section_header(
        "Simulasi Input Nilai Fitur (What-If Forecasting)",
        "Default otomatis mengarah ke periode forecast berikutnya. Ubah X1, X2, atau Bulan (X3) untuk melihat prediksi per pohon dan Decision Path.",
    )

    default_t, default_b = next_month_year(int(df_feat["Tahun"].iloc[-1]), int(df_feat["X3"].iloc[-1]))
    default_x1 = float(df_feat["Jumlah Pengunjung"].iloc[-1])
    default_x2 = float(df_feat["Jumlah Pengunjung"].iloc[-2]) if len(df_feat) >= 2 else default_x1

    with st.container(border=True):
        c1, c2, c3, c4 = st.columns(4)
        in_tahun = c1.number_input("Tahun", min_value=2020, max_value=2035, value=default_t, step=1)
        in_bulan_nama = c2.selectbox("Bulan (X3)", BULAN_LIST, index=default_b - 1)
        in_x3 = BULAN_MAP[in_bulan_nama]
        in_x1 = c3.number_input("X1 (Lag-1 / Bulan Lalu)", min_value=0.0, value=default_x1, step=1000.0)
        in_x2 = c4.number_input("X2 (Lag-2 / 2 Bulan Lalu)", min_value=0.0, value=default_x2, step=1000.0)

    rf_sim, tree_preds_sim, tree_paths_sim = active_model.predict_one_detailed(in_x1, in_x2, in_x3)

    if len(tree_preds_sim) >= 3:
        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Prediksi Pohon 1 (T1)", f"{tree_preds_sim[0]:,.2f}")
        r2.metric("Prediksi Pohon 2 (T2)", f"{tree_preds_sim[1]:,.2f}")
        r3.metric("Prediksi Pohon 3 (T3)", f"{tree_preds_sim[2]:,.2f}")
        r4.metric("Hasil Ensemble RF (Y_hat)", f"{rf_sim:,.2f}")
    else:
        r1, r2 = st.columns(2)
        r1.metric("Hasil Ensemble RF (Y_hat)", f"{rf_sim:,.2f}")
        r2.metric("Jumlah Pohon Aktif", f"{len(tree_preds_sim)}")

    st.markdown("**Jejak Keputusan (Decision Path) Masing-Masing Pohon:**")
    for idx, p_text in enumerate(tree_paths_sim, start=1):
        st.markdown(
            f"""
            <div class="tree-path-card">
                <div class="tree-path-title">Pohon {idx} (T{idx})</div>
                <div class="tree-path-body">{p_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.5rem;'></div>", unsafe_allow_html=True)
    render_section_header(
        "Tambah Data Aktual Baru ke Dataset Historis",
        "Masukkan realisasi pengunjung bulan terbaru agar sidebar, tabel historis, metrik evaluasi, dan forecast diperbarui otomatis.",
    )

    with st.form("form_tambah_data"):
        fc1, fc2, fc3 = st.columns(3)
        new_tahun = fc1.number_input("Tahun Baru", min_value=2020, max_value=2035, value=default_t, step=1)
        new_bulan = fc2.selectbox("Bulan Baru", BULAN_LIST, index=default_b - 1)
        new_aktual = fc3.number_input("Jumlah Pengunjung Aktual", min_value=0, value=int(round(fc_next["Prediksi_RF"])), step=500)
        submitted = st.form_submit_button("Tambahkan ke Dataset")

        if submitted:
            exists_mask = (
                (st.session_state.raw_df["Tahun"].astype(int) == int(new_tahun))
                & (st.session_state.raw_df["Bulan"].astype(str) == str(new_bulan))
            )
            if exists_mask.any():
                st.session_state.raw_df.loc[exists_mask, "Jumlah Pengunjung"] = int(new_aktual)
                st.success(f"Data {new_bulan} {new_tahun} sudah ada dan diperbarui menjadi {new_aktual:,} pengunjung.")
            else:
                new_row = pd.DataFrame([{
                    "Tahun": int(new_tahun),
                    "Bulan": new_bulan,
                    "Jumlah Pengunjung": int(new_aktual),
                }])
                st.session_state.raw_df = pd.concat([st.session_state.raw_df, new_row], ignore_index=True)
                st.success(f"Data {new_bulan} {new_tahun} ({new_aktual:,} pengunjung) berhasil ditambahkan!")
            st.rerun()

    with st.expander("Unggah Dataset Sendiri (.xlsx / .csv), Hapus Baris Terakhir, atau Reset", expanded=False):
        uploaded = st.file_uploader(
            "Unggah file Excel (.xlsx) atau CSV",
            type=["xlsx", "csv"],
            help="Kolom wajib: Tahun, Bulan, Jumlah Pengunjung.",
        )
        col_up1, col_up2, col_up3 = st.columns([2, 1, 1])
        with col_up1:
            if uploaded is not None:
                upload_key = f"{uploaded.name}_{uploaded.size}"
                if upload_key != st.session_state.last_uploaded_key:
                    try:
                        if uploaded.name.endswith(".csv"):
                            df_up = pd.read_csv(uploaded)
                        else:
                            xls = pd.ExcelFile(uploaded)
                            sheet = "Data Mentah" if "Data Mentah" in xls.sheet_names else xls.sheet_names[0]
                            df_up = pd.read_excel(uploaded, sheet_name=sheet)
                        if {"Tahun", "Bulan", "Jumlah Pengunjung"}.issubset(df_up.columns):
                            st.session_state.raw_df = df_up[["Tahun", "Bulan", "Jumlah Pengunjung"]].dropna().copy()
                            st.session_state.last_uploaded_key = upload_key
                            st.rerun()
                        else:
                            st.error("File harus memiliki kolom: Tahun, Bulan, Jumlah Pengunjung.")
                    except Exception as e:
                        st.error(f"Gagal membaca file: {e}")
                else:
                    st.success(f"Dataset aktif: {uploaded.name} ({len(st.session_state.raw_df)} baris).")
        with col_up2:
            if st.button("Hapus Baris Terakhir") and len(st.session_state.raw_df) > 3:
                st.session_state.raw_df = st.session_state.raw_df.iloc[:-1].reset_index(drop=True)
                st.rerun()
        with col_up3:
            if st.button("Reset Default (80 Baris)"):
                st.session_state.raw_df = get_default_dataframe()
                st.session_state.last_uploaded_key = None
                st.rerun()


# -----------------------------------------------------------------------------
# TAB 3: STRUKTUR POHON, EVALUASI DATA UJI, RINGKASAN TAHUNAN & UNDUH
# -----------------------------------------------------------------------------
with tab3:
    render_section_header(
        "Ringkasan Struktur Pohon & Nilai Daun (TAHAP 5–7)",
        "Aturan pemisahan node dan nilai rata-rata daun yang tersimpan di model_rf.pkl.",
    )

    leaf_rows = []
    for sp in active_model.manual_specs:
        rf_f, lf_f, rgt_f = sp["root_feature"], sp["left_feature"], sp["right_feature"]
        rt, lt, rgt_t = sp["root_threshold"], sp["left_threshold"], sp["right_threshold"]
        leaf_rows.extend([
            {"Pohon": sp["name"], "Daun": "LL", "Aturan": f"{rf_f} <= {rt:,.2f} dan {lf_f} <= {lt:,.2f}", "Prediksi Daun": sp["leaf_LL"]},
            {"Pohon": sp["name"], "Daun": "LR", "Aturan": f"{rf_f} <= {rt:,.2f} dan {lf_f} > {lt:,.2f}", "Prediksi Daun": sp["leaf_LR"]},
            {"Pohon": sp["name"], "Daun": "RL", "Aturan": f"{rf_f} > {rt:,.2f} dan {rgt_f} <= {rgt_t:,.2f}", "Prediksi Daun": sp["leaf_RL"]},
            {"Pohon": sp["name"], "Daun": "RR", "Aturan": f"{rf_f} > {rt:,.2f} dan {rgt_f} > {rgt_t:,.2f}", "Prediksi Daun": sp["leaf_RR"]},
        ])
    st.dataframe(
        pd.DataFrame(leaf_rows).style.format({"Prediksi Daun": "{:,.2f}"}),
        width="stretch",
        hide_index=True,
    )

    render_section_header(
        "Ringkasan Aktual vs Prediksi per Tahun (2021–2026)",
        "Agregasi rata-rata bulanan dan MAPE per tahun berdasarkan seluruh prediksi periode 2021–2026.",
    )
    if len(df_sidebar_hist) > 0:
        df_yearly = (
            df_sidebar_hist.groupby("Tahun", as_index=False)
            .agg(
                Jumlah_Bulan=("No", "count"),
                Rata_Aktual=("Jumlah Pengunjung", "mean"),
                Rata_Prediksi=("Prediksi_RF", "mean"),
                MAE_Tahunan=("Abs_Error", "mean"),
                MAPE_Tahunan=("APE_Pct", "mean"),
            )
        )
        st.dataframe(
            df_yearly.style.format({
                "Rata_Aktual": "{:,.2f}",
                "Rata_Prediksi": "{:,.2f}",
                "MAE_Tahunan": "{:,.2f}",
                "MAPE_Tahunan": "{:,.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

    render_section_header("Tabel Evaluasi Data Uji (TAHAP 8 & 9)")
    if len(df_test_eval) > 0:
        cols_test = ["No", "Periode", "X1", "X2", "X3", "Jumlah Pengunjung", "Prediksi_T1", "Prediksi_T2", "Prediksi_T3", "Prediksi_RF", "Error", "Abs_Error", "Sq_Error", "APE_Pct"]
        st.dataframe(
            df_test_eval[cols_test].style.format({
                "X1": "{:,.0f}", "X2": "{:,.0f}", "X3": "{:.0f}",
                "Jumlah Pengunjung": "{:,.0f}",
                "Prediksi_T1": "{:,.2f}", "Prediksi_T2": "{:,.2f}", "Prediksi_T3": "{:,.2f}",
                "Prediksi_RF": "{:,.2f}", "Error": "{:,.2f}", "Abs_Error": "{:,.2f}",
                "Sq_Error": "{:,.0f}", "APE_Pct": "{:,.2f}%",
            }),
            width="stretch",
            hide_index=True,
        )

    render_section_header("Tabel Lengkap Data Historis, Fitur (X1, X2, X3) & Hasil Prediksi")
    cols_show = [
        "No", "Tahun", "Bulan", "X3", "Jumlah Pengunjung",
        "X1", "X2", "Split",
        "Prediksi_T1", "Prediksi_T2", "Prediksi_T3", "Prediksi_RF",
        "Error", "Abs_Error", "Sq_Error", "APE_Pct",
    ]
    st.dataframe(
        df_full[cols_show].style.format({
            "Jumlah Pengunjung": "{:,.0f}",
            "X1": "{:,.0f}",
            "X2": "{:,.0f}",
            "Prediksi_T1": "{:,.2f}",
            "Prediksi_T2": "{:,.2f}",
            "Prediksi_T3": "{:,.2f}",
            "Prediksi_RF": "{:,.2f}",
            "Error": "{:,.2f}",
            "Abs_Error": "{:,.2f}",
            "Sq_Error": "{:,.0f}",
            "APE_Pct": "{:,.2f}%",
        }, na_rep="-"),
        width="stretch",
        hide_index=True,
        height=440,
    )

    dl1, dl2, dl3 = st.columns(3)
    csv_bytes = df_full[cols_show].to_csv(index=False).encode("utf-8")
    dl1.download_button(
        "Unduh Tabel Hasil (CSV)",
        data=csv_bytes,
        file_name="hasil_rf_soekarno_hatta.csv",
        mime="text/csv",
    )

    xlsx_buffer = io.BytesIO()
    with pd.ExcelWriter(xlsx_buffer, engine="openpyxl") as writer:
        df_full[cols_show].to_excel(writer, sheet_name="Hasil_Evaluasi", index=False)
        df_forecast.to_excel(writer, sheet_name="Forecast", index=False)
    dl2.download_button(
        "Unduh Tabel & Forecast (Excel)",
        data=xlsx_buffer.getvalue(),
        file_name="hasil_rf_soekarno_hatta.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f_pkl:
            dl3.download_button(
                "Unduh Model Pickle (model_rf.pkl)",
                data=f_pkl.read(),
                file_name="model_rf.pkl",
                mime="application/octet-stream",
            )