from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ------------------------------------------------------------
# Page setup and paths
# ------------------------------------------------------------
st.set_page_config(
    page_title="Churnly | Customer Intelligence",
    page_icon="✦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customer_churn_processed.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_prediction_model.pkl"
METRICS_PATH = BASE_DIR / "data" / "model_performance.csv"
IMPORTANCE_PATH = BASE_DIR / "data" / "feature_importance.csv"

# Midnight Ocean palette
BG = "#0B1220"
PANEL = "#121C2F"
PANEL_ALT = "#1A2740"
CREAM = "#E8F1F8"      # main light text
MUTED = "#93A8BC"
ORANGE = "#2DD4BF"     # primary accent (teal)
GOLD = "#7DD3FC"       # secondary accent (sky blue)
RED = "#F0647A"
GREEN = "#5FD3A0"
GRID = "#2C3E5C"

# ------------------------------------------------------------
# Global styling and lightweight CSS animations
# ------------------------------------------------------------
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

    :root {{
        color-scheme: dark;
        --bg: {BG};
        --panel: {PANEL};
        --panel-alt: {PANEL_ALT};
        --cream: {CREAM};
        --muted: {MUTED};
        --orange: {ORANGE};
        --gold: {GOLD};
    }}

    .stApp {{
        background:
            radial-gradient(circle at 88% 5%, rgba(45,212,191,.13), transparent 27%),
            radial-gradient(circle at 8% 35%, rgba(56,100,180,.12), transparent 30%),
            var(--bg);
        color: var(--cream);
        font-family: 'DM Sans', sans-serif;
    }}

    [data-testid="stSidebar"] {{
        background: linear-gradient(180deg, #101A2C 0%, #0A101C 100%);
        border-right: 1px solid rgba(125,211,252,.16);
    }}
    [data-testid="stSidebar"] * {{ color: var(--cream); }}

    .block-container {{
        padding-top: 2.0rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }}

    h1, h2, h3 {{
        color: var(--cream) !important;
        font-family: 'Playfair Display', Georgia, serif !important;
        letter-spacing: -.3px;
    }}
    p, label, span, div {{ }}
    [data-testid="stMetric"] {{
        background: linear-gradient(145deg, #1A2740, #121C2F);
        border: 1px solid rgba(125,211,252,.18);
        border-radius: 16px;
        padding: 17px 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,.22);
        transition: transform .25s ease, border-color .25s ease, box-shadow .25s ease;
        animation: riseIn .65s ease both;
    }}
    [data-testid="stMetric"]:hover {{
        transform: translateY(-4px);
        border-color: rgba(45,212,191,.65);
        box-shadow: 0 12px 28px rgba(0,0,0,.32);
    }}
    [data-testid="stMetricLabel"] {{ color: #A9BDD0 !important; }}
    [data-testid="stMetricValue"] {{ color: #F4FAFF !important; }}

    .hero {{
        position: relative;
        overflow: hidden;
        padding: 34px 36px;
        border: 1px solid rgba(125,211,252,.23);
        border-radius: 23px;
        background:
            radial-gradient(circle at 86% 25%, rgba(45,212,191,.28), transparent 25%),
            linear-gradient(115deg, #12304A 0%, #0F1D33 55%, #14405A 100%);
        box-shadow: 0 18px 48px rgba(0,0,0,.30);
        margin-bottom: 26px;
        animation: riseIn .7s ease both;
    }}
    .hero:after {{
        content: "";
        position: absolute;
        width: 230px; height: 230px;
        right: 5%; top: -115px;
        border: 1px solid rgba(232,241,248,.18);
        border-radius: 50%;
        box-shadow: 0 0 0 22px rgba(232,241,248,.025),
                    0 0 0 48px rgba(232,241,248,.02);
        animation: orbit 18s linear infinite;
    }}
    .eyebrow {{
        color: #7DD3FC; text-transform: uppercase;
        letter-spacing: 2.6px; font-size: 11px; font-weight: 700;
    }}
    .hero-title {{
        color: #F4FAFF; font-family: 'Playfair Display', Georgia, serif;
        font-size: clamp(32px, 4vw, 48px); line-height: 1.12;
        font-weight: 800; margin: 10px 0 12px;
    }}
    .hero-copy {{ color: #B8CCDD; font-size: 15px; max-width: 650px; }}
    .section-kicker {{
        color: #7DD3FC; text-transform: uppercase;
        letter-spacing: 2px; font-size: 10px; font-weight: 700;
        margin-bottom: 5px;
    }}
    .section-title {{
        font-family: 'Playfair Display', Georgia, serif;
        font-size: 25px; color: #F4FAFF; margin: 0 0 14px;
    }}
    .info-card {{
        background: linear-gradient(145deg, #1A2740, #121C2F);
        border: 1px solid rgba(125,211,252,.17);
        border-radius: 16px; padding: 18px 20px;
        min-height: 112px; transition: all .25s ease;
        animation: riseIn .7s ease both;
    }}
    .info-card:hover {{
        transform: translateY(-3px);
        border-color: rgba(45,212,191,.6);
    }}
    .info-label {{ color: #A9BDD0; font-size: 12px; }}
    .info-value {{ color: #F4FAFF; font-size: 25px; font-weight: 700; margin-top: 8px; }}
    .info-note {{ color: #2DD4BF; font-size: 11px; margin-top: 4px; }}
    .pill {{
        display: inline-block; padding: 6px 11px; border-radius: 30px;
        background: rgba(45,212,191,.14); color: #8FF0E0;
        border: 1px solid rgba(45,212,191,.3); font-size: 11px;
        letter-spacing: .5px; font-weight: 700;
    }}
    div.stButton > button {{
        background: linear-gradient(110deg, #14B8A6, #38BDF8);
        color: #04121A; border: 0; border-radius: 11px;
        padding: .65rem 1.2rem; font-weight: 700;
        transition: all .2s ease;
    }}
    div.stButton > button:hover {{
        background: linear-gradient(110deg, #38BDF8, #7DD3FC);
        color: #04121A; transform: translateY(-2px);
        box-shadow: 0 8px 22px rgba(45,212,191,.25);
    }}
    .field-label {{
        color: #C9D9E8; font-size: 14px; font-weight: 500;
        margin: 8px 0 4px; letter-spacing: .2px;
    }}
    [data-testid="stForm"] p, [data-testid="stForm"] label,
    [data-testid="stForm"] label p, [data-testid="stForm"] label span {{
        color: #C9D9E8 !important;
        -webkit-text-fill-color: #C9D9E8 !important;
        opacity: 1 !important;
    }}
    /* ---- Widget labels (Gender, Tenure, etc.) ---- */
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] *,
    [data-testid="stForm"] label, [data-testid="stForm"] label *,
    .stSelectbox label, .stSelectbox label *, .stNumberInput label, .stNumberInput label *,
    .stRadio label, .stSlider label, .stTextInput label {{
        color: #C9D9E8 !important;
        opacity: 1 !important;
        font-weight: 500;
    }}

    /* ---- Select boxes and inputs: dark background, light text ---- */
    div[data-baseweb="select"],
    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="input"],
    div[data-baseweb="input"] > div,
    div[data-baseweb="base-input"],
    [data-testid="stNumberInput"] input,
    [data-testid="stNumberInputContainer"] {{
        background-color: #16233A !important;
        border-color: rgba(125,211,252,.28) !important;
        border-radius: 10px !important;
    }}
    div[data-baseweb="select"] *,
    div[data-baseweb="input"] input,
    div[data-baseweb="base-input"] input {{
        color: #F4FAFF !important;
        -webkit-text-fill-color: #F4FAFF !important;
    }}
    div[data-baseweb="select"] svg {{ fill: #7DD3FC !important; }}
    div[data-baseweb="select"] > div:hover,
    div[data-baseweb="input"]:focus-within {{
        border-color: rgba(45,212,191,.7) !important;
    }}

    /* ---- Radio buttons: teal accent ---- */
    [data-testid="stRadio"] [role="radiogroup"] label > div:first-child {{
        background-color: #16233A !important;
        border-color: #2DD4BF !important;
    }}
    [data-testid="stRadio"] [role="radiogroup"] label[data-checked="true"] > div:first-child,
    [data-testid="stRadio"] [role="radiogroup"] label:has(input:checked) > div:first-child {{
        background-color: #2DD4BF !important;
    }}
    [data-testid="stRadio"] [role="radiogroup"] label > div:first-child > div {{
        background-color: #04121A !important;
    }}

    /* ---- Selectbox (closed state): cover every Streamlit/BaseWeb version ---- */
    [data-testid="stSelectbox"] [data-baseweb="select"],
    [data-testid="stSelectbox"] [data-baseweb="select"] > div,
    [data-testid="stSelectbox"] div,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] input {{
        background-color: #16233A !important;
    }}
    [data-testid="stSelectbox"] *,
    [data-testid="stSelectbox"] [role="combobox"],
    [data-testid="stSelectbox"] [role="combobox"] *,
    [data-testid="stSelectbox"] [value],
    [data-testid="stSelectbox"] span, [data-testid="stSelectbox"] p {{
        color: #F4FAFF !important;
        -webkit-text-fill-color: #F4FAFF !important;
        opacity: 1 !important;
        visibility: visible !important;
    }}
    [data-testid="stSelectbox"] svg, [data-testid="stSelectbox"] svg * {{
        fill: #7DD3FC !important; color: #7DD3FC !important;
    }}
    [data-testid="stSelectbox"] [data-baseweb="select"] > div {{
        min-height: 44px;
        border: 1px solid rgba(125,211,252,.35) !important;
    }}

    /* ---- Dropdown list (opened): works in popover or portal ---- */
    [role="listbox"], [role="listbox"] ul, ul[role="listbox"] {{
        background-color: #16233A !important;
    }}
    [role="option"], [role="option"] *, [data-testid="stSelectboxVirtualDropdown"] * {{
        background-color: #16233A !important;
        color: #E8F1F8 !important;
        -webkit-text-fill-color: #E8F1F8 !important;
        opacity: 1 !important;
    }}
    [role="option"]:hover, [role="option"]:hover *,
    [role="option"][aria-selected="true"], [role="option"][aria-selected="true"] * {{
        background-color: #1F3A56 !important;
        color: #7DD3FC !important;
        -webkit-text-fill-color: #7DD3FC !important;
    }}

    /* ---- Number input: every inner layer dark, value text light ---- */
    [data-testid="stNumberInput"],
    [data-testid="stNumberInput"] > div,
    [data-testid="stNumberInput"] div,
    [data-testid="stNumberInput"] input,
    div[data-baseweb="input"] *,
    div[data-baseweb="base-input"] * {{
        background-color: #16233A !important;
    }}
    [data-testid="stNumberInput"] input,
    input[type="number"], input[type="text"] {{
        color: #F4FAFF !important;
        -webkit-text-fill-color: #F4FAFF !important;
        caret-color: #2DD4BF !important;
        opacity: 1 !important;
        font-weight: 500;
    }}
    input:disabled {{
        color: #F4FAFF !important;
        -webkit-text-fill-color: #F4FAFF !important;
    }}
    /* ---- Select: inner layers dark, selected value light ---- */
    div[data-baseweb="select"] div,
    div[data-baseweb="select"] input {{
        background-color: #16233A !important;
        color: #F4FAFF !important;
        -webkit-text-fill-color: #F4FAFF !important;
        opacity: 1 !important;
    }}

    /* ---- Number input + / - buttons ---- */
    [data-testid="stNumberInput"] button {{
        background-color: #1F3050 !important;
        color: #F4FAFF !important;
        border: 0 !important;
    }}
    [data-testid="stNumberInput"] button:hover {{
        background-color: #2DD4BF !important;
        color: #04121A !important;
    }}
    [data-testid="stNumberInput"] button svg {{ fill: currentColor !important; }}

    /* ---- Dropdown option list (popup) ---- */
    div[data-baseweb="popover"] > div,
    div[data-baseweb="popover"] ul,
    div[data-baseweb="menu"] {{
        background-color: #16233A !important;
        border: 1px solid rgba(125,211,252,.25);
        border-radius: 10px;
    }}
    div[data-baseweb="popover"] li,
    div[data-baseweb="menu"] li,
    div[data-baseweb="popover"] li * {{
        background-color: #16233A !important;
        color: #E8F1F8 !important;
    }}
    div[data-baseweb="popover"] li:hover,
    div[data-baseweb="popover"] li[aria-selected="true"],
    div[data-baseweb="menu"] li:hover {{
        background-color: #1F3A56 !important;
        color: #7DD3FC !important;
    }}

    /* ---- Form container box ---- */
    [data-testid="stForm"] {{
        background: rgba(18,28,47,.55);
        border: 1px solid rgba(125,211,252,.18);
        border-radius: 18px;
        padding: 22px;
    }}
    .small-muted {{ color: #93A8BC; font-size: 12px; }}
    @keyframes riseIn {{
        from {{ opacity: 0; transform: translateY(12px); }}
        to {{ opacity: 1; transform: translateY(0); }}
    }}
    @keyframes orbit {{ from {{ transform: rotate(0deg); }} to {{ transform: rotate(360deg); }} }}
    @media (prefers-reduced-motion: reduce) {{
        *, *:before, *:after {{ animation: none !important; transition: none !important; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)

# ------------------------------------------------------------
# Load project files
# ------------------------------------------------------------
@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():
    return pd.read_csv(METRICS_PATH)


@st.cache_data
def load_importance():
    return pd.read_csv(IMPORTANCE_PATH)


try:
    model = load_model()
    df = load_data()
    metrics = load_metrics()
    feature_importance = load_importance()
except Exception as exc:
    st.error(f"Project files could not be loaded: {exc}")
    st.info("Check that the data/ and models/ folders contain the required project files.")
    st.stop()

# ------------------------------------------------------------
# Reusable chart styling
# ------------------------------------------------------------
def style_axis(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=CREAM, labelsize=9)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.title.set_color(CREAM)
    for spine in ax.spines.values():
        spine.set_color(GRID)
    ax.grid(axis="y", color=GRID, alpha=0.35, linewidth=0.7)
    ax.set_axisbelow(True)


def show_figure(fig):
    fig.patch.set_facecolor(BG)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)


def section_heading(kicker, title):
    st.markdown(
        f'<div class="section-kicker">{kicker}</div><div class="section-title">{title}</div>',
        unsafe_allow_html=True,
    )


def metric_card(label, value, note=""):
    st.markdown(
        f"""
        <div class="info-card">
            <div class="info-label">{label}</div>
            <div class="info-value">{value}</div>
            <div class="info-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def field_label(text):
    st.markdown(f'<div class="field-label">{text}</div>', unsafe_allow_html=True)


def select_field(label, options, **kwargs):
    """Selectbox with a custom, always-visible label."""
    field_label(label)
    return st.selectbox(label, options, label_visibility="collapsed", **kwargs)


def number_field(label, **kwargs):
    """Number input with a custom, always-visible label."""
    field_label(label)
    return st.number_input(label, label_visibility="collapsed", **kwargs)


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 4px 22px">
            <div style="font-family:Georgia,serif;font-size:27px;font-weight:800;color:#F4FAFF">
                CHURN<span style="color:#2DD4BF">LY</span>
            </div>
            <div style="font-size:10px;letter-spacing:2.1px;color:#93A8BC;margin-top:4px">
                CUSTOMER INTELLIGENCE
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<span class="pill">AI POWERED ANALYTICS</span>', unsafe_allow_html=True)
    st.write("")
    page = st.radio(
        "NAVIGATION",
        [
            "Overview",
            "Churn Analysis",
            "Predict Churn",
            "Model Comparison",
            "Feature Insights",
            "Retention Strategy",
            "About Project",
        ],
        label_visibility="visible",
    )
    st.markdown("---")
    st.markdown(
        '<div class="small-muted">MODEL STATUS</div>'
        '<div style="color:#5FD3A0;font-weight:700;margin-top:6px">● Trained model ready</div>',
        unsafe_allow_html=True,
    )
    st.caption("Customer Churn Prediction · ML Classification")


# ------------------------------------------------------------
# Overview dashboard
# ------------------------------------------------------------
if page == "Overview":
    total_customers = len(df)
    churned = int(df["Churn"].sum())
    active = total_customers - churned
    churn_rate = churned / total_customers * 100 if total_customers else 0
    avg_monthly = df["MonthlyCharges"].mean()

    st.markdown(
        """
        <div class="hero">
            <div class="eyebrow">CUSTOMER INTELLIGENCE PLATFORM</div>
            <div class="hero-title">Understand customers.<br>Predict churn. Retain loyalty.</div>
            <div class="hero-copy">
                Turn customer data into actionable retention insights with machine learning.
                Explore churn patterns, compare classification models and identify customers
                who may need attention.
            </div>
            <div style="margin-top:20px"><span class="pill">LIVE DATASET OVERVIEW</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_heading("AT A GLANCE", "Your customer portfolio")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL CUSTOMERS", f"{total_customers:,}", "Customers in the dataset")
    with c2:
        metric_card("ACTIVE CUSTOMERS", f"{active:,}", "Currently retained")
    with c3:
        metric_card("CHURNED CUSTOMERS", f"{churned:,}", "Customers who left")
    with c4:
        metric_card("CHURN RATE", f"{churn_rate:.2f}%", f"Avg. monthly charge ${avg_monthly:.2f}")

    st.write("")
    left, right = st.columns([1, 1.25])

    with left:
        section_heading("CUSTOMER STATUS", "Active vs churned")
        fig, ax = plt.subplots(figsize=(5, 3.5))
        wedges, _ = ax.pie(
            [active, churned],
            startangle=90,
            colors=[GOLD, ORANGE],
            wedgeprops={"width": 0.34, "edgecolor": BG, "linewidth": 3},
        )
        ax.text(0, 0.06, f"{churn_rate:.1f}%", ha="center", va="center",
                color=CREAM, fontsize=23, fontweight="bold")
        ax.text(0, -0.18, "CHURN RATE", ha="center", va="center",
                color=MUTED, fontsize=8)
        ax.legend(wedges, [f"Active  {active:,}", f"Churned  {churned:,}"],
                  loc="lower center", bbox_to_anchor=(0.5, -0.12),
                  ncol=2, frameon=False, labelcolor=CREAM, fontsize=9)
        ax.set_aspect("equal")
        show_figure(fig)

    with right:
        section_heading("REVENUE SNAPSHOT", "Monthly charges distribution")
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.hist(df["MonthlyCharges"].dropna(), bins=22, color=ORANGE,
                edgecolor=BG, alpha=0.92)
        ax.set_xlabel("Monthly charges")
        ax.set_ylabel("Number of customers")
        ax.set_title("Customer monthly charges", loc="left", fontsize=12, pad=12)
        style_axis(ax)
        show_figure(fig)

    section_heading("CUSTOMER TENURE", "How long have customers stayed?")
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.hist(df["tenure"].dropna(), bins=18, color=GOLD,
            edgecolor=BG, alpha=0.95)
    ax.set_xlabel("Tenure (months)")
    ax.set_ylabel("Number of customers")
    ax.set_title("Tenure distribution", loc="left", fontsize=12, pad=12)
    style_axis(ax)
    show_figure(fig)


# ------------------------------------------------------------
# Churn analysis
# ------------------------------------------------------------
elif page == "Churn Analysis":
    section_heading("DATA EXPLORATION", "Explore customer churn patterns")
    st.caption("These charts are calculated directly from the project's existing processed dataset.")

    def churn_rate_by(column):
        grouped = df.groupby(column, dropna=False)["Churn"].mean().mul(100).sort_values(ascending=False)
        return grouped

    available_columns = [
        col for col in
        ["Contract", "InternetService", "PaymentMethod", "TenureSegment",
         "MonthlyChargesCategory", "PaperlessBilling", "Partner", "Dependents"]
        if col in df.columns
    ]

    selected = select_field("Choose a customer attribute", available_columns)
    rates = churn_rate_by(selected)

    left, right = st.columns([1.1, 1])
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        rates.sort_values().plot(kind="barh", ax=ax, color=ORANGE, edgecolor=BG)
        ax.set_xlabel("Churn rate (%)")
        ax.set_ylabel("")
        ax.set_title(f"Churn rate by {selected}", loc="left", fontsize=12, pad=12)
        style_axis(ax)
        show_figure(fig)

    with right:
        counts = df.groupby(selected, dropna=False)["Churn"].agg(["count", "sum"])
        counts = counts.rename(columns={"count": "Customers", "sum": "Churned"})
        counts["Churn Rate (%)"] = (counts["Churned"] / counts["Customers"] * 100).round(2)
        st.markdown("#### Customer breakdown")
        st.dataframe(counts, use_container_width=True)

    st.write("")
    section_heading("CHARGE PATTERNS", "Monthly charges: active vs churned")
    fig, ax = plt.subplots(figsize=(10, 3.8))
    for churn_value, label, color in [(0, "Active", GOLD), (1, "Churned", ORANGE)]:
        subset = df.loc[df["Churn"] == churn_value, "MonthlyCharges"].dropna()
        ax.hist(subset, bins=22, alpha=0.58, label=label, color=color, edgecolor=BG)
    ax.set_xlabel("Monthly charges")
    ax.set_ylabel("Number of customers")
    ax.set_title("Monthly charges by churn status", loc="left", fontsize=12, pad=12)
    ax.legend(frameon=False, labelcolor=CREAM)
    style_axis(ax)
    show_figure(fig)


# ------------------------------------------------------------
# Churn prediction
# ------------------------------------------------------------
elif page == "Predict Churn":
    section_heading("MACHINE LEARNING", "Predict customer churn")
    st.markdown(
        '<p class="small-muted">Enter customer details to estimate churn probability using the selected trained model.</p>',
        unsafe_allow_html=True,
    )

    with st.form("prediction_form"):
        left, right = st.columns(2)

        with left:
            gender = select_field("Gender", ["Female", "Male"])
            senior_citizen = select_field("Senior Citizen", [0, 1])
            partner = select_field("Partner", ["Yes", "No"])
            dependents = select_field("Dependents", ["Yes", "No"])
            tenure = number_field("Tenure (months)", min_value=0, max_value=72, value=12)
            phone_service = select_field("Phone Service", ["Yes", "No"])
            multiple_lines = select_field("Multiple Lines", ["Yes", "No", "No phone service"])
            internet_service = select_field("Internet Service", ["DSL", "Fiber optic", "No"])
            online_security = select_field("Online Security", ["Yes", "No", "No internet service"])
            online_backup = select_field("Online Backup", ["Yes", "No", "No internet service"])

        with right:
            device_protection = select_field("Device Protection", ["Yes", "No", "No internet service"])
            tech_support = select_field("Tech Support", ["Yes", "No", "No internet service"])
            streaming_tv = select_field("Streaming TV", ["Yes", "No", "No internet service"])
            streaming_movies = select_field("Streaming Movies", ["Yes", "No", "No internet service"])
            contract = select_field("Contract", ["Month-to-month", "One year", "Two year"])
            paperless_billing = select_field("Paperless Billing", ["Yes", "No"])
            payment_method = select_field(
                "Payment Method",
                ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
            )
            monthly_charges = number_field("Monthly Charges", min_value=0.0, value=70.0, step=1.0)
            total_charges = number_field(
                "Total Charges", min_value=0.0, value=float(monthly_charges * tenure), step=1.0
            )

        submitted = st.form_submit_button("✦  Predict Churn", use_container_width=True)

    if submitted:
        if tenure <= 12:
            tenure_segment = "New Customer"
        elif tenure <= 48:
            tenure_segment = "Regular Customer"
        else:
            tenure_segment = "Loyal Customer"

        low_q = df["MonthlyCharges"].quantile(0.33)
        high_q = df["MonthlyCharges"].quantile(0.66)
        if monthly_charges <= low_q:
            monthly_category = "Low Spend"
        elif monthly_charges <= high_q:
            monthly_category = "Medium Spend"
        else:
            monthly_category = "High Spend"

        service_values = [
            phone_service, multiple_lines, internet_service, online_security,
            online_backup, device_protection, tech_support, streaming_tv, streaming_movies
        ]
        service_count = sum(value in ["Yes", "DSL", "Fiber optic"] for value in service_values)
        contract_risk_score = {"Month-to-month": 3, "One year": 2, "Two year": 1}[contract]

        input_data = pd.DataFrame({
            "gender": [gender],
            "SeniorCitizen": [senior_citizen],
            "Partner": [partner],
            "Dependents": [dependents],
            "tenure": [tenure],
            "PhoneService": [phone_service],
            "MultipleLines": [multiple_lines],
            "InternetService": [internet_service],
            "OnlineSecurity": [online_security],
            "OnlineBackup": [online_backup],
            "DeviceProtection": [device_protection],
            "TechSupport": [tech_support],
            "StreamingTV": [streaming_tv],
            "StreamingMovies": [streaming_movies],
            "Contract": [contract],
            "PaperlessBilling": [paperless_billing],
            "PaymentMethod": [payment_method],
            "MonthlyCharges": [monthly_charges],
            "TotalCharges": [total_charges],
            "TenureSegment": [tenure_segment],
            "MonthlyChargesCategory": [monthly_category],
            "TotalRevenue": [monthly_charges * tenure],
            "ServiceCount": [service_count],
            "ContractRiskScore": [contract_risk_score],
        })

        try:
            prediction = int(model.predict(input_data)[0])
            probability = float(model.predict_proba(input_data)[0][1])
            st.write("")
            section_heading("PREDICTION RESULT", "Customer risk assessment")
            gauge_col, result_col = st.columns([1, 1.5])

            with gauge_col:
                fig, ax = plt.subplots(figsize=(4, 2.8), subplot_kw={"projection": "polar"})
                ax.set_theta_zero_location("W")
                ax.set_theta_direction(-1)
                ax.barh(0, np.pi, left=0, height=0.34, color="#243553", edgecolor="none")
                ax.barh(0, np.pi * probability, left=0, height=0.34,
                        color=RED if probability >= 0.5 else GREEN, edgecolor="none")
                ax.set_ylim(-0.7, 0.7)
                ax.set_yticks([])
                ax.set_xticks([])
                ax.spines["polar"].set_visible(False)
                ax.text(np.pi / 2, 0, f"{probability * 100:.1f}%",
                        ha="center", va="center", color=CREAM, fontsize=21, fontweight="bold")
                ax.set_facecolor(BG)
                show_figure(fig)

            with result_col:
                if prediction == 1:
                    st.error(f"⚠️ Higher churn risk — {probability * 100:.1f}% predicted probability")
                    st.markdown("**Suggested action**")
                    st.write("Contact the customer, understand their concerns and consider a suitable retention offer.")
                else:
                    st.success(f"✓ Lower churn risk — {(1 - probability) * 100:.1f}% predicted retention likelihood")
                    st.markdown("**Suggested action**")
                    st.write("Continue positive engagement and monitor service satisfaction.")

            st.caption("This is a model estimate, not a guarantee of future customer behaviour.")
        except Exception as exc:
            st.error(f"Prediction could not be generated: {exc}")


# ------------------------------------------------------------
# Model comparison
# ------------------------------------------------------------
elif page == "Model Comparison":
    section_heading("MODEL EVALUATION", "Compare classification algorithms")
    st.caption("All three models were evaluated on the same 80/20 stratified train-test split.")

    display_metrics = metrics.copy()
    st.dataframe(display_metrics.style.format({
        col: "{:.3f}" for col in display_metrics.select_dtypes(include="number").columns
    }), use_container_width=True, hide_index=True)

    metric_choice = select_field(
        "Choose metric to compare",
        ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    )
    fig, ax = plt.subplots(figsize=(9, 4))
    ordered = display_metrics.sort_values(metric_choice, ascending=True)
    bars = ax.barh(ordered["Model"], ordered[metric_choice],
                   color=["#3B82F6", GOLD, ORANGE][:len(ordered)], edgecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_xlabel(metric_choice)
    ax.set_title(f"{metric_choice} comparison", loc="left", fontsize=13, pad=12)
    for bar in bars:
        ax.text(bar.get_width() + 0.012, bar.get_y() + bar.get_height()/2,
                f"{bar.get_width():.3f}", va="center", color=CREAM, fontsize=9)
    style_axis(ax)
    show_figure(fig)

    st.info(
        "Interpretation: Logistic Regression achieved the strongest F1 Score and ROC-AUC "
        "in the current experiment, while Gaussian Naive Bayes achieved the highest Recall. "
        "The preferred model depends on the business cost of missed churners versus false alarms."
    )


# ------------------------------------------------------------
# Feature insights
# ------------------------------------------------------------
elif page == "Feature Insights":
    section_heading("MODEL EXPLAINABILITY", "What influences churn predictions?")
    st.caption("Feature importance shown here is calculated from the Decision Tree model.")
    top_features = feature_importance.head(12).sort_values("Importance", ascending=True)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.barh(top_features["Feature"], top_features["Importance"],
            color=ORANGE, edgecolor=BG)
    ax.set_xlabel("Decision Tree importance")
    ax.set_title("Most influential features", loc="left", fontsize=13, pad=12)
    style_axis(ax)
    show_figure(fig)

    st.dataframe(feature_importance.head(12), use_container_width=True, hide_index=True)


# ------------------------------------------------------------
# Retention strategy
# ------------------------------------------------------------
elif page == "Retention Strategy":
    section_heading("FROM INSIGHT TO ACTION", "Customer retention strategy")
    recommendations = [
        ("01", "Review month-to-month contracts",
         "Customers on shorter contracts may need stronger engagement and clear value communication."),
        ("02", "Monitor high monthly charges",
         "Review whether customers understand the value of their plan and whether a suitable package is available."),
        ("03", "Support new customers",
         "Early onboarding and proactive service check-ins can help identify issues before customers leave."),
        ("04", "Improve service experience",
         "Use support interactions and service feedback to identify recurring customer pain points."),
        ("05", "Prioritize model-flagged customers",
         "Use churn probability as a decision-support signal, then validate with customer context before taking action."),
    ]
    for number, title, description in recommendations:
        st.markdown(
            f"""
            <div class="info-card" style="margin-bottom:13px;min-height:unset">
                <div style="color:#2DD4BF;font-size:12px;font-weight:800;letter-spacing:1px">{number}</div>
                <div style="color:#F4FAFF;font-family:Georgia,serif;font-size:20px;margin:5px 0">{title}</div>
                <div style="color:#93A8BC;font-size:13px">{description}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ------------------------------------------------------------
# About project
# ------------------------------------------------------------
elif page == "About Project":
    section_heading("PROJECT INFORMATION", "Customer churn prediction")
    st.markdown(
        """
        This project applies supervised machine learning classification to estimate
        whether a customer may leave a service provider.

        **Algorithms implemented**
        - Logistic Regression
        - Decision Tree Classifier
        - Gaussian Naive Bayes

        **Evaluation metrics**
        - Accuracy
        - Precision
        - Recall
        - F1 Score
        - ROC-AUC

        **Dataset**
        The application uses the project's existing processed customer dataset.
        The model pipeline performs numerical scaling and categorical encoding
        before classification.
        """
    )
    st.markdown(
        '<div class="info-card"><div class="info-label">EXPERIMENT SETUP</div>'
        '<div class="info-value">80 / 20</div>'
        '<div class="info-note">Stratified train-test split · random_state = 42</div></div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div style="border-top:1px solid rgba(125,211,252,.16);margin-top:42px;padding-top:16px;
                color:#6C8299;font-size:11px;text-align:center;letter-spacing:.5px">
        CHURNLY · CUSTOMER INTELLIGENCE · MACHINE LEARNING CLASSIFICATION
    </div>
    """,
    unsafe_allow_html=True,
)
