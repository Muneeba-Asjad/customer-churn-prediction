import html
import time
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
AMBER = "#F5C06B"
GRID = "#2C3E5C"

# ------------------------------------------------------------
# Global styling
# Design rule: the page is dark, but form inputs are LIGHT with DARK text,
# so what the user types / selects is always clearly readable.
# ------------------------------------------------------------
CSS = """
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700;800&display=swap');

:root {
    --bg: #0B1220; --panel: #121C2F; --panel-alt: #1A2740;
    --cream: #E8F1F8; --muted: #93A8BC; --teal: #2DD4BF; --sky: #7DD3FC;
}

.stApp {
    background:
        radial-gradient(circle at 88% 5%, rgba(45,212,191,.13), transparent 27%),
        radial-gradient(circle at 8% 35%, rgba(56,100,180,.12), transparent 30%),
        var(--bg);
    color: var(--cream);
    font-family: 'DM Sans', sans-serif;
}
[data-testid="stHeader"] { background: transparent; }

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101A2C 0%, #0A101C 100%);
    border-right: 1px solid rgba(125,211,252,.16);
}
[data-testid="stSidebar"] * { color: var(--cream); }

.block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1500px; }

h1, h2, h3, h4, h5, h6 {
    color: var(--cream) !important;
    font-family: 'Playfair Display', Georgia, serif !important;
    letter-spacing: -.3px;
}

/* ---------- Normal text everywhere (captions, paragraphs, lists) ---------- */
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] strong,
[data-testid="stMarkdownContainer"] em,
[data-testid="stCaptionContainer"],
[data-testid="stCaptionContainer"] * {
    color: #D5E3EF !important;
}

/* ---------- Form box ---------- */
[data-testid="stForm"] {
    background: rgba(18,28,47,.55);
    border: 1px solid rgba(125,211,252,.18);
    border-radius: 18px;
    padding: 22px;
}
.field-label {
    color: #C9D9E8; font-size: 14px; font-weight: 500;
    margin: 8px 0 4px; letter-spacing: .2px;
}

/* ---------- Inputs: light box + dark text (always readable) ---------- */
div[data-baseweb="select"] > div,
div[data-baseweb="input"],
div[data-baseweb="base-input"] {
    background-color: #EEF5FA !important;
    border: 1px solid rgba(125,211,252,.55) !important;
    border-radius: 10px !important;
}
div[data-baseweb="select"] *,
div[data-baseweb="input"] input,
div[data-baseweb="base-input"] input,
[data-testid="stNumberInput"] input {
    color: #0B1220 !important;
    -webkit-text-fill-color: #0B1220 !important;
    opacity: 1 !important;
    font-weight: 500;
}
[data-testid="stNumberInput"] input { background-color: #EEF5FA !important; }
div[data-baseweb="select"] svg { fill: #0B1220 !important; }
[data-testid="stNumberInput"] button {
    background-color: #D6E6F2 !important;
    color: #0B1220 !important;
    border: 0 !important;
}
[data-testid="stNumberInput"] button:hover { background-color: #2DD4BF !important; }
[data-testid="stNumberInput"] button svg { fill: #0B1220 !important; }

/* ---------- Dropdown option list ---------- */
div[data-baseweb="popover"] > div,
div[data-baseweb="popover"] ul,
div[data-baseweb="menu"],
[role="listbox"] {
    background-color: #FFFFFF !important;
    border-radius: 10px;
}
div[data-baseweb="popover"] li,
div[data-baseweb="popover"] li *,
[role="option"], [role="option"] * {
    background-color: #FFFFFF !important;
    color: #0B1220 !important;
    -webkit-text-fill-color: #0B1220 !important;
    opacity: 1 !important;
}
div[data-baseweb="popover"] li:hover, div[data-baseweb="popover"] li:hover *,
[role="option"]:hover, [role="option"]:hover *,
[role="option"][aria-selected="true"], [role="option"][aria-selected="true"] * {
    background-color: #CFF5EF !important;
}

/* ---------- Buttons ---------- */
div.stButton > button,
button[data-testid^="stBaseButton"],
[data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button {
    background: linear-gradient(110deg, #14B8A6, #38BDF8) !important;
    color: #04121A !important; border: 0 !important; border-radius: 11px !important;
    padding: .65rem 1.2rem; font-weight: 700; transition: all .2s ease;
}
div.stButton > button *, button[data-testid^="stBaseButton"] *,
[data-testid="stFormSubmitButton"] button *, [data-testid="stDownloadButton"] button * {
    color: #04121A !important;
}
div.stButton > button:hover, button[data-testid^="stBaseButton"]:hover,
[data-testid="stFormSubmitButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {
    background: linear-gradient(110deg, #38BDF8, #7DD3FC) !important;
    transform: translateY(-2px); box-shadow: 0 8px 22px rgba(45,212,191,.25);
}

/* ---------- Metric cards ---------- */
[data-testid="stMetric"] {
    background: linear-gradient(145deg, #1A2740, #121C2F);
    border: 1px solid rgba(125,211,252,.18); border-radius: 16px; padding: 17px 18px;
}
[data-testid="stMetricLabel"] { color: #A9BDD0 !important; }
[data-testid="stMetricValue"] { color: #F4FAFF !important; }

/* ---------- Hero + cards ---------- */
.hero {
    position: relative; overflow: hidden; padding: 34px 36px;
    border: 1px solid rgba(125,211,252,.23); border-radius: 23px;
    background:
        radial-gradient(circle at 86% 25%, rgba(45,212,191,.28), transparent 25%),
        linear-gradient(115deg, #12304A 0%, #0F1D33 55%, #14405A 100%);
    box-shadow: 0 18px 48px rgba(0,0,0,.30); margin-bottom: 26px;
    animation: riseIn .7s ease both;
}
.hero:after {
    content: ""; position: absolute; width: 230px; height: 230px;
    right: 5%; top: -115px; border: 1px solid rgba(232,241,248,.18); border-radius: 50%;
    box-shadow: 0 0 0 22px rgba(232,241,248,.025), 0 0 0 48px rgba(232,241,248,.02);
    animation: orbit 18s linear infinite;
}
.eyebrow { color: #7DD3FC; text-transform: uppercase; letter-spacing: 2.6px; font-size: 11px; font-weight: 700; }
.hero-title {
    color: #F4FAFF; font-family: 'Playfair Display', Georgia, serif;
    font-size: clamp(32px, 4vw, 48px); line-height: 1.12; font-weight: 800; margin: 10px 0 12px;
}
.hero-copy { color: #B8CCDD; font-size: 15px; max-width: 650px; }
.section-kicker { color: #7DD3FC; text-transform: uppercase; letter-spacing: 2px; font-size: 10px; font-weight: 700; margin-bottom: 5px; }
.section-title { font-family: 'Playfair Display', Georgia, serif; font-size: 25px; color: #F4FAFF; margin: 0 0 14px; }
.info-card {
    background: linear-gradient(145deg, #1A2740, #121C2F);
    border: 1px solid rgba(125,211,252,.17); border-radius: 16px; padding: 18px 20px;
    min-height: 112px; transition: all .25s ease; animation: riseIn .7s ease both;
}
.info-card:hover { transform: translateY(-3px); border-color: rgba(45,212,191,.6); }
.info-label { color: #A9BDD0; font-size: 12px; }
.info-value { color: #F4FAFF; font-size: 25px; font-weight: 700; margin-top: 8px; }
.info-note { color: #2DD4BF; font-size: 11px; margin-top: 4px; }
.pill {
    display: inline-block; padding: 6px 11px; border-radius: 30px;
    background: rgba(45,212,191,.14); color: #8FF0E0; border: 1px solid rgba(45,212,191,.3);
    font-size: 11px; letter-spacing: .5px; font-weight: 700;
}
.small-muted { color: #93A8BC; font-size: 12px; }

/* ---------- Callout boxes (replace st.info / st.error / st.success) ---------- */
.callout {
    border-radius: 14px; padding: 16px 18px; margin: 4px 0 14px;
    background: rgba(125,211,252,.08); border: 1px solid rgba(125,211,252,.25);
    border-left: 5px solid #7DD3FC;
}
.callout.risk { background: rgba(240,100,122,.10); border-color: rgba(240,100,122,.35); border-left-color: #F0647A; }
.callout.safe { background: rgba(95,211,160,.10); border-color: rgba(95,211,160,.35); border-left-color: #5FD3A0; }
.callout.warn { background: rgba(245,192,107,.10); border-color: rgba(245,192,107,.35); border-left-color: #F5C06B; }
.callout-title { color: #F4FAFF; font-weight: 700; font-size: 17px; margin-bottom: 4px; }
.callout-body { color: #D5E3EF; font-size: 14px; line-height: 1.55; }

/* ---------- Tables ---------- */
.table-wrap {
    overflow-x: auto; background: #121C2F; margin: 6px 0 20px;
    border: 1px solid rgba(125,211,252,.20); border-radius: 14px;
}
.report-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.report-table th {
    background: #1A2740; color: #7DD3FC; text-align: left; padding: 12px 14px;
    font-size: 11.5px; letter-spacing: .9px; text-transform: uppercase; white-space: nowrap;
}
.report-table td { padding: 11px 14px; border-top: 1px solid rgba(125,211,252,.10); color: #E8F1F8; }
.report-table td.k { color: #A9BDD0; font-weight: 600; }
.report-table tbody tr:hover td { background: rgba(45,212,191,.07); }
.tag { font-weight: 700; padding: 3px 10px; border-radius: 20px; font-size: 12.5px; white-space: nowrap; display: inline-block; }
.tag-high { color: #F0647A; background: rgba(240,100,122,.14); }
.tag-mid  { color: #F5C06B; background: rgba(245,192,107,.14); }
.tag-low  { color: #5FD3A0; background: rgba(95,211,160,.14); }


/* =====================================================================
   POLISH LAYER: animations & visual effects (never changes text colours
   of inputs, so readability stays intact)
   ===================================================================== */
.stApp { position: relative; isolation: isolate; }
[data-testid="stAppViewContainer"], [data-testid="stMain"] { background: transparent !important; }

/* Slowly drifting aurora behind everything */
.stApp::before {
    content: ""; position: fixed; inset: -20%; z-index: -1; pointer-events: none;
    background:
        radial-gradient(40% 35% at 18% 22%, rgba(45,212,191,.17), transparent 70%),
        radial-gradient(35% 40% at 82% 28%, rgba(56,130,246,.16), transparent 70%),
        radial-gradient(40% 40% at 52% 92%, rgba(125,211,252,.10), transparent 70%);
    filter: blur(28px);
    animation: aurora 26s ease-in-out infinite alternate;
}
@keyframes aurora {
    0%   { transform: translate3d(0,0,0) scale(1); }
    100% { transform: translate3d(-4%,3%,0) scale(1.14); }
}

/* Page fade-in */
.block-container { animation: pageIn .7s ease both; }
@keyframes pageIn { from { opacity: 0; transform: translateY(10px); } to { opacity: 1; transform: none; } }

/* Custom scrollbar */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-track { background: #0B1220; }
::-webkit-scrollbar-thumb { background: linear-gradient(#1F3A56, #2DD4BF55); border-radius: 10px; }

/* ---------- Hero ---------- */
.hero {
    background:
        radial-gradient(circle at 86% 25%, rgba(45,212,191,.30), transparent 25%),
        linear-gradient(115deg, #12304A, #0F1D33, #14405A, #0F2A44, #12304A);
    background-size: 100% 100%, 300% 300%;
    animation: riseIn .7s ease both, heroShift 16s ease-in-out infinite alternate;
}
@keyframes heroShift { 0% { background-position: 0 0, 0% 50%; } 100% { background-position: 0 0, 100% 50%; } }
.hero > *:not(.orb) { position: relative; z-index: 1; }
.orb { position: absolute; border-radius: 50%; filter: blur(2px); pointer-events: none; z-index: 0; }
.orb.o1 { width: 14px; height: 14px; background: #2DD4BF; left: 58%; top: 22%; opacity: .7; animation: floaty 7s ease-in-out infinite; }
.orb.o2 { width: 9px;  height: 9px;  background: #7DD3FC; left: 70%; top: 68%; opacity: .8; animation: floaty 9s ease-in-out infinite reverse; }
.orb.o3 { width: 20px; height: 20px; background: rgba(45,212,191,.35); left: 86%; top: 55%; animation: floaty 11s ease-in-out infinite; }
@keyframes floaty { 0%,100% { transform: translateY(0) translateX(0); } 50% { transform: translateY(-22px) translateX(10px); } }

@supports ((-webkit-background-clip: text) or (background-clip: text)) {
    .hero-title {
        background: linear-gradient(90deg, #F4FAFF, #7DD3FC, #2DD4BF, #F4FAFF);
        background-size: 300% 100%;
        -webkit-background-clip: text; background-clip: text;
        -webkit-text-fill-color: transparent; color: transparent;
        animation: shine 7s linear infinite;
    }
}
@keyframes shine { to { background-position: 300% 0; } }
.chips { margin-top: 20px; display: flex; flex-wrap: wrap; gap: 10px; }
.chip {
    padding: 7px 14px; border-radius: 30px; font-size: 12px; font-weight: 600; color: #DFF3FA;
    background: rgba(125,211,252,.10); border: 1px solid rgba(125,211,252,.28);
    animation: floatChip 5s ease-in-out infinite;
}
.chip:nth-child(2) { animation-delay: .6s; } .chip:nth-child(3) { animation-delay: 1.2s; } .chip:nth-child(4) { animation-delay: 1.8s; }
@keyframes floatChip { 0%,100% { transform: translateY(0); } 50% { transform: translateY(-4px); } }

/* ---------- Cards: stagger, top glow bar, shine sweep ---------- */
.info-card { position: relative; overflow: hidden; animation: riseIn .7s ease both; animation-delay: var(--d, 0s); }
.info-card::before {
    content: ""; position: absolute; left: 0; top: 0; height: 3px; width: 34%;
    background: linear-gradient(90deg, #2DD4BF, #7DD3FC); border-radius: 0 0 6px 0;
    transition: width .45s ease;
}
.info-card:hover::before { width: 100%; }
.info-card::after {
    content: ""; position: absolute; top: 0; left: -60%; width: 40%; height: 100%;
    background: linear-gradient(100deg, transparent, rgba(255,255,255,.07), transparent);
    transform: skewX(-20deg); transition: left .8s ease; pointer-events: none;
}
.info-card:hover::after { left: 130%; }
.info-card:hover { box-shadow: 0 14px 34px rgba(0,0,0,.35), 0 0 0 1px rgba(45,212,191,.25); }

/* ---------- Section headings ---------- */
.section-kicker::before {
    content: ""; display: inline-block; width: 22px; height: 2px; margin-right: 9px;
    vertical-align: middle; background: linear-gradient(90deg, #2DD4BF, transparent);
    animation: lineGrow 1.2s ease both;
}
@keyframes lineGrow { from { width: 0; } to { width: 22px; } }

/* ---------- Charts fade in ---------- */
[data-testid="stImage"] img, [data-testid="stPyplot"] img {
    border-radius: 14px; animation: riseIn .8s ease both;
}

/* ---------- Sidebar ---------- */
.logo-ly { text-shadow: 0 0 14px rgba(45,212,191,.55); animation: glowText 3.2s ease-in-out infinite; }
@keyframes glowText { 0%,100% { text-shadow: 0 0 6px rgba(45,212,191,.25); } 50% { text-shadow: 0 0 20px rgba(45,212,191,.9); } }
[data-testid="stSidebar"] [data-testid="stRadio"] label {
    padding: 8px 12px; border-radius: 10px; margin-bottom: 3px; transition: all .22s ease; cursor: pointer;
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
    background: rgba(45,212,191,.10); transform: translateX(5px);
}
[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
    background: linear-gradient(90deg, rgba(45,212,191,.24), rgba(45,212,191,0));
    box-shadow: inset 3px 0 0 #2DD4BF;
}
.live-dot {
    display: inline-block; width: 9px; height: 9px; border-radius: 50%; background: #5FD3A0;
    margin-right: 9px; animation: ping 1.9s infinite;
}
@keyframes ping {
    0% { box-shadow: 0 0 0 0 rgba(95,211,160,.65); }
    80%,100% { box-shadow: 0 0 0 10px rgba(95,211,160,0); }
}

/* ---------- Inputs: focus glow ---------- */
div[data-baseweb="select"] > div, div[data-baseweb="input"] { transition: box-shadow .2s ease, border-color .2s ease; }
div[data-baseweb="select"] > div:hover, div[data-baseweb="input"]:hover { border-color: #2DD4BF !important; }
div[data-baseweb="select"]:focus-within > div, div[data-baseweb="input"]:focus-within {
    border-color: #2DD4BF !important; box-shadow: 0 0 0 3px rgba(45,212,191,.28) !important;
}
[data-testid="stForm"] { transition: border-color .3s ease, box-shadow .3s ease; }
[data-testid="stForm"]:hover { border-color: rgba(45,212,191,.35); box-shadow: 0 10px 40px rgba(0,0,0,.25); }

/* ---------- Buttons: moving gradient + glow pulse ---------- */
div.stButton > button, button[data-testid^="stBaseButton"],
[data-testid="stFormSubmitButton"] > button, [data-testid="stDownloadButton"] > button {
    background: linear-gradient(110deg, #14B8A6, #38BDF8, #7DD3FC, #14B8A6) !important;
    background-size: 300% 100% !important; background-position: 0% 0 !important;
    transition: background-position .6s ease, transform .2s ease, box-shadow .2s ease !important;
}
div.stButton > button:hover, button[data-testid^="stBaseButton"]:hover,
[data-testid="stFormSubmitButton"] > button:hover, [data-testid="stDownloadButton"] > button:hover {
    background-position: 100% 0 !important; transform: translateY(-2px) scale(1.01);
}
[data-testid="stFormSubmitButton"] > button { animation: glowPulse 2.8s ease-in-out infinite; }
@keyframes glowPulse {
    0%,100% { box-shadow: 0 0 0 0 rgba(45,212,191,.0), 0 6px 18px rgba(45,212,191,.18); }
    50%     { box-shadow: 0 0 0 6px rgba(45,212,191,.12), 0 8px 26px rgba(45,212,191,.38); }
}
[data-testid="stSpinner"], [data-testid="stSpinner"] * { color: #D5E3EF !important; }

/* ---------- Callouts & tags ---------- */
.callout { animation: slideIn .6s ease both; }
@keyframes slideIn { from { opacity: 0; transform: translateX(-16px); } to { opacity: 1; transform: none; } }
.callout.risk { animation: slideIn .6s ease both, riskPulse 2.6s ease-in-out 1s infinite; }
@keyframes riskPulse {
    0%,100% { box-shadow: 0 0 0 0 rgba(240,100,122,0); }
    50% { box-shadow: 0 0 22px 0 rgba(240,100,122,.25); }
}
.tag-high { animation: tagBlink 2s ease-in-out infinite; }
@keyframes tagBlink { 0%,100% { opacity: 1; } 50% { opacity: .65; } }

/* ---------- Table rows slide in one by one ---------- */
.report-table tbody tr { animation: rowIn .5s ease both; }
@keyframes rowIn { from { opacity: 0; transform: translateX(-10px); } to { opacity: 1; transform: none; } }
.table-wrap { animation: riseIn .6s ease both; }

/* ---------- Probability meter ---------- */
.prob-wrap { margin: 2px 0 16px; }
.prob-head { display: flex; justify-content: space-between; color: #C9D9E8; font-size: 13px; margin-bottom: 7px; }
.prob-track { position: relative; height: 14px; border-radius: 10px; background: #1A2740; overflow: hidden; border: 1px solid rgba(125,211,252,.18); }
.prob-fill { height: 100%; width: var(--w); border-radius: 10px; animation: fillBar 1.4s cubic-bezier(.2,.8,.2,1) both; }
@keyframes fillBar { from { width: 0; } to { width: var(--w); } }
.prob-mark { position: absolute; top: 0; bottom: 0; width: 2px; background: rgba(232,241,248,.35); }
.prob-scale { display: flex; margin-top: 6px; font-size: 11px; color: #93A8BC; letter-spacing: .6px; }
.prob-scale span:nth-child(1) { width: 30%; } .prob-scale span:nth-child(2) { width: 30%; } .prob-scale span:nth-child(3) { width: 40%; text-align: right; }
.report-table tbody tr:nth-child(1) { animation-delay: 0.05s; }
.report-table tbody tr:nth-child(2) { animation-delay: 0.10s; }
.report-table tbody tr:nth-child(3) { animation-delay: 0.15s; }
.report-table tbody tr:nth-child(4) { animation-delay: 0.20s; }
.report-table tbody tr:nth-child(5) { animation-delay: 0.25s; }
.report-table tbody tr:nth-child(6) { animation-delay: 0.30s; }
.report-table tbody tr:nth-child(7) { animation-delay: 0.35s; }
.report-table tbody tr:nth-child(8) { animation-delay: 0.40s; }
.report-table tbody tr:nth-child(9) { animation-delay: 0.45s; }
.report-table tbody tr:nth-child(10) { animation-delay: 0.50s; }
.report-table tbody tr:nth-child(11) { animation-delay: 0.55s; }
.report-table tbody tr:nth-child(12) { animation-delay: 0.60s; }
.report-table tbody tr:nth-child(13) { animation-delay: 0.65s; }
.report-table tbody tr:nth-child(14) { animation-delay: 0.70s; }
.report-table tbody tr:nth-child(15) { animation-delay: 0.75s; }
.report-table tbody tr:nth-child(16) { animation-delay: 0.80s; }
.report-table tbody tr:nth-child(17) { animation-delay: 0.85s; }
.report-table tbody tr:nth-child(18) { animation-delay: 0.90s; }
.report-table tbody tr:nth-child(19) { animation-delay: 0.95s; }
.report-table tbody tr:nth-child(20) { animation-delay: 1.00s; }
.report-table tbody tr:nth-child(21) { animation-delay: 1.05s; }
.report-table tbody tr:nth-child(22) { animation-delay: 1.10s; }
.report-table tbody tr:nth-child(23) { animation-delay: 1.15s; }
.report-table tbody tr:nth-child(24) { animation-delay: 1.20s; }
.report-table tbody tr:nth-child(25) { animation-delay: 1.25s; }

@keyframes riseIn { from { opacity: 0; transform: translateY(12px); } to { opacity: 1; transform: translateY(0); } }
@keyframes orbit { from { transform: rotate(0deg); } to { transform: rotate(360deg); } }
@media (prefers-reduced-motion: reduce) {
    *, *:before, *:after { animation: none !important; transition: none !important; }
}
"""
st.markdown(f"<style>{CSS}</style>", unsafe_allow_html=True)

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
# Reusable helpers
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


def metric_card(label, value, note="", delay=0.0):
    st.markdown(
        f"""
        <div class="info-card" style="--d:{delay}s">
            <div class="info-label">{label}</div>
            <div class="info-value">{value}</div>
            <div class="info-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def esc(value):
    """HTML-escape a value (and '$', so Markdown never treats it as math)."""
    return html.escape(str(value)).replace("$", "&#36;")


def tag(text, kind):
    """Coloured pill. kind: high | mid | low"""
    return f'<span class="tag tag-{kind}">{esc(text)}</span>'


def callout(kind, title, body):
    """Readable replacement for st.info / st.error / st.success. kind: info | risk | safe | warn"""
    st.markdown(
        f'<div class="callout {kind}"><div class="callout-title">{esc(title)}</div>'
        f'<div class="callout-body">{esc(body)}</div></div>',
        unsafe_allow_html=True,
    )


def table_html(headers, rows, first_col_key=False):
    """Render a styled table. Cells in `rows` must already be HTML-safe strings."""
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = ""
    for row in rows:
        cells = ""
        for i, cell in enumerate(row):
            cls = ' class="k"' if (first_col_key and i == 0) else ""
            cells += f"<td{cls}>{cell}</td>"
        body += f"<tr>{cells}</tr>"
    st.markdown(
        f'<div class="table-wrap"><table class="report-table"><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def df_table(frame, index=False, decimals=2):
    """Render a DataFrame as a styled, always-readable table."""
    def fmt(v):
        if isinstance(v, (float, np.floating)):
            return esc(f"{v:,.{decimals}f}")
        if isinstance(v, (int, np.integer)):
            return esc(f"{v:,}")
        return esc(v)

    headers = ([frame.index.name or ""] if index else []) + [str(c) for c in frame.columns]
    rows = []
    for idx, rec in frame.iterrows():
        cells = ([esc(idx)] if index else []) + [fmt(v) for v in rec.tolist()]
        rows.append(cells)
    table_html(headers, rows, first_col_key=index)


def field_label(text):
    st.markdown(f'<div class="field-label">{esc(text)}</div>', unsafe_allow_html=True)


def select_field(label, options, **kwargs):
    """Selectbox with a custom, always-visible label."""
    field_label(label)
    return st.selectbox(label, options, label_visibility="collapsed", **kwargs)


def number_field(label, **kwargs):
    """Number input with a custom, always-visible label."""
    field_label(label)
    return st.number_input(label, label_visibility="collapsed", **kwargs)


def prob_bar(probability):
    """Animated horizontal risk meter with Low / Medium / High zones."""
    _, kind = risk_level(probability)
    color = {"high": RED, "mid": AMBER, "low": GREEN}[kind]
    pct = probability * 100
    st.markdown(
        f'<div class="prob-wrap"><div class="prob-head"><span>Churn probability</span>'
        f'<span style="color:{color};font-weight:700">{pct:.1f}%</span></div>'
        f'<div class="prob-track"><div class="prob-fill" style="--w:{pct:.1f}%;'
        f'background:linear-gradient(90deg,{color}77,{color})"></div>'
        f'<div class="prob-mark" style="left:30%"></div><div class="prob-mark" style="left:60%"></div></div>'
        f'<div class="prob-scale"><span>LOW</span><span>MEDIUM</span><span>HIGH</span></div></div>',
        unsafe_allow_html=True,
    )


def risk_level(probability):
    if probability >= 0.60:
        return "High", "high"
    if probability >= 0.30:
        return "Medium", "mid"
    return "Low", "low"


# ------------------------------------------------------------
# Prediction report (stored in session_state so it survives reruns,
# e.g. when the download button is clicked)
# ------------------------------------------------------------
def render_prediction_report(rep):
    probability = rep["probability"]
    prediction = rep["prediction"]
    level, level_kind = risk_level(probability)
    overall_rate = float(df["Churn"].mean() * 100)

    section_heading("PREDICTION REPORT", "Customer risk assessment")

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
            callout("risk", f"Higher churn risk — {probability * 100:.1f}% predicted probability",
                    "This customer looks likely to leave. " + rep["action"])
        else:
            callout("safe", f"Lower churn risk — {(1 - probability) * 100:.1f}% predicted retention likelihood",
                    "This customer looks likely to stay. " + rep["action"])
        prob_bar(probability)

    # --- Table 1: conclusion at a glance -----------------------
    st.markdown("**1. Conclusion at a glance**")
    table_html(
        ["Item", "Result"],
        [
            ["Prediction", esc("Likely to churn" if prediction == 1 else "Likely to stay")],
            ["Churn probability", esc(f"{probability * 100:.1f}%")],
            ["Retention probability", esc(f"{(1 - probability) * 100:.1f}%")],
            ["Risk level", tag(level, level_kind)],
            ["Average churn rate (all customers)", esc(f"{overall_rate:.1f}%")],
            ["Recommended action", esc(rep["action"])],
        ],
        first_col_key=True,
    )

    # --- Table 2: how this customer's segments compare ---------
    st.markdown("**2. How this customer compares with similar customers**")
    seg_rows = []
    for row in rep["segments"]:
        diff = row["rate"] - overall_rate
        if diff > 3:
            signal = tag("Higher risk", "high")
        elif diff < -3:
            signal = tag("Lower risk", "low")
        else:
            signal = tag("Average", "mid")
        seg_rows.append([
            esc(row["attribute"]), esc(row["value"]), esc(f"{row['count']:,}"),
            esc(f"{row['rate']:.1f}%"), signal,
        ])
    if seg_rows:
        table_html(
            ["Attribute", "Customer value", "Customers in group", "Group churn rate", "Signal"],
            seg_rows, first_col_key=True,
        )
    else:
        st.caption("No matching customer groups were found in the dataset.")

    # --- Table 3: details that were submitted -------------------
    st.markdown("**3. Customer details submitted**")
    profile = rep["profile"]
    rows = []
    for i in range(0, len(profile), 2):
        left = profile[i]
        right = profile[i + 1] if i + 1 < len(profile) else ("", "")
        rows.append([esc(left[0]), esc(left[1]), esc(right[0]), esc(right[1])])
    table_html(["Field", "Value", "Field", "Value"], rows)

    # --- Download ------------------------------------------------
    report_df = pd.DataFrame(
        [("Conclusion", "Prediction", "Likely to churn" if prediction == 1 else "Likely to stay"),
         ("Conclusion", "Churn probability", f"{probability * 100:.1f}%"),
         ("Conclusion", "Risk level", level),
         ("Conclusion", "Recommended action", rep["action"])]
        + [("Group comparison", f"{r['attribute']} = {r['value']}", f"{r['rate']:.1f}% churn ({r['count']:,} customers)")
           for r in rep["segments"]]
        + [("Customer details", k, v) for k, v in profile],
        columns=["Section", "Item", "Value"],
    )
    st.download_button(
        "⬇  Download report (CSV)",
        report_df.to_csv(index=False).encode("utf-8"),
        file_name="churn_prediction_report.csv",
        mime="text/csv",
    )
    st.caption("This is a model estimate, not a guarantee of future customer behaviour.")


# ------------------------------------------------------------
# Sidebar navigation
# ------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="padding:12px 4px 22px">
            <div style="font-family:Georgia,serif;font-size:27px;font-weight:800;color:#F4FAFF">
                CHURN<span class="logo-ly" style="color:#2DD4BF">LY</span>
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
    NAV = {
        "🏠  Overview": "Overview",
        "📊  Churn Analysis": "Churn Analysis",
        "🔮  Predict Churn": "Predict Churn",
        "⚖️  Model Comparison": "Model Comparison",
        "🧠  Feature Insights": "Feature Insights",
        "🎯  Retention Strategy": "Retention Strategy",
        "ℹ️  About Project": "About Project",
    }
    page = NAV[st.radio("NAVIGATION", list(NAV.keys()), label_visibility="visible")]
    st.markdown("---")
    st.markdown(
        '<div class="small-muted">MODEL STATUS</div>'
        '<div style="color:#5FD3A0;font-weight:700;margin-top:8px"><span class="live-dot"></span>Trained model ready</div>',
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
        <div class="hero"><span class="orb o1"></span><span class="orb o2"></span><span class="orb o3"></span>
            <div class="eyebrow">CUSTOMER INTELLIGENCE PLATFORM</div>
            <div class="hero-title">Understand customers.<br>Predict churn. Retain loyalty.</div>
            <div class="hero-copy">
                Turn customer data into actionable retention insights with machine learning.
                Explore churn patterns, compare classification models and identify customers
                who may need attention.
            </div>
            <div class="chips"><span class="chip">📊 Churn insights</span><span class="chip">🔮 Instant prediction</span><span class="chip">⚖️ Model comparison</span><span class="chip">🎯 Retention actions</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    section_heading("AT A GLANCE", "Your customer portfolio")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        metric_card("TOTAL CUSTOMERS", f"{total_customers:,}", "Customers in the dataset", 0.0)
    with c2:
        metric_card("ACTIVE CUSTOMERS", f"{active:,}", "Currently retained", 0.12)
    with c3:
        metric_card("CHURNED CUSTOMERS", f"{churned:,}", "Customers who left", 0.24)
    with c4:
        metric_card("CHURN RATE", f"{churn_rate:.2f}%", f"Avg. monthly charge &#36;{avg_monthly:.2f}", 0.36)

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
        counts = counts.sort_values("Churn Rate (%)", ascending=False)
        section_heading("TABLE", "Customer breakdown")
        df_table(counts, index=True)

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
            with st.spinner("Analysing customer profile…"):
                time.sleep(0.7)
                prediction = int(model.predict(input_data)[0])
                probability = float(model.predict_proba(input_data)[0][1])

            level, _ = risk_level(probability)
            if level == "High":
                action = ("Contact the customer soon, understand their concerns and consider "
                          "a suitable retention offer or a longer-term plan.")
            elif level == "Medium":
                action = "Monitor this customer closely and engage proactively with a check-in or service review."
            else:
                action = "Continue positive engagement and monitor service satisfaction."

            # How similar customers in the dataset behaved
            segment_checks = [
                ("Contract", contract), ("InternetService", internet_service),
                ("PaymentMethod", payment_method), ("TenureSegment", tenure_segment),
                ("MonthlyChargesCategory", monthly_category), ("PaperlessBilling", paperless_billing),
                ("Partner", partner), ("Dependents", dependents),
                ("OnlineSecurity", online_security), ("TechSupport", tech_support),
            ]
            segments = []
            for column, value in segment_checks:
                if column in df.columns:
                    mask = df[column].astype(str) == str(value)
                    if mask.sum() > 0:
                        segments.append({
                            "attribute": column, "value": value,
                            "count": int(mask.sum()),
                            "rate": float(df.loc[mask, "Churn"].mean() * 100),
                        })

            profile = [
                ("Gender", gender), ("Senior Citizen", senior_citizen),
                ("Partner", partner), ("Dependents", dependents),
                ("Tenure (months)", tenure), ("Phone Service", phone_service),
                ("Multiple Lines", multiple_lines), ("Internet Service", internet_service),
                ("Online Security", online_security), ("Online Backup", online_backup),
                ("Device Protection", device_protection), ("Tech Support", tech_support),
                ("Streaming TV", streaming_tv), ("Streaming Movies", streaming_movies),
                ("Contract", contract), ("Paperless Billing", paperless_billing),
                ("Payment Method", payment_method),
                ("Monthly Charges", f"${monthly_charges:,.2f}"),
                ("Total Charges", f"${total_charges:,.2f}"),
                ("Tenure Segment", tenure_segment), ("Spend Category", monthly_category),
                ("Service Count", service_count), ("Contract Risk Score", contract_risk_score),
            ]

            st.session_state["report"] = {
                "prediction": prediction, "probability": probability,
                "action": action, "segments": segments, "profile": profile,
            }
            if level == "Low":
                st.balloons()
        except Exception as exc:
            st.session_state.pop("report", None)
            st.error(f"Prediction could not be generated: {exc}")

    if "report" in st.session_state:
        st.write("")
        render_prediction_report(st.session_state["report"])


# ------------------------------------------------------------
# Model comparison
# ------------------------------------------------------------
elif page == "Model Comparison":
    section_heading("MODEL EVALUATION", "Compare classification algorithms")
    st.caption("All three models were evaluated on the same 80/20 stratified train-test split.")

    display_metrics = metrics.copy()
    df_table(display_metrics, decimals=3)

    metric_options = [m for m in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
                      if m in display_metrics.columns]
    metric_choice = select_field("Choose metric to compare", metric_options)

    fig, ax = plt.subplots(figsize=(9, 4))
    ordered = display_metrics.sort_values(metric_choice, ascending=True)
    bars = ax.barh(ordered["Model"], ordered[metric_choice],
                   color=["#3B82F6", GOLD, ORANGE][:len(ordered)], edgecolor=BG)
    ax.set_xlim(0, 1)
    ax.set_xlabel(metric_choice)
    ax.set_title(f"{metric_choice} comparison", loc="left", fontsize=13, pad=12)
    for bar in bars:
        ax.text(bar.get_width() + 0.012, bar.get_y() + bar.get_height() / 2,
                f"{bar.get_width():.3f}", va="center", color=CREAM, fontsize=9)
    style_axis(ax)
    show_figure(fig)

    section_heading("CONCLUSION", "Best model for each metric")
    meaning = {
        "Accuracy": "Overall share of correct predictions",
        "Precision": "Fewer false alarms (flagged customers who would have stayed)",
        "Recall": "Fewer missed churners (customers who left but were not flagged)",
        "F1 Score": "Balance between precision and recall",
        "ROC-AUC": "How well the model separates churners from non-churners",
    }
    best_rows = []
    for m in metric_options:
        top = display_metrics.loc[display_metrics[m].idxmax()]
        best_rows.append([esc(m), esc(top["Model"]), esc(f"{top[m]:.3f}"), esc(meaning.get(m, ""))])
    table_html(["Metric", "Best model", "Score", "What it means"], best_rows, first_col_key=True)

    callout(
        "info", "How to choose",
        "The preferred model depends on the business cost of missed churners versus false alarms. "
        "If losing a customer is costly, favour higher Recall; if retention offers are costly, favour higher Precision.",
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

    section_heading("TABLE", "Top 12 features")
    ranked = feature_importance.head(12).reset_index(drop=True)
    ranked.insert(0, "Rank", range(1, len(ranked) + 1))
    df_table(ranked, decimals=4)


# ------------------------------------------------------------
# Retention strategy
# ------------------------------------------------------------
elif page == "Retention Strategy":
    section_heading("FROM INSIGHT TO ACTION", "Customer retention strategy")
    recommendations = [
        ("01", "Month-to-month contracts",
         "Customers on shorter contracts may need stronger engagement and clear value communication."),
        ("02", "High monthly charges",
         "Review whether customers understand the value of their plan and whether a suitable package is available."),
        ("03", "New customers",
         "Early onboarding and proactive service check-ins can help identify issues before customers leave."),
        ("04", "Service experience",
         "Use support interactions and service feedback to identify recurring customer pain points."),
        ("05", "Model-flagged customers",
         "Use churn probability as a decision-support signal, then validate with customer context before taking action."),
    ]
    table_html(
        ["No.", "Focus area", "Recommended action"],
        [[esc(n), esc(t), esc(d)] for n, t, d in recommendations],
        first_col_key=True,
    )


# ------------------------------------------------------------
# About project
# ------------------------------------------------------------
elif page == "About Project":
    section_heading("PROJECT INFORMATION", "Customer churn prediction")
    callout(
        "info", "What this project does",
        "It applies supervised machine learning classification to estimate whether a customer may leave a service provider.",
    )
    table_html(
        ["Topic", "Details"],
        [
            [esc("Algorithms"), esc("Logistic Regression, Decision Tree Classifier, Gaussian Naive Bayes")],
            [esc("Evaluation metrics"), esc("Accuracy, Precision, Recall, F1 Score, ROC-AUC")],
            [esc("Dataset"), esc("The project's existing processed customer dataset")],
            [esc("Preprocessing"), esc("Numerical scaling and categorical encoding inside the model pipeline")],
            [esc("Experiment setup"), esc("80 / 20 stratified train-test split, random_state = 42")],
        ],
        first_col_key=True,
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
