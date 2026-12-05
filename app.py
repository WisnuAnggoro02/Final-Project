"""Rintik - Streamlit app: will it rain tomorrow? (RainTomorrow, weatherAUS)

Jalankan lokal:  streamlit run app.py
Butuh file di folder yang sama: best_model_rain_aus.pkl, rain_prep.py, model_comparison.csv
"""
import re
from datetime import date
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from rain_prep import month_to_season, zona_hujan  # rain_prep juga dibutuhkan untuk membuka pickle

ROOT = Path(__file__).parent
APP_NAME = "Rintik"
st.set_page_config(page_title=f"{APP_NAME} · Rain Tomorrow in Australia", page_icon="🌿", layout="wide")


@st.cache_resource
def muat_model():
    return joblib.load(ROOT / "best_model_rain_aus.pkl")


@st.cache_data
def muat_perbandingan():
    path = ROOT / "model_comparison.csv"
    return pd.read_csv(path) if path.exists() else None


art = muat_model()
PIPE = art["pipeline"]
THRESHOLD = float(art["threshold"])
BATAS_WASPADA = float(art["batas_waspada"])

# ---------------------------------------------------------------------------
# Definisi isian form: (kolom dataset, label, satuan, min, max, step, bantuan)
# ---------------------------------------------------------------------------
KELOMPOK = {
    ("🌅", "Morning", "9 am"): [
        ("Temp9am", "Temperature", "°C", -10.0, 45.0, 0.1, "Air temperature at 9 am."),
        ("Humidity9am", "Humidity", "%", 0.0, 100.0, 1.0, "Relative humidity at 9 am."),
        ("Pressure9am", "Pressure", "hPa", 970.0, 1050.0, 0.1, "Mean sea-level pressure at 9 am."),
    ],
    ("🌇", "Afternoon", "3 pm"): [
        ("Temp3pm", "Temperature", "°C", -10.0, 50.0, 0.1, "Air temperature at 3 pm."),
        ("Humidity3pm", "Humidity", "%", 0.0, 100.0, 1.0, "Relative humidity at 3 pm. The most influential input."),
        ("Cloud3pm", "Cloud cover", "oktas", 0.0, 8.0, 1.0, "0 = clear sky, 8 = completely overcast."),
    ],
    ("📅", "Whole day", "last 24 hours"): [
        ("MinTemp", "Min temperature", "°C", -10.0, 40.0, 0.1, "Lowest temperature in the last 24 hours."),
        ("MaxTemp", "Max temperature", "°C", -10.0, 50.0, 0.1, "Highest temperature in the last 24 hours."),
        ("Rainfall", "Rainfall", "mm", 0.0, 400.0, 0.1, "Rain in the 24 hours to 9 am. More than 1 mm counts as a rainy day."),
        ("Sunshine", "Sunshine", "hours", 0.0, 15.0, 0.1, "Hours of bright sunshine. Many stations do not record it, so it can be left blank."),
        ("WindGustSpeed", "Strongest wind gust", "km/h", 0.0, 140.0, 1.0, "Speed of the strongest wind gust in the last 24 hours."),
    ],
}
SEMUA_ISIAN = [f for daftar in KELOMPOK.values() for f in daftar]
LABEL = {
    "Temp9am": "9 am temperature", "Humidity9am": "9 am humidity", "Pressure9am": "9 am pressure",
    "Temp3pm": "3 pm temperature", "Humidity3pm": "3 pm humidity", "Cloud3pm": "3 pm cloud cover",
    "MinTemp": "Min temperature", "MaxTemp": "Max temperature", "Rainfall": "Rainfall",
    "Sunshine": "Sunshine", "WindGustSpeed": "Strongest wind gust",
}
PENTING = ["Humidity3pm", "Rainfall"]  # dua kolom teratas pada permutation importance

# Contoh dari data test asli (2015-2017), untuk demo.
CONTOH = {
    "hujan": {"ikon": "🌧️", "judul": "Rainy day", "Location": "Darwin", "Date": date(2016, 12, 28),
              "Temp9am": 25.0, "Humidity9am": 98.0, "Pressure9am": 1007.2, "Temp3pm": 27.5, "Humidity3pm": 84.0,
              "Cloud3pm": 7.0, "MinTemp": 23.9, "MaxTemp": 28.7, "Rainfall": 58.4, "Sunshine": 0.0, "WindGustSpeed": 56.0,
              "catatan": "Darwin, 28 Dec 2016 · it did rain the next day"},
    "waspada": {"ikon": "⛅", "judul": "Borderline day", "Location": "Hobart", "Date": date(2016, 8, 27),
                "Temp9am": 12.1, "Humidity9am": 54.0, "Pressure9am": 1010.6, "Temp3pm": 13.8, "Humidity3pm": 45.0,
                "Cloud3pm": 7.0, "MinTemp": 9.2, "MaxTemp": 14.9, "Rainfall": 0.0, "Sunshine": 3.8, "WindGustSpeed": 69.0,
                "catatan": "Hobart, 27 Aug 2016 · it turned out to rain the next day"},
    "cerah": {"ikon": "☀️", "judul": "Clear day", "Location": "Sydney", "Date": date(2016, 12, 9),
              "Temp9am": 20.2, "Humidity9am": 35.0, "Pressure9am": 1007.9, "Temp3pm": 26.4, "Humidity3pm": 14.0,
              "Cloud3pm": 1.0, "MinTemp": 18.1, "MaxTemp": 27.8, "Rainfall": 0.4, "Sunshine": 13.4, "WindGustSpeed": 72.0,
              "catatan": "Sydney, 9 Dec 2016 · it stayed dry the next day"},
}

MUSIM_ID = {"Summer": "summer", "Autumn": "autumn", "Winter": "winter", "Spring": "spring"}
# zone -> (headline, advice); the official prediction is still Yes only from THRESHOLD upwards
PESAN = {
    "hujan": ("Rain is likely tomorrow", "Don't forget your umbrella."),
    "waspada": ("Probably dry tomorrow, but be prepared", "Pack an umbrella just in case."),
    "aman": ("Probably dry tomorrow", "No umbrella needed."),
}
# zona -> (warna utama, latar, ikon)
WARNA = {"hujan": ("#1f6b6f", "#e1f0ee", "🌧️"), "waspada": ("#9a6312", "#fbf0d8", "⛅"), "aman": ("#3e7a33", "#e7f2dc", "☀️")}

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Nunito:wght@400;600;700;800&family=Fraunces:opsz,wght@9..144,600;9..144,700&display=swap');
html, body, .stApp, .stMarkdown, p, label, button, input, select, textarea { font-family: 'Nunito', sans-serif; }
[data-testid="stIconMaterial"], .material-symbols-rounded { font-family: 'Material Symbols Rounded' !important; }
.block-container { padding-top: 1.6rem; max-width: 1240px; }
#MainMenu, footer { visibility: hidden; }
.hero { position:relative; display:flex; align-items:center; gap:28px; padding:28px 32px; border-radius:22px; color:#f4f8ee;
        background: linear-gradient(135deg, #1f3d2b 0%, #2f5d3a 50%, #5b8a4a 100%); margin-bottom: 18px; overflow:hidden; }
.hero .merek { font-size:.95rem; font-weight:800; letter-spacing:.03em; color:#d6e8c3; margin-bottom:6px; }
.hero h1 { margin:0; padding:0 !important; font-family:'Fraunces', serif; font-size: clamp(1.8rem, 3.2vw, 2.6rem); font-weight:700; line-height:1.08; color:#fbfdf7; }
.hero p { margin:.55rem 0 0; font-size:1.03rem; color:#e3eed8; max-width: 640px; }
.hero svg { flex: none; width: 170px; height: 120px; }
.chip { display:inline-block; margin:.8rem .4rem 0 0; padding:4px 12px; border-radius:999px; font-size:.82rem;
        background: rgba(214,232,195,.16); border:1px solid rgba(214,232,195,.35); color:#eef5e6; }
.sec { display:flex; align-items:baseline; gap:8px; margin: 2px 0 6px; }
.sec b { font-size:1.08rem; color:#24452f; } .sec span { color:#6d7a62; font-size:.86rem; }
.hasil { border-radius:20px; padding:22px 24px; border:1px solid rgba(47,93,58,.12); }
.hasil .lokasi { font-size:.9rem; font-weight:700; opacity:.75; }
.hasil .angka { font-family:'Fraunces', serif; font-size: clamp(3rem, 6vw, 4.4rem); font-weight:700; line-height:1; margin:10px 0 2px; }
.hasil .angka small { font-family:'Nunito', sans-serif; font-size:1rem; font-weight:700; margin-left:6px; opacity:.8; }
.hasil .judul { font-size:1.25rem; font-weight:800; line-height:1.3; margin-top:8px; }
.hasil .saran { margin-top:4px; color:#33402b; }
.bar { position:relative; height:14px; border-radius:7px; margin:18px 0 6px; overflow:hidden;
       background:linear-gradient(90deg,#d8e8c8 0 var(--w),#f3dfae var(--w) var(--h),#c6e0dc var(--h) 100%); }
.bar .isi { position:absolute; inset:0 auto 0 0; border-radius:7px; }
.bar .tanda { position:absolute; top:-2px; bottom:-2px; width:2px; background:#fbfdf7; }
.skala { position:relative; height:18px; font-size:.75rem; color:#5f6b55; }
.skala span { position:absolute; transform:translateX(-50%); white-space:nowrap; }
.kosong { border:2px dashed #b9cba7; border-radius:20px; padding:34px 24px; text-align:center; color:#5f6b55; background:#f8fbf3; }
.kosong .ikon { font-size:2.6rem; }
.legend { display:flex; flex-wrap:wrap; gap:8px; margin-top:12px; font-size:.82rem; }
.legend span { padding:3px 10px; border-radius:999px; }
.stApp { background: linear-gradient(180deg, rgba(16,34,22,.50), rgba(16,34,22,.70)), url("app/static/bg_perth.jpg") center 70% / cover fixed; }
[data-testid="stHeader"] { background: transparent; }
.block-container { background: rgba(246,250,241,.88); backdrop-filter: blur(10px); -webkit-backdrop-filter: blur(10px);
                   border-radius: 26px; padding: 1.4rem 2rem 2rem !important; margin-top: 2.4rem; margin-bottom: 2rem;
                   box-shadow: 0 24px 70px rgba(0,0,0,.30); }
.hero { background: linear-gradient(120deg, rgba(24,52,33,.90) 0%, rgba(36,74,46,.72) 55%, rgba(60,105,60,.35) 100%),
                    url("app/static/bg_perth.jpg") center 30% / cover; }
.kredit { font-size:.75rem; color:#6d7a62; margin-top:10px; }
@media (max-width: 640px) { .block-container { padding: 1rem 1rem 1.5rem !important; margin-top: 1rem; border-radius: 18px; } }
@media (max-width: 640px) { .hero { flex-direction:column; align-items:flex-start; padding:22px; } .hero svg { width:120px; height:86px; } }
</style>
"""

HERO_SVG = """
<svg viewBox="0 0 170 120" aria-hidden="true">
  <path d="M0 104 Q40 78 84 96 T170 88 V120 H0z" fill="#7aa35f"/>
  <path d="M0 112 Q52 94 104 108 T170 104 V120 H0z" fill="#4f7d3f"/>
  <g fill="#eef5e6"><circle cx="72" cy="40" r="15"/><circle cx="94" cy="30" r="21"/><circle cx="118" cy="40" r="15"/><rect x="72" y="36" width="46" height="19"/></g>
  <rect x="72" y="49" width="46" height="6" fill="#d6e6c6"/>
  <g stroke="#bfe3e0" stroke-width="3.5" stroke-linecap="round">
    <line x1="66" y1="60" x2="62" y2="72"/><line x1="86" y1="60" x2="82" y2="76"/><line x1="106" y1="60" x2="102" y2="72"/><line x1="126" y1="58" x2="122" y2="70"/>
  </g>
  <g transform="translate(12 84) rotate(-24)">
    <path d="M0 0 C14 -16 38 -14 46 0 C38 14 14 16 0 0z" fill="#a8cf7a"/>
    <path d="M2 0 H42" stroke="#5b8a4a" stroke-width="2"/>
  </g>
  <g transform="translate(132 72) rotate(24)">
    <path d="M0 0 C10 -12 28 -10 34 0 C28 10 10 12 0 0z" fill="#c4dd8f"/>
    <path d="M2 0 H31" stroke="#5b8a4a" stroke-width="1.6"/>
  </g>
  <circle cx="84" cy="90" r="3.2" fill="#bfe3e0"/>
</svg>
"""


HUJAN_NEAR = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIyNjAiIGhlaWdodD0iMjYwIj48ZyBzdHJva2U9InJnYmEoMjI1LDI0MiwyNTUsMC44NSkiIHN0cm9rZS13aWR0aD0iMS44IiBzdHJva2UtbGluZWNhcD0icm91bmQiPjxsaW5lIHgxPSIzNC45IiB5MT0iMjIwLjMiIHgyPSIzMC4wIiB5Mj0iMjQ4LjAiLz48bGluZSB4MT0iMzQuOSIgeTE9Ii0zOS43IiB4Mj0iMzAuMCIgeTI9Ii0xMi4wIi8+PGxpbmUgeDE9IjM0LjkiIHkxPSI0ODAuMyIgeDI9IjMwLjAiIHkyPSI1MDguMCIvPjxsaW5lIHgxPSI2Ni4zIiB5MT0iMTI4LjgiIHgyPSI2MS45IiB5Mj0iMTUzLjMiLz48bGluZSB4MT0iNjYuMyIgeTE9Ii0xMzEuMiIgeDI9IjYxLjkiIHkyPSItMTA2LjciLz48bGluZSB4MT0iNjYuMyIgeTE9IjM4OC44IiB4Mj0iNjEuOSIgeTI9IjQxMy4zIi8+PGxpbmUgeDE9IjE2OS40IiB5MT0iMjA1LjEiIHgyPSIxNjUuNiIgeTI9IjIyNi4wIi8+PGxpbmUgeDE9IjE2OS40IiB5MT0iLTU0LjkiIHgyPSIxNjUuNiIgeTI9Ii0zNC4wIi8+PGxpbmUgeDE9IjE2OS40IiB5MT0iNDY1LjEiIHgyPSIxNjUuNiIgeTI9IjQ4Ni4wIi8+PGxpbmUgeDE9IjcuNCIgeTE9IjIxNy4zIiB4Mj0iMy4wIiB5Mj0iMjQxLjYiLz48bGluZSB4MT0iNy40IiB5MT0iLTQyLjciIHgyPSIzLjAiIHkyPSItMTguNCIvPjxsaW5lIHgxPSI3LjQiIHkxPSI0NzcuMyIgeDI9IjMuMCIgeTI9IjUwMS42Ii8+PGxpbmUgeDE9IjE5OC4yIiB5MT0iMC41IiB4Mj0iMTkzLjgiIHkyPSIyNS4wIi8+PGxpbmUgeDE9IjE5OC4yIiB5MT0iLTI1OS41IiB4Mj0iMTkzLjgiIHkyPSItMjM1LjAiLz48bGluZSB4MT0iMTk4LjIiIHkxPSIyNjAuNSIgeDI9IjE5My44IiB5Mj0iMjg1LjAiLz48bGluZSB4MT0iMTg3LjYiIHkxPSI1OS41IiB4Mj0iMTgyLjMiIHkyPSI4OC45Ii8+PGxpbmUgeDE9IjE4Ny42IiB5MT0iLTIwMC41IiB4Mj0iMTgyLjMiIHkyPSItMTcxLjEiLz48bGluZSB4MT0iMTg3LjYiIHkxPSIzMTkuNSIgeDI9IjE4Mi4zIiB5Mj0iMzQ4LjkiLz48bGluZSB4MT0iMjM0LjQiIHkxPSI4LjAiIHgyPSIyMzAuNyIgeTI9IjI4LjIiLz48bGluZSB4MT0iMjM0LjQiIHkxPSItMjUyLjAiIHgyPSIyMzAuNyIgeTI9Ii0yMzEuOCIvPjxsaW5lIHgxPSIyMzQuNCIgeTE9IjI2OC4wIiB4Mj0iMjMwLjciIHkyPSIyODguMiIvPjxsaW5lIHgxPSIxNDAuOCIgeTE9IjI0NC4yIiB4Mj0iMTM2LjUiIHkyPSIyNjguMCIvPjxsaW5lIHgxPSIxNDAuOCIgeTE9Ii0xNS44IiB4Mj0iMTM2LjUiIHkyPSI4LjAiLz48bGluZSB4MT0iMTQwLjgiIHkxPSI1MDQuMiIgeDI9IjEzNi41IiB5Mj0iNTI4LjAiLz48bGluZSB4MT0iNTYuMyIgeTE9IjEwOS44IiB4Mj0iNTIuNyIgeTI9IjEzMC4wIi8+PGxpbmUgeDE9IjU2LjMiIHkxPSItMTUwLjIiIHgyPSI1Mi43IiB5Mj0iLTEzMC4wIi8+PGxpbmUgeDE9IjU2LjMiIHkxPSIzNjkuOCIgeDI9IjUyLjciIHkyPSIzOTAuMCIvPjwvZz48L3N2Zz4="
HUJAN_FAR = "data:image/svg+xml;base64,PHN2ZyB4bWxucz0iaHR0cDovL3d3dy53My5vcmcvMjAwMC9zdmciIHdpZHRoPSIxNjAiIGhlaWdodD0iMTYwIj48ZyBzdHJva2U9InJnYmEoMjI1LDI0MiwyNTUsMC42KSIgc3Ryb2tlLXdpZHRoPSIxLjEiIHN0cm9rZS1saW5lY2FwPSJyb3VuZCI+PGxpbmUgeDE9IjE1My4wIiB5MT0iMTUxLjciIHgyPSIxNTEuMyIgeTI9IjE2MC45Ii8+PGxpbmUgeDE9IjE1My4wIiB5MT0iLTguMyIgeDI9IjE1MS4zIiB5Mj0iMC45Ii8+PGxpbmUgeDE9IjE1My4wIiB5MT0iMzExLjciIHgyPSIxNTEuMyIgeTI9IjMyMC45Ii8+PGxpbmUgeDE9IjEzLjYiIHkxPSIxMzMuNyIgeDI9IjExLjMiIHkyPSIxNDYuNCIvPjxsaW5lIHgxPSIxMy42IiB5MT0iLTI2LjMiIHgyPSIxMS4zIiB5Mj0iLTEzLjYiLz48bGluZSB4MT0iMTMuNiIgeTE9IjI5My43IiB4Mj0iMTEuMyIgeTI9IjMwNi40Ii8+PGxpbmUgeDE9IjEwNy4yIiB5MT0iNDkuMyIgeDI9IjEwNS4wIiB5Mj0iNjEuMyIvPjxsaW5lIHgxPSIxMDcuMiIgeTE9Ii0xMTAuNyIgeDI9IjEwNS4wIiB5Mj0iLTk4LjciLz48bGluZSB4MT0iMTA3LjIiIHkxPSIyMDkuMyIgeDI9IjEwNS4wIiB5Mj0iMjIxLjMiLz48bGluZSB4MT0iOTcuMSIgeTE9IjkzLjAiIHgyPSI5NS4zIiB5Mj0iMTAyLjgiLz48bGluZSB4MT0iOTcuMSIgeTE9Ii02Ny4wIiB4Mj0iOTUuMyIgeTI9Ii01Ny4yIi8+PGxpbmUgeDE9Ijk3LjEiIHkxPSIyNTMuMCIgeDI9Ijk1LjMiIHkyPSIyNjIuOCIvPjxsaW5lIHgxPSI2OC45IiB5MT0iNjMuMCIgeDI9IjY2LjYiIHkyPSI3NS42Ii8+PGxpbmUgeDE9IjY4LjkiIHkxPSItOTcuMCIgeDI9IjY2LjYiIHkyPSItODQuNCIvPjxsaW5lIHgxPSI2OC45IiB5MT0iMjIzLjAiIHgyPSI2Ni42IiB5Mj0iMjM1LjYiLz48bGluZSB4MT0iMTU5LjIiIHkxPSIxNTEuOSIgeDI9IjE1Ny4xIiB5Mj0iMTYzLjYiLz48bGluZSB4MT0iMTU5LjIiIHkxPSItOC4xIiB4Mj0iMTU3LjEiIHkyPSIzLjYiLz48bGluZSB4MT0iMTU5LjIiIHkxPSIzMTEuOSIgeDI9IjE1Ny4xIiB5Mj0iMzIzLjYiLz48bGluZSB4MT0iNzEuMiIgeTE9IjQyLjkiIHgyPSI2OS41IiB5Mj0iNTIuMSIvPjxsaW5lIHgxPSI3MS4yIiB5MT0iLTExNy4xIiB4Mj0iNjkuNSIgeTI9Ii0xMDcuOSIvPjxsaW5lIHgxPSI3MS4yIiB5MT0iMjAyLjkiIHgyPSI2OS41IiB5Mj0iMjEyLjEiLz48bGluZSB4MT0iNC40IiB5MT0iNzQuNCIgeDI9IjIuNSIgeTI9Ijg1LjAiLz48bGluZSB4MT0iNC40IiB5MT0iLTg1LjYiIHgyPSIyLjUiIHkyPSItNzUuMCIvPjxsaW5lIHgxPSI0LjQiIHkxPSIyMzQuNCIgeDI9IjIuNSIgeTI9IjI0NS4wIi8+PGxpbmUgeDE9IjYwLjgiIHkxPSIxNDIuNyIgeDI9IjU4LjciIHkyPSIxNTQuMyIvPjxsaW5lIHgxPSI2MC44IiB5MT0iLTE3LjMiIHgyPSI1OC43IiB5Mj0iLTUuNyIvPjxsaW5lIHgxPSI2MC44IiB5MT0iMzAyLjciIHgyPSI1OC43IiB5Mj0iMzE0LjMiLz48bGluZSB4MT0iODkuNyIgeTE9IjM3LjgiIHgyPSI4OC4wIiB5Mj0iNDYuOSIvPjxsaW5lIHgxPSI4OS43IiB5MT0iLTEyMi4yIiB4Mj0iODguMCIgeTI9Ii0xMTMuMSIvPjxsaW5lIHgxPSI4OS43IiB5MT0iMTk3LjgiIHgyPSI4OC4wIiB5Mj0iMjA2LjkiLz48bGluZSB4MT0iNTIuMCIgeTE9IjIxLjkiIHgyPSI0OS45IiB5Mj0iMzMuNCIvPjxsaW5lIHgxPSI1Mi4wIiB5MT0iLTEzOC4xIiB4Mj0iNDkuOSIgeTI9Ii0xMjYuNiIvPjxsaW5lIHgxPSI1Mi4wIiB5MT0iMTgxLjkiIHgyPSI0OS45IiB5Mj0iMTkzLjQiLz48bGluZSB4MT0iMTU5LjgiIHkxPSIxMDcuOSIgeDI9IjE1OC4wIiB5Mj0iMTE3LjgiLz48bGluZSB4MT0iMTU5LjgiIHkxPSItNTIuMSIgeDI9IjE1OC4wIiB5Mj0iLTQyLjIiLz48bGluZSB4MT0iMTU5LjgiIHkxPSIyNjcuOSIgeDI9IjE1OC4wIiB5Mj0iMjc3LjgiLz48bGluZSB4MT0iMTQzLjAiIHkxPSIxMjcuNSIgeDI9IjE0MC43IiB5Mj0iMTQwLjIiLz48bGluZSB4MT0iMTQzLjAiIHkxPSItMzIuNSIgeDI9IjE0MC43IiB5Mj0iLTE5LjgiLz48bGluZSB4MT0iMTQzLjAiIHkxPSIyODcuNSIgeDI9IjE0MC43IiB5Mj0iMzAwLjIiLz48bGluZSB4MT0iMTQ1LjEiIHkxPSIxMjIuMSIgeDI9IjE0Mi43IiB5Mj0iMTM1LjAiLz48bGluZSB4MT0iMTQ1LjEiIHkxPSItMzcuOSIgeDI9IjE0Mi43IiB5Mj0iLTI1LjAiLz48bGluZSB4MT0iMTQ1LjEiIHkxPSIyODIuMSIgeDI9IjE0Mi43IiB5Mj0iMjk1LjAiLz48L2c+PC9zdmc+"


def gaya_hujan(zona):
    """CSS hujan bergerak di seluruh layar: deras di zona hujan, gerimis di zona waspada, berhenti di zona aman."""
    lapisan = {
        "hujan": [("before", HUJAN_NEAR, 260, ".55s", 0.5), ("after", HUJAN_FAR, 160, ".85s", 0.42)],
        "waspada": [("after", HUJAN_FAR, 160, "1.25s", 0.38)],
    }.get(zona, [])
    if not lapisan:
        return ""
    css = []
    for pseudo, gambar, ukuran, durasi, opasitas in lapisan:
        nama = f"jatuh{ukuran}"
        css.append(
            ".stApp::" + pseudo + " { content:''; position:fixed; inset:0; pointer-events:none; z-index:999990;"
            f" background-image:url('{gambar}'); background-size:{ukuran}px {ukuran}px; opacity:{opasitas};"
            f" animation:{nama} {durasi} linear infinite; }}"
            f"@keyframes {nama} {{ from {{ background-position:0 0; }} to {{ background-position:0 {ukuran}px; }} }}"
        )
    css.append("@media (prefers-reduced-motion: reduce) { .stApp::before, .stApp::after { animation:none !important; display:none; } }")
    return "<style>" + "".join(css) + "</style>"


def nama_kota(kode):
    """'BadgerysCreek' -> 'Badgerys Creek'."""
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", kode)


def isi_contoh(nama):
    c = CONTOH[nama]
    st.session_state["Location"] = c["Location"]
    st.session_state["Date"] = c["Date"]
    for kolom, *_ in SEMUA_ISIAN:
        st.session_state[kolom] = c[kolom]
    st.session_state["catatan_contoh"] = f"{c['ikon']} Sample data: {c['catatan']}"
    st.session_state["hasil"] = None


def kosongkan():
    st.session_state["Location"] = None
    st.session_state["Date"] = date.today()
    for kolom, *_ in SEMUA_ISIAN:
        st.session_state[kolom] = None
    st.session_state["catatan_contoh"] = None
    st.session_state["hasil"] = None


def validasi(nilai, lokasi):
    """Kembalikan daftar pesan error (aturan sama dengan Bagian 9 notebook)."""
    err = []
    if not lokasi:
        err.append("Please choose a weather station first.")
    tmin, tmax = nilai.get("MinTemp"), nilai.get("MaxTemp")
    if tmin is not None and tmax is not None:
        if tmin > tmax:
            err.append(f"Min temperature ({tmin} °C) cannot be higher than max temperature ({tmax} °C).")
        else:
            for kolom in ["Temp9am", "Temp3pm"]:
                t = nilai.get(kolom)
                if t is not None and not (tmin - 1 <= t <= tmax + 1):
                    err.append(f"{LABEL[kolom]} ({t} °C) must lie between the min and max temperature (1 °C tolerance).")
    return err


def prediksi(nilai, lokasi, tanggal):
    baris = pd.DataFrame([{c: np.nan for c in art["raw_features"]}])
    for kolom, v in nilai.items():
        baris[kolom] = np.nan if v is None else float(v)
    baris["Location"] = lokasi
    hujan = nilai.get("Rainfall")
    baris["RainToday"] = np.nan if hujan is None else ("Yes" if hujan > 1 else "No")
    baris["Month"] = tanggal.month
    baris["Season"] = month_to_season(tanggal.month)
    for c in ["Location", "WindGustDir", "WindDir9am", "WindDir3pm", "RainToday", "Season"]:
        baris[c] = baris[c].astype(object)
    return float(PIPE.predict_proba(baris)[0, 1])


def kartu_hasil(hasil):
    p = hasil["p"]
    h = zona_hujan(p, BATAS_WASPADA, THRESHOLD)
    tinta, latar, ikon = WARNA[h["zona"]]
    w, t = BATAS_WASPADA * 100, THRESHOLD * 100
    st.markdown(
        f"""<div class="hasil" style="background:{latar}">
        <div class="lokasi">{ikon} {nama_kota(hasil['lokasi'])} · tomorrow · {hasil['musim']}</div>
        <div class="angka" style="color:{tinta}">{p:.0%}<small>chance of rain</small></div>
        <div class="judul" style="color:{tinta}">{PESAN[h['zona']][0]}</div>
        <div class="saran">{PESAN[h['zona']][1]}</div>
        <div class="bar" style="--w:{w}%;--h:{t}%">
          <div class="isi" style="width:{p*100:.1f}%;background:{tinta}"></div>
          <div class="tanda" style="left:{w}%"></div><div class="tanda" style="left:{t}%"></div>
        </div>
        <div class="skala"><span style="left:2%">0%</span><span style="left:{w}%">{BATAS_WASPADA:.0%}</span>
          <span style="left:{t}%">{THRESHOLD:.0%}</span><span style="left:97%">100%</span></div>
        <div class="legend">
          <span style="background:#d8e8c8">☀️ dry &lt; {BATAS_WASPADA:.0%}</span>
          <span style="background:#f3dfae">⛅ be prepared {BATAS_WASPADA:.0%}–{THRESHOLD:.0%}</span>
          <span style="background:#c6e0dc">🌧️ rain ≥ {THRESHOLD:.0%}</span>
        </div></div>""",
        unsafe_allow_html=True,
    )
    if hasil["kosong"]:
        st.info(f"**{len(hasil['kosong'])} field(s) filled in automatically:** {', '.join(hasil['kosong'])}.")
    if hasil["kosong_penting"]:
        st.warning(f"{' and '.join(hasil['kosong_penting'])} left blank. These inputs matter most, so the prediction is less reliable.")
    with st.expander("What does this mean?"):
        st.markdown(
            f"- The model estimates a **{p:.1%} chance of rain tomorrow** (rain = more than 1 mm).\n"
            f"- Official model prediction: **{'Rain (Yes)' if h['prediksi'] == 'Yes' else 'No rain (No)'}**, "
            f"using a {THRESHOLD:.0%} threshold.\n"
            f"- The *be-prepared* zone ({BATAS_WASPADA:.0%}–{THRESHOLD:.0%}) still counts as a no-rain prediction. "
            f"However, on the test data it rained on 38.5% of days in this zone, versus 9.7% in the dry zone."
        )


# ---------------------------------------------------------------------------
# Tampilan
# ---------------------------------------------------------------------------
if "Date" not in st.session_state:
    kosongkan()

st.markdown(CSS, unsafe_allow_html=True)
st.markdown(
    f"""<div class="hero">{HERO_SVG}<div>
    <div class="merek">🌿 {APP_NAME} · read the sky, one drop at a time</div>
    <h1>Will it rain tomorrow?</h1>
    <p>Tell us how the sky looked today, and we'll let you know if tomorrow calls for an umbrella.
    Pick your nearest station, fill in what you know, and leave the rest to us.</p>
    <span class="chip">✓ Right about 85% of the time</span>
    <span class="chip">📍 Covers 49 places across Australia</span></div></div>""",
    unsafe_allow_html=True,
)

tab_prediksi, tab_model = st.tabs(["🌦️  Forecast", "🍃  How it works"])

with tab_prediksi:
    kiri, kanan = st.columns([1.55, 1], gap="large")

    with kiri:
        st.markdown('<div class="sec"><b>Try real examples</b><span>fills in the form for you</span></div>', unsafe_allow_html=True)
        kol = st.columns(4)
        for i, nama in enumerate(CONTOH):
            kol[i].button(f"{CONTOH[nama]['ikon']} {CONTOH[nama]['judul']}", key=f"btn_{nama}",
                          on_click=isi_contoh, args=(nama,), width="stretch")
        kol[3].button("↺ Clear", key="btn_reset", on_click=kosongkan, width="stretch")
        if st.session_state.get("catatan_contoh"):
            st.caption(st.session_state["catatan_contoh"])

        with st.form("form_cuaca", border=False):
            with st.container(border=True):
                st.markdown('<div class="sec"><b>📍 Location & date</b><span>required</span></div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                lokasi = c1.selectbox("Weather station", art["locations"], key="Location", format_func=nama_kota,
                                      placeholder="Choose a city")
                tanggal = c2.date_input("Observation date", key="Date", format="DD/MM/YYYY",
                                        help="Used to work out the season, which guides how blank fields are filled in.")

            nilai = {}
            for (ikon, judul, waktu), daftar in KELOMPOK.items():
                with st.container(border=True):
                    st.markdown(f'<div class="sec"><b>{ikon} {judul}</b><span>{waktu} · optional</span></div>',
                                unsafe_allow_html=True)
                    kolom_ui = st.columns(3)
                    for j, (kolom, label, satuan, vmin, vmaks, step, bantuan) in enumerate(daftar):
                        nilai[kolom] = kolom_ui[j % 3].number_input(
                            f"{label} ({satuan})", min_value=vmin, max_value=vmaks, step=step, key=kolom,
                            placeholder="auto", help=f"{bantuan} Dataset column: {kolom}.",
                            format="%.0f" if step == 1.0 else "%.1f",
                        )
            kirim = st.form_submit_button("Predict tomorrow's rain", type="primary", width="stretch")
        st.caption("Blank fields are filled with the median for the same station and season from the training data. "
                   "RainToday is worked out automatically: more than 1 mm of rainfall means it rained today.")

    if kirim:
        pesan = validasi(nilai, lokasi)
        if pesan:
            st.session_state["hasil"] = {"error": pesan}
        else:
            st.session_state["hasil"] = {
                "p": prediksi(nilai, lokasi, tanggal),
                "lokasi": lokasi,
                "musim": MUSIM_ID[month_to_season(tanggal.month)],
                "kosong": [LABEL[k] for k, v in nilai.items() if v is None],
                "kosong_penting": [LABEL[k] for k in PENTING if nilai.get(k) is None],
            }

    with kanan:
        st.markdown('<div class="sec"><b>Forecast</b></div>', unsafe_allow_html=True)
        hasil = st.session_state.get("hasil")
        if not hasil:
            st.markdown('<div class="kosong"><div class="ikon">🌱</div><b>No forecast yet</b><br>'
                        'Pick an example or fill in the form, then press <b>Predict tomorrow\'s rain</b>.</div>',
                        unsafe_allow_html=True)
        elif "error" in hasil:
            for m in hasil["error"]:
                st.error(m)
        else:
            kartu_hasil(hasil)
            st.markdown(gaya_hujan(zona_hujan(hasil["p"], BATAS_WASPADA, THRESHOLD)["zona"]), unsafe_allow_html=True)

    st.markdown('<div class="kredit">A student project trained on historical BOM observations (2007–2017). '
                'For learning and demo purposes, not an official forecast. For real forecasts, visit '
                '<a href="https://www.bom.gov.au" target="_blank">bom.gov.au</a>.</div>', unsafe_allow_html=True)

with tab_model:
    st.markdown('<div class="sec"><b>In plain words</b></div>', unsafe_allow_html=True)
    st.markdown(
        f"""
{APP_NAME} learned from ten years of daily weather records (2007–2017) collected by the Bureau of Meteorology at 49 places
across Australia. It looks at how today's humidity, rain, wind, temperature and clouds usually play out the next day, and turns
that into a chance of rain for tomorrow. Any field you leave blank is filled with a typical value for that place and season.
"""
    )
    g1, g2 = st.columns([1, 1.3], gap="large")
    with g1:
        st.markdown('<div class="sec"><b>Behind the scenes</b></div>', unsafe_allow_html=True)
        st.markdown(
            f"""
1. **Imputation:** blank fields get the median/mode for the same station and season (from training data).
2. **Derived features:** daily temperature range, humidity drop, and daytime temperature drop.
3. **Scaling** and **one-hot encoding** of the station.
4. **SMOTENC** balances rainy and dry days, during training only.
5. **{art['model_name']}** estimates tomorrow's chance of rain.

The data is split by time (training up to Nov 2015, testing afterwards), so the model never learns from the future.
"""
        )
    with g2:
        st.markdown('<div class="sec"><b>5 models compared</b><span>test-set accuracy, 0.5 threshold</span></div>',
                    unsafe_allow_html=True)
        tabel = muat_perbandingan()
        bench = tabel[tabel["tahap"] == "benchmark @0.50"] if tabel is not None else pd.DataFrame()
        if not bench.empty:
            data = bench[["model", "accuracy"]].assign(terpilih=lambda d: d["model"] == art["model_name"])
            batang = alt.Chart(data).mark_bar(cornerRadiusEnd=6, height=26).encode(
                x=alt.X("accuracy:Q", title="Accuracy", scale=alt.Scale(domain=[0.7, 0.87]), axis=alt.Axis(format="%")),
                y=alt.Y("model:N", sort="-x", title=None),
                color=alt.condition("datum.terpilih", alt.value("#2f5d3a"), alt.value("#c5d3bb")),
                tooltip=[alt.Tooltip("model:N", title="Model"), alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%")],
            )
            label = batang.mark_text(align="left", dx=6, fontWeight=600).encode(text=alt.Text("accuracy:Q", format=".1%"),
                                                                              color=alt.value("#24452f"))
            garis = alt.Chart(pd.DataFrame({"x": [0.7768]})).mark_rule(strokeDash=[5, 4], color="#a0522d").encode(x="x:Q")
            st.altair_chart((batang + label + garis).properties(height=230), width="stretch")
            st.caption("Dashed brown line = 77.7% baseline. The highlighted model has the highest accuracy and was selected.")

    final = tabel[tabel["model"].str.contains("FINAL", na=False)] if tabel is not None else pd.DataFrame()
    if not final.empty:
        r = final.iloc[0]
        st.markdown(f'<div class="sec"><b>How well it performs</b><span>{art["model_name"]}, final model</span></div>',
                    unsafe_allow_html=True)
        m = st.columns(4)
        m[0].metric("Accuracy", f"{r['accuracy']:.1%}", f"+{(r['accuracy'] - 0.7768) * 100:.1f} pts vs baseline", border=True)
        m[1].metric("Rain precision", f"{r['precision']:.1%}", border=True,
                    help="When the model says 'rain', how often it is right.")
        m[2].metric("Rain recall", f"{r['recall']:.1%}", border=True,
                    help="Of all rainy days, how many the model caught.")
        m[3].metric("ROC-AUC", f"{r['roc_auc']:.3f}", border=True)
        st.caption("Measured on 28,439 test days (10 Nov 2015 – 25 Jun 2017). "
                   "Baseline = a model that always answers 'no rain' (77.7% accuracy).")

    with st.expander(f"{len(art['features'])} features used by the model"):
        st.write(", ".join(art["features"]))
        st.caption(f"Library versions when the model was saved: {art['versions']}")
    st.markdown('<div class="kredit">Background photo: Perth as seen from Kings Park, by cogdogblog '
                '(<a href="https://commons.wikimedia.org/wiki/File:Perth_as_seen_from_Kings_Park._(1711810652).jpg">Wikimedia Commons</a>), '
                'licensed CC0.</div>', unsafe_allow_html=True)
