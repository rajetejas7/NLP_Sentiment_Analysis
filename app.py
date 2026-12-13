import streamlit as st
import pandas as pd
import numpy as np
import joblib
import re
import unicodedata
import contractions
import nltk

from nltk.corpus import stopwords

# =========================================================
# REVIEWIQ | P728 CUSTOMER REVIEW SENTIMENT ANALYSIS
# Uses the existing calibrated Linear SVM + fitted TF-IDF.
# No model training or retraining is performed in this app.
# =========================================================

st.set_page_config(
    page_title="ReviewIQ | Customer Sentiment Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------- DESIGN -----------------------

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');

    html, body, [class*="css"] {
        font-family: 'DM Sans', sans-serif;
    }
    .stApp {
        background: #F5F7FB;
    }
    [data-testid="stHeader"] {
        background: rgba(245,247,251,0.92);
    }
    .block-container {
        padding-top: 1.6rem;
        padding-bottom: 3rem;
        max-width: 1450px;
    }
    [data-testid="stSidebar"] {
        background: #101C35;
    }
    [data-testid="stSidebar"] * {
        color: #E8EEF8 !important;
    }
    .hero {
        background: linear-gradient(120deg, #101C35 0%, #1B3155 100%);
        padding: 2rem 2.1rem;
        border-radius: 20px;
        color: white;
        margin-bottom: 1.4rem;
        box-shadow: 0 12px 30px rgba(16,28,53,.12);
    }
    .hero-kicker {
        color: #9CCBFA;
        font-size: .82rem;
        font-weight: 700;
        letter-spacing: .12em;
        text-transform: uppercase;
    }
    .hero h1 {
        color: white;
        font-family: 'Manrope', sans-serif;
        font-size: 2.15rem;
        font-weight: 800;
        margin: .45rem 0 .35rem 0;
    }
    .hero p {
        color: #C5D2E5;
        margin: 0;
        font-size: 1rem;
    }
    .section-title {
        color: #172642;
        font-family: 'Manrope', sans-serif;
        font-weight: 800;
        font-size: 1.25rem;
        margin: .3rem 0 .8rem 0;
    }
    .subtle {
        color: #718096;
        font-size: .88rem;
    }
    .panel {
        background: white;
        border: 1px solid #E7ECF3;
        border-radius: 16px;
        padding: 1.2rem 1.25rem;
        box-shadow: 0 4px 16px rgba(23,38,66,.035);
    }
    .metric-label {
