# Chat GPT generated code
# 15.7.2. Centralized Data Loading

from pathlib import Path

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"


MODEL_LABELS = {
    "ridge_full": "Ridge Full",
    "ridge_reduced": "Ridge Reduced",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost"
}

MODEL_COLORS = {
    "Ridge Full": "#94A3B8",
    "Ridge Reduced": "#64748B",
    "Random Forest": "#0D9488",
    "XGBoost": "#2563EB"
}

GDP_UNIT = "Constant 2015 USD"


@st.cache_data
def load_predictions():
    return pd.read_csv(
        OUTPUTS_DIR / "gdp_predictions.csv"
    )


@st.cache_data
def load_evaluation_metrics():
    return pd.read_csv(
        OUTPUTS_DIR / "model_evaluation_metrics.csv"
    )


@st.cache_data
def load_size_errors():
    return pd.read_csv(
        OUTPUTS_DIR / "model_errors_by_gdp_size.csv"
    )


@st.cache_data
def load_economy_errors():
    return pd.read_csv(
        OUTPUTS_DIR / "model_errors_by_economy.csv"
    )


@st.cache_data
def load_detailed_errors():
    return pd.read_csv(
        OUTPUTS_DIR / "model_error_analysis.csv"
    )


@st.cache_data
def load_diagnostic_results():
    return pd.read_csv(
        OUTPUTS_DIR / "diagnostic_without_india.csv"
    )


@st.cache_data
def load_integrated_data():
    return pd.read_csv(
        PROCESSED_DATA_DIR / "viirs_gdp_2013_2025.csv"
    )