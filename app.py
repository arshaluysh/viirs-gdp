# Chat GPT generated code
# 15.13.4. Main Application and Presentation Navigation

import streamlit as st

from app_pages import (
    overview,
    methodology,
    data_explorer,
    model_performance,
    gdp_explorer
)


st.set_page_config(
    page_title="VIIRS-GDP Explorer",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded"
)


with st.sidebar:

    st.title("🌍 VIIRS-GDP")

    st.caption(
        "Satellite-Based Economic Estimation"
    )

    st.divider()

    selected_page = st.radio(
        "Navigation",
        options=[
            "Project Overview",
            "Satellite Data & Methodology",
            "Data Explorer",
            "Model Performance",
            "GDP Explorer"
        ]
    )

    st.divider()

    st.markdown(
        "**Project information**"
    )

    st.caption(
        "Armenian Code Academy"
    )

    st.caption(
        "ML Engineer Course · 2026"
    )

    st.caption(
        "Data coverage: 2013–2025"
    )

    st.markdown(
        "[GitHub Repository]"
        "(https://github.com/arshaluysh/viirs-gdp)"
    )


pages = {
    "Project Overview": overview.render,
    "Satellite Data & Methodology": methodology.render,
    "Data Explorer": data_explorer.render,
    "Model Performance": model_performance.render,
    "GDP Explorer": gdp_explorer.render
}


pages[selected_page]()