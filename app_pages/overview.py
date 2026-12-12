# Chat GPT generated code
# 15.9.2. Project Overview Page

import streamlit as st

from app_pages.data_loader import (
    load_predictions,
    load_evaluation_metrics,
    load_integrated_data,
    MODEL_LABELS,
    FIGURES_DIR
)


def render():

    predictions = load_predictions()
    metrics = load_evaluation_metrics()
    integrated_data = load_integrated_data()

    model_columns = list(MODEL_LABELS.keys())

    # Page header

    st.title("Satellite-Based GDP Estimation")

    st.subheader(
        "Estimating Economic Activity Using "
        "Nighttime Lights and Machine Learning"
    )

    st.caption(
        "Armenian Code Academy | ML Engineer Course | 2026"
    )

    st.markdown(
        """
        This project investigates the relationship between
        satellite-observed nighttime lights and economic
        activity using machine learning.

        By combining VIIRS satellite imagery with population
        and economic statistics, the project develops models
        capable of estimating GDP across economies and years.
        """
    )

    st.divider()

    # Project statistics

    st.header("Project at a Glance")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Economies",
        predictions["wb_code"].nunique()
    )

    col2.metric(
        "Period",
        f"{predictions['year'].min()}–"
        f"{predictions['year'].max()}"
    )

    col3.metric(
        "Country-Year Observations",
        f"{len(predictions):,}"
    )

    col4, col5, col6 = st.columns(3)

    col4.metric(
        "VIIRS Features",
        len(integrated_data.columns) - 5
    )

    col5.metric(
        "Machine Learning Models",
        len(model_columns)
    )

    col6.metric(
        "GDP Estimates",
        f"{predictions[model_columns].count().sum():,}"
    )

    st.divider()

    # Research objective

    st.header("Research Objective")

    st.markdown(
        """
        **Can satellite-observed nighttime lights and
        population data provide reliable estimates of GDP?**

        Nighttime lights capture aspects of human settlement,
        infrastructure, electricity consumption and economic
        activity.

        Unlike conventional economic statistics, satellite
        observations provide geographically consistent
        measurements across many regions of the world.

        This makes nighttime lights particularly interesting
        for economies where official economic statistics
        are incomplete or unavailable.
        """
    )

    st.info(
        "The project estimates GDP using nighttime lights "
        "and population information from the same year. "
        "It does not forecast future GDP."
    )

    st.divider()

    # Data sources

    st.header("Data Sources")

    left, right = st.columns(2)

    with left:

        st.subheader("VIIRS Nighttime Lights")

        st.markdown(
            """
            Annual satellite-derived nighttime light products:

            - VIIRS Annual V2.1: 2013–2021
            - VIIRS Annual V2.2: 2022–2025
            - Eight original satellite image bands
            - Approximately 464 m nominal pixel resolution
            - 44 engineered country-level features
            - Google Earth Engine processing
            """
        )

        st.markdown(
            "[VIIRS V2.1 Data Catalog]"
            "(https://developers.google.com/earth-engine/"
            "datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V21)"
        )

        st.markdown(
            "[VIIRS V2.2 Data Catalog]"
            "(https://developers.google.com/earth-engine/"
            "datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V22)"
        )

    with right:

        st.subheader("World Bank")

        st.markdown(
            """
            World Development Indicators:

            - GDP in constant 2015 USD
            - Total population
            - Annual economic observations
            - Standardized economy codes
            - Missing GDP values preserved without imputation
            """
        )

        st.markdown(
            "[GDP — NY.GDP.MKTP.KD]"
            "(https://data.worldbank.org/indicator/"
            "NY.GDP.MKTP.KD)"
        )

        st.markdown(
            "[Population — SP.POP.TOTL]"
            "(https://data.worldbank.org/indicator/"
            "SP.POP.TOTL)"
        )

    st.divider()

    # Research methodology

    st.header("Research Methodology")

    methodology = [
        (
            "01. Data Collection",
            "Collect annual VIIRS nighttime light imagery "
            "and World Bank economic statistics."
        ),
        (
            "02. Geographical Harmonization",
            "Align satellite-derived geographical boundaries "
            "with World Bank economy definitions."
        ),
        (
            "03. Feature Engineering",
            "Extract radiance statistics, area-weighted "
            "radiance, illuminated areas and coverage features."
        ),
        (
            "04. Exploratory Data Analysis",
            "Investigate distributions, correlations, "
            "skewness and multicollinearity."
        ),
        (
            "05. Model Development",
            "Develop and optimize Ridge Regression, "
            "Random Forest and XGBoost models."
        ),
        (
            "06. Independent Evaluation",
            "Evaluate temporal, geographical and combined "
            "generalization performance."
        )
    ]

    for title, description in methodology:

        with st.expander(title):
            st.write(description)

    harmonization_figure = (
        FIGURES_DIR / "geographical_harmonization_workflow.png"
    )

    if harmonization_figure.exists():

        with st.expander("Geographical Harmonization Workflow"):

            st.image(
                str(harmonization_figure),
                width="stretch"
            )

    st.divider()

    # Dataset splitting strategy

    st.header("Dataset Splitting Strategy")

    st.markdown(
        """
        The evaluation framework was designed to investigate
        both temporal and geographical generalization.

        Twenty economies were deliberately excluded from
        model training to evaluate performance on previously
        unseen economies.
        """
    )

    split_summary = (
        predictions.groupby("dataset", sort=False)
        .agg(
            Observations=("year", "count"),
            Economies=("wb_code", "nunique"),
            Start_Year=("year", "min"),
            End_Year=("year", "max")
        )
        .reindex([
            "Training",
            "Validation",
            "Test A - Temporal",
            "Test B - Geographical",
            "Test C - Combined",
            "Prediction only"
        ])
        .reset_index()
        .rename(columns={
            "dataset": "Dataset",
            "Start_Year": "Start Year",
            "End_Year": "End Year"
        })
    )

    st.dataframe(
        split_summary,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Economies may appear in multiple temporal datasets. "
        "The geographical and combined test datasets contain "
        "economies excluded from training."
    )

    st.divider()

    # Model descriptions

    st.header("Machine Learning Models")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Ridge Full")

        st.markdown(
            """
            - 38 predictors
            - Logarithmic GDP target
            - L2 regularization
            - Linear benchmark
            """
        )

        st.subheader("Random Forest")

        st.markdown(
            """
            - 11 selected predictors
            - Logarithmic GDP per capita target
            - Ensemble of decision trees
            - Strong temporal performance
            """
        )

    with col2:

        st.subheader("Ridge Reduced")

        st.markdown(
            """
            - 11 selected predictors
            - Logarithmic GDP target
            - Reduced multicollinearity
            - Compact linear benchmark
            """
        )

        st.subheader("XGBoost")

        st.markdown(
            """
            - 11 selected predictors
            - Logarithmic GDP target
            - Gradient-boosted decision trees
            - Comparatively balanced generalization
            """
        )

    st.divider()

    # Key evaluation findings

    st.header("Key Research Findings")

    rf_validation = metrics.loc[
        (metrics["dataset"] == "Validation")
        & (metrics["model"] == "random_forest")
    ].iloc[0]

    rf_temporal = metrics.loc[
        (metrics["dataset"] == "Test A - Temporal")
        & (metrics["model"] == "random_forest")
    ].iloc[0]

    xgb_combined = metrics.loc[
        (metrics["dataset"] == "Test C - Combined")
        & (metrics["model"] == "xgboost")
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "RF Validation MAPE",
        f"{rf_validation['mape']:.2%}"
    )

    col2.metric(
        "RF Temporal GDP R²",
        f"{rf_temporal['r2']:.4f}"
    )

    col3.metric(
        "XGBoost Combined GDP R²",
        f"{xgb_combined['r2']:.4f}"
    )

    performance_figure = (
        FIGURES_DIR / "overall_model_performance.png"
    )

    if performance_figure.exists():

        st.image(
            str(performance_figure),
            width="stretch"
        )

    st.markdown(
        """
        - Random Forest demonstrated strong validation
          and temporal generalization performance.
        - XGBoost achieved comparatively balanced performance
          across the three independent test scenarios.
        - Ridge Regression remained a useful benchmark,
          particularly for relative prediction accuracy
          in geographical generalization.
        - No single model consistently outperformed all
          alternatives across every evaluation metric.
        """
    )

    st.divider()

    # Predictions for missing GDP

    st.header("Estimating Unavailable GDP")

    unlabeled = predictions.loc[
        predictions["gdp"].isna()
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Unlabeled Observations",
        len(unlabeled)
    )

    col2.metric(
        "Affected Economies",
        unlabeled["wb_code"].nunique()
    )

    col3.metric(
        "Generated Estimates",
        f"{unlabeled[model_columns].count().sum():,}"
    )

    st.markdown(
        """
        The trained models generate GDP estimates even
        when World Bank GDP observations are unavailable.

        These predictions illustrate a potential practical
        application of satellite-based economic estimation.
        """
    )

    st.warning(
        "Machine learning estimates are not official economic "
        "statistics. Their accuracy cannot be directly verified "
        "when comparable actual GDP observations are unavailable."
    )

    st.divider()

    # Limitations

    st.header("Research Limitations")

    st.markdown(
        """
        - Nighttime lights are an indirect proxy for GDP.
        - Economic structures differ across economies.
        - Geographical holdouts were deliberately selected.
        - VIIRS product versions may introduce temporal shifts.
        - Fixed boundaries do not capture historical changes.
        - Model disagreement is not a calibrated uncertainty interval.
        - The combined test dataset contains only 40 observations.
        - Complete Ridge training reproducibility remains unresolved,
          although the saved inference artifacts were verified.
        """
    )

    st.divider()

    st.caption(
        "VIIRS-GDP | Armenian Code Academy | "
        "ML Engineer Personal Project | 2026"
    )