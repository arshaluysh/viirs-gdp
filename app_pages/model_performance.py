# Chat GPT generated code
# 15.11.2. Model Performance Page

import pandas as pd
import streamlit as st
import plotly.express as px

from app_pages.data_loader import (
    load_evaluation_metrics,
    load_size_errors,
    load_economy_errors,
    load_diagnostic_results,
    MODEL_LABELS,
    MODEL_COLORS,
    FIGURES_DIR
)


DATASET_ORDER = [
    "Validation",
    "Test A - Temporal",
    "Test B - Geographical",
    "Test C - Combined"
]


GDP_SIZE_ORDER = [
    "Very small",
    "Small",
    "Medium",
    "Large",
    "Very large"
]


METRIC_CONFIG = {
    "mape": ("MAPE (%)", 100, False),
    "rmse_log": ("Log GDP RMSE", 1, False),
    "mae_log": ("Log GDP MAE", 1, False),
    "r2_log": ("Log GDP R²", 1, True),
    "rmse": ("GDP RMSE (Billion USD)", 1e-9, False),
    "mae": ("GDP MAE (Billion USD)", 1e-9, False),
    "r2": ("GDP R²", 1, True)
}


def show_figure(filename, caption=None):

    figure_path = FIGURES_DIR / filename

    if figure_path.exists():

        st.image(
            str(figure_path),
            caption=caption,
            width="stretch"
        )


def format_metric(value, metric):

    if metric == "mape":
        return f"{value:.2%}"

    if metric in ["rmse", "mae"]:
        return f"${value / 1e9:,.2f}B"

    return f"{value:.4f}"


def render():

    metrics = load_evaluation_metrics().copy()
    size_errors = load_size_errors().copy()
    economy_errors = load_economy_errors().copy()
    diagnostic = load_diagnostic_results().copy()

    st.title("Model Performance")

    st.markdown(
        """
        Explore model development, evaluation results,
        generalization performance and prediction errors
        across different economic conditions.
        """
    )

    st.caption(
        "All monetary evaluation metrics use constant 2015 USD."
    )

    # --------------------------------------------------
    # 1. Model development
    # --------------------------------------------------

    st.divider()

    st.header("1. Model Development")

    st.markdown(
        """
        The model development process investigated:

        - Linear and regularized regression benchmarks
        - Full and reduced feature sets
        - Direct GDP, logarithmic GDP and GDP per capita targets
        - Random Forest and XGBoost ensemble models
        - Hyperparameter optimization using expanding-window
          cross-validation
        """
    )

    model_summary = pd.DataFrame([
        {
            "Model": "Ridge Full",
            "Predictors": 38,
            "Target": "Log GDP",
            "CV Log RMSE": 0.5862047
        },
        {
            "Model": "Ridge Reduced",
            "Predictors": 11,
            "Target": "Log GDP",
            "CV Log RMSE": 0.706440
        },
        {
            "Model": "Random Forest",
            "Predictors": 11,
            "Target": "Log GDP per capita",
            "CV Log RMSE": 0.310125
        },
        {
            "Model": "XGBoost",
            "Predictors": 11,
            "Target": "Log GDP",
            "CV Log RMSE": 0.275150
        }
    ])

    st.dataframe(
        model_summary,
        hide_index=True,
        width="stretch",
        column_config={
            "CV Log RMSE": st.column_config.NumberColumn(
                format="%.4f"
            )
        }
    )

    st.caption(
        "Cross-validation errors are measured in log GDP "
        "space after reconstructing total GDP where necessary."
    )

    with st.expander("Expanding-window cross-validation"):

        cv_folds = pd.DataFrame({
            "Fold": [1, 2, 3],
            "Training Period": [
                "2013–2015",
                "2013–2017",
                "2013–2019"
            ],
            "Validation Period": [
                "2016–2017",
                "2018–2019",
                "2020–2021"
            ],
            "Training Observations": [
                572, 950, 1327
            ],
            "Validation Observations": [
                378, 377, 376
            ]
        })

        st.dataframe(
            cv_folds,
            hide_index=True,
            width="stretch"
        )

        st.markdown(
            """
            Each fold trains on earlier years and validates
            on subsequent years, preserving temporal order.

            The separate 2022–2023 validation dataset was
            used for additional model selection and assessment.
            """
        )

    with st.expander("Final model hyperparameters"):

        st.subheader("Ridge Full")

        st.json({
            "alpha": 0.075
        })

        st.subheader("Ridge Reduced")

        st.json({
            "alpha": 0.001
        })

        st.subheader("Random Forest")

        st.json({
            "n_estimators": 100,
            "max_depth": 25,
            "max_features": 0.6,
            "min_samples_leaf": 1,
            "random_state": 42
        })

        st.subheader("XGBoost")

        st.json({
            "n_estimators": 1000,
            "max_depth": 4,
            "learning_rate": 0.075,
            "min_child_weight": 4,
            "subsample": 1.0,
            "colsample_bytree": 1.0,
            "random_state": 42
        })

    with st.expander("Baseline model experiments"):

        show_figure(
            "random_forest_baseline_comparison.png",
            "Random Forest baseline experiments"
        )

        show_figure(
            "xgboost_baseline_comparison.png",
            "XGBoost baseline experiments"
        )

    with st.expander("Impact of feature reduction"):

        show_figure(
            "random_forest_feature_reduction_impact.png"
        )

        show_figure(
            "xgboost_feature_reduction_impact.png"
        )

    # --------------------------------------------------
    # 2. Evaluation methodology
    # --------------------------------------------------

    st.divider()

    st.header("2. Evaluation Methodology")

    evaluation_summary = pd.DataFrame({
        "Dataset": DATASET_ORDER,
        "Years": [
            "2022–2023",
            "2024–2025",
            "2013–2023",
            "2024–2025"
        ],
        "Observations": [
            371, 345, 220, 40
        ],
        "Economies": [
            188, 179, 20, 20
        ],
        "Purpose": [
            "Model selection",
            "Unseen years",
            "Unseen economies",
            "Unseen years and economies"
        ]
    })

    st.dataframe(
        evaluation_summary,
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Test C is the most challenging evaluation scenario "
        "because both the economies and years were excluded "
        "from model training."
    )

    with st.expander("Understanding the evaluation metrics"):

        st.markdown(
            """
            **RMSE — Root Mean Squared Error**

            Penalizes large prediction errors more strongly.

            **MAE — Mean Absolute Error**

            Measures the average absolute prediction error.

            **R² — Coefficient of Determination**

            Measures performance relative to a constant
            mean-target baseline. Negative values indicate
            performance worse than that baseline.

            **MAPE — Mean Absolute Percentage Error**

            Measures the average absolute relative error.

            **MPE — Mean Percentage Error**

            Measures signed relative error and indicates
            systematic overestimation or underestimation.

            Log-space metrics emphasize multiplicative
            differences, while monetary metrics are more
            sensitive to errors in large economies.
            """
        )

        st.latex(
            r"RMSE = \sqrt{\frac{1}{n}"
            r"\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
        )

        st.latex(
            r"MAE = \frac{1}{n}"
            r"\sum_{i=1}^{n}|y_i-\hat{y}_i|"
        )

        st.latex(
            r"R^2 = 1 - "
            r"\frac{\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}"
            r"{\sum_{i=1}^{n}(y_i-\bar{y})^2}"
        )

        st.latex(
            r"MAPE = \frac{100}{n}"
            r"\sum_{i=1}^{n}"
            r"\left|\frac{y_i-\hat{y}_i}{y_i}\right|"
        )

        st.latex(
            r"MPE = \frac{100}{n}"
            r"\sum_{i=1}^{n}"
            r"\frac{\hat{y}_i-y_i}{y_i}"
        )

    # --------------------------------------------------
    # 3. Overall model performance
    # --------------------------------------------------

    st.divider()

    st.header("3. Overall Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        selected_dataset = st.selectbox(
            "Evaluation dataset",
            options=DATASET_ORDER,
            key="performance_dataset"
        )

    with col2:

        selected_metric = st.selectbox(
            "Evaluation metric",
            options=list(METRIC_CONFIG.keys()),
            format_func=lambda metric: METRIC_CONFIG[metric][0],
            key="performance_metric"
        )

    metric_label, multiplier, higher_is_better = (
        METRIC_CONFIG[selected_metric]
    )

    selected_metrics = metrics.loc[
        metrics["dataset"] == selected_dataset
    ].copy()

    selected_metrics["Model"] = (
        selected_metrics["model"].map(MODEL_LABELS)
    )

    selected_metrics["Metric Value"] = (
        selected_metrics[selected_metric] * multiplier
    )

    selected_metrics["Formatted Value"] = (
        selected_metrics[selected_metric].apply(
            lambda value: format_metric(value, selected_metric)
        )
    )

    fig = px.bar(
        selected_metrics,
        x="Model",
        y="Metric Value",
        color="Model",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "Model": list(MODEL_LABELS.values())
        },
        text="Formatted Value",
        title=f"{metric_label} — {selected_dataset}"
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title=metric_label,
        height=450,
        margin=dict(t=70, b=40)
    )

    fig.update_yaxes(
        zeroline=True,
        rangemode="tozero"
    )

    st.plotly_chart(
        fig,
        width="stretch",
        key="overall_performance_chart"
    )

    if higher_is_better:

        best_index = selected_metrics[
            selected_metric
        ].idxmax()

    else:

        best_index = selected_metrics[
            selected_metric
        ].idxmin()

    best_row = selected_metrics.loc[best_index]

    col1, col2 = st.columns(2)

    col1.metric(
        "Best Model",
        best_row["Model"]
    )

    col2.metric(
        metric_label,
        format_metric(
            best_row[selected_metric],
            selected_metric
        )
    )

    st.caption(
        "The best model depends on the selected evaluation "
        "dataset and metric."
    )

    # Complete metric comparison table

    comparison_table = selected_metrics[
        [
            "Model",
            "rmse_log",
            "mae_log",
            "r2_log",
            "rmse",
            "mae",
            "r2",
            "mape"
        ]
    ].copy()

    comparison_table["rmse"] /= 1e9
    comparison_table["mae"] /= 1e9
    comparison_table["mape"] *= 100

    comparison_table = comparison_table.rename(columns={
        "rmse_log": "Log RMSE",
        "mae_log": "Log MAE",
        "r2_log": "Log R²",
        "rmse": "RMSE (B USD)",
        "mae": "MAE (B USD)",
        "r2": "GDP R²",
        "mape": "MAPE (%)"
    })

    st.dataframe(
        comparison_table.round(4),
        hide_index=True,
        width="stretch"
    )

    with st.expander("Compare all evaluation datasets"):

        all_metrics = metrics.copy()

        all_metrics["Model"] = (
            all_metrics["model"].map(MODEL_LABELS)
        )

        all_metrics["Metric Value"] = (
            all_metrics[selected_metric] * multiplier
        )

        comparison_fig = px.bar(
            all_metrics,
            x="dataset",
            y="Metric Value",
            color="Model",
            barmode="group",
            color_discrete_map=MODEL_COLORS,
            category_orders={
                "dataset": DATASET_ORDER,
                "Model": list(MODEL_LABELS.values())
            },
            title=f"{metric_label} Across Evaluation Datasets"
        )

        comparison_fig.update_layout(
            xaxis_title=None,
            yaxis_title=metric_label,
            height=500
        )

        st.plotly_chart(
            comparison_fig,
            width="stretch",
            key="all_datasets_comparison"
        )

        show_figure(
            "overall_model_performance.png"
        )

    # --------------------------------------------------
    # 4. Performance by GDP size
    # --------------------------------------------------

    st.divider()

    st.header("4. Performance by GDP Size")

    st.markdown(
        """
        Economies differ substantially in economic size.
        Aggregate evaluation metrics can therefore conceal
        important differences in model performance.
        """
    )

    size_definitions = pd.DataFrame({
        "GDP Category": GDP_SIZE_ORDER,
        "GDP Range": [
            "Below $1 billion",
            "$1–10 billion",
            "$10–100 billion",
            "$100 billion–1 trillion",
            "$1 trillion and above"
        ]
    })

    st.dataframe(
        size_definitions,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "These categories are analytical groupings created "
        "for this project, not official World Bank classifications."
    )

    col1, col2 = st.columns(2)

    with col1:

        size_dataset = st.selectbox(
            "Test dataset",
            options=DATASET_ORDER[1:],
            key="size_analysis_dataset"
        )

    with col2:

        size_metric = st.selectbox(
            "Error metric",
            options=["mape", "mpe", "rmse", "mae", "rmse_log"],
            format_func=lambda metric: {
                "mape": "MAPE (%)",
                "mpe": "MPE (%)",
                "rmse": "GDP RMSE (Billion USD)",
                "mae": "GDP MAE (Billion USD)",
                "rmse_log": "Log GDP RMSE"
            }[metric],
            key="size_analysis_metric"
        )

    size_df = size_errors.loc[
        size_errors["dataset"] == size_dataset
    ].copy()

    size_df["Model"] = (
        size_df["model"].map(MODEL_LABELS)
    )

    if size_metric in ["mape", "mpe"]:

        size_multiplier = 100
        size_label = f"{size_metric.upper()} (%)"

    elif size_metric in ["rmse", "mae"]:

        size_multiplier = 1e-9
        size_label = (
            f"GDP {size_metric.upper()} (Billion USD)"
        )

    else:

        size_multiplier = 1
        size_label = "Log GDP RMSE"

    size_df["Metric Value"] = (
        size_df[size_metric] * size_multiplier
    )

    size_fig = px.bar(
        size_df,
        x="gdp_size",
        y="Metric Value",
        color="Model",
        barmode="group",
        color_discrete_map=MODEL_COLORS,
        category_orders={
            "gdp_size": GDP_SIZE_ORDER,
            "Model": list(MODEL_LABELS.values())
        },
        hover_data=[
            "observations",
            "economies"
        ],
        title=f"{size_label} by GDP Size"
    )

    size_fig.update_layout(
        xaxis_title="GDP Category",
        yaxis_title=size_label,
        height=500
    )

    st.plotly_chart(
        size_fig,
        width="stretch",
        key="gdp_size_chart"
    )

    size_table = size_df[
        [
            "gdp_size",
            "Model",
            "observations",
            "economies",
            "Metric Value"
        ]
    ].rename(columns={
        "gdp_size": "GDP Category",
        "observations": "Observations",
        "economies": "Economies",
        "Metric Value": size_label
    })

    st.dataframe(
        size_table.round(3),
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Approximately 75% of training country-year "
        "observations have GDP below $100 billion. "
        "The geographical and combined test datasets "
        "contain proportionally more large economies."
    )

    st.caption(
        "GDP categories without observations are not displayed. "
        "Results based on small groups should be interpreted "
        "with caution."
    )

    with st.expander("Complete GDP size error analysis"):

        show_figure(
            "model_errors_by_gdp_size.png"
        )

    # --------------------------------------------------
    # 5. Individual economy analysis
    # --------------------------------------------------

    st.divider()

    st.header("5. Individual Economy Error Analysis")

    st.markdown(
        """
        Investigate which economies contribute most
        strongly to model prediction errors.
        """
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        economy_dataset = st.selectbox(
            "Test dataset",
            options=DATASET_ORDER[1:],
            index=1,
            key="economy_error_dataset"
        )

    with col2:

        economy_model = st.selectbox(
            "Machine learning model",
            options=list(MODEL_LABELS.keys()),
            index=2,
            format_func=lambda model: MODEL_LABELS[model],
            key="economy_error_model"
        )

    ranking_options = {
        "Contribution to Squared Error": "sse_share",
        "Mean Absolute Percentage Error": "mape",
        "Mean Absolute Error": "mae",
        "Absolute Mean Percentage Error": "absolute_mpe"
    }

    with col3:

        ranking_label = st.selectbox(
            "Rank economies by",
            options=list(ranking_options.keys()),
            key="economy_error_ranking"
        )

    economy_df = economy_errors.loc[
        (economy_errors["dataset"] == economy_dataset)
        & (economy_errors["model"] == economy_model)
    ].copy()

    economy_df["absolute_mpe"] = (
        economy_df["mpe"].abs()
    )

    ranking_column = ranking_options[ranking_label]

    max_economies = len(economy_df)

    top_n = st.slider(
        "Number of economies",
        min_value=1,
        max_value=max_economies,
        value=min(10, max_economies),
        key="economy_error_top_n"
    )

    ranked_df = economy_df.nlargest(
        top_n,
        ranking_column
    ).copy()

    if ranking_column == "mae":

        ranked_df["Ranking Value"] = (
            ranked_df[ranking_column] / 1e9
        )

        ranking_axis = "MAE (Billion USD)"

    else:

        ranked_df["Ranking Value"] = (
            ranked_df[ranking_column] * 100
        )

        ranking_axis = f"{ranking_label} (%)"

    ranked_df["Actual GDP (B USD)"] = (
        ranked_df["mean_actual_gdp"] / 1e9
    )

    ranked_df["Predicted GDP (B USD)"] = (
        ranked_df["mean_predicted_gdp"] / 1e9
    )

    ranked_df["MAPE (%)"] = (
        ranked_df["mape"] * 100
    )

    ranked_df["MPE (%)"] = (
        ranked_df["mpe"] * 100
    )

    ranked_df["SSE Share (%)"] = (
        ranked_df["sse_share"] * 100
    )

    economy_fig = px.bar(
        ranked_df.sort_values("Ranking Value"),
        x="Ranking Value",
        y="wb_name",
        orientation="h",
        color_discrete_sequence=[
            MODEL_COLORS[MODEL_LABELS[economy_model]]
        ],
        hover_data={
            "Actual GDP (B USD)": ":,.2f",
            "Predicted GDP (B USD)": ":,.2f",
            "MAPE (%)": ":.2f",
            "MPE (%)": ":+.2f",
            "SSE Share (%)": ":.2f",
            "observations": True
        },
        title=(
            f"{MODEL_LABELS[economy_model]} — "
            f"{economy_dataset}"
        )
    )

    economy_fig.update_layout(
        xaxis_title=ranking_axis,
        yaxis_title=None,
        height=max(400, top_n * 32)
    )

    st.plotly_chart(
        economy_fig,
        width="stretch",
        key="economy_error_chart"
    )

    economy_table = ranked_df[
        [
            "wb_name",
            "observations",
            "Actual GDP (B USD)",
            "Predicted GDP (B USD)",
            "MAPE (%)",
            "MPE (%)",
            "SSE Share (%)"
        ]
    ].rename(columns={
        "wb_name": "Economy",
        "observations": "Observations"
    })

    st.dataframe(
        economy_table.round(2),
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "SSE share measures the proportion of the model's "
        "total squared prediction error attributable to "
        "an individual economy within the selected dataset."
    )

    # --------------------------------------------------
    # 6. Sensitivity analysis
    # --------------------------------------------------

    st.divider()

    st.header("6. Sensitivity Analysis — India")

    st.markdown(
        """
        During geographical evaluation, Random Forest
        produced particularly large prediction errors
        for India.

        We investigated how strongly this individual
        economy affected aggregate evaluation metrics.
        """
    )

    india_row = economy_errors.loc[
        (economy_errors["dataset"] == "Test B - Geographical")
        & (economy_errors["model"] == "random_forest")
        & (economy_errors["wb_code"] == "IND")
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "India — Mean Actual GDP",
        f"${india_row['mean_actual_gdp'] / 1e12:.2f}T"
    )

    col2.metric(
        "India — Mean Predicted GDP",
        f"${india_row['mean_predicted_gdp'] / 1e12:.2f}T"
    )

    col3.metric(
        "Share of RF Squared Error",
        f"{india_row['sse_share']:.2%}"
    )

    st.markdown(
        """
        A diagnostic experiment recalculated the evaluation
        metrics after excluding India from Test B.

        No models were retrained.
        """
    )

    original_b = metrics.loc[
        metrics["dataset"] == "Test B - Geographical"
    ].copy()

    diagnostic_comparison = original_b[
        ["model", "rmse", "mae", "r2", "mape"]
    ].merge(
        diagnostic[
            ["model", "rmse", "mae", "r2", "mape"]
        ],
        on="model",
        suffixes=("_original", "_diagnostic"),
        validate="one_to_one"
    )

    diagnostic_comparison["Model"] = (
        diagnostic_comparison["model"].map(MODEL_LABELS)
    )

    diagnostic_comparison["Original RMSE (B USD)"] = (
        diagnostic_comparison["rmse_original"] / 1e9
    )

    diagnostic_comparison["Without India RMSE (B USD)"] = (
        diagnostic_comparison["rmse_diagnostic"] / 1e9
    )

    diagnostic_comparison["RMSE Reduction (%)"] = (
        (
            diagnostic_comparison["rmse_original"]
            - diagnostic_comparison["rmse_diagnostic"]
        )
        / diagnostic_comparison["rmse_original"]
        * 100
    )

    diagnostic_plot = diagnostic_comparison.melt(
        id_vars="Model",
        value_vars=[
            "Original RMSE (B USD)",
            "Without India RMSE (B USD)"
        ],
        var_name="Evaluation",
        value_name="RMSE (B USD)"
    )

    diagnostic_fig = px.bar(
        diagnostic_plot,
        x="Model",
        y="RMSE (B USD)",
        color="Evaluation",
        barmode="group",
        color_discrete_sequence=[
            "#64748B",
            "#0D9488"
        ],
        title="Geographical Test — Sensitivity to India"
    )

    diagnostic_fig.update_layout(
        xaxis_title=None,
        height=450
    )

    st.plotly_chart(
        diagnostic_fig,
        width="stretch",
        key="india_diagnostic_chart"
    )

    rf_diagnostic = diagnostic_comparison.loc[
        diagnostic_comparison["model"] == "random_forest"
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "RF Original GDP R²",
        f"{rf_diagnostic['r2_original']:.4f}"
    )

    col2.metric(
        "RF GDP R² Without India",
        f"{rf_diagnostic['r2_diagnostic']:.4f}"
    )

    col3.metric(
        "RF RMSE Reduction",
        f"{rf_diagnostic['RMSE Reduction (%)']:.2f}%"
    )

    diagnostic_table = diagnostic_comparison[
        [
            "Model",
            "Original RMSE (B USD)",
            "Without India RMSE (B USD)",
            "RMSE Reduction (%)",
            "r2_original",
            "r2_diagnostic"
        ]
    ].rename(columns={
        "r2_original": "Original GDP R²",
        "r2_diagnostic": "GDP R² Without India"
    })

    st.dataframe(
        diagnostic_table.round(4),
        hide_index=True,
        width="stretch"
    )

    st.warning(
        "This is a post-hoc sensitivity analysis, not a "
        "replacement for the original independent test results. "
        "India remains part of the official evaluation dataset."
    )

    with st.expander("Detailed individual economy analysis"):

        show_figure(
            "individual_economy_error_analysis.png"
        )

    # --------------------------------------------------
    # 7. Research conclusions
    # --------------------------------------------------

    st.divider()

    st.header("7. Model Evaluation Conclusions")

    st.markdown(
        """
        **Random Forest**

        Demonstrated strong validation and temporal
        generalization performance, but was sensitive
        to large errors in unseen economies.

        **XGBoost**

        Achieved comparatively balanced generalization
        performance and was the only model with positive
        monetary GDP R² on both geographical and combined
        test datasets.

        **Ridge Regression**

        Remained a valuable linear benchmark. Reduced
        Ridge achieved the lowest MAPE on the geographical
        and combined test datasets.

        **Overall conclusion**

        No single model consistently outperformed every
        alternative across all evaluation scenarios and metrics.
        Model suitability depends on the intended application,
        economic size and generalization requirements.
        """
    )

    st.divider()

    st.download_button(
        "Download Complete Evaluation Metrics",
        data=metrics.to_csv(index=False).encode("utf-8"),
        file_name="model_evaluation_metrics.csv",
        mime="text/csv"
    )

    st.caption(
        "VIIRS-GDP | Model Development and Evaluation"
    )