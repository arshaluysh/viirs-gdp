# Chat GPT generated code
# 15.10.1–15.10.2. GDP Explorer

import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from app_pages.data_loader import (
    load_predictions,
    MODEL_LABELS,
    MODEL_COLORS,
    GDP_UNIT
)

from app_pages.world_map import render_world_map

def format_gdp(value):

    if pd.isna(value):
        return "Unavailable"

    if abs(value) >= 1e12:
        return f"${value / 1e12:,.3f}T"

    if abs(value) >= 1e9:
        return f"${value / 1e9:,.3f}B"

    if abs(value) >= 1e6:
        return f"${value / 1e6:,.3f}M"

    return f"${value:,.0f}"


def render():

    predictions = load_predictions()

    st.title("GDP Explorer")

    st.markdown(
        """
        Explore actual GDP and machine learning estimates
        for individual economies between 2013 and 2025.
        """
    )

    st.caption(f"All GDP values are expressed in {GDP_UNIT}.")

    # --------------------------------------------------
    # Economy and year selection
    # --------------------------------------------------

    economies = (
        predictions[["wb_code", "wb_name"]]
        .drop_duplicates()
        .sort_values("wb_name")
    )

    economy_labels = dict(
        zip(economies["wb_code"], economies["wb_name"])
    )

    economy_codes = economies["wb_code"].tolist()

    col1, col2 = st.columns(2)

    with col1:

        selected_economy = st.selectbox(
            "Select economy",
            options=economy_codes,
            index=economy_codes.index("ARM"),
            format_func=lambda code: economy_labels[code]
        )

    economy_data = (
        predictions.loc[
            predictions["wb_code"] == selected_economy
        ]
        .sort_values("year")
    )

    available_years = economy_data["year"].tolist()

    with col2:

        selected_year = st.selectbox(
            "Select year",
            options=available_years,
            index=len(available_years) - 1
        )

    selected_row = economy_data.loc[
        economy_data["year"] == selected_year
    ].iloc[0]

    actual_gdp = selected_row["gdp"]

    dataset = selected_row["dataset"]

    model_columns = list(MODEL_LABELS.keys())

    # --------------------------------------------------
    # Selected observation
    # --------------------------------------------------

    st.divider()

    st.header(
        f"{selected_row['wb_name']} — {selected_year}"
    )

    st.caption(
        f"Economy code: {selected_economy} | "
        f"Dataset: {dataset}"
    )

    dataset_descriptions = {
        "Training":
            "This observation was used during model training. "
            "The displayed predictions are in-sample estimates.",

        "Validation":
            "This observation belongs to the validation dataset "
            "used during model selection.",

        "Test A - Temporal":
            "This observation belongs to a previously seen "
            "economy in a year excluded from training.",

        "Test B - Geographical":
            "This economy was excluded from model training.",

        "Test C - Combined":
            "Both this economy and this year were excluded "
            "from model training.",

        "Prediction only":
            "Actual GDP is unavailable for this observation."
    }

    st.info(dataset_descriptions[dataset])

    # --------------------------------------------------
    # Actual GDP and population
    # --------------------------------------------------

    col1, col2 = st.columns(2)

    col1.metric(
        "Actual World Bank GDP",
        format_gdp(actual_gdp)
    )

    col2.metric(
        "Population",
        f"{selected_row['population']:,.0f}"
    )

    if pd.isna(actual_gdp):

        st.info(
            "At the time of data collection "
            "(December 1, 2026), GDP data for the selected "
            "economy and year was unavailable in the World "
            "Bank dataset. The displayed GDP values are "
            "machine learning estimates based on nighttime "
            "satellite imagery and population data. "
            "If you obtain GDP data from another reliable "
            "source, we encourage you to compare it with "
            "our models' estimates."
        )

    # --------------------------------------------------
    # Machine learning GDP estimates
    # --------------------------------------------------

    st.divider()

    st.header("Machine Learning GDP Estimates")

    metric_columns = st.columns(len(model_columns))

    for column, model in zip(metric_columns, model_columns):

        column.metric(
            MODEL_LABELS[model],
            format_gdp(selected_row[model])
        )

    # --------------------------------------------------
    # GDP comparison chart
    # --------------------------------------------------

    comparison_records = []

    if pd.notna(actual_gdp):

        comparison_records.append({
            "Model": "Actual GDP",
            "GDP": actual_gdp
        })

    for model, label in MODEL_LABELS.items():

        comparison_records.append({
            "Model": label,
            "GDP": selected_row[model]
        })

    comparison_df = pd.DataFrame(comparison_records)

    comparison_df["GDP (Billions USD)"] = (
        comparison_df["GDP"] / 1e9
    )

    comparison_df["Formatted GDP"] = (
        comparison_df["GDP"].apply(format_gdp)
    )

    chart_colors = {
        "Actual GDP": "#16A34A",
        **MODEL_COLORS
    }

    fig = px.bar(
        comparison_df,
        x="Model",
        y="GDP (Billions USD)",
        color="Model",
        color_discrete_map=chart_colors,
        text="Formatted GDP",
        title="Actual GDP and Model Estimates"
    )

    fig.update_traces(
        textposition="outside",
        cliponaxis=False
    )

    fig.update_layout(
        showlegend=False,
        xaxis_title=None,
        yaxis_title="GDP (Billions, Constant 2015 USD)",
        height=450
    )

    fig.update_yaxes(
        range=[
            0,
            comparison_df["GDP (Billions USD)"].max() * 1.20
        ]
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )

    # --------------------------------------------------
    # Prediction error comparison
    # --------------------------------------------------

    st.divider()

    st.header("Prediction Error Comparison")

    if pd.notna(actual_gdp):

        error_records = []

        for model, label in MODEL_LABELS.items():

            predicted_gdp = selected_row[model]

            error = predicted_gdp - actual_gdp

            relative_error = error / actual_gdp

            error_records.append({
                "Model": label,
                "Predicted GDP": format_gdp(predicted_gdp),
                "Absolute Error": format_gdp(abs(error)),
                "Relative Error": f"{relative_error:+.2%}",
                "Absolute Relative Error":
                    f"{abs(relative_error):.2%}",
                "Direction":
                    "Overestimation" if error > 0
                    else "Underestimation" if error < 0
                    else "Exact"
            })

        error_df = pd.DataFrame(error_records)

        st.dataframe(
            error_df,
            hide_index=True,
            width="stretch"
        )

        best_model = min(
            model_columns,
            key=lambda model: abs(
                selected_row[model] - actual_gdp
            )
        )

        st.success(
            f"Closest estimate for this observation: "
            f"{MODEL_LABELS[best_model]}"
        )

        st.caption(
            "The closest model for an individual observation "
            "is not necessarily the best-performing model "
            "across the complete dataset."
        )

    else:

        st.warning(
            "Prediction errors cannot be calculated because "
            "actual World Bank GDP is unavailable."
        )

    # --------------------------------------------------
    # Model disagreement
    # --------------------------------------------------

    st.divider()

    st.header("Model Disagreement")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Lowest Estimate",
        format_gdp(selected_row["min_estimate"])
    )

    col2.metric(
        "Highest Estimate",
        format_gdp(selected_row["max_estimate"])
    )

    col3.metric(
        "Disagreement Ratio",
        f"{selected_row['disagreement_ratio']:.2f}×"
    )

    st.caption(
        "The disagreement ratio is the highest model "
        "estimate divided by the lowest model estimate. "
        "It measures variation between model predictions "
        "and is not a calibrated uncertainty interval."
    )

    # --------------------------------------------------
    # 15.10.2.1. Historical GDP trends
    # --------------------------------------------------

    st.divider()

    st.header("Historical GDP Trends")

    st.markdown(
        "Compare actual GDP and model estimates "
        "throughout the observation period."
    )

    historical_fig = go.Figure()

    historical_fig.add_trace(
        go.Scatter(
            x=economy_data["year"],
            y=economy_data["gdp"] / 1e9,
            name="Actual GDP",
            mode="lines+markers",
            line=dict(
                color="#16A34A",
                width=4
            ),
            connectgaps=False
        )
    )

    for model, label in MODEL_LABELS.items():

        historical_fig.add_trace(
            go.Scatter(
                x=economy_data["year"],
                y=economy_data[model] / 1e9,
                name=label,
                mode="lines+markers",
                line=dict(
                    color=MODEL_COLORS[label],
                    width=2
                )
            )
        )

    historical_fig.add_vline(
        x=selected_year,
        line_dash="dot",
        line_color="gray",
        annotation_text="Selected year"
    )

    historical_fig.update_layout(
        title=f"GDP Trends — {selected_row['wb_name']}",
        xaxis_title="Year",
        yaxis_title="GDP (Billions, Constant 2015 USD)",
        hovermode="x unified",
        height=500,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0
        )
    )

    historical_fig.update_xaxes(
        dtick=1
    )

    historical_fig.update_yaxes(
        rangemode="tozero"
    )

    st.plotly_chart(
        historical_fig,
        width="stretch"
    )

    st.caption(
        "Missing actual GDP observations are left as gaps. "
        "Click legend entries to show or hide individual models."
    )

    # --------------------------------------------------
    # 15.10.2.2. External GDP comparison
    # --------------------------------------------------

    if pd.isna(actual_gdp):

        st.divider()

        st.header("External GDP Comparison")

        st.markdown(
            """
            If you obtain GDP information from another
            reliable source, you can compare it with our
            machine learning estimates.

            The external GDP value must be expressed in
            **constant 2015 USD** to ensure comparability.
            """
        )

        col1, col2 = st.columns(2)

        with col1:

            external_value = st.number_input(
                "Enter external GDP",
                min_value=0.0,
                value=None,
                format="%.6f",
                placeholder="Enter GDP value",
                key=f"external_gdp_{selected_economy}_{selected_year}"
            )

        with col2:

            external_unit = st.selectbox(
                "GDP magnitude",
                options=[
                    "USD",
                    "Million USD",
                    "Billion USD",
                    "Trillion USD"
                ],
                index=2,
                key=f"external_unit_{selected_economy}_{selected_year}"
            )

        external_source = st.text_input(
            "Data source (optional)",
            placeholder="Source name or URL",
            key=f"external_source_{selected_economy}_{selected_year}"
        )

        comparable = st.checkbox(
            "I confirm that the external GDP value is "
            "expressed in constant 2015 USD.",
            key=f"confirm_gdp_{selected_economy}_{selected_year}"
        )

        unit_multipliers = {
            "USD": 1,
            "Million USD": 1e6,
            "Billion USD": 1e9,
            "Trillion USD": 1e12
        }

        if external_value is not None:

            external_gdp = (
                external_value
                * unit_multipliers[external_unit]
            )

            if not np.isfinite(external_gdp) or external_gdp <= 0:

                st.error(
                    "Please enter a finite, positive GDP value."
                )

            elif not comparable:

                st.warning(
                    "Confirm that the external GDP value "
                    "uses comparable units before calculating errors."
                )

            else:

                st.metric(
                    "External Reference GDP",
                    format_gdp(external_gdp)
                )

                if external_source.strip():

                    st.caption(
                        f"User-provided source: {external_source}"
                    )

                external_records = []

                for model, label in MODEL_LABELS.items():

                    predicted_gdp = selected_row[model]

                    error = predicted_gdp - external_gdp

                    relative_error = error / external_gdp

                    external_records.append({
                        "Model": label,
                        "Predicted GDP": format_gdp(predicted_gdp),
                        "Absolute Error": format_gdp(abs(error)),
                        "Relative Error": f"{relative_error:+.2%}",
                        "Absolute Relative Error":
                            f"{abs(relative_error):.2%}",
                        "Direction":
                            "Overestimation" if error > 0
                            else "Underestimation" if error < 0
                            else "Exact"
                    })

                external_comparison_df = pd.DataFrame(
                    external_records
                )

                st.dataframe(
                    external_comparison_df,
                    hide_index=True,
                    width="stretch"
                )

                closest_model = min(
                    model_columns,
                    key=lambda model: abs(
                        selected_row[model] - external_gdp
                    )
                )

                st.success(
                    "Closest estimate to the external reference: "
                    f"{MODEL_LABELS[closest_model]}"
                )

        st.caption(
            "External GDP values are supplied by the user "
            "and are not independently verified. They do not "
            "modify the original dataset, trained models "
            "or official evaluation results."
        )

    render_world_map(predictions, selected_year)