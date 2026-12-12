# Chat GPT generated code
# 15.10.3. Interactive World Map

import numpy as np
import streamlit as st
import plotly.express as px

from app_pages.data_loader import MODEL_LABELS


def render_world_map(predictions, selected_year):

    st.divider()

    st.header("Interactive World Map")

    st.markdown(
        """
        Explore the geographical distribution of economic
        activity, machine learning estimates, prediction
        errors and GDP data availability.
        """
    )

    map_df = predictions.loc[
        predictions["year"] == selected_year
    ].copy()

    # --------------------------------------------------
    # Map controls
    # --------------------------------------------------

    map_options = {
        "Actual GDP": "gdp",
        **{
            label: model
            for model, label in MODEL_LABELS.items()
        },
        "Model Disagreement": "disagreement_ratio",
        "Relative Prediction Error": "relative_error",
        "GDP Availability": "availability"
    }

    col1, col2 = st.columns(2)

    with col1:

        selected_metric = st.selectbox(
            "Map visualization",
            options=list(map_options.keys()),
            key="world_map_metric"
        )

    selected_column = map_options[selected_metric]

    is_gdp = selected_column in [
        "gdp",
        *MODEL_LABELS.keys()
    ]

    color_scale = "Viridis"

    color_range = None

    color_midpoint = None

    category_colors = None

    category_orders = None

    map_title = f"{selected_metric} — {selected_year}"

    # --------------------------------------------------
    # Prepare hover information
    # --------------------------------------------------

    map_df["Actual GDP (B USD)"] = (
        map_df["gdp"] / 1e9
    )

    for model, label in MODEL_LABELS.items():

        map_df[f"{label} (B USD)"] = (
            map_df[model] / 1e9
        )

    hover_data = {
        "wb_code": True,
        "dataset": True,
        "Actual GDP (B USD)": ":,.3f",
        "Ridge Full (B USD)": ":,.3f",
        "Ridge Reduced (B USD)": ":,.3f",
        "Random Forest (B USD)": ":,.3f",
        "XGBoost (B USD)": ":,.3f",
        "disagreement_ratio": ":.2f",
        "map_value": False
    }

    # --------------------------------------------------
    # GDP visualization
    # --------------------------------------------------

    if is_gdp:

        with col2:

            scale_type = st.radio(
                "Color scale",
                options=["Logarithmic", "Linear"],
                horizontal=True,
                key="world_map_scale"
            )

        map_df["Selected GDP (B USD)"] = (
            map_df[selected_column] / 1e9
        )

        if scale_type == "Logarithmic":

            positive_gdp = map_df[selected_column].where(
                map_df[selected_column] > 0
            )

            map_df["map_value"] = np.log10(
                positive_gdp
            )

            color_label = "GDP (log10 USD)"

        else:

            map_df["map_value"] = (
                map_df[selected_column] / 1e9
            )

            color_label = "GDP (Billion USD)"

        hover_data["Selected GDP (B USD)"] = ":,.3f"

    # --------------------------------------------------
    # Model disagreement
    # --------------------------------------------------

    elif selected_column == "disagreement_ratio":

        map_df["map_value"] = (
            map_df["disagreement_ratio"]
        )

        color_scale = "YlOrRd"

        color_label = "Disagreement ratio"

        st.caption(
            "Higher values indicate greater disagreement "
            "between the four models."
        )

    # --------------------------------------------------
    # Relative prediction error
    # --------------------------------------------------

    elif selected_column == "relative_error":

        with col2:

            selected_model = st.selectbox(
                "Select model",
                options=list(MODEL_LABELS.keys()),
                format_func=lambda model: MODEL_LABELS[model],
                key="world_map_error_model"
            )

        valid_actual = map_df["gdp"].where(
            map_df["gdp"] > 0
        )

        map_df["Relative Error (%)"] = (
            (
                map_df[selected_model] - valid_actual
            )
            / valid_actual
            * 100
        )

        map_df["map_value"] = (
            map_df["Relative Error (%)"]
        )

        color_scale = [
            [0.0, "#2563EB"],
            [0.5, "#F8FAFC"],
            [1.0, "#DC2626"]
        ]

        color_range = [-100, 100]

        color_midpoint = 0

        color_label = "Relative error (%)"

        map_title = (
            f"{MODEL_LABELS[selected_model]} "
            f"Relative Error — {selected_year}"
        )

        hover_data["Relative Error (%)"] = ":+.2f"

        st.caption(
            "Blue indicates underestimation and red "
            "indicates overestimation. The color scale "
            "is capped at ±100%, but hover information "
            "preserves the original error values."
        )

    # --------------------------------------------------
    # GDP availability
    # --------------------------------------------------

    else:

        map_df["map_value"] = np.where(
            map_df["gdp"].notna(),
            "Available",
            "Unavailable"
        )

        category_colors = {
            "Available": "#16A34A",
            "Unavailable": "#DC2626"
        }

        category_orders = {
            "map_value": [
                "Available",
                "Unavailable"
            ]
        }

        color_label = "World Bank GDP"

    # --------------------------------------------------
    # Construct choropleth
    # --------------------------------------------------

    fig = px.choropleth(
        map_df,
        locations="wb_code",
        locationmode="ISO-3",
        color="map_value",
        hover_name="wb_name",
        hover_data=hover_data,
        color_continuous_scale=color_scale,
        range_color=color_range,
        color_continuous_midpoint=color_midpoint,
        color_discrete_map=category_colors,
        category_orders=category_orders,
        labels={
            "map_value": color_label,
            "wb_code": "Economy code",
            "dataset": "Dataset",
            "disagreement_ratio": "Disagreement ratio"
        },
        title=map_title,
        projection="natural earth"
    )

    fig.update_geos(
        showframe=False,
        showcoastlines=True,
        showcountries=True,
        showland=True,
        landcolor="#D1D5DB",
        countrycolor="#FFFFFF",
        showocean=True,
        oceancolor="#E8F1F8"
    )

    fig.update_layout(
        height=600,
        margin=dict(
            l=0,
            r=0,
            t=60,
            b=0
        )
    )

    # Human-readable logarithmic colorbar

    if is_gdp and scale_type == "Logarithmic":

        fig.update_coloraxes(
            colorbar=dict(
                title="GDP",
                tickvals=[6, 7, 8, 9, 10, 11, 12, 13],
                ticktext=[
                    "$1M",
                    "$10M",
                    "$100M",
                    "$1B",
                    "$10B",
                    "$100B",
                    "$1T",
                    "$10T"
                ]
            )
        )

    st.plotly_chart(
        fig,
        width="stretch",
        key="world_gdp_map"
    )

    # --------------------------------------------------
    # Annual coverage statistics
    # --------------------------------------------------

    available_count = map_df["gdp"].notna().sum()

    unavailable_count = map_df["gdp"].isna().sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Economies in Dataset",
        map_df["wb_code"].nunique()
    )

    col2.metric(
        "Actual GDP Available",
        int(available_count)
    )

    col3.metric(
        "Actual GDP Unavailable",
        int(unavailable_count)
    )

    st.caption(
        "All GDP values are expressed in constant 2015 USD. "
        "Some small economies and territories may not be "
        "rendered by Plotly's geographical boundaries. "
        "The map boundaries are for visualization and may "
        "differ from the harmonized boundaries used during "
        "satellite feature extraction."
    )

    if selected_column == "disagreement_ratio":

        st.info(
            "Model disagreement is not a calibrated "
            "uncertainty interval."
        )

    if selected_column == "relative_error":

        st.info(
            "Prediction errors are displayed for all "
            "observations with available GDP, including "
            "training and validation observations. "
            "They should not be interpreted exclusively "
            "as independent test results."
        )