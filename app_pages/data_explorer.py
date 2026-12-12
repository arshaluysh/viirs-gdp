# Chat GPT generated code
# 15.12.3. Data Explorer Page

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from app_pages.data_loader import (
    load_integrated_data,
    load_predictions,
    FIGURES_DIR
)


REDUCED_FEATURES = [
    "average_masked_mean",
    "average_masked_stdDev",
    "average_masked_area_weighted",
    "average_sum",
    "lit_area_gt_0_km2",
    "lit_area_gt_5_km2",
    "lit_area_gt_20_km2",
    "valid_area_km2",
    "cf_cvg_mean",
    "cvg_stdDev",
    "population"
]


DATASET_ORDER = [
    "Training",
    "Validation",
    "Test A - Temporal",
    "Test B - Geographical",
    "Test C - Combined",
    "Prediction only"
]


BAND_DEFINITIONS = {
    "average": "Annual average radiance",
    "average_masked": "Masked annual average radiance",
    "median": "Annual median radiance",
    "median_masked": "Masked annual median radiance",
    "maximum": "Annual maximum radiance",
    "minimum": "Annual minimum radiance",
    "cf_cvg": "Cloud-free observation coverage",
    "cvg": "Total observation coverage"
}


STATISTIC_DEFINITIONS = {
    "mean": "Mean pixel value within the economy",
    "sum": "Sum of pixel values within the economy",
    "stdDev": "Standard deviation of pixel values",
    "count": "Number of included pixels"
}


def show_figure(filename, caption=None):

    figure_path = FIGURES_DIR / filename

    if figure_path.exists():

        st.image(
            str(figure_path),
            caption=caption,
            width="stretch"
        )


def get_feature_group(column):

    if column in ["wb_code", "wb_name", "year"]:
        return "Identifiers"

    if column == "gdp":
        return "GDP target"

    if column == "population":
        return "Population"

    if column.startswith("lit_area_gt_"):
        return "Illuminated areas"

    if column == "valid_area_km2":
        return "Valid observation area"

    if column.endswith("_area_weighted"):
        return "Area-weighted radiance"

    if column.startswith(("cf_cvg_", "cvg_")):
        return "Coverage statistics"

    return "Radiance statistics"


def get_feature_definition(column):

    special_definitions = {
        "wb_code": "World Bank economy code",
        "wb_name": "World Bank economy name",
        "year": "Observation year",
        "gdp": "Gross domestic product",
        "population": "Total population",
        "valid_area_km2":
            "Area of valid masked-radiance observations"
    }

    if column in special_definitions:
        return special_definitions[column]

    if column.startswith("lit_area_gt_"):

        threshold = (
            column
            .replace("lit_area_gt_", "")
            .replace("_km2", "")
        )

        return (
            "Valid observed area where masked average "
            f"radiance is strictly greater than {threshold}"
        )

    if column.endswith("_area_weighted"):

        band = column.replace("_area_weighted", "")

        return (
            f"{BAND_DEFINITIONS.get(band, band)} "
            "multiplied by pixel area and summed"
        )

    band, statistic = column.rsplit("_", 1)

    band_description = BAND_DEFINITIONS.get(band, band)

    statistic_description = STATISTIC_DEFINITIONS.get(
        statistic,
        statistic
    )

    return (
        f"{band_description}: "
        f"{statistic_description}"
    )


def get_feature_unit(column):

    if column in ["wb_code", "wb_name"]:
        return "Identifier"

    if column == "year":
        return "Year"

    if column == "gdp":
        return "Constant 2015 USD"

    if column == "population":
        return "People"

    if column.endswith("_km2"):
        return "km²"

    if column.endswith("_count"):
        return "Pixels"

    if column.endswith("_area_weighted"):
        return "(nW/cm²/sr) × km²"

    if column.startswith(("cf_cvg_", "cvg_")):
        return "Observation count"

    return "nW/cm²/sr"


def render():

    data = load_integrated_data().copy()
    predictions = load_predictions().copy()

    # Add dataset membership without modifying
    # the original integrated dataset.

    explorer_data = data.merge(
        predictions[["wb_code", "year", "dataset"]],
        on=["wb_code", "year"],
        how="left",
        validate="one_to_one"
    )

    training_data = explorer_data.loc[
        explorer_data["dataset"] == "Training"
    ].copy()

    st.title("Data Explorer")

    st.markdown(
        """
        Explore the integrated VIIRS and World Bank dataset,
        understand the engineered features and investigate
        the exploratory data analysis that supported
        machine learning development.
        """
    )

    # --------------------------------------------------
    # 1. Dataset overview
    # --------------------------------------------------

    st.divider()

    st.header("1. Dataset Overview")

    labeled_count = data["gdp"].notna().sum()
    missing_count = data["gdp"].isna().sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Country-Year Observations",
        f"{len(data):,}"
    )

    col2.metric(
        "Dataset Columns",
        len(data.columns)
    )

    col3.metric(
        "Economies",
        data["wb_code"].nunique()
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Labeled Observations",
        f"{labeled_count:,}"
    )

    col2.metric(
        "Missing GDP",
        f"{missing_count:,}"
    )

    col3.metric(
        "GDP Availability",
        f"{labeled_count / len(data):.2%}"
    )

    st.caption(
        f"Observation period: {data['year'].min()}–"
        f"{data['year'].max()}. "
        "GDP is expressed in constant 2015 USD."
    )

    # --------------------------------------------------
    # 2. Dataset structure
    # --------------------------------------------------

    st.divider()

    st.header("2. Dataset Structure")

    feature_dictionary = pd.DataFrame([
        {
            "Feature": column,
            "Group": get_feature_group(column),
            "Definition": get_feature_definition(column),
            "Unit": get_feature_unit(column),
            "Reduced Feature Set":
                column in REDUCED_FEATURES
        }
        for column in data.columns
    ])

    group_summary = (
        feature_dictionary
        .groupby("Group")
        .size()
        .reset_index(name="Columns")
    )

    group_colors = {
        "Radiance statistics": "#2563EB",
        "Coverage statistics": "#0D9488",
        "Area-weighted radiance": "#8B5CF6",
        "Illuminated areas": "#D97706",
        "Valid observation area": "#CA8A04",
        "Identifiers": "#64748B",
        "Population": "#0891B2",
        "GDP target": "#16A34A"
    }

    structure_fig = px.pie(
        group_summary,
        names="Group",
        values="Columns",
        hole=0.55,
        color="Group",
        color_discrete_map=group_colors,
        title="Integrated Dataset Composition"
    )

    structure_fig.update_traces(
        textinfo="label+value"
    )

    structure_fig.update_layout(
        height=450
    )

    st.plotly_chart(
        structure_fig,
        width="stretch",
        key="dataset_structure_chart"
    )

    st.dataframe(
        group_summary,
        hide_index=True,
        width="stretch"
    )

    # --------------------------------------------------
    # 3. Feature dictionary
    # --------------------------------------------------

    st.divider()

    st.header("3. Feature Dictionary")

    st.markdown(
        """
        The integrated dataset contains 44 satellite-derived
        features, population, GDP and three identifiers.

        Use the feature dictionary to explore the meaning
        and measurement units of each column.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_group = st.selectbox(
            "Feature group",
            options=[
                "All features",
                *feature_dictionary["Group"].unique()
            ],
            key="dictionary_feature_group"
        )

    with col2:

        reduced_only = st.checkbox(
            "Show only reduced model predictors",
            key="dictionary_reduced_only"
        )

    dictionary_view = feature_dictionary.copy()

    if selected_group != "All features":

        dictionary_view = dictionary_view.loc[
            dictionary_view["Group"] == selected_group
        ]

    if reduced_only:

        dictionary_view = dictionary_view.loc[
            dictionary_view["Reduced Feature Set"]
        ]

    st.dataframe(
        dictionary_view,
        hide_index=True,
        width="stretch",
        height=450,
        column_config={
            "Definition": st.column_config.TextColumn(
                width="large"
            )
        }
    )

    st.download_button(
        "Download Complete Feature Dictionary",
        data=feature_dictionary.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="viirs_feature_dictionary.csv",
        mime="text/csv"
    )

    st.caption(
        "The detailed satellite feature extraction "
        "methodology is explained separately in the "
        "Satellite Data & Methodology page."
    )

    # --------------------------------------------------
    # 4. Data availability
    # --------------------------------------------------

    st.divider()

    st.header("4. GDP Data Availability")

    availability = (
        data.assign(
            available=data["gdp"].notna().astype(int),
            unavailable=data["gdp"].isna().astype(int)
        )
        .groupby("year")[
            ["available", "unavailable"]
        ]
        .sum()
        .reset_index()
        .rename(columns={
            "available": "Available",
            "unavailable": "Unavailable"
        })
    )

    availability_long = availability.melt(
        id_vars="year",
        var_name="GDP Status",
        value_name="Economies"
    )

    availability_fig = px.bar(
        availability_long,
        x="year",
        y="Economies",
        color="GDP Status",
        barmode="stack",
        color_discrete_map={
            "Available": "#0D9488",
            "Unavailable": "#D97706"
        },
        title="Annual GDP Availability"
    )

    availability_fig.update_xaxes(
        dtick=1
    )

    availability_fig.update_layout(
        xaxis_title="Year",
        height=400
    )

    st.plotly_chart(
        availability_fig,
        width="stretch",
        key="data_availability_chart"
    )

    economy_availability = (
        data.groupby(
            ["wb_code", "wb_name"]
        )["gdp"]
        .count()
        .reset_index(name="Available Years")
    )

    total_years = data["year"].nunique()

    complete_economies = (
        economy_availability["Available Years"]
        == total_years
    ).sum()

    partial_economies = (
        (
            economy_availability["Available Years"] > 0
        )
        & (
            economy_availability["Available Years"]
            < total_years
        )
    ).sum()

    unlabeled_economies = (
        economy_availability["Available Years"] == 0
    ).sum()

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Complete GDP Coverage",
        int(complete_economies)
    )

    col2.metric(
        "Partial GDP Coverage",
        int(partial_economies)
    )

    col3.metric(
        "No GDP Observations",
        int(unlabeled_economies)
    )

    with st.expander("Economies with missing GDP"):

        incomplete = economy_availability.loc[
            economy_availability["Available Years"]
            < total_years
        ].copy()

        incomplete["Missing Years"] = (
            total_years - incomplete["Available Years"]
        )

        incomplete = incomplete.sort_values(
            "Missing Years",
            ascending=False
        )

        st.dataframe(
            incomplete.rename(columns={
                "wb_code": "Economy Code",
                "wb_name": "Economy"
            }),
            hide_index=True,
            width="stretch"
        )

    st.info(
        "Missing GDP values were preserved without "
        "imputation. Unlabeled observations were excluded "
        "from supervised training and evaluation but retained "
        "for machine learning estimation."
    )

    # --------------------------------------------------
    # 5. GDP distributions
    # --------------------------------------------------

    st.divider()

    st.header("5. GDP Distributions and Transformations")

    st.caption(
        "Exploratory statistics in this section use "
        "the training dataset only."
    )

    training_gdp = training_data["gdp"]

    training_gdp_per_capita = (
        training_data["gdp"]
        / training_data["population"]
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Mean Training GDP",
        f"${training_gdp.mean() / 1e9:,.2f}B"
    )

    col2.metric(
        "Median Training GDP",
        f"${training_gdp.median() / 1e9:,.2f}B"
    )

    col3.metric(
        "GDP Below $100 Billion",
        f"{(training_gdp < 1e11).mean():.2%}"
    )

    target_option = st.radio(
        "Target distribution",
        options=["GDP", "GDP per capita"],
        horizontal=True,
        key="distribution_target"
    )

    if target_option == "GDP":

        target_values = training_gdp
        raw_values = target_values / 1e9
        raw_label = "GDP (Billion USD)"

    else:

        target_values = training_gdp_per_capita
        raw_values = target_values
        raw_label = "GDP per capita (USD)"

    log_values = np.log(target_values)

    raw_skewness = target_values.skew()
    log_skewness = log_values.skew()

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Original Skewness",
            f"{raw_skewness:.4f}"
        )

        raw_fig = px.histogram(
            x=raw_values,
            nbins=50,
            labels={"x": raw_label},
            title=f"Original {target_option} Distribution",
            color_discrete_sequence=["#64748B"]
        )

        raw_fig.update_layout(
            yaxis_title="Observations",
            height=380
        )

        st.plotly_chart(
            raw_fig,
            width="stretch",
            key="raw_target_distribution"
        )

    with col2:

        st.metric(
            "Log-Transformed Skewness",
            f"{log_skewness:.4f}"
        )

        log_fig = px.histogram(
            x=log_values,
            nbins=50,
            labels={
                "x": f"Natural Log of {target_option}"
            },
            title=f"Log {target_option} Distribution",
            color_discrete_sequence=["#0D9488"]
        )

        log_fig.update_layout(
            yaxis_title="Observations",
            height=380
        )

        st.plotly_chart(
            log_fig,
            width="stretch",
            key="log_target_distribution"
        )

    st.markdown(
        """
        GDP is highly right-skewed because a relatively small
        number of economies account for very large economic
        output.

        The logarithmic transformation compresses large
        values and reduces distributional asymmetry.

        Training in logarithmic space also changes the
        optimization objective, placing greater emphasis
        on multiplicative rather than absolute differences.
        """
    )

    with st.expander("Target transformation formulas"):

        st.latex(
            r"z=\ln(GDP)"
        )

        st.latex(
            r"\widehat{GDP}=\exp(\hat{z})"
        )

        st.latex(
            r"z_{pc}=\ln\left(\frac{GDP}{Population}\right)"
        )

        st.latex(
            r"\widehat{GDP}="
            r"\exp(\hat{z}_{pc})\times Population"
        )

        st.caption(
            "Exponentiating log-space predictions does not "
            "automatically produce an unbiased estimate "
            "of the conditional arithmetic mean of GDP."
        )

    with st.expander("Original notebook visualizations"):

        show_figure(
            "gdp_log_transformation.png"
        )

        show_figure(
            "target_distribution_comparison.png"
        )

    # --------------------------------------------------
    # 6. Feature skewness
    # --------------------------------------------------

    st.divider()

    st.header("6. Feature Skewness")

    st.markdown(
        """
        Many satellite-derived features have highly
        asymmetric distributions. This motivated the
        investigation of logarithmic transformations
        during linear model development.
        """
    )

    with st.expander("Training feature skewness analysis"):

        show_figure(
            "training_feature_skewness.png"
        )

    numeric_columns = data.select_dtypes(
        include="number"
    ).columns.tolist()

    feature_options = [
        column
        for column in numeric_columns
        if column not in ["year", "gdp"]
    ]

    selected_feature = st.selectbox(
        "Explore feature distribution",
        options=feature_options,
        index=feature_options.index("population"),
        key="feature_distribution"
    )

    feature_values = training_data[
        selected_feature
    ].dropna()

    transformation = st.radio(
        "Feature transformation",
        options=[
            "Original",
            "Signed Log",
            "Log1p"
        ],
        horizontal=True,
        key="feature_transformation"
    )

    if transformation == "Signed Log":

        transformed_values = (
            np.sign(feature_values)
            * np.log1p(np.abs(feature_values))
        )

    elif transformation == "Log1p":

        if (feature_values <= -1).any():

            st.warning(
                "Log1p requires values greater than -1. "
                "The original distribution is displayed."
            )

            transformed_values = feature_values

        else:

            transformed_values = np.log1p(
                feature_values
            )

    else:

        transformed_values = feature_values

    col1, col2 = st.columns(2)

    col1.metric(
        "Original Skewness",
        f"{feature_values.skew():.4f}"
    )

    col2.metric(
        "Displayed Skewness",
        f"{transformed_values.skew():.4f}"
    )

    feature_fig = px.histogram(
        x=transformed_values,
        nbins=50,
        labels={"x": selected_feature},
        title=(
            f"{selected_feature} — "
            f"{transformation}"
        ),
        color_discrete_sequence=["#2563EB"]
    )

    feature_fig.update_layout(
        yaxis_title="Observations",
        height=400
    )

    st.plotly_chart(
        feature_fig,
        width="stretch",
        key="feature_distribution_chart"
    )

    st.caption(
        "This interactive transformation is educational. "
        "It does not modify the dataset or the preprocessing "
        "configuration of any trained model."
    )

    # --------------------------------------------------
    # 7. Correlation analysis
    # --------------------------------------------------

    st.divider()

    st.header("7. Correlation Analysis")

    col1, col2 = st.columns(2)

    with col1:

        correlation_method = st.selectbox(
            "Correlation method",
            options=["pearson", "spearman"],
            format_func=str.capitalize,
            key="correlation_method"
        )

    with col2:

        correlation_target = st.selectbox(
            "Target variable",
            options=[
                "GDP",
                "Log GDP",
                "GDP per capita",
                "Log GDP per capita"
            ],
            key="correlation_target"
        )

    correlation_targets = {
        "GDP": training_gdp,
        "Log GDP": np.log(training_gdp),
        "GDP per capita": training_gdp_per_capita,
        "Log GDP per capita":
            np.log(training_gdp_per_capita)
    }

    correlation_features = [
        column
        for column in feature_options
        if not column.endswith("_count")
        or column == "average_count"
    ]

    target_series = correlation_targets[
        correlation_target
    ]

    correlation_values = training_data[
        correlation_features
    ].corrwith(
        target_series,
        method=correlation_method
    )

    correlation_df = (
        correlation_values
        .rename("Correlation")
        .reset_index()
        .rename(columns={"index": "Feature"})
    )

    correlation_df["Absolute Correlation"] = (
        correlation_df["Correlation"].abs()
    )

    top_correlations = (
        correlation_df
        .nlargest(15, "Absolute Correlation")
        .sort_values("Absolute Correlation")
    )

    correlation_fig = px.bar(
        top_correlations,
        x="Correlation",
        y="Feature",
        orientation="h",
        color="Correlation",
        color_continuous_scale="RdBu_r",
        range_color=[-1, 1],
        title=(
            f"Top Feature Correlations with "
            f"{correlation_target}"
        )
    )

    correlation_fig.update_layout(
        height=550,
        yaxis_title=None
    )

    correlation_fig.update_xaxes(
        range=[-1, 1]
    )

    st.plotly_chart(
        correlation_fig,
        width="stretch",
        key="feature_target_correlations"
    )

    st.caption(
        "Correlations are calculated using training "
        "observations only. They describe statistical "
        "associations and do not establish causality "
        "or independent predictive performance."
    )

    with st.expander("Complete target correlation analysis"):

        show_figure(
            "target_correlation_heatmaps.png"
        )

    # --------------------------------------------------
    # 8. Multicollinearity
    # --------------------------------------------------

    st.divider()

    st.header("8. Multicollinearity Analysis")

    st.markdown(
        """
        Many satellite-derived predictors describe
        related physical characteristics.

        For example, different radiance summaries and
        illuminated area measurements can be strongly
        correlated.

        This creates multicollinearity, which can make
        linear regression coefficients unstable.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Full Model Predictors",
        38
    )

    col2.metric(
        "Predictors with VIF > 10",
        34
    )

    col3.metric(
        "Highly Correlated Pairs",
        "92 / 703"
    )

    st.caption(
        "Highly correlated pairs have an absolute "
        "Pearson correlation of at least 0.95."
    )

    with st.expander("Understanding VIF"):

        st.markdown(
            """
            The Variance Inflation Factor measures how
            strongly the variance of an estimated linear
            regression coefficient is inflated by
            relationships with other predictors.
            """
        )

        st.latex(
            r"VIF_j=\frac{1}{1-R_j^2}"
        )

        st.markdown(
            """
            Here, the auxiliary R² measures how well
            predictor j can be explained by the remaining
            predictors.

            As the auxiliary R² approaches one,
            VIF increases rapidly.
            """
        )

        auxiliary_r2 = np.linspace(
            0, 0.999, 500
        )

        vif_demo = pd.DataFrame({
            "Auxiliary R²": auxiliary_r2,
            "VIF": 1 / (1 - auxiliary_r2)
        })

        vif_fig = px.line(
            vif_demo,
            x="Auxiliary R²",
            y="VIF",
            log_y=True,
            title="Relationship Between Auxiliary R² and VIF"
        )

        vif_fig.add_hline(
            y=10,
            line_dash="dash",
            annotation_text="VIF = 10"
        )

        vif_fig.update_layout(
            height=400
        )

        st.plotly_chart(
            vif_fig,
            width="stretch",
            key="vif_demonstration"
        )

    with st.expander("Actual training VIF results"):

        show_figure(
            "feature_vif_analysis.png"
        )

    with st.expander("Predictor correlation heatmap"):

        show_figure(
            "predictor_correlation_heatmap.png"
        )

    # --------------------------------------------------
    # 9. Feature selection
    # --------------------------------------------------

    st.divider()

    st.header("9. Feature Selection")

    reduction_df = pd.DataFrame({
        "Stage": [
            "Integrated dataset",
            "Potential predictors",
            "Full feature set",
            "Reduced feature set"
        ],
        "Columns": [49, 45, 38, 11]
    })

    reduction_fig = px.funnel(
        reduction_df,
        x="Columns",
        y="Stage",
        title="Feature Reduction Workflow"
    )

    reduction_fig.update_layout(
        height=400
    )

    st.plotly_chart(
        reduction_fig,
        width="stretch",
        key="feature_reduction_workflow"
    )

    st.markdown(
        """
        **49 integrated columns → 45 potential predictors**

        Exclude economy identifiers, observation year
        and the GDP target.

        **45 potential predictors → 38 full predictors**

        Remove seven redundant pixel-count features.

        **38 full predictors → 11 reduced predictors**

        Select a smaller set of physically meaningful
        features using exploratory analysis and
        domain knowledge.
        """
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Selected Predictors",
        len(REDUCED_FEATURES)
    )

    col2.metric(
        "Feature Reduction",
        f"{1 - len(REDUCED_FEATURES) / 38:.2%}"
    )

    selected_dictionary = (
        feature_dictionary
        .set_index("Feature")
        .loc[REDUCED_FEATURES]
        .reset_index()
    )

    st.dataframe(
        selected_dictionary[
            ["Feature", "Definition", "Unit"]
        ],
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "The reduced feature set was selected using "
        "domain knowledge and exploratory analysis. "
        "It is not claimed to be a mathematically optimal "
        "feature subset."
    )

    # --------------------------------------------------
    # 10. Interactive dataset browser
    # --------------------------------------------------

    st.divider()

    st.header("10. Interactive Dataset Browser")

    st.markdown(
        """
        Filter the integrated dataset and inspect
        actual country-year observations.
        """
    )

    col1, col2 = st.columns(2)

    with col1:

        selected_economies = st.multiselect(
            "Filter economies",
            options=sorted(
                explorer_data["wb_name"].unique()
            ),
            placeholder="All economies",
            key="browser_economies"
        )

    with col2:

        year_range = st.slider(
            "Observation period",
            min_value=int(data["year"].min()),
            max_value=int(data["year"].max()),
            value=(
                int(data["year"].min()),
                int(data["year"].max())
            ),
            key="browser_year_range"
        )

    col1, col2 = st.columns(2)

    with col1:

        selected_datasets = st.multiselect(
            "Dataset membership",
            options=DATASET_ORDER,
            placeholder="All datasets",
            key="browser_dataset"
        )

    with col2:

        gdp_status = st.selectbox(
            "GDP availability",
            options=[
                "All observations",
                "Available GDP",
                "Unavailable GDP"
            ],
            key="browser_gdp_status"
        )

    column_view = st.selectbox(
        "Columns to display",
        options=[
            "Core information",
            "Reduced feature set",
            "Full feature set",
            "All columns"
        ],
        key="browser_column_view"
    )

    filtered_data = explorer_data.loc[
        explorer_data["year"].between(
            year_range[0],
            year_range[1]
        )
    ].copy()

    if selected_economies:

        filtered_data = filtered_data.loc[
            filtered_data["wb_name"].isin(
                selected_economies
            )
        ]

    if selected_datasets:

        filtered_data = filtered_data.loc[
            filtered_data["dataset"].isin(
                selected_datasets
            )
        ]

    if gdp_status == "Available GDP":

        filtered_data = filtered_data.loc[
            filtered_data["gdp"].notna()
        ]

    elif gdp_status == "Unavailable GDP":

        filtered_data = filtered_data.loc[
            filtered_data["gdp"].isna()
        ]

    core_columns = [
        "wb_code",
        "wb_name",
        "year",
        "dataset",
        "gdp",
        "population"
    ]

    if column_view == "Core information":

        display_columns = core_columns

    elif column_view == "Reduced feature set":

        display_columns = list(dict.fromkeys(
            core_columns + REDUCED_FEATURES
        ))

    elif column_view == "Full feature set":

        display_columns = list(dict.fromkeys(
            core_columns + correlation_features
        ))

    else:

        display_columns = list(dict.fromkeys(
            core_columns + list(data.columns)
        ))

    filtered_data = filtered_data.sort_values(
        ["wb_name", "year"]
    )

    display_data = filtered_data[
        display_columns
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Selected Observations",
        f"{len(display_data):,}"
    )

    col2.metric(
        "Selected Economies",
        filtered_data["wb_code"].nunique()
    )

    col3.metric(
        "Displayed Columns",
        len(display_columns)
    )

    st.dataframe(
        display_data,
        hide_index=True,
        width="stretch",
        height=500,
        column_config={
            "gdp": st.column_config.NumberColumn(
                "GDP (Constant 2015 USD)",
                format="dollar"
            ),
            "population": st.column_config.NumberColumn(
                "Population",
                format="localized"
            )
        }
    )

    st.download_button(
        "Download Filtered Dataset",
        data=display_data.to_csv(
            index=False
        ).encode("utf-8"),
        file_name="viirs_gdp_filtered.csv",
        mime="text/csv",
        disabled=display_data.empty
    )

    with st.expander("Descriptive statistics"):

        if not display_data.empty:

            descriptive_statistics = (
                display_data
                .select_dtypes(include="number")
                .describe()
                .T
            )

            st.dataframe(
                descriptive_statistics,
                width="stretch"
            )

        else:

            st.info(
                "No observations match the selected filters."
            )

    st.divider()

    st.caption(
        "VIIRS-GDP | Integrated Dataset and "
        "Exploratory Data Analysis"
    )