# Chat GPT generated code
# 15.13.3. Satellite Data and Methodology Page

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go

from app_pages.data_loader import FIGURES_DIR


def show_figure(filename, caption=None):

    figure_path = FIGURES_DIR / filename

    if figure_path.exists():

        st.image(
            str(figure_path),
            caption=caption,
            width="stretch"
        )


def render_latitude_demo():

    latitude = st.slider(
        "Select latitude",
        min_value=0,
        max_value=75,
        value=40,
        step=1,
        key="methodology_latitude"
    )

    earth_radius_km = 6371

    angular_resolution = np.radians(1 / 240)

    pixel_height = (
        earth_radius_km * angular_resolution
    )

    pixel_width = (
        pixel_height
        * np.cos(np.radians(latitude))
    )

    pixel_area = pixel_height * pixel_width

    equatorial_area = pixel_height ** 2

    # Construct an illustrative globe

    fig = go.Figure()

    longitude = np.linspace(-180, 180, 361)

    for parallel in range(-60, 61, 20):

        fig.add_trace(
            go.Scattergeo(
                lon=longitude,
                lat=np.full(
                    longitude.shape,
                    parallel
                ),
                mode="lines",
                line=dict(
                    color="#94A3B8",
                    width=1
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )

    meridian_latitudes = np.linspace(
        -90, 90, 181
    )

    for meridian in range(-180, 180, 30):

        fig.add_trace(
            go.Scattergeo(
                lon=np.full(
                    meridian_latitudes.shape,
                    meridian
                ),
                lat=meridian_latitudes,
                mode="lines",
                line=dict(
                    color="#94A3B8",
                    width=1
                ),
                hoverinfo="skip",
                showlegend=False
            )
        )

    fig.add_trace(
        go.Scattergeo(
            lon=longitude,
            lat=np.zeros(longitude.shape),
            mode="lines",
            line=dict(
                color="#2563EB",
                width=3
            ),
            name="Equator"
        )
    )

    fig.add_trace(
        go.Scattergeo(
            lon=longitude,
            lat=np.full(
                longitude.shape,
                latitude
            ),
            mode="lines",
            line=dict(
                color="#D97706",
                width=4
            ),
            name=f"Selected latitude: {latitude}°"
        )
    )

    fig.update_geos(
        projection_type="orthographic",
        projection_rotation=dict(
            lon=30,
            lat=20
        ),
        showland=True,
        landcolor="#CBD5E1",
        showocean=True,
        oceancolor="#DBEAFE",
        showcountries=True,
        countrycolor="#FFFFFF",
        showcoastlines=True,
        coastlinecolor="#64748B",
        showframe=False
    )

    fig.update_layout(
        height=450,
        margin=dict(
            l=0, r=0, t=20, b=20
        ),
        legend=dict(
            orientation="h",
            y=-0.05
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            fig,
            width="stretch",
            key="latitude_globe"
        )

    with col2:

        pixel_fig = go.Figure()

        pixel_fig.add_shape(
            type="rect",
            x0=0,
            y0=0,
            x1=pixel_height,
            y1=pixel_height,
            fillcolor="#2563EB",
            opacity=0.6,
            line=dict(
                color="#2563EB"
            )
        )

        selected_x = 0.8

        pixel_fig.add_shape(
            type="rect",
            x0=selected_x,
            y0=0,
            x1=selected_x + pixel_width,
            y1=pixel_height,
            fillcolor="#0D9488",
            opacity=0.6,
            line=dict(
                color="#0D9488"
            )
        )

        pixel_fig.add_annotation(
            x=pixel_height / 2,
            y=-0.07,
            text="Equator",
            showarrow=False
        )

        pixel_fig.add_annotation(
            x=selected_x + pixel_width / 2,
            y=-0.07,
            text=f"{latitude}° latitude",
            showarrow=False
        )

        pixel_fig.add_annotation(
            x=pixel_height / 2,
            y=pixel_height / 2,
            text=f"{equatorial_area:.4f} km²",
            showarrow=False
        )

        pixel_fig.add_annotation(
            x=selected_x + pixel_width / 2,
            y=pixel_height / 2,
            text=f"{pixel_area:.4f} km²",
            showarrow=False
        )

        pixel_fig.update_xaxes(
            range=[-0.15, 1.45],
            visible=False
        )

        pixel_fig.update_yaxes(
            range=[-0.2, 0.65],
            visible=False,
            scaleanchor="x",
            scaleratio=1
        )

        pixel_fig.update_layout(
            title="Physical Pixel Area Comparison",
            height=400,
            margin=dict(
                l=10, r=10, t=50, b=10
            )
        )

        st.plotly_chart(
            pixel_fig,
            width="stretch",
            key="pixel_area_comparison"
        )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "North–South Dimension",
        f"{pixel_height * 1000:.1f} m"
    )

    col2.metric(
        "East–West Dimension",
        f"{pixel_width * 1000:.1f} m"
    )

    col3.metric(
        "Approximate Pixel Area",
        f"{pixel_area:.4f} km²"
    )

    st.metric(
        "Area Reduction Relative to Equator",
        f"{1 - pixel_area / equatorial_area:.2%}"
    )

    st.latex(
        r"A(\phi)\approx R^2"
        r"\Delta\phi\Delta\lambda\cos(\phi)"
    )

    st.caption(
        "This demonstration uses an approximate spherical "
        "Earth model. Actual feature extraction uses "
        "Earth Engine's pixelArea() function."
    )


def render_raster_demo():

    st.markdown(
        """
        Consider a hypothetical country containing
        16 valid satellite pixels.

        Each pixel has a radiance value and an assumed
        physical area. We can calculate country-level
        features by combining these observations.
        """
    )

    radiance = np.array([
        [0, 0, 1, 2],
        [0, 3, 8, 4],
        [1, 12, 25, 6],
        [0, 5, 15, 2]
    ], dtype=float)

    col1, col2 = st.columns(2)

    with col1:

        threshold = st.select_slider(
            "Radiance threshold",
            options=[0, 1, 5, 10, 20],
            value=5,
            key="raster_threshold"
        )

    with col2:

        pixel_area = st.slider(
            "Assumed pixel area (km²)",
            min_value=0.05,
            max_value=0.25,
            value=0.20,
            step=0.01,
            key="raster_pixel_area"
        )

    illuminated = radiance > threshold

    pixel_count = radiance.size

    radiance_sum = radiance.sum()

    radiance_mean = radiance.mean()

    radiance_std = radiance.std(ddof=0)

    area_weighted_sum = (
        radiance * pixel_area
    ).sum()

    illuminated_count = illuminated.sum()

    illuminated_area = (
        illuminated_count * pixel_area
    )

    valid_area = pixel_count * pixel_area

    # Radiance raster

    raster_fig = go.Figure(
        data=go.Heatmap(
            z=radiance,
            text=radiance.astype(int),
            texttemplate="%{text}",
            colorscale=[
                [0, "#0F172A"],
                [0.2, "#334155"],
                [0.5, "#D97706"],
                [1, "#FEF08A"]
            ],
            zmin=0,
            zmax=25,
            xgap=2,
            ygap=2,
            colorbar=dict(
                title="Radiance"
            ),
            hovertemplate=(
                "Radiance: %{z}"
                "<extra></extra>"
            )
        )
    )

    for row in range(radiance.shape[0]):

        for column in range(radiance.shape[1]):

            if illuminated[row, column]:

                raster_fig.add_shape(
                    type="rect",
                    x0=column - 0.48,
                    x1=column + 0.48,
                    y0=row - 0.48,
                    y1=row + 0.48,
                    line=dict(
                        color="#22C55E",
                        width=3
                    )
                )

    raster_fig.update_xaxes(
        visible=False
    )

    raster_fig.update_yaxes(
        visible=False,
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1
    )

    raster_fig.update_layout(
        title="Illustrative Nighttime Radiance Raster",
        height=420,
        margin=dict(
            l=10, r=10, t=60, b=10
        )
    )

    # Binary illuminated-area mask

    mask_fig = go.Figure(
        data=go.Heatmap(
            z=illuminated.astype(int),
            text=illuminated.astype(int),
            texttemplate="%{text}",
            colorscale=[
                [0, "#334155"],
                [1, "#22C55E"]
            ],
            zmin=0,
            zmax=1,
            xgap=2,
            ygap=2,
            showscale=False,
            hovertemplate=(
                "Above threshold: %{z}"
                "<extra></extra>"
            )
        )
    )

    mask_fig.update_xaxes(
        visible=False
    )

    mask_fig.update_yaxes(
        visible=False,
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1
    )

    mask_fig.update_layout(
        title=f"Binary Mask: Radiance > {threshold}",
        height=420,
        margin=dict(
            l=10, r=10, t=60, b=10
        )
    )

    col1, col2 = st.columns(2)

    with col1:

        st.plotly_chart(
            raster_fig,
            width="stretch",
            key="illustrative_raster"
        )

    with col2:

        st.plotly_chart(
            mask_fig,
            width="stretch",
            key="illustrative_binary_mask"
        )

    st.caption(
        "Green outlines identify pixels strictly above "
        "the selected radiance threshold."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Pixel Count",
        pixel_count
    )

    col2.metric(
        "Radiance Sum",
        f"{radiance_sum:.2f}"
    )

    col3.metric(
        "Mean Radiance",
        f"{radiance_mean:.4f}"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Radiance Standard Deviation",
        f"{radiance_std:.4f}"
    )

    col2.metric(
        "Area-Weighted Radiance",
        f"{area_weighted_sum:.4f}"
    )

    col3.metric(
        "Valid Observation Area",
        f"{valid_area:.2f} km²"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Illuminated Pixels",
        int(illuminated_count)
    )

    col2.metric(
        "Illuminated Area",
        f"{illuminated_area:.2f} km²"
    )

    with st.expander(
        "Mathematical feature calculations",
        expanded=True
    ):

        st.markdown("**Radiance sum**")

        st.latex(
            r"S=\sum_{i=1}^{N}r_i"
        )

        st.latex(
            rf"S={radiance_sum:.2f}"
        )

        st.markdown("**Mean radiance**")

        st.latex(
            r"\bar{r}=\frac{1}{N}"
            r"\sum_{i=1}^{N}r_i"
        )

        st.latex(
            rf"\bar{{r}}="
            rf"\frac{{{radiance_sum:.0f}}}"
            rf"{{{pixel_count}}}"
            rf"={radiance_mean:.4f}"
        )

        st.markdown(
            "**Population standard deviation**"
        )

        st.latex(
            r"\sigma=\sqrt{\frac{1}{N}"
            r"\sum_{i=1}^{N}(r_i-\bar{r})^2}"
        )

        st.markdown(
            "**Area-weighted radiance sum**"
        )

        st.latex(
            r"S_A=\sum_{i=1}^{N}r_i A_i"
        )

        st.latex(
            rf"S_A={radiance_sum:.0f}"
            rf"\times{pixel_area:.2f}"
            rf"={area_weighted_sum:.4f}"
        )

        st.markdown(
            "**Illuminated area above threshold**"
        )

        st.latex(
            r"A_{>t}=\sum_{i=1}^{N}"
            r"\mathbf{1}(r_i>t)A_i"
        )

        st.latex(
            rf"A_{{>{threshold}}}="
            rf"{illuminated_count}"
            rf"\times{pixel_area:.2f}"
            rf"={illuminated_area:.2f}"
            r"\text{ km}^2"
        )

        st.markdown(
            "**Valid observation area**"
        )

        st.latex(
            r"A_{\mathrm{valid}}="
            r"\sum_{i=1}^{N}A_i"
        )

    st.info(
        "These are synthetic pixel values for educational "
        "purposes. All pixels are assumed valid, equally "
        "sized and fully inside the hypothetical country. "
        "Actual Earth Engine reductions account for image "
        "masks, pixel areas and geographical boundaries."
    )


def render():

    st.title("Satellite Data & Methodology")

    st.markdown(
        """
        From satellite observations of nighttime lights
        to country-level economic estimation.

        This page explains the scientific foundations,
        geographical processing and feature engineering
        methodology used in the VIIRS-GDP project.
        """
    )

    # --------------------------------------------------
    # 1. Satellite observations
    # --------------------------------------------------

    st.divider()

    st.header("1. Observing Earth at Night")

    st.markdown(
        """
        The Visible Infrared Imaging Radiometer Suite
        (VIIRS) is a satellite-based instrument that
        observes the Earth across multiple spectral bands.

        Its Day/Night Band (DNB) is particularly sensitive
        to low levels of visible and near-infrared light,
        making nighttime observations possible.

        Artificial nighttime lighting is associated with
        human settlements, infrastructure, transportation
        networks and economic activity.
        """
    )

    image_dir = FIGURES_DIR / "methodology"

    satellite_image = image_dir / "viirs_satellite.jpg"

    nighttime_image = image_dir / "earth_at_night.jpg"

    col1, col2 = st.columns(2)

    with col1:

        if satellite_image.exists():

            st.image(
                str(satellite_image),
                caption="Satellite observing Earth",
                width="stretch"
            )

        else:

            st.markdown(
                "### VIIRS Satellite Instrument"
            )

            st.markdown(
                "[Explore NOAA VIIRS]"
                "(https://www.star.nesdis.noaa.gov/jpss/VIIRS.php)"
            )

    with col2:

        if nighttime_image.exists():

            st.image(
                str(nighttime_image),
                caption="Earth at night",
                width="stretch"
            )

        else:

            st.markdown(
                "### Global Nighttime Lights"
            )

            st.markdown(
                "[Explore NASA Black Marble]"
                "(https://blackmarble.gsfc.nasa.gov/)"
            )

    st.info(
        "Nighttime lights are an indirect proxy for economic "
        "activity. They do not directly measure GDP, and "
        "economic sectors differ in their dependence on "
        "artificial nighttime lighting."
    )

    # --------------------------------------------------
    # 2. Annual VIIRS collections
    # --------------------------------------------------

    st.divider()

    st.header("2. Annual VIIRS Satellite Imagery")

    st.markdown(
        """
        The project uses annual VIIRS nighttime light
        composites distributed by the Earth Observation
        Group and accessed through Google Earth Engine.
        """
    )

    collections = pd.DataFrame({
        "Collection": [
            "Annual VIIRS V2.1",
            "Annual VIIRS V2.2"
        ],
        "Earth Engine Asset": [
            "NOAA/VIIRS/DNB/ANNUAL_V21",
            "NOAA/VIIRS/DNB/ANNUAL_V22"
        ],
        "Project Years": [
            "2013–2021",
            "2022–2025"
        ],
        "Annual Images": [9, 4]
    })

    st.dataframe(
        collections,
        hide_index=True,
        width="stretch"
    )

    timeline = pd.DataFrame({
        "Year": list(range(2013, 2026)),
        "Collection": (
            ["V2.1"] * 9
            + ["V2.2"] * 4
        ),
        "Annual Images": [1] * 13
    })

    timeline_fig = px.bar(
        timeline,
        x="Year",
        y="Annual Images",
        color="Collection",
        color_discrete_map={
            "V2.1": "#2563EB",
            "V2.2": "#0D9488"
        },
        title="Annual VIIRS Data Coverage"
    )

    timeline_fig.update_xaxes(
        dtick=1
    )

    timeline_fig.update_yaxes(
        visible=False
    )

    timeline_fig.update_layout(
        height=250
    )

    st.plotly_chart(
        timeline_fig,
        width="stretch",
        key="viirs_collection_timeline"
    )

    st.markdown(
        """
        **Original satellite bands**

        Each annual image provides eight bands:
        six radiance-related bands and two
        observation-coverage bands.
        """
    )

    bands = pd.DataFrame([
        {
            "Band": "average",
            "Description": "Annual average radiance",
            "Type": "Radiance"
        },
        {
            "Band": "average_masked",
            "Description": "Masked annual average radiance",
            "Type": "Radiance"
        },
        {
            "Band": "median",
            "Description": "Annual median radiance",
            "Type": "Radiance"
        },
        {
            "Band": "median_masked",
            "Description": "Masked annual median radiance",
            "Type": "Radiance"
        },
        {
            "Band": "maximum",
            "Description": "Annual maximum radiance",
            "Type": "Radiance"
        },
        {
            "Band": "minimum",
            "Description": "Annual minimum radiance",
            "Type": "Radiance"
        },
        {
            "Band": "cf_cvg",
            "Description": "Cloud-free observation coverage",
            "Type": "Coverage"
        },
        {
            "Band": "cvg",
            "Description": "Total observation coverage",
            "Type": "Coverage"
        }
    ])

    st.dataframe(
        bands,
        hide_index=True,
        width="stretch"
    )

    st.latex(
        r"\text{Radiance unit: }"
        r"\mathrm{nW\,cm^{-2}\,sr^{-1}}"
    )

    with st.expander(
        "Masked versus unmasked radiance"
    ):

        st.markdown(
            """
            Annual nighttime light products apply
            processing procedures intended to distinguish
            persistent nighttime lighting from background
            signals and unwanted observations.

            Masked radiance bands represent the product's
            background-screened radiance measurements.

            Coverage bands provide information about
            observation availability.

            A zero radiance value should not automatically
            be interpreted as missing data. Negative values
            can also occur in radiance products.
            """
        )

    st.markdown(
        """
        Data documentation:

        [Annual VIIRS V2.1]
        (https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V21)

        [Annual VIIRS V2.2]
        (https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V22)
        """
    )

    st.warning(
        "The transition from V2.1 to V2.2 coincides with "
        "the beginning of our validation period. Potential "
        "product-processing differences are a methodological "
        "limitation."
    )

    # --------------------------------------------------
    # 3. Raster representation
    # --------------------------------------------------

    st.divider()

    st.header("3. Raster Data and Spatial Resolution")

    st.markdown(
        """
        Satellite imagery is represented as a raster:
        a geographical grid of pixels containing
        numerical measurements.

        Our annual VIIRS images use a geographical
        coordinate reference system, EPSG:4326,
        with an angular pixel spacing of approximately
        15 arcseconds.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Coordinate System",
        "EPSG:4326"
    )

    col2.metric(
        "Angular Resolution",
        "15 arcsec"
    )

    col3.metric(
        "Nominal Resolution",
        "463.83 m"
    )

    st.latex(
        r"15''=\frac{15}{3600}^{\circ}"
        r"\approx0.00416667^{\circ}"
    )

    st.markdown(
        """
        Country boundaries are represented as vector
        geometries, while nighttime light observations
        are represented as raster pixels.

        Earth Engine combines these representations
        through geographical region reductions,
        producing statistical summaries for each economy.
        """
    )

    # Illustrative polygon over raster pixels

    grid_values = np.array([
        [0, 1, 0, 0, 1, 0, 0, 0],
        [0, 2, 3, 1, 0, 0, 1, 0],
        [1, 3, 8, 5, 2, 0, 0, 1],
        [0, 5, 15, 25, 8, 3, 1, 0],
        [0, 3, 10, 20, 12, 5, 0, 0],
        [1, 0, 3, 8, 5, 2, 1, 0],
        [0, 1, 0, 2, 3, 0, 0, 0],
        [0, 0, 1, 0, 0, 0, 1, 0]
    ])

    boundary_x = [
        0.7, 2.0, 4.5, 6.2,
        6.0, 4.8, 3.0, 1.0, 0.7
    ]

    boundary_y = [
        2.0, 0.7, 1.0, 2.6,
        4.5, 6.2, 6.7, 5.0, 2.0
    ]

    boundary_fig = go.Figure(
        data=go.Heatmap(
            z=grid_values,
            colorscale="Cividis",
            text=grid_values,
            texttemplate="%{text}",
            xgap=1,
            ygap=1,
            colorbar=dict(
                title="Radiance"
            )
        )
    )

    boundary_fig.add_trace(
        go.Scatter(
            x=boundary_x,
            y=boundary_y,
            mode="lines",
            line=dict(
                color="#22C55E",
                width=4
            ),
            name="Country boundary"
        )
    )

    boundary_fig.update_xaxes(
        visible=False
    )

    boundary_fig.update_yaxes(
        visible=False,
        autorange="reversed",
        scaleanchor="x",
        scaleratio=1
    )

    boundary_fig.update_layout(
        title="Illustrative Country Boundary over Raster Data",
        height=500
    )

    st.plotly_chart(
        boundary_fig,
        width="stretch",
        key="raster_boundary_demonstration"
    )

    st.caption(
        "Synthetic raster and geographical boundary. "
        "This figure illustrates spatial extraction, "
        "not an actual country or numerical reduction."
    )

    # --------------------------------------------------
    # 4. Pixel area and latitude
    # --------------------------------------------------

    st.divider()

    st.header("4. Why Pixel Area Matters")

    st.markdown(
        """
        A geographical raster has constant angular
        pixel spacing, but its physical pixel area
        changes with latitude.

        Longitude lines converge toward the poles,
        reducing the east–west dimensions of pixels.

        Consequently, a simple radiance sum does not
        account for differences in physical pixel area.
        """
    )

    render_latitude_demo()

    # --------------------------------------------------
    # 5. Interactive feature extraction
    # --------------------------------------------------

    st.divider()

    st.header("5. Interactive Feature Extraction")

    render_raster_demo()

    # --------------------------------------------------
    # 6. Earth Engine methodology
    # --------------------------------------------------

    st.divider()

    st.header("6. Google Earth Engine Methodology")

    st.markdown(
        """
        Google Earth Engine provides cloud-based
        access to satellite imagery and geographical
        computation.

        Instead of downloading global satellite rasters,
        we calculated economy-level statistical summaries
        directly within Earth Engine.
        """
    )

    with st.expander(
        "6.1. Earth Engine assets"
    ):

        st.markdown(
            """
            An Earth Engine asset is a stored geographical
            dataset that can be reused in later computations.

            We created reusable country boundary assets
            to avoid repeating expensive geographical
            aggregation operations during annual exports.

            The final harmonized boundary asset contains
            216 economy geometries.
            """
        )

    with st.expander(
        "6.2. Reducers and shared inputs"
    ):

        st.markdown(
            """
            A reducer converts a collection of numerical
            observations into statistical summaries.

            Four statistical reducers were applied
            to each original VIIRS band:

            - Mean
            - Sum
            - Standard deviation
            - Count

            Combining reducers with sharedInputs=True
            allows multiple statistics to use the same
            input values.

            Reducers for separate bands were combined
            with sharedInputs=False.
            """
        )

        st.latex(
            r"8\text{ bands}\times"
            r"4\text{ statistics}=32\text{ features}"
        )

        st.code(
            """
reducer = (
    ee.Reducer.mean()
    .combine(
        ee.Reducer.sum(),
        sharedInputs=True
    )
    .combine(
        ee.Reducer.stdDev(),
        sharedInputs=True
    )
    .combine(
        ee.Reducer.count(),
        sharedInputs=True
    )
)
            """.strip(),
            language="python"
        )

    with st.expander(
        "6.3. Native resolution versus 1,000 metres"
    ):

        st.markdown(
            """
            Initial experiments used a coarser spatial
            resolution to reduce computational requirements.

            However, ordinary radiance sums were strongly
            affected by the number and arrangement of
            sampled pixels.

            Area-weighted radiance sums were considerably
            more stable in the resolution comparison.

            We therefore selected the native VIIRS
            projection and grid for the final extraction.
            """
        )

        resolution_table = pd.DataFrame({
            "Extraction": [
                "1,000 m",
                "Native grid"
            ],
            "Example Runtime (seconds)": [
                81.632,
                179.116
            ]
        })

        st.dataframe(
            resolution_table,
            hide_index=True,
            width="stretch"
        )

        show_figure(
            "radiance_resolution_sensitivity.png",
            "Original resolution sensitivity experiment"
        )

        st.caption(
            "These runtimes refer to the original "
            "resolution experiment, not every annual export."
        )

    with st.expander(
        "6.4. Pixel area and threshold features"
    ):

        st.markdown(
            """
            Physical pixel areas were calculated using
            Earth Engine and converted from square metres
            to square kilometres.

            Illuminated-area features were derived from
            average_masked radiance, restricted to pixels
            with positive cloud-free observation coverage.
            """
        )

        st.code(
            """
pixel_area_km2 = (
    ee.Image.pixelArea()
    .divide(1e6)
)

valid_radiance = (
    viirs_image.select("average_masked")
    .updateMask(
        viirs_image.select("cf_cvg").gt(0)
    )
)

lit_area = (
    valid_radiance.gt(threshold)
    .multiply(pixel_area_km2)
)

valid_area = (
    pixel_area_km2.updateMask(
        valid_radiance.mask()
    )
)
            """.strip(),
            language="python"
        )

        st.caption(
            "Illustrative excerpts of the feature "
            "engineering operations."
        )

    with st.expander(
        "6.5. Regional reductions and tileScale"
    ):

        st.markdown(
            """
            The reduceRegions operation applies statistical
            reducers to a collection of geographical regions.

            The final extraction used the native image
            coordinate system and affine transformation
            to preserve the original raster grid.

            tileScale=4 was used to reduce the size of
            aggregation tiles, helping manage memory
            requirements.

            A larger tileScale can reduce memory pressure
            but may increase processing overhead. It does
            not change the intended spatial resolution.
            """
        )

    with st.expander(
        "6.6. Annual data exports"
    ):

        st.markdown(
            """
            Early attempts to process multiple years
            together encountered computational limitations.

            The final extraction workflow used separate
            annual export tasks.

            Each annual CSV contains 216 economy-level
            records, including 44 satellite-derived
            features and geographical identifiers.

            The annual files were validated before
            concatenation into a unified dataset.
            """
        )

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Annual Files",
            13
        )

        col2.metric(
            "Records per Year",
            216
        )

        col3.metric(
            "Validation Checks Passed",
            "312 / 312"
        )

    # --------------------------------------------------
    # 7. Geographical harmonization
    # --------------------------------------------------

    st.divider()

    st.header("7. Geographical Harmonization")

    st.markdown(
        """
        Satellite boundary datasets and World Bank
        economic datasets do not always use identical
        geographical definitions or naming conventions.

        Directly joining country names can therefore
        omit economies or incorrectly associate
        satellite observations with economic data.
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Original Boundary Features",
        312
    )

    col2.metric(
        "Grouped Geographical Entities",
        284
    )

    col3.metric(
        "Harmonized Economies",
        216
    )

    harmonization = pd.DataFrame({
        "Mapping Decision": [
            "Exact name match",
            "Renamed",
            "Aggregated",
            "Excluded"
        ],
        "Geographical Entities": [
            172, 42, 24, 46
        ]
    })

    harmonization_fig = px.bar(
        harmonization,
        x="Mapping Decision",
        y="Geographical Entities",
        color="Mapping Decision",
        text="Geographical Entities",
        title="Country Mapping Decisions"
    )

    harmonization_fig.update_layout(
        showlegend=False,
        xaxis_title=None,
        height=400
    )

    harmonization_fig.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        harmonization_fig,
        width="stretch",
        key="harmonization_decisions"
    )

    show_figure(
        "geographical_harmonization_workflow.png",
        "Original geographical harmonization workflow"
    )

    st.markdown(
        """
        The final mapping retained 238 geographical
        entities, which were represented by 216
        World Bank economy codes.

        Nine economies required aggregation of
        multiple geographical entities.

        Geometries were combined before feature
        extraction so that non-additive statistics,
        including means and standard deviations,
        could be calculated over the complete region.
        """
    )

    st.caption(
        "The project uses a fixed geographical boundary "
        "definition across all observation years. "
        "Historical boundary changes are not modeled."
    )

    # --------------------------------------------------
    # 8. Feature engineering structure
    # --------------------------------------------------

    st.divider()

    st.header("8. Final Satellite Feature Engineering")

    feature_groups = pd.DataFrame({
        "Feature Group": [
            "Radiance statistics",
            "Coverage statistics",
            "Area-weighted radiance",
            "Illuminated area thresholds",
            "Valid observation area"
        ],
        "Features": [
            24, 8, 6, 5, 1
        ]
    })

    feature_fig = px.bar(
        feature_groups,
        x="Features",
        y="Feature Group",
        orientation="h",
        color="Feature Group",
        text="Features",
        title="Composition of 44 VIIRS Features"
    )

    feature_fig.update_traces(
        textposition="outside"
    )

    feature_fig.update_layout(
        showlegend=False,
        yaxis_title=None,
        height=400
    )

    feature_fig.update_xaxes(
        range=[0, 28]
    )

    st.plotly_chart(
        feature_fig,
        width="stretch",
        key="methodology_feature_groups"
    )

    st.latex(
        r"24+8+6+5+1=44"
    )

    feature_definitions = pd.DataFrame([
        {
            "Feature Group": "Radiance statistics",
            "Calculation": "6 bands × 4 reducers",
            "Features": 24
        },
        {
            "Feature Group": "Coverage statistics",
            "Calculation": "2 bands × 4 reducers",
            "Features": 8
        },
        {
            "Feature Group": "Area-weighted radiance",
            "Calculation": "6 radiance bands × pixel area",
            "Features": 6
        },
        {
            "Feature Group": "Illuminated areas",
            "Calculation": "Thresholds: 0, 1, 5, 10, 20",
            "Features": 5
        },
        {
            "Feature Group": "Valid observation area",
            "Calculation": "Sum of valid pixel areas",
            "Features": 1
        }
    ])

    st.dataframe(
        feature_definitions,
        hide_index=True,
        width="stretch"
    )

    st.caption(
        "Illuminated-area thresholds are project-specific "
        "feature engineering choices rather than official "
        "economic or urban classifications."
    )

    # --------------------------------------------------
    # 9. World Bank integration
    # --------------------------------------------------

    st.divider()

    st.header("9. Integration with World Bank Data")

    st.markdown(
        """
        Satellite-derived observations were integrated
        with annual GDP and population data using
        harmonized World Bank economy codes and years.
        """
    )

    indicators = pd.DataFrame({
        "Variable": [
            "GDP",
            "Population"
        ],
        "World Bank Indicator": [
            "NY.GDP.MKTP.KD",
            "SP.POP.TOTL"
        ],
        "Unit": [
            "Constant 2015 USD",
            "People"
        ]
    })

    st.dataframe(
        indicators,
        hide_index=True,
        width="stretch"
    )

    st.markdown(
        """
        [World Bank GDP indicator]
        (https://data.worldbank.org/indicator/NY.GDP.MKTP.KD)

        [World Bank population indicator]
        (https://data.worldbank.org/indicator/SP.POP.TOTL)
        """
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Economies",
        216
    )

    col2.metric(
        "Observation Years",
        13
    )

    col3.metric(
        "Integrated Observations",
        "2,808"
    )

    st.latex(
        r"216\times13=2808"
    )

    st.latex(
        r"44+1+1+3=49\text{ columns}"
    )

    st.markdown(
        """
        The final dataset contains:

        - 44 satellite-derived features
        - 1 population variable
        - 1 GDP target variable
        - 3 geographical and temporal identifiers
        """
    )

    st.info(
        "The project estimates GDP using satellite "
        "observations and population from the same year. "
        "It is not a future GDP forecasting system."
    )

    # --------------------------------------------------
    # 10. Methodological limitations
    # --------------------------------------------------

    st.divider()

    st.header("10. Methodological Limitations")

    st.markdown(
        """
        - Nighttime lighting is an indirect economic proxy.
        - Lighting technology and energy efficiency can
          change radiance without proportional GDP changes.
        - Different economic sectors have different
          relationships with artificial lighting.
        - Temporary lighting, gas flares and other
          non-economic light sources may affect observations.
        - Annual satellite products may differ in processing.
        - Fixed geographical boundaries do not capture
          historical boundary changes.
        - Missing GDP observations may introduce
          selection bias.
        - Satellite feature correlations do not establish
          causal relationships with economic output.
        """
    )

    st.divider()

    st.success(
        "The satellite extraction and geographical "
        "integration workflow produces the country-year "
        "dataset used by all four machine learning models."
    )

    st.caption(
        "VIIRS-GDP | Satellite Data Collection and "
        "Feature Engineering Methodology"
    )