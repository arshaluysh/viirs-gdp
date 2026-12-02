# VIIRS Nighttime Lights and GDP

## Project goal

Explore whether satellite-observed nighttime lights can be used to estimate country-level GDP using machine learning.

This project is being developed as a personal project within the Armenian Code Academy (ACA) ML Engineer program.

## Data sources

### VIIRS nighttime lights

Annual nighttime light observations from NOAA's VIIRS Day/Night Band, accessed through Google Earth Engine.

Collections:

- `NOAA/VIIRS/DNB/ANNUAL_V21` — 2013–2021
- `NOAA/VIIRS/DNB/ANNUAL_V22` — 2022–2025

Country boundaries:

- `USDOS/LSIB_SIMPLE/2017`

The intended study period is 2013–2025.

### GDP data

World Bank — World Development Indicators.

- Indicator: GDP (constant 2015 US$)
- Indicator code: `NY.GDP.MKTP.KD`

### Population data

- Indicator: Pop
- Indicator code: X

## Planned workflow

1. Export and inspect country-level VIIRS measurements.
2. Obtain and prepare World Bank GDP data.
3. Harmonize country names and join the datasets by country and year.
4. Perform exploratory data analysis.
5. Explore relationships between nighttime lights and GDP.
6. Engineer and select relevant features.
7. Train and evaluate machine learning models.
8. Analyze model performance and limitations.

## Project structure

- `data/raw/` — original downloaded or exported data
- `data/processed/` — cleaned and joined data
- `src/` — reusable Python scripts
- `notebooks/` — data collection, exploration and experiments
- `models/` — saved machine learning models
- `outputs/` — generated results, reports and visualizations
- `gee_config.example.py` — Google Earth Engine configuration template
- `requirements.txt` — project dependencies

## Environment and installation

The project is developed using Python 3.12.9.

Install the required dependencies:

`pip install -r requirements.txt`

### Google Earth Engine configuration

To reproduce the satellite data collection process:

1. Create or use an existing Google Cloud project with Earth Engine access.
2. Copy `gee_config.example.py` to `gee_config.py`.
3. Replace the placeholder project ID with your own Google Cloud project ID.
4. Authenticate by running `python gee_config.py` from the project root.

The local configuration file is excluded from version control.

Authentication is normally required only once. Earth Engine initialization is performed at the beginning of each notebook session.

## Current status

- [x] Project structure established
- [x] Google Earth Engine environment configured
- [x] VIIRS annual collections identified
- [x] Country boundary geometries inspected and grouped
- [x] Country-level nighttime light aggregation implemented
- [x] VIIRS data exported for 2013
- [x] Initial exported data validated
- [x] Dataset columns documented
- [x] World Bank GDP dataset obtained
- [ ] VIIRS data collection for 2014–2025
- [ ] Country name harmonization
- [ ] Dataset merging and preprocessing
- [ ] Exploratory data analysis
- [ ] Feature engineering
- [ ] Model training and evaluation
- [ ] Final results and conclusions

## Project status

Work in progress. This repository will be updated throughout the development of the project.