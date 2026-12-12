# VIIRS Nighttime Lights and GDP Estimation

### Satellite-Based Economic Estimation Using Machine Learning

**Armenian Code Academy — ML Engineer Program, 2026**

## 1. Project Overview

This project investigates whether satellite-observed nighttime lights, combined with population data, can be used to estimate country-level gross domestic product (GDP) using machine learning.

The project covers the complete machine learning workflow, from satellite data collection and geographical harmonization to feature engineering, model development, independent evaluation and interactive application development.

The primary research objective is to investigate how well machine learning models generalize across both time and geographical regions.

The project estimates GDP using observations from the same year. It is not a future GDP forecasting system.

## 2. Project at a Glance

| Characteristic | Value |
|---|---:|
| Study period | 2013–2025 |
| Economies | 216 |
| Annual satellite images | 13 |
| Country-year observations | 2,808 |
| Observations with available GDP | 2,679 |
| Observations without GDP | 129 |
| Satellite-derived features | 44 |
| Integrated dataset columns | 49 |
| Full predictor set | 38 |
| Reduced predictor set | 11 |
| Final machine learning models | 4 |
| Generated GDP estimates | 11,232 |
| Interactive application pages | 5 |

## 3. Interactive Application

The project includes a Streamlit application designed for research exploration, model interpretation and interactive presentation.

The application consists of five pages:

### Project Overview

Research objectives, dataset characteristics, methodology, key findings and limitations.

### Satellite Data & Methodology

Scientific explanations of VIIRS nighttime light observations, raster data, geographical boundaries, pixel area, Earth Engine processing and satellite feature engineering.

Includes interactive demonstrations of latitude-dependent pixel areas and country-level radiance calculations.

### Data Explorer

Interactive exploration of the integrated dataset, feature definitions, GDP availability, statistical distributions, logarithmic transformations, correlations and feature selection.

### Model Performance

Comparison of model performance across validation and independent test datasets, including GDP-size analysis, individual economy errors and sensitivity diagnostics.

### GDP Explorer

Interactive economy and year selection, actual GDP comparisons, model estimates, historical trends, prediction errors, model disagreement and geographical visualization.

For observations without available World Bank GDP, users can compare model estimates against externally obtained GDP values expressed in constant 2015 USD.

## 4. Running the Application

The application uses precomputed datasets and model predictions stored in the repository.

**Google Earth Engine authentication, GPU access and model retraining are not required to run the application.**

### Installation

The project was developed using Python 3.12.9.

Clone the repository:

```bash
git clone https://github.com/arshaluysh/viirs-gdp.git
cd viirs-gdp
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate the environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

For Linux or macOS:

```bash
source .venv/bin/activate
```

Install the required dependencies:

```bash
python -m pip install -r requirements.txt
```

Launch the application:

```bash
streamlit run app.py --server.address 127.0.0.1
```

Open the following address in a web browser:

http://127.0.0.1:8501

Internet access may be required for geographical map resources and external documentation.

## 5. Data Sources

### 5.1. VIIRS Nighttime Lights

Annual nighttime light composites produced by the Earth Observation Group and accessed through Google Earth Engine.

The Visible Infrared Imaging Radiometer Suite (VIIRS) Day/Night Band provides observations of nighttime radiance that can serve as an indirect proxy for human and economic activity.

Collections:

- `NOAA/VIIRS/DNB/ANNUAL_V21` — 2013–2021
- `NOAA/VIIRS/DNB/ANNUAL_V22` — 2022–2025

Documentation:

- [Annual VIIRS V2.1](https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V21)
- [Annual VIIRS V2.2](https://developers.google.com/earth-engine/datasets/catalog/NOAA_VIIRS_DNB_ANNUAL_V22)

### 5.2. Geographical Boundaries

Country and territory boundaries were obtained from:

- `USDOS/LSIB_SIMPLE/2017`

The original boundary dataset was processed, grouped and harmonized with World Bank economy definitions.

### 5.3. GDP Data

World Bank — World Development Indicators.

- Indicator: GDP (constant 2015 US$)
- Indicator code: `NY.GDP.MKTP.KD`
- [World Bank GDP data](https://data.worldbank.org/indicator/NY.GDP.MKTP.KD)

### 5.4. Population Data

World Bank — World Development Indicators.

- Indicator: Population, total
- Indicator code: `SP.POP.TOTL`
- [World Bank population data](https://data.worldbank.org/indicator/SP.POP.TOTL)

## 6. Satellite Data Collection and Feature Engineering

Satellite observations were processed directly within Google Earth Engine using geographical region reductions.

The final extraction uses the native VIIRS geographical grid, with approximately 15 arcseconds of angular pixel spacing.

The eight original satellite bands were used to construct 44 satellite-derived features.

| Feature group | Number of features |
|---|---:|
| Radiance statistics | 24 |
| Observation coverage statistics | 8 |
| Area-weighted radiance sums | 6 |
| Illuminated area thresholds | 5 |
| Valid observation area | 1 |
| **Total** | **44** |

Statistical reductions include mean, sum, standard deviation and pixel count.

Area-weighted radiance features account for differences in physical pixel area.

Illuminated area features were calculated using radiance thresholds of 0, 1, 5, 10 and 20, restricted to valid observations.

These thresholds are project-specific feature engineering choices.

### Geographical Harmonization

The original boundary dataset contained 312 geographical features, grouped into 284 geographical entities.

After name harmonization, geographical aggregation and exclusions, the final dataset retained 238 geographical entities represented by 216 World Bank economy codes.

Geometries were combined before statistical extraction to preserve the correct calculation of non-additive statistics.

### Data Validation

Separate annual satellite datasets were exported and validated before concatenation.

All 312 implemented annual data validation checks passed.

Satellite-derived features were subsequently integrated with World Bank GDP and population observations using harmonized economy codes and years.

Missing GDP values were retained without imputation.

## 7. Exploratory Data Analysis and Feature Selection

Exploratory data analysis investigated:

- GDP and GDP per capita distributions.
- Feature skewness and logarithmic transformations.
- Pearson and Spearman correlations.
- Predictor multicollinearity.
- Variance Inflation Factors (VIF).
- Feature redundancy.
- Economic size distributions.

The initial integrated dataset contains 49 columns.

After excluding identifiers and the GDP target, 45 potential predictors remained.

Seven redundant pixel-count features were removed, producing a full feature set of 38 predictors.

A reduced set of 11 predictors was subsequently selected using domain knowledge and exploratory analysis.

This represents a 71.05% reduction relative to the full predictor set.

### GDP Distribution

GDP exhibited substantial positive skewness in the training dataset. Logarithmic transformation significantly reduced this asymmetry.

![GDP logarithmic transformation](outputs/figures/gdp_log_transformation.png)

### Multicollinearity

The analysis identified substantial redundancy among satellite-derived predictors.

Of the 38 full predictors, 34 had VIF values greater than 10.

![Feature VIF analysis](outputs/figures/feature_vif_analysis.png)

## 8. Machine Learning Methodology

### 8.1. Dataset Partitioning

A combined temporal and geographical evaluation strategy was implemented to investigate different generalization scenarios.

Twenty economies were deliberately held out from model training.

| Dataset | Years | Observations | Purpose |
|---|---|---:|---|
| Training | 2013–2021 | 1,703 | Model development |
| Validation | 2022–2023 | 371 | Model selection |
| Test A — Temporal | 2024–2025 | 345 | Unseen years |
| Test B — Geographical | 2013–2023 | 220 | Unseen economies |
| Test C — Combined | 2024–2025 | 40 | Unseen economies and years |
| Prediction only | 2013–2025 | 129 | Missing GDP estimation |
| **Total** | | **2,808** | |

Hyperparameter optimization used expanding-window temporal cross-validation within the training dataset.

### 8.2. Model Development

Several model configurations were investigated, including:

- Ordinary Least Squares Linear Regression.
- Ridge Regression.
- Lasso Regression.
- Random Forest Regression.
- XGBoost Regression.

Experiments considered full and reduced feature sets, direct GDP estimation, logarithmic GDP estimation and logarithmic GDP per capita estimation.

Four final models were retained.

| Final model | Predictors | Training target |
|---|---:|---|
| Ridge Full | 38 | Log GDP |
| Ridge Reduced | 11 | Log GDP |
| Random Forest | 11 | Log GDP per capita |
| XGBoost | 11 | Log GDP |

All final model artifacts were saved and verified through a unified inference pipeline.

## 9. Model Evaluation and Key Findings

Model performance was evaluated using:

- Root Mean Squared Error (RMSE).
- Mean Absolute Error (MAE).
- Coefficient of Determination (R²).
- Mean Absolute Percentage Error (MAPE).

Evaluation was performed in both logarithmic and original GDP space, where applicable.

### Selected Evaluation Results

| Dataset | Model | GDP R² | MAPE |
|---|---|---:|---:|
| Validation | Random Forest | 0.9589 | 25.38% |
| Test A — Temporal | Random Forest | 0.9883 | 42.16% |
| Test B — Geographical | XGBoost | 0.4389 | 55.70% |
| Test C — Combined | XGBoost | 0.4565 | 55.89% |

These results highlight selected model strengths rather than a universal ranking.

![Overall model performance](outputs/figures/overall_model_performance.png)

### Main Findings

- Nighttime light features demonstrate strong statistical associations with economic output.
- Logarithmic target transformations substantially reduce GDP distributional skewness.
- Satellite-derived predictors exhibit considerable multicollinearity.
- Feature reduction provides a more compact and interpretable predictor set.
- Random Forest demonstrates strong temporal generalization for previously observed economies.
- XGBoost demonstrates stronger monetary-scale generalization across the geographical and combined test scenarios.
- Reduced Ridge Regression achieves the lowest MAPE on the geographical and combined test datasets.
- No single model consistently dominates across all evaluation scenarios and metrics.

### Individual Economy Error Analysis

Model errors were also investigated at the individual economy level and across GDP-size categories.

The analysis identified substantial sensitivity of monetary-scale evaluation metrics to errors involving large economies.

A supplementary sensitivity analysis investigated the influence of India on geographical test performance.

This diagnostic does not replace the original independent test results.

### GDP Estimation for Unlabeled Observations

The four final models generated 516 GDP estimates for 129 observations without available World Bank GDP data.

These estimates demonstrate a potential application of satellite-based economic estimation.

Model disagreement is reported as an exploratory indicator and should not be interpreted as a statistically calibrated prediction interval.

## 10. Project Structure

```text
viirs-gdp/
├── app.py
├── app_pages/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── overview.py
│   ├── methodology.py
│   ├── data_explorer.py
│   ├── model_performance.py
│   ├── gdp_explorer.py
│   └── world_map.py
├── data/
│   ├── raw/
│   └── processed/
│       └── splits/
├── notebooks/
│   ├── 01_viirs_data_collection.ipynb
│   ├── 02_world_bank_data_collection.ipynb
│   ├── 03_data_integration_and_eda.ipynb
│   ├── 04_model_development.ipynb
│   └── 05_model_evaluation.ipynb
├── models/
├── outputs/
│   └── figures/
├── src/
│   ├── collect_data.py
│   ├── validate_data.py
│   └── predict.py
├── gee_config.example.py
├── requirements.txt
├── .gitignore
└── README.md
```

### Main Generated Outputs

- `outputs/gdp_predictions.csv`
- `outputs/model_evaluation_metrics.csv`
- `outputs/model_errors_by_gdp_size.csv`
- `outputs/model_errors_by_economy.csv`
- `outputs/model_error_analysis.csv`
- `outputs/diagnostic_without_india.csv`

## 11. Reproducing the Research

The notebooks document the principal stages of data collection, integration, exploratory analysis, model development and evaluation.

### Google Earth Engine Configuration

To reproduce satellite data collection:

1. Create or use an existing Google Cloud project with Earth Engine access.
2. Copy `gee_config.example.py` to `gee_config.py`.
3. Replace the placeholder project ID with your own Google Cloud project ID.
4. Authenticate by running `python gee_config.py` from the project root.
5. Recreate the required geographical boundary assets using the documented notebook workflow.

The local configuration file is excluded from version control.

Authentication is normally required only once. Earth Engine initialization is performed at the beginning of relevant notebook sessions.

### Model Inference

The reusable inference pipeline is implemented in `src/predict.py`.

Saved model artifacts contain trained estimators, ordered feature definitions, preprocessing configurations, target transformations and evaluation metadata.

The unified inference pipeline was verified against the original validation results for all four final models.

A preprocessing inconsistency was identified during Ridge artifact verification. The saved inference metadata was corrected to match the actual training transformations. However, exact end-to-end reproduction of the original Ridge training notebook remains an identified limitation.

## 12. Limitations

- Nighttime lights are an indirect proxy for economic activity rather than a direct measurement of GDP.
- Economic sectors differ in their dependence on artificial nighttime lighting.
- Changes in lighting technology and energy efficiency may affect observed radiance.
- Annual VIIRS product versions may introduce processing differences.
- Fixed geographical boundaries do not capture historical boundary changes.
- Missing GDP observations may introduce selection bias.
- The geographical holdout economies are deliberately selected rather than randomly sampled.
- The combined test dataset contains only 40 observations from 20 economies.
- Feature selection was not repeated independently within each cross-validation fold.
- Large economies can disproportionately influence monetary-scale evaluation metrics.
- Estimates for unlabeled observations cannot be independently validated without reliable reference GDP data.
- Model disagreement does not represent a calibrated measure of predictive uncertainty.

## 13. Future Research

Potential extensions include:

- Additional satellite and socioeconomic predictors.
- Alternative geographical holdout strategies.
- More extensive geographical cross-validation.
- Regional and economy-size-specific models.
- GDP growth estimation.
- Improved treatment of temporal and geographical distribution shifts.
- Calibrated predictive uncertainty.
- Comparison with independent economic data sources.

## 14. Technologies

- Python
- Google Earth Engine
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Joblib
- Matplotlib
- Plotly
- Streamlit
- Jupyter Notebook
- Git and GitHub

## 15. AI-Assisted Development

ChatGPT was used as a learning, programming and research assistance tool throughout the project.

AI assistance supported code development, debugging, methodological discussions, documentation, visualization and application implementation.

AI-generated Python code is identified through comments where applicable.

Project decisions, implementation, experimentation and interpretation were developed through an iterative human–AI collaboration.

## 16. Project Status

- [x] Project environment and repository established
- [x] Google Earth Engine configuration
- [x] Satellite data collection for 2013–2025
- [x] Geographical harmonization
- [x] Annual satellite data validation
- [x] World Bank data collection
- [x] Dataset integration and preprocessing
- [x] Exploratory data analysis
- [x] Feature engineering and selection
- [x] Machine learning model development
- [x] Hyperparameter optimization
- [x] Model artifact saving and verification
- [x] Independent model evaluation
- [x] Individual economy error analysis
- [x] GDP estimation for unlabeled observations
- [x] Interactive Streamlit application development

**Core research and application development completed — December 2026.**

## Author

**Arshaluys Harutyunyan**

Armenian Code Academy  
ML Engineer Program — 2026

## Acknowledgments

Armenian Code Academy, the Earth Observation Group, Google Earth Engine, the World Bank and the open-source Python machine learning community.