# Chat GPT generated code
# 13.3. Unified Prediction Module

from pathlib import Path

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. Project Configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"


MODEL_FILES = {
    "ridge_full": "ridge_full_log_gdp.joblib",
    "ridge_reduced": "ridge_reduced_log_gdp.joblib",
    "random_forest": "random_forest_reduced_log_gdp_per_capita.joblib",
    "xgboost": "xgboost_reduced_log_gdp.joblib"
}


# ============================================================
# 2. Model Loading
# ============================================================

def load_models() -> dict:
    """Load all saved model artifacts."""

    artifacts = {}

    for model_name, filename in MODEL_FILES.items():

        model_path = MODELS_DIR / filename

        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model artifact not found: {model_path}"
            )

        artifacts[model_name] = joblib.load(model_path)

    return artifacts


# ============================================================
# 3. Feature Transformation
# ============================================================

def signed_log(x):
    """Apply a logarithmic transformation preserving the sign."""

    return np.sign(x) * np.log1p(np.abs(x))


def prepare_features(
    artifact: dict,
    df: pd.DataFrame
) -> pd.DataFrame:
    """Prepare predictors according to saved model metadata."""

    features = artifact["features"]
    transformations = artifact["feature_transformations"]

    missing_features = [
        col for col in features
        if col not in df.columns
    ]

    if missing_features:
        raise ValueError(
            f"Missing required features: {missing_features}"
        )

    # Preserve the original feature order
    X = df[features].copy()

    # Check original feature values
    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Input features contain missing or infinite values."
        )

    # Natural logarithm
    for col in transformations["log"]:

        if (X[col] <= 0).any():
            raise ValueError(
                f"Log transformation requires positive values: {col}"
            )

        X[col] = np.log(X[col])

    # Logarithm of one plus the value
    for col in transformations["log1p"]:

        if (X[col] <= -1).any():
            raise ValueError(
                f"Invalid values for log1p transformation: {col}"
            )

        X[col] = np.log1p(X[col])

    # Signed logarithm
    for col in transformations["signed_log"]:
        X[col] = signed_log(X[col])

    # Features listed as unchanged require no transformation

    if not np.isfinite(X.to_numpy(dtype=float)).all():
        raise ValueError(
            "Transformed features contain non-finite values."
        )

    return X


# ============================================================
# 4. Individual Model Prediction
# ============================================================

def predict_from_artifact(
    artifact: dict,
    df: pd.DataFrame
) -> np.ndarray:
    """Generate GDP predictions in constant 2015 USD."""

    X = prepare_features(artifact, df)

    model = artifact["model"]

    raw_predictions = model.predict(X)

    inverse_transformation = artifact["inverse_transformation"]

    if inverse_transformation == "exp":

        predictions = np.exp(raw_predictions)

    elif inverse_transformation == "exp_times_population":

        if "population" not in df.columns:
            raise ValueError(
                "Population is required for GDP per capita models."
            )

        population = df["population"].to_numpy()

        if (
            not np.isfinite(population).all()
            or (population <= 0).any()
        ):
            raise ValueError(
                "Population must contain finite positive values."
            )

        predictions = (
            np.exp(raw_predictions) * population
        )

    else:
        raise ValueError(
            f"Unsupported inverse transformation: "
            f"{inverse_transformation}"
        )

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Model produced non-finite GDP predictions."
        )

    if (predictions <= 0).any():
        raise ValueError(
            "Model produced non-positive GDP predictions."
        )

    return predictions


# ============================================================
# 5. Unified Prediction Interface
# ============================================================

def predict_all_models(
    df: pd.DataFrame,
    artifacts: dict
) -> pd.DataFrame:
    """Generate GDP predictions using all loaded models."""

    predictions = pd.DataFrame(index=df.index)

    for model_name, artifact in artifacts.items():

        predictions[model_name] = predict_from_artifact(
            artifact,
            df
        )

    return predictions