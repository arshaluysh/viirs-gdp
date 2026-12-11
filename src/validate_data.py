# Chat GPT generated code (from human-made notebook)

"""
VIIRS Annual Data Validation
----------------------------

Validate harmonized country-level VIIRS datasets for 2013–2025.

The validation includes:
    - Annual file availability
    - Dataset dimensions
    - Column names and order
    - Data types
    - Economy codes and names
    - Code-name relationships
    - Year consistency
    - Duplicate observations
    - Missing values
    - Non-finite numerical values
    - VIIRS-specific logical consistency

This script validates the datasets without modifying them.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"

START_YEAR = 2013
END_YEAR = 2025

EXPECTED_YEARS = list(range(START_YEAR, END_YEAR + 1))

EXPECTED_ROWS = 216
EXPECTED_COLUMNS = 47

EXPECTED_COUNT_COLUMNS = 8
EXPECTED_STDDEV_COLUMNS = 8

# Explicit threshold order for monotonicity validation
ILLUMINATED_AREA_COLUMNS = [
    "lit_area_gt_0_km2",
    "lit_area_gt_1_km2",
    "lit_area_gt_5_km2",
    "lit_area_gt_10_km2",
    "lit_area_gt_20_km2",
]


# ============================================================
# 2. ANNUAL FILE DISCOVERY
# ============================================================

def discover_annual_files():
    """Discover annual CSV files and verify their availability."""

    annual_files = sorted(
        RAW_DATA_DIR.glob(
            "viirs_country_stats_harmonized_*.csv"
        )
    )

    expected_filenames = {
        f"viirs_country_stats_harmonized_{year}.csv"
        for year in EXPECTED_YEARS
    }

    actual_filenames = {
        file.name for file in annual_files
    }

    missing_files = expected_filenames - actual_filenames
    unexpected_files = actual_filenames - expected_filenames

    print(f"Expected files: {len(expected_filenames)}")
    print(f"Files found:    {len(actual_filenames)}")

    if missing_files:
        print("\nMissing files:")

        for filename in sorted(missing_files):
            print(f"  - {filename}")

    if unexpected_files:
        print("\nUnexpected files:")

        for filename in sorted(unexpected_files):
            print(f"  - {filename}")

    if missing_files or unexpected_files:
        raise ValueError("Annual file availability check failed.")

    return annual_files


# ============================================================
# 3. REFERENCE DATASET
# ============================================================

def prepare_reference(reference_df):
    """
    Extract reference properties from the first annual dataset.

    The 2013 dataset is used as the reference for consistency
    checks across all subsequent years.
    """

    reference = {
        "columns": reference_df.columns,
        "dtypes": reference_df.dtypes,
        "codes": set(reference_df["wb_code"]),
        "names": set(reference_df["wb_name"]),
        "codes_names": set(
            zip(
                reference_df["wb_code"],
                reference_df["wb_name"]
            )
        ),
    }

    return reference


# ============================================================
# 4. STRUCTURAL VALIDATION
# ============================================================

def validate_structure(df, reference):
    """Validate dataset dimensions, schema and data types."""

    checks = {
        "Expected dataset dimensions":
            df.shape == (EXPECTED_ROWS, EXPECTED_COLUMNS),

        "Column names and order":
            df.columns.equals(reference["columns"]),

        "Data type consistency":
            df.dtypes.equals(reference["dtypes"]),

        "Expected string column count":
            df.select_dtypes(include="str").shape[1] == 2,

        "Expected integer column count":
            df.select_dtypes(include="int64").shape[1] == 9,

        "Expected float column count":
            df.select_dtypes(include="float64").shape[1] == 36,
    }

    return checks


# ============================================================
# 5. ECONOMY AND YEAR VALIDATION
# ============================================================

def validate_identifiers(df, expected_year, reference):
    """Validate economy identifiers and temporal consistency."""

    current_codes = set(df["wb_code"])
    current_names = set(df["wb_name"])

    current_codes_names = set(
        zip(df["wb_code"], df["wb_name"])
    )

    checks = {
        "Economy codes match reference":
            current_codes == reference["codes"],

        "Economy names match reference":
            current_names == reference["names"],

        "Code-name relationships match reference":
            current_codes_names == reference["codes_names"],

        "Expected number of unique economy codes":
            df["wb_code"].nunique() == EXPECTED_ROWS,

        "Year matches filename":
            df["year"].eq(expected_year).all(),

        "Unique economy-year observations":
            not df.duplicated(
                subset=["wb_code", "year"]
            ).any(),
    }

    return checks


# ============================================================
# 6. GENERAL DATA QUALITY VALIDATION
# ============================================================

def validate_data_quality(df):
    """Check for missing and non-finite numerical values."""

    numerical_df = df.select_dtypes(include="number")

    checks = {
        "No missing values":
            not df.isna().any().any(),

        "All numerical values are finite":
            np.isfinite(numerical_df).all().all(),
    }

    return checks


# ============================================================
# 7. VIIRS LOGICAL CONSISTENCY VALIDATION
# ============================================================

def validate_logical_consistency(df):
    """Validate the physical and logical relationships of features."""

    # Identify pixel count columns
    count_columns = [
        col for col in df.columns
        if col.endswith("_count")
    ]

    # Identify standard deviation columns
    stddev_columns = [
        col for col in df.columns
        if col.endswith("_stdDev")
    ]

    # Identify illuminated area columns
    illuminated_area_columns = [
        col for col in df.columns
        if col.startswith("lit_area_")
    ]

    valid_area = df["valid_area_km2"]

    # Verify feature groups before performing numerical checks.
    # This prevents empty column selections from incorrectly
    # passing validation through .all().
    checks = {
        "Expected number of pixel count columns":
            len(count_columns) == EXPECTED_COUNT_COLUMNS,

        "Expected number of standard deviation columns":
            len(stddev_columns) == EXPECTED_STDDEV_COLUMNS,

        "Illuminated area columns and threshold order":
            illuminated_area_columns == ILLUMINATED_AREA_COLUMNS,
    }

    if not all(checks.values()):
        return checks

    # Select illuminated area columns in explicit threshold order
    illuminated_area = df[ILLUMINATED_AREA_COLUMNS]

    logical_checks = {
        # Pixel counts must be strictly positive
        "Pixel counts are strictly positive":
            df[count_columns].gt(0).all().all(),

        # Standard deviations cannot be negative
        "Standard deviations are non-negative":
            df[stddev_columns].ge(0).all().all(),

        # Every economy must have a positive valid area
        "Valid area is strictly positive":
            valid_area.gt(0).all(),

        # Illuminated areas cannot be negative
        "Illuminated areas are non-negative":
            illuminated_area.ge(0).all().all(),

        # Illuminated area cannot exceed the valid observation area
        "Illuminated areas do not exceed valid area":
            illuminated_area.le(
                valid_area, axis=0
            ).all().all(),

        # Higher radiance thresholds cannot produce larger lit areas
        "Illuminated areas are non-increasing":
            illuminated_area.diff(
                axis=1
            ).iloc[:, 1:].le(0).all().all(),

        # Cloud-free coverage cannot exceed total coverage
        "Cloud-free coverage does not exceed total coverage": (
            df["cf_cvg_mean"].le(df["cvg_mean"]).all()
            and df["cf_cvg_sum"].le(df["cvg_sum"]).all()
        ),
    }

    checks.update(logical_checks)

    return checks


# ============================================================
# 8. INDIVIDUAL ANNUAL DATASET VALIDATION
# ============================================================

def validate_annual_dataset(df, expected_year, reference):
    """Execute all validation groups for one annual dataset."""

    checks = {}

    # Structural validation must be performed first
    structural_checks = validate_structure(df, reference)
    checks.update(structural_checks)

    # Stop further validation if the dataset structure is invalid
    if not all(structural_checks.values()):
        return checks

    # Validate economy identifiers and year
    checks.update(
        validate_identifiers(df, expected_year, reference)
    )

    # Validate general data quality
    checks.update(
        validate_data_quality(df)
    )

    # Validate VIIRS-specific logical relationships
    checks.update(
        validate_logical_consistency(df)
    )

    return checks


# ============================================================
# 9. MAIN VALIDATION WORKFLOW
# ============================================================

def main():
    """Execute the complete annual dataset validation workflow."""

    print("=" * 65)
    print("VIIRS ANNUAL DATA VALIDATION")
    print("=" * 65)

    print(f"Expected years: {START_YEAR}-{END_YEAR}")
    print(f"Expected economies per year: {EXPECTED_ROWS}")
    print(f"Expected columns: {EXPECTED_COLUMNS}")
    print()

    # Discover and verify annual files
    try:
        annual_files = discover_annual_files()

    except ValueError as error:
        print(f"\nValidation stopped: {error}")
        return False

    # Load the reference dataset
    try:
        reference_df = pd.read_csv(annual_files[0])
        reference = prepare_reference(reference_df)

    except Exception as error:
        print(f"\nFailed to prepare reference dataset: {error}")
        return False

    print(f"\nReference dataset: {annual_files[0].name}")
    print("-" * 65)

    # Initialize validation counters
    passed_files = 0
    failed_files = 0

    total_observations = 0
    total_checks = 0
    passed_checks = 0

    # Validate each annual dataset
    for file in annual_files:

        expected_year = int(file.stem[-4:])

        try:
            # Reuse the reference DataFrame to avoid reading it twice
            if file == annual_files[0]:
                df = reference_df
            else:
                df = pd.read_csv(file)

            total_observations += len(df)

            checks = validate_annual_dataset(
                df,
                expected_year,
                reference
            )

            all_passed = all(checks.values())

            total_checks += len(checks)
            passed_checks += sum(
                bool(result) for result in checks.values()
            )

            print(
                f"{file.name} - "
                f"all checks passed: {all_passed}"
            )

            if all_passed:
                passed_files += 1

            else:
                failed_files += 1

                # Report individual failed checks
                for name, result in checks.items():
                    if not result:
                        print(f"    FAILED: {name}")

        except Exception as error:
            failed_files += 1

            print(f"{file.name} - VALIDATION ERROR")
            print(f"    {type(error).__name__}: {error}")

    # ========================================================
    # 10. FINAL VALIDATION REPORT
    # ========================================================

    expected_observations = (
        len(EXPECTED_YEARS) * EXPECTED_ROWS
    )

    overall_passed = (
        failed_files == 0
        and passed_files == len(EXPECTED_YEARS)
        and total_observations == expected_observations
    )

    print()
    print("=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Files processed:       {len(annual_files)}")
    print(f"Files passed:          {passed_files}")
    print(f"Files failed:          {failed_files}")

    print("-" * 65)

    print(f"Total checks executed: {total_checks}")
    print(f"Checks passed:         {passed_checks}")
    print(f"Checks failed:         {total_checks - passed_checks}")

    print("-" * 65)

    print(f"Expected observations: {expected_observations:,}")
    print(f"Total observations:    {total_observations:,}")

    print("-" * 65)

    print(
        "Overall status:        "
        f"{'PASSED' if overall_passed else 'FAILED'}"
    )

    print("=" * 65)

    return overall_passed


# ============================================================
# 11. SCRIPT ENTRY POINT
# ============================================================

if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)