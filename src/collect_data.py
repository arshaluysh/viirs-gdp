# Chat GPT generated code

"""
VIIRS annual nighttime lights data collection.

Extracts 44 numerical features for 216 harmonized World Bank
economies at the native VIIRS spatial resolution.

Default collection period: 2014-2025.
The validated 2013 dataset is preserved.
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

import ee


# ============================================================
# 1. Project configuration
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from gee_config import PROJECT_ID, initialize_gee

HARMONIZED_ASSET_ID = (
    f"projects/{PROJECT_ID}/assets/viirs_harmonized_boundaries"
)

DRIVE_FOLDER = "VIIRS_GDP"
TILE_SCALE = 4
POLL_INTERVAL = 30

RADIANCE_BANDS = [
    "average",
    "average_masked",
    "median",
    "median_masked",
    "maximum",
    "minimum"
]

COVERAGE_BANDS = [
    "cf_cvg",
    "cvg"
]

ALL_BANDS = RADIANCE_BANDS + COVERAGE_BANDS

THRESHOLDS = [0, 1, 5, 10, 20]


# ============================================================
# 2. Load annual VIIRS image
# ============================================================

def load_annual_image(year):

    if not 2013 <= year <= 2025:
        raise ValueError("Supported years: 2013-2025.")

    collection_id = (
        "NOAA/VIIRS/DNB/ANNUAL_V21"
        if year <= 2021
        else "NOAA/VIIRS/DNB/ANNUAL_V22"
    )

    collection = (
        ee.ImageCollection(collection_id)
        .filterDate(
            f"{year}-01-01",
            f"{year + 1}-01-01"
        )
    )

    image_count = collection.size().getInfo()

    if image_count != 1:
        raise ValueError(
            f"Expected one image for {year}, "
            f"found {image_count}."
        )

    image = collection.first().select(ALL_BANDS)

    return image, collection_id


# ============================================================
# 3. Construct derived image bands
# ============================================================

def build_combined_image(viirs_image):

    pixel_area_km2 = ee.Image.pixelArea().divide(1e6)

    # Area-weighted radiance bands
    weighted_band_names = [
        f"{band}_area_weighted"
        for band in RADIANCE_BANDS
    ]

    area_weighted_image = (
        viirs_image
        .select(RADIANCE_BANDS)
        .multiply(pixel_area_km2)
        .rename(weighted_band_names)
    )

    # Valid masked radiance
    masked_radiance = viirs_image.select(
        "average_masked"
    )

    valid_radiance = masked_radiance.updateMask(
        viirs_image.select("cf_cvg").gt(0)
    )

    # Illuminated areas
    lit_area_bands = []
    lit_area_names = []

    for threshold in THRESHOLDS:

        band_name = f"lit_area_gt_{threshold}_km2"

        lit_area = (
            valid_radiance
            .gt(threshold)
            .multiply(pixel_area_km2)
            .rename(band_name)
        )

        lit_area_bands.append(lit_area)
        lit_area_names.append(band_name)

    lit_area_image = ee.Image.cat(lit_area_bands)

    # Valid observation area
    valid_area_image = (
        pixel_area_km2
        .updateMask(valid_radiance.mask())
        .rename("valid_area_km2")
    )

    # Combine all 20 input bands
    combined_image = (
        viirs_image
        .addBands(area_weighted_image)
        .addBands(lit_area_image)
        .addBands(valid_area_image)
    )

    derived_bands = (
        weighted_band_names
        + lit_area_names
        + ["valid_area_km2"]
    )

    return combined_image, derived_bands


# ============================================================
# 4. Construct the combined reducer
# ============================================================

def build_reducer(derived_bands):

    standard_reducer = (
        ee.Reducer.mean()
        .combine(
            reducer2=ee.Reducer.sum(),
            sharedInputs=True
        )
        .combine(
            reducer2=ee.Reducer.stdDev(),
            sharedInputs=True
        )
        .combine(
            reducer2=ee.Reducer.count(),
            sharedInputs=True
        )
    )

    final_reducer = None
    output_names = []

    # Four statistics for each original band
    for band in ALL_BANDS:

        band_outputs = [
            f"{band}_mean",
            f"{band}_sum",
            f"{band}_stdDev",
            f"{band}_count"
        ]

        band_reducer = standard_reducer.setOutputs(
            band_outputs
        )

        if final_reducer is None:
            final_reducer = band_reducer
        else:
            final_reducer = final_reducer.combine(
                reducer2=band_reducer,
                sharedInputs=False
            )

        output_names.extend(band_outputs)

    # Sum each derived band
    for band in derived_bands:

        band_reducer = ee.Reducer.sum().setOutputs(
            [band]
        )

        final_reducer = final_reducer.combine(
            reducer2=band_reducer,
            sharedInputs=False
        )

        output_names.append(band)

    final_reducer = final_reducer.setOutputs(
        output_names
    )

    if len(output_names) != 44:
        raise ValueError(
            "Expected exactly 44 numerical features."
        )

    return final_reducer, output_names


# ============================================================
# 5. Prepare annual country-level statistics
# ============================================================

def prepare_annual_statistics(year, countries):

    viirs_image, collection_id = load_annual_image(year)

    combined_image, derived_bands = build_combined_image(
        viirs_image
    )

    final_reducer, output_names = build_reducer(
        derived_bands
    )

    # Preserve the exact native VIIRS pixel grid
    native_projection = (
        viirs_image.select("average").projection()
    )

    projection_info = native_projection.getInfo()

    native_crs = projection_info["crs"]
    native_transform = projection_info["transform"]

    annual_stats = combined_image.reduceRegions(
        collection=countries,
        reducer=final_reducer,
        crs=native_crs,
        crsTransform=native_transform,
        tileScale=TILE_SCALE
    )

    annual_stats = annual_stats.map(
        lambda feature: (
            feature
            .set("year", year)
            .setGeometry(None)
        )
    )

    export_columns = [
        "wb_code",
        "wb_name",
        "year"
    ] + output_names

    print(f"Collection: {collection_id}")
    print(f"CRS: {native_crs}")
    print(f"Native transform: {native_transform}")
    print(f"Numerical features: {len(output_names)}")
    print(f"Export columns: {len(export_columns)}")

    return annual_stats, export_columns


# ============================================================
# 6. Create and start export task
# ============================================================

def start_export(year, countries):

    annual_stats, export_columns = (
        prepare_annual_statistics(year, countries)
    )

    export_name = (
        f"viirs_country_stats_harmonized_{year}"
    )

    task = ee.batch.Export.table.toDrive(
        collection=annual_stats,
        description=export_name,
        folder=DRIVE_FOLDER,
        fileNamePrefix=export_name,
        fileFormat="CSV",
        selectors=export_columns
    )

    task.start()

    print(f"Export started: {export_name}")

    return task


# ============================================================
# 7. Monitor export task
# ============================================================

def monitor_task(task):

    while True:

        status = task.status()
        state = status["state"]

        timestamp = datetime.now().strftime("%H:%M:%S")

        print(f"[{timestamp}] Status: {state}")

        if state == "COMPLETED":

            start_ms = status.get("start_timestamp_ms")
            end_ms = status.get("update_timestamp_ms")

            runtime = (
                (end_ms - start_ms) / 1000
                if start_ms is not None
                and end_ms is not None
                else None
            )

            eecu_seconds = status.get(
                "batch_eecu_usage_seconds"
            )

            print("Export completed successfully.")

            if runtime is not None:
                print(f"Runtime: {runtime:.2f} seconds")

            if eecu_seconds is not None:
                print(f"EECU-seconds: {eecu_seconds:.2f}")
                print(
                    f"EECU-hours: "
                    f"{eecu_seconds / 3600:.4f}"
                )

            return {
                "state": state,
                "runtime_seconds": runtime,
                "eecu_seconds": eecu_seconds
            }

        if state in ["FAILED", "CANCELLED"]:

            print(
                "Error:",
                status.get("error_message", state)
            )

            return {
                "state": state,
                "runtime_seconds": None,
                "eecu_seconds": None
            }

        time.sleep(POLL_INTERVAL)


# ============================================================
# 8. Identify previously submitted exports
# ============================================================

def get_existing_exports():

    existing_exports = {}

    for task in ee.batch.Task.list():

        description = task.config.get(
            "description", ""
        ) if task.config else ""

        state = task.state

        if state in ["READY", "RUNNING", "COMPLETED"]:

            existing_exports.setdefault(
                description, set()
            ).add(state)

    return existing_exports


# ============================================================
# 9. Collect all requested years
# ============================================================

def collect_years(start_year, end_year, force=False):

    initialize_gee()

    countries = ee.FeatureCollection(
        HARMONIZED_ASSET_ID
    )

    economy_count = countries.size().getInfo()

    unique_codes = countries.aggregate_count_distinct(
        "wb_code"
    ).getInfo()

    if economy_count != 216 or unique_codes != 216:
        raise ValueError(
            "Harmonized boundary validation failed."
        )

    years = list(range(start_year, end_year + 1))

    print("=" * 65)
    print("VIIRS ANNUAL DATA COLLECTION")
    print("=" * 65)
    print(f"Period: {start_year}-{end_year}")
    print(f"Number of years: {len(years)}")
    print(f"Economies: {economy_count}")
    print("Numerical features: 44")
    print("Resolution: native VIIRS")
    print(f"Drive folder: {DRIVE_FOLDER}")
    print("=" * 65)

    existing_exports = get_existing_exports()

    results = []

    for year in years:

        print("\n" + "=" * 65)
        print(f"PROCESSING YEAR: {year}")
        print("=" * 65)

        export_name = (
            f"viirs_country_stats_harmonized_{year}"
        )

        local_file = (
            PROJECT_ROOT
            / "data"
            / "raw"
            / f"{export_name}.csv"
        )

        if not force and local_file.exists():

            print("Skipped: local CSV already exists.")

            results.append({
                "year": year,
                "state": "SKIPPED_LOCAL"
            })

            continue

        if not force and export_name in existing_exports:

            states = existing_exports[export_name]

            print(
                "Skipped: existing Earth Engine task.",
                states
            )

            results.append({
                "year": year,
                "state": "SKIPPED_EXISTING"
            })

            continue

        try:

            task = start_export(year, countries)
            result = monitor_task(task)

            result["year"] = year
            results.append(result)

        except Exception as error:

            print(f"Error processing {year}: {error}")

            results.append({
                "year": year,
                "state": "ERROR"
            })

    # Final collection summary
    print("\n" + "=" * 65)
    print("COLLECTION SUMMARY")
    print("=" * 65)

    for result in results:

        year = result["year"]
        state = result["state"]

        runtime = result.get("runtime_seconds")

        runtime_text = (
            f" | {runtime:.2f} seconds"
            if runtime is not None
            else ""
        )

        print(f"{year}: {state}{runtime_text}")

    completed = [
        result for result in results
        if result["state"] == "COMPLETED"
    ]

    skipped = [
        result for result in results
        if result["state"].startswith("SKIPPED")
    ]

    failed = [
        result for result in results
        if result["state"] in [
            "FAILED", "CANCELLED", "ERROR"
        ]
    ]

    total_runtime = sum(
        result.get("runtime_seconds") or 0
        for result in completed
    )

    total_eecu = sum(
        result.get("eecu_seconds") or 0
        for result in completed
    )

    print("-" * 65)
    print(f"Completed: {len(completed)}")
    print(f"Skipped: {len(skipped)}")
    print(f"Failed: {len(failed)}")
    print(f"Total execution time: {total_runtime / 60:.2f} min")
    print(f"Total EECU-hours: {total_eecu / 3600:.4f}")
    print(f"Output location: Google Drive / {DRIVE_FOLDER}")

    if failed:
        print("Unsuccessful years:")
        print([result["year"] for result in failed])


# ============================================================
# 10. Command-line interface
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Collect annual VIIRS country statistics."
    )

    parser.add_argument(
        "--start-year",
        type=int,
        default=2014
    )

    parser.add_argument(
        "--end-year",
        type=int,
        default=2025
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-export years even if existing exports are found."
    )

    args = parser.parse_args()

    if not 2013 <= args.start_year <= args.end_year <= 2025:

        parser.error(
            "Year range must be within 2013-2025."
        )

    collect_years(
        start_year=args.start_year,
        end_year=args.end_year,
        force=args.force
    )