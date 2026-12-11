"""Orchestration pipeline combining all TV2 preprocessing stages."""

from __future__ import annotations

from src.preprocessing.aggregator import (
    aggregate_to_daily,
    build_tv3_clustering_datasets,
    build_tv4_prediction_datasets,
)
from src.preprocessing.cleaner import clean_hourly_dataframe
from src.preprocessing.config import DATE_END, DATE_START, PreprocessConfig
from src.preprocessing.exporter import export_all_outputs
from src.preprocessing.loader import load_hourly_dataset, load_locations
from src.preprocessing.validator import (
    validate_daily_contract,
    validate_hourly_coverage,
    validate_hourly_integrity,
)


def run_preprocessing_pipeline(config: PreprocessConfig | None = None) -> dict:
    """Execute the full TV2 preprocessing pipeline end-to-end."""
    cfg = config or PreprocessConfig()

    locations = load_locations(cfg.locations_path)
    df_hourly, schema_info = load_hourly_dataset(cfg.hourly_dir)
    dataset_version = schema_info["dataset_version"]

    hourly_audit = validate_hourly_integrity(df_hourly, locations)
    df_clean, cleaning_log = clean_hourly_dataframe(df_hourly)

    # Free raw hourly reference before aggregation
    del df_hourly

    hourly_coverage = validate_hourly_coverage(df_clean, locations)
    df_daily_contract, df_daily_extended = aggregate_to_daily(
        df_clean,
        locations,
        precip_hour_threshold_mm=cfg.precip_hour_threshold_mm,
    )
    del df_clean

    contract_validation = validate_daily_contract(
        df_daily_contract,
        expected_dataset_version=dataset_version,
        expected_cities=len(locations),
        expected_start_date=DATE_START,
        expected_end_date=DATE_END,
        expected_city_ids=set(locations["city_id"]),
    )

    tv3_outputs = (
        build_tv3_clustering_datasets(
            df_daily_extended,
            locations,
            rain_day_threshold_mm=cfg.rain_day_threshold_mm,
        )
        if cfg.build_tv3
        else None
    )
    tv4_outputs = (
        build_tv4_prediction_datasets(
            df_daily_extended,
            rain_day_threshold_mm=cfg.rain_day_threshold_mm,
        )
        if cfg.build_tv4
        else None
    )

    quality_report = {
        "dataset_version": dataset_version,
        "source_schema": schema_info,
        "hourly_audit": hourly_audit,
        "hourly_coverage": hourly_coverage,
        "cleaning_log": cleaning_log,
        "daily_contract_validation": contract_validation,
    }

    manifest = export_all_outputs(
        output_dir=cfg.output_dir,
        df_daily_contract=df_daily_contract,
        df_daily_extended=df_daily_extended,
        tv3_outputs=tv3_outputs,
        tv4_outputs=tv4_outputs,
        quality_report=quality_report,
        dataset_version=dataset_version,
    )

    return {
        "quality_report": quality_report,
        "manifest": manifest,
    }
