"""Stage 1: Read-only loading of hourly ERA5 snapshots and location metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pandas as pd
import pyarrow.parquet as pq

from src.preprocessing.config import HOURLY_REQUIRED_COLUMNS


def discover_hourly_files(hourly_dir: Path) -> list[Path]:
    """Return sorted yearly ERA5 hourly parquet files."""
    if not hourly_dir.exists():
        raise FileNotFoundError(f"Hourly data directory not found: {hourly_dir}")
    files = sorted(hourly_dir.glob("era5_hourly_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No era5_hourly_*.parquet files found in {hourly_dir}")
    return files


def load_locations(locations_path: Path) -> pd.DataFrame:
    """Load the canonical location metadata table and verify uniqueness."""
    if not locations_path.exists():
        raise FileNotFoundError(f"Locations config not found: {locations_path}")
    locations = pd.read_csv(locations_path)
    required = {"city_id", "display_name", "province_name", "latitude", "longitude", "elevation", "region"}
    missing = required - set(locations.columns)
    if missing:
        raise ValueError(f"Locations config missing required columns: {sorted(missing)}")
    if locations["city_id"].duplicated().any():
        raise ValueError("Duplicate city_id found in locations.csv")
    return locations


def inspect_parquet_schemas(files: Sequence[Path]) -> dict:
    """Inspect schema consistency and row counts across all hourly parquet files."""
    base_names: list[str] | None = None
    per_file = []
    for path in files:
        pf = pq.ParquetFile(path)
        names = pf.schema_arrow.names
        if base_names is None:
            base_names = names
        elif names != base_names:
            raise ValueError(f"Schema mismatch in {path.name} compared to {files[0].name}")
        missing_req = set(HOURLY_REQUIRED_COLUMNS) - set(names)
        if missing_req:
            raise ValueError(f"File {path.name} missing required columns: {sorted(missing_req)}")
        per_file.append({"file": path.name, "rows": pf.metadata.num_rows, "columns": len(names)})
    return {"file_count": len(files), "column_count": len(base_names or []), "files": per_file}


def load_hourly_dataset(
    hourly_dir: Path,
    columns: Sequence[str] = HOURLY_REQUIRED_COLUMNS,
) -> tuple[pd.DataFrame, dict]:
    """Load and concatenate all yearly hourly parquet files without modifying source files."""
    files = discover_hourly_files(hourly_dir)
    schema_info = inspect_parquet_schemas(files)

    frames = [pd.read_parquet(path, columns=list(columns)) for path in files]
    df = pd.concat(frames, ignore_index=True)

    versions = df["dataset_version"].dropna().unique().tolist()
    if len(versions) != 1:
        raise ValueError(f"Expected a single dataset_version across hourly files, found: {versions}")

    schema_info["dataset_version"] = versions[0]
    schema_info["total_rows"] = int(len(df))
    return df, schema_info
