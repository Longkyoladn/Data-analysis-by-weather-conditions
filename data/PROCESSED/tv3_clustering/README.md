# TV3 Clustering Inputs

- `dataset_version`: `era5_hourly_vietnam_63_locations_2010_2024_v1`
- `city_climate_profiles.parquet` / `.csv`: 63-province climate features (2010–2024, excludes `region`, `latitude`, `longitude`, `elevation` so clustering does not leak geographic labels).
- `city_climate_profiles_by_period.parquet` / `.csv`: Same 22 climate features computed separately for 3 five-year periods (`2010-2014`, `2015-2019`, `2020-2024`) to support TV3 temporal stability evaluation.
- `monthly_climatology.parquet`: 63 provinces x 12 months climate normals.
- `city_metadata.csv`: Geographic & administrative metadata for post-clustering interpretation and mapping.
