# TV3 Clustering Inputs

- `dataset_version`: `era5_hourly_vietnam_63_locations_2010_2024_v1`
- `city_climate_profiles.parquet` / `.csv`: 63-province climate features (excludes `region`, `latitude`, `longitude`, `elevation` so clustering does not leak geographic labels).
- `monthly_climatology.parquet`: 63 provinces x 12 months climate normals.
- `city_metadata.csv`: Geographic & administrative metadata for post-clustering interpretation and mapping.
