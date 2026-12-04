# TV4 Rain Prediction Inputs

- `dataset_version`: `era5_hourly_vietnam_63_locations_2010_2024_v1`
- `daily_prediction_dataset.parquet`: Time-ordered daily records per `city_id`, with `rain_today` and leakage-free per-city `rain_tomorrow` (`precipitation_sum >= 1.0 mm` next day).
- `split` column follows `task.md`: `train` (2010–2021), `validation` (2022–2023), `test` (2024).
- Note: The final date (`2024-12-31`) per city has `rain_tomorrow = <NA>`; filter `.dropna(subset=['rain_tomorrow'])` after computing `shift(1)` lag/rolling features.
- `split_summary.csv`: Row counts and positive class balance per temporal split.
