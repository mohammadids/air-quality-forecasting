# Air Quality Forecasting: Predicting Pollution Levels with Time-Series Data

Author: Mohammad Mohammadihojghan

This project forecasts near-term air pollution levels from public OpenAQ measurements. I used the Torino - Rubino monitoring station in Turin, Italy, focused the forecasting task on PM2.5, and used PM10, NO2, and O3 for exploratory comparison.

## Motivation

Air pollution changes with traffic patterns, weather, seasonality, and local activity. A short-term forecasting workflow is useful because it turns raw sensor readings into a practical time-series problem: collect measurements, clean gaps and invalid values, build lag-based features, compare simple baselines against machine learning, and explain what the model learned.

## Dataset and Source

The data comes from OpenAQ, using the current OpenAQ API v3 conventions and the official OpenAQ archive on AWS.

- API documentation: https://docs.openaq.org/about/about
- API quick start and API key usage: https://docs.openaq.org/using-the-api/quick-start
- Measurements endpoints: https://docs.openaq.org/resources/measurements
- OpenAQ AWS archive structure: https://docs.openaq.org/aws/about

OpenAQ API v3 requires an API key for programmatic API requests, so this repository reads `OPENAQ_API_KEY` from `.env` and includes `.env.example`. For reproducibility without a private key, the default pipeline uses the official OpenAQ AWS archive.

## Location Choice

I selected `Torino - Rubino` (`location_id=8541`) because OpenAQ Explorer lists it as a Turin reference-grade stationary station with PM2.5, PM10, NO2, and O3 measurements and reporting history since 2020. The final run uses 2024-01-01 through 2025-12-31 from the OpenAQ archive.

The archive returned:

- 35,475 raw measurement rows
- 677 daily archive files
- 7,554 PM2.5 target readings after cleaning
- 56.9% missing values after expanding to a full hourly grid

Turin was still usable for the project, but the missing-data rate is an important limitation and is documented in the results.

## Methods

The workflow is split into reusable Python modules:

- Data collection from OpenAQ API v3 or OpenAQ AWS archive
- Timestamp parsing and conversion to Europe/Rome local time
- Removal of negative and clearly unreasonable concentration values
- Hourly resampling for the PM2.5 target series
- Short-gap interpolation up to 3 hours for lag features only
- Chronological train/test split with no random split
- Walk-forward validation for the machine learning model

Feature engineering includes:

- Lag values from 1 hour to 1 week
- Rolling means and rolling standard deviations
- Previous-day and previous-week pollution values
- Hour, day of week, month, weekend flag, and day of year

Models compared:

- Naive persistence forecast
- 24-hour moving-average baseline
- Random Forest model using lag and calendar features

## Results

Chronological holdout performance for next-hour PM2.5 forecasting:

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Random Forest | 3.18 | 4.17 | 34.46% |
| Naive baseline | 3.28 | 4.35 | 35.23% |
| 24h moving average | 4.93 | 6.80 | 48.93% |

The Random Forest model performed best, but only slightly better than the naive baseline. This is a useful result: for short-horizon pollution forecasting, the latest reading is already a strong predictor.

Walk-forward validation for the Random Forest stayed in a similar range:

| Fold | MAE | RMSE | MAPE |
|---:|---:|---:|---:|
| 1 | 3.30 | 4.50 | 41.50% |
| 2 | 3.38 | 5.01 | 43.13% |
| 3 | 3.24 | 4.25 | 32.60% |

## Key Charts

![Pollution over time](reports/figures/pollution_over_time.png)

![Missing data patterns](reports/figures/missing_data_patterns.png)

![Daily weekly monthly trends](reports/figures/daily_weekly_monthly_trends.png)

![Actual vs predicted](reports/figures/actual_vs_predicted.png)

![Error comparison](reports/figures/error_comparison_chart.png)

![Feature importance](reports/figures/feature_importance.png)

## Project Structure

```text
.
├── README.md
├── requirements.txt
├── .env.example
├── data
│   ├── raw
│   └── processed
├── models
├── notebooks
├── reports
│   └── figures
└── src
    ├── cleaning.py
    ├── data_collection.py
    ├── eda.py
    ├── evaluation.py
    ├── features.py
    ├── modeling.py
    ├── openaq_client.py
    └── run_pipeline.py
```

## How to Run Locally

Create an environment and install dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Run the full reproducible archive workflow:

```bash
python -m src.run_pipeline --source archive
```

To use the OpenAQ API directly, create `.env` from the example file:

```bash
cp .env.example .env
```

Then add your OpenAQ API key to `.env`:

```text
OPENAQ_API_KEY=your_real_key_here
```

Run API collection:

```bash
python -m src.run_pipeline --source api
```

## Main Outputs

- Raw data: `data/raw/openaq_torino_rubino_2024-01-01_2025-12-31_raw.csv`
- Cleaned long data: `data/processed/openaq_torino_rubino_cleaned_long.csv`
- Target hourly series: `data/processed/torino_pm25_hourly.csv`
- Feature table: `data/processed/features_pm25_hourly.csv`
- Predictions: `data/processed/model_predictions_pm25.csv`
- Metrics: `reports/model_metrics.csv`
- Model summary: `reports/model_summary.md`
- Best model: `models/best_model.joblib`

## Conclusions

PM2.5 at Torino - Rubino shows clear variability, with periods of higher pollution during colder months and shorter spikes across the hourly series. The Random Forest model was the best performer, but the improvement over the naive forecast was modest, which means recent pollution levels carry most of the short-term signal.

The most useful model features were recent lag values and rolling averages. Calendar features helped describe repeated timing patterns but were less powerful than recent measurements.

## Limitations

- The selected station has many missing hourly PM2.5 values after expanding to a full hourly grid.
- Weather variables were not included, so the model cannot directly learn wind, precipitation, temperature, or boundary-layer effects.
- The forecast is next-hour only; longer forecast horizons would need a different setup.
- PM2.5 values close to zero make MAPE less stable, so MAE and RMSE are more reliable here.

## Future Improvements

- Add meteorological features from a weather API or reanalysis data.
- Test multi-step forecasting horizons, such as 6, 12, and 24 hours ahead.
- Compare more models, including SARIMA, LightGBM, and sequence models.
- Tune the Random Forest model with time-series cross-validation.
- Build a small dashboard for browsing pollutant trends and forecasts.
