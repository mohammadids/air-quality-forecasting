# Modeling Summary

Target: next-hour PM2.5 concentration at Torino - Rubino.

## Holdout Results

```text
             model   MAE  RMSE   MAPE
     random_forest 3.183 4.168 34.460
             naive 3.281 4.348 35.235
moving_average_24h 4.932 6.804 48.933
```

Best holdout model: random_forest with MAE 3.18.
Improvement versus naive baseline: 3.0% by MAE.

## Walk-Forward Validation

```text
 fold         model   MAE  RMSE   MAPE
    1 random_forest 3.301 4.500 41.499
    2 random_forest 3.378 5.011 43.127
    3 random_forest 3.235 4.248 32.598
```

The split is chronological. No random train/test split is used.