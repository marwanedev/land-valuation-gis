# Model comparison v1 (2026-12-06 19:17)

Spatial block CV (1000 m blocks, 5 folds), metrics in TL/m².

| model        |    R2 |    RMSE |     MAE |   MAPE_% |   R2_fold_std |
|:-------------|------:|--------:|--------:|---------:|--------------:|
| XGBoost      | 0.677 | 6917.65 | 4152.34 |   53.532 |         0.089 |
| RandomForest | 0.667 | 7025.21 | 4056.55 |   51.329 |         0.08  |
| LightGBM     | 0.641 | 7299.22 | 4134.02 |   52.578 |         0.1   |

Best: **XGBoost** {'n_estimators': 700, 'max_depth': 5, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 3}

Random 5-fold CV of the best model (optimistic, for comparison): R²=0.651, RMSE=7,197
