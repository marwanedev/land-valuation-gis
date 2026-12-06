# Model comparison v1 (2026-12-06 21:12)

Spatial block CV (1000 m blocks, 5 folds), metrics in TL/m².

| model        |    R2 |    RMSE |     MAE |   MAPE_% |   R2_fold_std |
|:-------------|------:|--------:|--------:|---------:|--------------:|
| XGBoost      | 0.7   | 6617.48 | 3920.15 |   50.778 |         0.041 |
| RandomForest | 0.697 | 6650.26 | 3842.45 |   51.835 |         0.04  |
| LightGBM     | 0.658 | 7071.59 | 4064.88 |   52.944 |         0.08  |

Best: **XGBoost** {'n_estimators': 700, 'max_depth': 3, 'learning_rate': 0.08, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 1}

Random 5-fold CV of the best model (optimistic, for comparison): R²=0.710, RMSE=6,510
