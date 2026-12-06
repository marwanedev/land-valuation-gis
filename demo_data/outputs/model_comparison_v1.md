# Model comparison v1 (2026-12-01 01:04)

Spatial block CV (1000 m blocks, 5 folds), metrics in TL/m².

| model        |    R2 |    RMSE |     MAE |   MAPE_% |   R2_fold_std |
|:-------------|------:|--------:|--------:|---------:|--------------:|
| XGBoost      | 0.773 | 773.293 | 495.072 |   22.987 |         0.072 |
| LightGBM     | 0.772 | 774.913 | 497.136 |   23.066 |         0.061 |
| RandomForest | 0.686 | 910.173 | 583.844 |   26.52  |         0.077 |

Best: **XGBoost** {'n_estimators': 700, 'max_depth': 3, 'learning_rate': 0.03, 'subsample': 0.8, 'colsample_bytree': 0.8, 'min_child_weight': 1}

Random 5-fold CV of the best model (optimistic, for comparison): R²=0.802, RMSE=722
