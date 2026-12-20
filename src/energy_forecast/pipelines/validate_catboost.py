import json
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from energy_forecast.config import TrainConfig
from energy_forecast.models.catboost_model import create_catboost_model


def run_catboost_validation(
    config: TrainConfig,
    fit_part: pd.DataFrame,
    x_train_df: pd.DataFrame,
    y_train_s: np.ndarray,
) -> dict[str, Any]:
    fit_filtered = fit_part.loc[x_train_df.index].copy().reset_index(drop=True)
    x_fit = x_train_df.to_numpy(dtype=np.float32)
    y_fit = y_train_s

    year_values = fit_filtered["year"].to_numpy()
    years = sorted(np.unique(year_values).tolist())
    cv = [
        (idx_train, idx_val)
        for y in years[2:]
        for idx_train, idx_val in [
            (
                np.where(year_values < y)[0],
                np.where(year_values == y)[0],
            )
        ]
        if len(idx_train) > 0 and len(idx_val) > 0
    ]
    if not cv:
        raise RuntimeError("Not enough time splits for GridSearchCV validation")

    param_grid = {
        "depth": [4, 6, 8],
        "l2_leaf_reg": [1, 3, 10],
        "learning_rate": [0.03, 0.05, 0.1],
        "loss_function": ["MAE", "RMSE"],
    }
    model = create_catboost_model(
        iterations=config.epochs,
        learning_rate=config.learning_rate,
        random_state=config.seed,
        depth=config.depth,
        l2_leaf_reg=config.l2_leaf_reg,
        loss_function=config.loss_function,
    )
    search = GridSearchCV(
        model,
        param_grid,
        cv=cv,
        scoring="neg_mean_absolute_error",
    )
    search.fit(x_fit, y_fit)

    validation_result = {
        "best_params": search.best_params_,
        "best_score_neg_mae": float(search.best_score_),
        "cv_splits": len(cv),
    }
    (config.output_dir / "catboost_validation.json").write_text(
        json.dumps(validation_result, indent=2),
        encoding="utf-8",
    )
    return validation_result
