import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from energy_forecast.models.mlp import MLPRegressor


def predict_values(model: MLPRegressor, x: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32, device=device)).cpu().numpy().reshape(-1)


def evaluate_predictions(y_true: np.ndarray, preds: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true).reshape(-1)
    preds = np.asarray(preds).reshape(-1)

    mae = mean_absolute_error(y_true, preds)
    rmse = float(np.sqrt(mean_squared_error(y_true, preds)))
    r2 = r2_score(y_true, preds)
    mape = float(np.mean(np.abs((y_true - preds) / np.clip(np.abs(y_true), 1e-6, None))) * 100)

    return {
        "mae": float(mae),
        "rmse": rmse,
        "r2": float(r2),
        "mape_percent": mape,
    }


def evaluate(model: MLPRegressor, x: np.ndarray, y_true: np.ndarray, device: torch.device) -> dict[str, float]:
    preds = predict_values(model, x, device)
    return evaluate_predictions(y_true, preds)
