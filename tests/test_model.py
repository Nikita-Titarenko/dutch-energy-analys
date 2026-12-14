import numpy as np
import torch

from energy_forecast.models.mlp import train_model


def test_train_model_returns_network() -> None:
    rng = np.random.default_rng(42)
    x_train = rng.normal(size=(64, 8)).astype(np.float32)
    y_train = rng.normal(size=64).astype(np.float32)
    x_val = rng.normal(size=(16, 8)).astype(np.float32)
    y_val = rng.normal(size=16).astype(np.float32)

    model = train_model(
        x_train=x_train,
        y_train=y_train,
        x_val=x_val,
        y_val=y_val,
        device=torch.device("cpu"),
        epochs=2,
        batch_size=16,
        learning_rate=1e-3,
    )
    assert hasattr(model, "state_dict")
