from pathlib import Path
from typing import Any

import yaml

from energy_forecast.config import TrainConfig
from energy_forecast.pipelines.train_catboost import run_training as run_catboost_training
from energy_forecast.pipelines.train_mlp import run_training as run_mlp_training


def load_config_from_yaml(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")
    return loaded


def load_startup_config() -> dict[str, Any]:
    startup_path = Path("configs/startup.yaml")
    startup = load_config_from_yaml(startup_path)
    if "inference" not in startup or "validate" not in startup:
        raise ValueError("configs/startup.yaml must define 'inference' and 'validate'")
    return startup


def to_train_config(config_data: dict[str, Any]) -> TrainConfig:
    dataset_name = config_data.get("dataset_name") or config_data.get("dataset")
    if dataset_name is None:
        raise ValueError("Config must define 'dataset_name'")

    required_keys = [
        "seed",
        "model_type",
        "load_percent",
        "epochs",
        "batch_size",
        "learning_rate",
        "depth",
        "l2_leaf_reg",
        "loss_function",
        "output_dir",
        "inference",
        "validate",
        "target_column",
        "key_columns",
        "model_columns",
        "numeric_columns",
        "feature_numeric_columns",
        "lag_training_required_columns",
    ]
    missing = [key for key in required_keys if key not in config_data]
    if missing:
        raise ValueError(f"Missing required config keys: {', '.join(missing)}")

    return TrainConfig(
        seed=int(config_data["seed"]),
        dataset_name=str(dataset_name),
        model_type=str(config_data["model_type"]),
        load_percent=float(config_data["load_percent"]),
        epochs=int(config_data["epochs"]),
        batch_size=int(config_data["batch_size"]),
        learning_rate=float(config_data["learning_rate"]),
        depth=int(config_data["depth"]),
        l2_leaf_reg=float(config_data["l2_leaf_reg"]),
        loss_function=str(config_data["loss_function"]),
        output_dir=Path(config_data["output_dir"]),
        inference=bool(config_data["inference"]),
        validate=bool(config_data["validate"]),
        target_column=str(config_data["target_column"]),
        key_columns=[str(x) for x in config_data["key_columns"]],
        model_columns=[str(x) for x in config_data["model_columns"]],
        numeric_columns=[str(x) for x in config_data["numeric_columns"]],
        feature_numeric_columns=[str(x) for x in config_data["feature_numeric_columns"]],
        lag_training_required_columns=[str(x) for x in config_data["lag_training_required_columns"]],
    )


def run_training(config: TrainConfig) -> None:
    model_type = config.model_type.lower()
    if config.validate and model_type != "catboost":
        raise ValueError("validate=true is supported only for model_type=catboost")
    if model_type == "mlp":
        run_mlp_training(config)
        return
    if model_type == "catboost":
        run_catboost_training(config)
        return
    raise ValueError(f"Unsupported model_type: {config.model_type}")


def load_runtime_config() -> TrainConfig:
    startup = load_startup_config()
    inference = bool(startup["inference"])
    validate = bool(startup["validate"])

    if validate:
        inference = False
        config_path = Path("configs/train.yaml")
    else:
        config_path = Path("configs/inference.yaml" if inference else "configs/train.yaml")

    merged = load_config_from_yaml(config_path)
    merged["inference"] = inference
    merged["validate"] = validate
    return to_train_config(merged)


def main() -> None:
    run_training(load_runtime_config())


if __name__ == "__main__":
    main()