import argparse
from pathlib import Path
from typing import Any

import yaml

from energy_forecast.config import TrainConfig
from energy_forecast.pipelines.train_catboost import run_training as run_catboost_training
from energy_forecast.pipelines.train_mlp import run_training as run_mlp_training


def load_config_from_yaml(is_inference: bool) -> dict[str, Any]:
    config_path = Path("configs/inference.yaml" if is_inference else "configs/train.yaml")
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    loaded = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a mapping: {config_path}")
    return loaded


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
        "output_dir",
        "is_inference",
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
        output_dir=Path(config_data["output_dir"]),
        is_inference=bool(config_data["is_inference"]),
    )


def run_training(config: TrainConfig) -> None:
    model_type = config.model_type.lower()
    if model_type == "mlp":
        run_mlp_training(config)
        return
    if model_type == "catboost":
        run_catboost_training(config)
        return
    raise ValueError(f"Unsupported model_type: {config.model_type}")


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Forecast Netherlands energy consumption")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--dataset-name", type=str)
    parser.add_argument("--model-type", type=str, choices=["mlp", "catboost"])
    parser.add_argument("--load-percent", type=float)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()

    merged = load_config_from_yaml(args.inference)
    merged["is_inference"] = args.inference

    overrides = {
        "seed": args.seed,
        "dataset_name": args.dataset_name,
        "model_type": args.model_type,
        "load_percent": args.load_percent,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "output_dir": str(args.output_dir) if args.output_dir is not None else None,
    }
    for key, value in overrides.items():
        if value is not None:
            merged[key] = value

    return to_train_config(merged)


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()