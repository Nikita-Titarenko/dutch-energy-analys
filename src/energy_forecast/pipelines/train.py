import argparse
from pathlib import Path

from energy_forecast.config import TrainConfig
from energy_forecast.pipelines.train_catboost import run_training as run_catboost_training
from energy_forecast.pipelines.train_mlp import run_training as run_mlp_training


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
    parser.add_argument("--model-type", type=str, choices=["mlp", "catboost"], default="mlp")
    parser.add_argument("--load-percent", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        model_type=args.model_type,
        load_percent=args.load_percent,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        is_inference=args.inference,
    )


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()