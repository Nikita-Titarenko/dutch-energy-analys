import argparse
import json
from pathlib import Path

import numpy as np

from energy_forecast.config import TrainConfig
from energy_forecast.constants import KEY_COLUMNS, TARGET_COLUMN
from energy_forecast.data import aggregate_zipcode_ranges, build_lagged_training_data, load_dataset
from energy_forecast.features import align_feature_frame, make_feature_frame
from energy_forecast.models.baseline import previous_year_baseline
from energy_forecast.models.catboost_model import create_catboost_model
from energy_forecast.pipelines.evaluate import evaluate_predictions
from energy_forecast.utils.seed import set_seed


def run_training(config: TrainConfig) -> None:
    set_seed(config.seed)
    out = config.output_dir
    out.mkdir(parents=True, exist_ok=True)

    full = load_dataset(config.dataset_name, sample_percent=config.load_percent, random_state=config.seed)
    aggregated = aggregate_zipcode_ranges(full)
    training_df = build_lagged_training_data(aggregated)
    if training_df.empty:
        raise RuntimeError("Training set is empty after lag construction")

    max_year = int(training_df["year"].max())
    train_part = training_df[training_df["year"] < max_year]
    test_part = training_df[training_df["year"] == max_year]
    if train_part.empty or test_part.empty:
        raise RuntimeError("Could not build time-based train/test split")

    if config.is_inference:
        feature_columns = json.loads((out / "feature_columns_catboost.json").read_text(encoding="utf-8"))
        stats = np.load(out / "catboost_stats.npz")
        delta_mean = float(stats["delta_mean"])
        delta_scale = float(stats["delta_scale"])

        x_test_df = align_feature_frame(test_part, feature_columns)
        y_test = test_part.loc[x_test_df.index, TARGET_COLUMN].to_numpy(dtype=np.float32)
        lag1_test = test_part.loc[x_test_df.index, "lag1_annual_consume"].to_numpy(dtype=np.float32)

        model = create_catboost_model(iterations=config.epochs, learning_rate=config.learning_rate, random_state=config.seed)
        model.load_model(str(out / "catboost_energy_model.cbm"))
        train_rows = val_rows = 0
    else:
        val_year = int(train_part["year"].max())
        fit_part = train_part[train_part["year"] < val_year]
        val_part = train_part[train_part["year"] == val_year]
        if fit_part.empty or val_part.empty:
            raise RuntimeError("Not enough years for a time-based validation split")

        x_train_df, feature_columns = make_feature_frame(fit_part)
        y_train = fit_part.loc[x_train_df.index, TARGET_COLUMN].to_numpy(dtype=np.float32)
        lag1_train = fit_part.loc[x_train_df.index, "lag1_annual_consume"].to_numpy(dtype=np.float32)

        x_val_df = align_feature_frame(val_part, feature_columns)
        y_val = val_part.loc[x_val_df.index, TARGET_COLUMN].to_numpy(dtype=np.float32)
        lag1_val = val_part.loc[x_val_df.index, "lag1_annual_consume"].to_numpy(dtype=np.float32)

        x_test_df = align_feature_frame(test_part, feature_columns)
        y_test = test_part.loc[x_test_df.index, TARGET_COLUMN].to_numpy(dtype=np.float32)
        lag1_test = test_part.loc[x_test_df.index, "lag1_annual_consume"].to_numpy(dtype=np.float32)

        delta_train = (y_train - lag1_train).astype(np.float32)
        delta_val = (y_val - lag1_val).astype(np.float32)

        delta_mean = float(delta_train.mean())
        delta_scale = float(delta_train.std()) or 1.0
        y_train_s = ((delta_train - delta_mean) / delta_scale).astype(np.float32)
        y_val_s = ((delta_val - delta_mean) / delta_scale).astype(np.float32)

        x_train = x_train_df.to_numpy(dtype=np.float32)
        x_val = x_val_df.to_numpy(dtype=np.float32)

        model = create_catboost_model(iterations=config.epochs, learning_rate=config.learning_rate, random_state=config.seed)
        model.fit(x_train, y_train_s, eval_set=(x_val, y_val_s), use_best_model=True)
        train_rows, val_rows = len(x_train_df), len(x_val_df)

    x_test = x_test_df.to_numpy(dtype=np.float32)
    delta_test_preds = model.predict(x_test).reshape(-1) * delta_scale + delta_mean
    test_preds = lag1_test + delta_test_preds

    metrics = evaluate_predictions(y_test, test_preds)
    metrics.update(test_year=max_year, train_rows=int(train_rows), val_rows=int(val_rows), test_rows=int(len(x_test_df)))

    baseline_preds = previous_year_baseline(test_part.loc[x_test_df.index]).to_numpy(dtype=np.float32)
    baseline_metrics = evaluate_predictions(y_test, baseline_preds)
    baseline_metrics.update(test_year=max_year, test_rows=int(len(x_test_df)))

    test_predictions = test_part.loc[x_test_df.index, [*KEY_COLUMNS, "year", TARGET_COLUMN]].copy()
    test_predictions = test_predictions.rename(columns={TARGET_COLUMN: "actual_annual_consume"})
    test_predictions["predicted_annual_consume"] = test_preds
    test_predictions["baseline_annual_consume"] = baseline_preds
    test_predictions.to_csv(out / "test_predictions.csv", index=False)

    if not config.is_inference:
        (out / "metrics.json").write_text(json.dumps({"model": metrics, "baseline": baseline_metrics}, indent=2), encoding="utf-8")
        model.save_model(str(out / "catboost_energy_model.cbm"))
        np.savez(out / "catboost_stats.npz", delta_mean=delta_mean, delta_scale=delta_scale)
        (out / "feature_columns_catboost.json").write_text(json.dumps(feature_columns, indent=2), encoding="utf-8")

    print("baseline_metrics")
    print(json.dumps(baseline_metrics, indent=2))
    print("model_metrics")
    print(json.dumps(metrics, indent=2))


def parse_args() -> TrainConfig:
    parser = argparse.ArgumentParser(description="Forecast Netherlands energy consumption with CatBoost")
    parser.add_argument("--load-percent", type=float, default=4.0)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=0.05)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    parser.add_argument("--inference", action="store_true")
    args = parser.parse_args()

    return TrainConfig(
        load_percent=args.load_percent,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        output_dir=args.output_dir,
        is_inference=args.inference,
        model_type="catboost",
    )


def main() -> None:
    run_training(parse_args())


if __name__ == "__main__":
    main()
