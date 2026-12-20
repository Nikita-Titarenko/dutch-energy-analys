import numpy as np
import pandas as pd

from energy_forecast.constants import KEY_COLUMNS, NUMERIC_COLUMNS, TARGET_COLUMN


def to_numeric(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    frame = df.copy()
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    return frame


def aggregate_zipcode_ranges(df: pd.DataFrame) -> pd.DataFrame:
    frame = to_numeric(df, NUMERIC_COLUMNS)
    frame = frame.dropna(subset=["year", "annual_consume", "num_connections"])
    frame = frame[frame["num_connections"] > 0]

    WEIGHTED_COLUMNS = [
    "delivery_perc",
    "perc_of_active_connections",
    "type_conn_perc",
    "annual_consume",
    "smartmeter_perc",
]

    w = frame["num_connections"]
    for col in WEIGHTED_COLUMNS:
        frame[col] = frame[col] * w

    grouped = (
        frame.groupby([*KEY_COLUMNS, "year"], dropna=False, sort=False, observed=True)
        [["num_connections", *WEIGHTED_COLUMNS]]
        .sum()
    )

    for col in WEIGHTED_COLUMNS:
        grouped[col] /= grouped["num_connections"]

    grouped = grouped.reset_index()
    grouped["year"] = grouped["year"].astype(int)
    return grouped


def build_lagged_training_data(aggregated: pd.DataFrame) -> pd.DataFrame:
    frame = aggregated.copy()
    frame["_key"] = frame.groupby(KEY_COLUMNS, dropna=False, sort=False, observed=True).ngroup()
    frame = frame.sort_values(["_key", "year"], ignore_index=True)

    g = frame.groupby("_key", sort=False)

    lag_columns = [
        "annual_consume",
        "smartmeter_perc",
        "num_connections",
        "delivery_perc",
        "perc_of_active_connections",
        "type_conn_perc",
    ]

    for col in lag_columns:
        frame[f"lag1_{col}"] = g[col].shift(1)

    frame["lag2_annual_consume"] = g["annual_consume"].shift(2)
    frame["lag3_annual_consume"] = g["annual_consume"].shift(3)
    frame["lag1_minus_lag2_annual_consume"] = frame["lag1_annual_consume"] - frame["lag2_annual_consume"]
    frame["lag123_mean_annual_consume"] = (
        frame["lag1_annual_consume"] + frame["lag2_annual_consume"] + frame["lag3_annual_consume"]
    ) / 3.0

    frame["year_delta"] = frame["year"] - g["year"].shift(1)
    frame["year_delta_lag2"] = frame["year"] - g["year"].shift(2)
    frame["year_delta_lag3"] = frame["year"] - g["year"].shift(3)

    training = frame.dropna(
        subset=[
            "lag1_annual_consume",
            "lag2_annual_consume",
            "lag3_annual_consume",
            "lag1_minus_lag2_annual_consume",
            "lag123_mean_annual_consume",
            "lag1_smartmeter_perc",
            "lag1_num_connections",
            "year_delta",
            "year_delta_lag2",
            "year_delta_lag3",
            TARGET_COLUMN,
        ]
    )
    training = training[
        (training["year_delta"] == 1)
        & (training["year_delta_lag2"] == 2)
        & (training["year_delta_lag3"] == 3)
    ].drop(columns=["_key", "year_delta_lag2", "year_delta_lag3"])
    return training
