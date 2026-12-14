import pandas as pd

from energy_forecast.constants import MODEL_COLUMNS


def make_feature_frame(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    frame = df[MODEL_COLUMNS].copy()
    numeric_cols = [
        "year",
        "year_delta",
        "lag1_annual_consume",
        "lag1_smartmeter_perc",
        "lag1_num_connections",
        "lag1_delivery_perc",
        "lag1_perc_of_active_connections",
        "lag1_type_conn_perc",
    ]
    frame[numeric_cols] = frame[numeric_cols].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna()

    encoded = pd.get_dummies(
        frame,
        columns=["energy_type", "net_manager", "purchase_area", "type_of_connection"],
        dtype=float,
    )
    return encoded, list(encoded.columns)


def align_feature_frame(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    frame, _ = make_feature_frame(df)
    for col in feature_columns:
        if col not in frame.columns:
            frame[col] = 0.0

    extra = [col for col in frame.columns if col not in feature_columns]
    if extra:
        frame = frame.drop(columns=extra)

    return frame[feature_columns]
