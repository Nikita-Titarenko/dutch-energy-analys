import pandas as pd


def make_feature_frame(
    df: pd.DataFrame,
    model_columns: list[str],
    feature_numeric_columns: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    frame = df[model_columns].copy()
    frame[feature_numeric_columns] = frame[feature_numeric_columns].apply(pd.to_numeric, errors="coerce")
    frame = frame.dropna()

    encoded = pd.get_dummies(
        frame,
        columns=["energy_type", "net_manager", "purchase_area", "type_of_connection"],
        dtype=float,
    )
    return encoded, list(encoded.columns)


def align_feature_frame(
    df: pd.DataFrame,
    feature_columns: list[str],
    model_columns: list[str],
    feature_numeric_columns: list[str],
) -> pd.DataFrame:
    frame, _ = make_feature_frame(df, model_columns, feature_numeric_columns)
    for col in feature_columns:
        if col not in frame.columns:
            frame[col] = 0.0

    extra = [col for col in frame.columns if col not in feature_columns]
    if extra:
        frame = frame.drop(columns=extra)

    return frame[feature_columns]
