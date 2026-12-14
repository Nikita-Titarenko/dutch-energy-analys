import pandas as pd


def previous_year_baseline(df: pd.DataFrame) -> pd.Series:
    return pd.to_numeric(df["lag1_annual_consume"], errors="coerce")
