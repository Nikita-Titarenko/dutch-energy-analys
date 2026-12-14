import pandas as pd

from energy_forecast.data.preprocessing import to_numeric


def test_to_numeric_coerces_invalid_values() -> None:
    frame = pd.DataFrame({"a": ["1", "x"]})
    output = to_numeric(frame, ["a"])
    assert output["a"].isna().sum() == 1
