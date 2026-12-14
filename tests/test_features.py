import pandas as pd

from energy_forecast.features.builder import make_feature_frame


def test_make_feature_frame_returns_columns() -> None:
    frame = pd.DataFrame(
        {
            "energy_type": ["electricity"],
            "net_manager": ["A"],
            "purchase_area": ["B"],
            "type_of_connection": ["1x35"],
            "year": [2020],
            "year_delta": [1],
            "lag1_annual_consume": [1000],
            "lag1_smartmeter_perc": [20],
            "lag1_num_connections": [10],
            "lag1_delivery_perc": [90],
            "lag1_perc_of_active_connections": [95],
            "lag1_type_conn_perc": [80],
        }
    )
    x, columns = make_feature_frame(frame)
    assert len(x) == 1
    assert len(columns) > 0
