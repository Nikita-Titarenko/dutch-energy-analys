TARGET_COLUMN = "annual_consume"
KEY_COLUMNS = [
    "energy_type",
    "net_manager",
    "purchase_area",
    "zipcode_from",
    "zipcode_to",
    "type_of_connection",
]
MODEL_COLUMNS = [
    "energy_type",
    "net_manager",
    "purchase_area",
    "type_of_connection",
    "year",
    "year_delta",
    "lag1_annual_consume",
    "lag2_annual_consume",
    "lag3_annual_consume",
    "lag1_minus_lag2_annual_consume",
    "lag123_mean_annual_consume",
    "lag1_smartmeter_perc",
    "lag1_num_connections",
    "lag1_delivery_perc",
    "lag1_perc_of_active_connections",
    "lag1_type_conn_perc",
]
NUMERIC_COLUMNS = [
    "num_connections",
    "delivery_perc",
    "perc_of_active_connections",
    "type_conn_perc",
    "annual_consume",
    "smartmeter_perc",
]
