from catboost import CatBoostRegressor


def create_catboost_model(iterations: int, learning_rate: float, random_state: int) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        loss_function="RMSE",
        random_seed=random_state,
        verbose=False,
    )
