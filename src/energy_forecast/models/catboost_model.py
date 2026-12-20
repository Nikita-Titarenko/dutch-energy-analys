from catboost import CatBoostRegressor


def create_catboost_model(
    iterations: int,
    learning_rate: float,
    random_state: int,
    depth: int,
    l2_leaf_reg: float,
    loss_function: str,
) -> CatBoostRegressor:
    return CatBoostRegressor(
        iterations=iterations,
        learning_rate=learning_rate,
        depth=depth,
        l2_leaf_reg=l2_leaf_reg,
        loss_function=loss_function,
        random_seed=random_state,
        verbose=False,
    )
