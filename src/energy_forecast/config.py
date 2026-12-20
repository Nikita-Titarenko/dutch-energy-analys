from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    seed: int
    dataset_name: str
    model_type: str
    load_percent: float
    epochs: int
    batch_size: int
    learning_rate: float
    depth: int
    l2_leaf_reg: float
    loss_function: str
    output_dir: Path
    inference: bool
    validate: bool
    target_column: str
    key_columns: list[str]
    model_columns: list[str]
    numeric_columns: list[str]
    feature_numeric_columns: list[str]
    lag_training_required_columns: list[str]
