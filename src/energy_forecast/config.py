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
    output_dir: Path
    is_inference: bool
