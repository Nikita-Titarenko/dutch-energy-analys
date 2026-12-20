from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 42
    dataset_name: str = "lucabasa/dutch-energy"
    model_type: str = "mlp"
    load_percent: float = 4.0
    epochs: int = 120
    batch_size: int = 1024
    learning_rate: float = 1e-3
    output_dir: Path = Path("artifacts")
    is_inference: bool = True
