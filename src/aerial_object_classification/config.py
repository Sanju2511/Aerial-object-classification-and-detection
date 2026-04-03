from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "classification_dataset"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"
CHECKPOINTS_DIR = ARTIFACTS_ROOT / "checkpoints"
FIGURES_DIR = ARTIFACTS_ROOT / "figures"
METRICS_DIR = ARTIFACTS_ROOT / "metrics"


@dataclass
class TrainingConfig:
    model_name: str
    image_size: int = 224
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 6
    patience: int = 3
    num_workers: int = 0
    random_seed: int = 42
    freeze_backbone: bool = True
    fine_tune_epochs: int = 2
    fine_tune_lr: float = 3e-4
    label_names: tuple[str, str] = ("bird", "drone")
    train_dir: Path = field(default_factory=lambda: DATA_ROOT / "train")
    valid_dir: Path = field(default_factory=lambda: DATA_ROOT / "valid")
    test_dir: Path = field(default_factory=lambda: DATA_ROOT / "test")
    checkpoints_dir: Path = field(default_factory=lambda: CHECKPOINTS_DIR)
    figures_dir: Path = field(default_factory=lambda: FIGURES_DIR)
    metrics_dir: Path = field(default_factory=lambda: METRICS_DIR)

