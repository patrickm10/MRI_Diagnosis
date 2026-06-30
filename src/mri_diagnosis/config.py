"""Training and data configuration."""

from dataclasses import dataclass
import os


@dataclass(frozen=True)
class Config:
    """Project hyperparameters and paths."""

    db_dir: str = os.environ.get("MRI_DB_DIR", "/content/Image_DB/Image_DB")
    work_dir: str = os.environ.get("MRI_WORK_DIR", "/content/Image_DB")
    modality: str = "T2_PNG"
    img_width: int = 500
    img_height: int = 500
    batch_size: int = 10
    epochs: int = 5
    random_seed: int = 42
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    ms_label: str = "OASIS"  # subjects without this substring are MS


def default_config() -> Config:
    return Config()
