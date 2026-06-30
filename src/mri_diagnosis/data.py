"""Dataset inventory, subject-level splits, and generator setup."""

from __future__ import annotations

import os
import random
import shutil
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from mri_diagnosis.config import Config


MODALITY_DIRS = ("T1_PNG", "T2_PNG", "F_PNG")


def is_normal_subject(subject_id: str, ms_label: str) -> bool:
    return ms_label in subject_id


def collect_images_by_subject(db_dir: Path, modality: str, ms_label: str) -> Tuple[Dict[str, List[Path]], Dict[str, List[Path]]]:
    """Group image paths by subject for MS and normal cohorts."""
    ms_by_subject: Dict[str, List[Path]] = defaultdict(list)
    norm_by_subject: Dict[str, List[Path]] = defaultdict(list)

    if not db_dir.is_dir():
        raise FileNotFoundError(f"Database directory not found: {db_dir}")

    for subject_id in sorted(os.listdir(db_dir)):
        subject_path = db_dir / subject_id
        if not subject_path.is_dir():
            continue

        modality_path = subject_path / modality
        if not modality_path.is_dir():
            continue

        target = norm_by_subject if is_normal_subject(subject_id, ms_label) else ms_by_subject
        for image_name in sorted(os.listdir(modality_path)):
            image_path = modality_path / image_name
            if image_path.is_file():
                target[subject_id].append(image_path)

    return dict(ms_by_subject), dict(norm_by_subject)


def count_modality_inventory(db_dir: Path, ms_label: str) -> Dict[str, Dict[str, int]]:
    """Return image counts per modality for MS and normal classes."""
    counts = {"ms": {}, "norm": {}}
    for modality in MODALITY_DIRS:
        ms_by_subject, norm_by_subject = collect_images_by_subject(db_dir, modality, ms_label)
        counts["ms"][modality] = sum(len(paths) for paths in ms_by_subject.values())
        counts["norm"][modality] = sum(len(paths) for paths in norm_by_subject.values())
    return counts


def split_subjects(
    subject_ids: Sequence[str],
    train_ratio: float,
    val_ratio: float,
    test_ratio: float,
    seed: int,
) -> Tuple[List[str], List[str], List[str]]:
    """Split subject IDs into disjoint train, validation, and test sets."""
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("train_ratio, val_ratio, and test_ratio must sum to 1.0")

    subjects = list(subject_ids)
    rng = random.Random(seed)
    rng.shuffle(subjects)

    n = len(subjects)
    if n == 0:
        return [], [], []

    n_train = max(1, int(n * train_ratio)) if n >= 3 else max(1, n - 2)
    n_val = max(1, int(n * val_ratio)) if n >= 3 else (1 if n > 1 else 0)
    n_test = n - n_train - n_val

    if n_test < 1 and n >= 2:
        n_test = 1
        if n_train > 1:
            n_train -= 1
        elif n_val > 1:
            n_val -= 1

    train_subjects = subjects[:n_train]
    val_subjects = subjects[n_train : n_train + n_val]
    test_subjects = subjects[n_train + n_val :]
    return train_subjects, val_subjects, test_subjects


def paths_for_subjects(by_subject: Dict[str, List[Path]], subject_ids: Iterable[str]) -> List[Path]:
    paths: List[Path] = []
    for subject_id in subject_ids:
        paths.extend(by_subject.get(subject_id, []))
    return paths


def materialize_split(image_paths: Sequence[Path], split_dir: Path, class_name: str) -> None:
    """Copy images into class folders for Keras flow_from_directory."""
    class_dir = split_dir / class_name
    if class_dir.exists():
        shutil.rmtree(class_dir)
    class_dir.mkdir(parents=True, exist_ok=True)

    for src in image_paths:
        shutil.copy2(src, class_dir / src.name)


def prepare_split_directories(
    config: Config,
    ms_by_subject: Dict[str, List[Path]],
    norm_by_subject: Dict[str, List[Path]],
) -> Dict[str, Path]:
    """Create disjoint train/validation/test folders using subject-level splits."""
    ms_train, ms_val, ms_test = split_subjects(
        ms_by_subject.keys(),
        config.train_ratio,
        config.val_ratio,
        config.test_ratio,
        config.random_seed,
    )
    norm_train, norm_val, norm_test = split_subjects(
        norm_by_subject.keys(),
        config.train_ratio,
        config.val_ratio,
        config.test_ratio,
        config.random_seed + 1,
    )

    split_paths: Dict[str, Path] = {}
    for split_name, ms_subjects, norm_subjects in (
        ("Train", ms_train, norm_train),
        ("Valid", ms_val, norm_val),
        ("Test", ms_test, norm_test),
    ):
        split_dir = Path(config.work_dir) / split_name
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

        materialize_split(paths_for_subjects(ms_by_subject, ms_subjects), split_dir, "ms")
        materialize_split(paths_for_subjects(norm_by_subject, norm_subjects), split_dir, "norm")
        split_paths[split_name.lower()] = split_dir

    return split_paths


def build_generators(config: Config, split_paths: Dict[str, Path]):
    """Create train, validation, and test image generators."""
    from tensorflow.keras.preprocessing.image import ImageDataGenerator

    train_aug = ImageDataGenerator(
        rescale=1.0 / 255,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
    )
    eval_gen = ImageDataGenerator(rescale=1.0 / 255)

    target_size = (config.img_height, config.img_width)
    common_kwargs = {
        "target_size": target_size,
        "class_mode": "binary",
        "batch_size": config.batch_size,
        "color_mode": "rgb",
    }

    train = train_aug.flow_from_directory(str(split_paths["train"]), shuffle=True, **common_kwargs)
    valid = eval_gen.flow_from_directory(str(split_paths["valid"]), shuffle=False, **common_kwargs)
    test = eval_gen.flow_from_directory(str(split_paths["test"]), shuffle=False, **common_kwargs)
    return train, valid, test


def setup_colab_dataset(
    drive_archive_dir: str = "/content/drive/MyDrive/Image_DB_Dir",
    work_dir: str = "/content/Image_DB",
    archive_name: str = "Image_DB.tar.gz",
) -> Path:
    """Mount Google Drive, extract the dataset archive, and return db path."""
    from google.colab import drive

    drive.mount("/content/drive")

    work_path = Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)

    archive_src = Path(drive_archive_dir) / archive_name
    archive_dst = work_path / archive_name
    db_dir = work_path / "Image_DB"

    if not db_dir.is_dir():
        if not archive_src.is_file():
            raise FileNotFoundError(
                f"Dataset archive not found at {archive_src}. "
                "Copy Image_DB.tar.gz to your Drive Image_DB_Dir folder first."
            )
        shutil.copy2(archive_src, archive_dst)
        with tarfile.open(archive_dst, "r:gz") as tar:
            tar.extractall(path=work_path)
        archive_dst.unlink(missing_ok=True)

    drive.flush_and_unmount()
    return db_dir
