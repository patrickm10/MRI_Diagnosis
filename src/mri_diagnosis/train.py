"""End-to-end training and evaluation pipeline."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from mri_diagnosis.config import Config, default_config
from mri_diagnosis.data import (
    build_generators,
    collect_images_by_subject,
    count_modality_inventory,
    prepare_split_directories,
)
from mri_diagnosis.evaluate import collect_predictions, evaluate_predictions, print_metrics
from mri_diagnosis.model import build_model, compute_class_weights


def plot_sample_batch(train_generator, output_path: Path | None = None) -> None:
    """Visualize one batch from the training generator."""
    class_indices = train_generator.class_indices
    index_to_name = {index: name.upper() for name, index in class_indices.items()}

    batch_x, batch_y = next(train_generator)
    plt.figure(figsize=(12, 6))
    for index in range(min(10, len(batch_x))):
        plt.subplot(2, 5, index + 1)
        plt.imshow(np.squeeze(batch_x[index]))
        plt.title(index_to_name[int(batch_y[index])])
        plt.axis("off")
    plt.tight_layout()

    if output_path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(output_path, bbox_inches="tight")
    else:
        plt.show()
    plt.close()


def run_training(config: Config | None = None, show_samples: bool = True) -> dict:
    """Prepare data, train the model, and evaluate on the held-out test set."""
    config = config or default_config()
    db_dir = Path(config.db_dir)

    inventory = count_modality_inventory(db_dir, config.ms_label)
    print("Image inventory by modality:")
    print(f"  MS:    {inventory['ms']}")
    print(f"  Normal:{inventory['norm']}")

    ms_by_subject, norm_by_subject = collect_images_by_subject(db_dir, config.modality, config.ms_label)
    split_paths = prepare_split_directories(config, ms_by_subject, norm_by_subject)

    for split_name, split_dir in split_paths.items():
        ms_count = len(list((split_dir / "ms").glob("*")))
        norm_count = len(list((split_dir / "norm").glob("*")))
        print(f"{split_name.title()} split: {ms_count} MS, {norm_count} normal images")

    train, valid, test = build_generators(config, split_paths)

    if show_samples:
        plot_sample_batch(train)

    model = build_model(config.img_width, config.img_height)
    model.summary()

    class_weights = compute_class_weights(train.classes)
    print(f"Class weights: {class_weights}")
    print(f"Class indices: {train.class_indices}")

    callbacks = [
        EarlyStopping(monitor="val_loss", mode="min", patience=3, restore_best_weights=True),
        ReduceLROnPlateau(
            monitor="val_loss",
            patience=2,
            verbose=1,
            factor=0.1,
            min_lr=1e-6,
        ),
    ]

    history = model.fit(
        train,
        epochs=config.epochs,
        validation_data=valid,
        class_weight=class_weights,
        callbacks=callbacks,
    )

    y_true, y_pred, y_prob = collect_predictions(model, test)
    metrics = evaluate_predictions(y_true, y_pred, y_prob, test.class_indices)
    print_metrics(metrics)

    return {
        "history": history.history,
        "metrics": metrics,
        "class_weights": class_weights,
        "split_paths": {name: str(path) for name, path in split_paths.items()},
    }
