"""Model construction and class-weight helpers."""

from __future__ import annotations

import numpy as np
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.layers import Conv2D, Dense, Flatten, MaxPooling2D
from tensorflow.keras.losses import BinaryCrossentropy
from tensorflow.keras.models import Sequential


def build_model(img_width: int, img_height: int) -> Sequential:
    """Build a frozen DenseNet121 transfer-learning classifier."""
    base_model = DenseNet121(
        weights="imagenet",
        include_top=False,
        input_shape=(img_height, img_width, 3),
    )
    for layer in base_model.layers:
        layer.trainable = False

    model = Sequential(
        [
            base_model,
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D(pool_size=(2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dense(64, activation="relu"),
            Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(optimizer="adam", loss=BinaryCrossentropy(), metrics=["accuracy"])
    return model


def compute_class_weights(class_indices: np.ndarray) -> dict[int, float]:
    """Return a Keras-compatible class_weight mapping."""
    classes = np.unique(class_indices)
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=class_indices)
    return {int(cls): float(weight) for cls, weight in zip(classes, weights)}
