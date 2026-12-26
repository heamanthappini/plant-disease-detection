"""High-throughput tf.data input pipelines and training-only augmentations."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import pandas as pd


def load_manifest_splits(
    manifest_csv: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load train, val, and test DataFrames from dataset_manifest.csv."""
    df = pd.read_csv(manifest_csv)
    required = {"filepath", "label", "class_index", "split"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest {manifest_csv} missing required columns: {missing}")

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "val"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)
    return train_df, val_df, test_df


def build_augmentation_layer(seed: int = 42):
    """Build Keras training-only augmentation pipeline.

    Designed to preserve diagnostic lesion characteristics (spots, rust, mold, mosaic)
    while simulating realistic field lighting, orientation, and framing variations.
    """
    import tensorflow as tf

    layers = [
        tf.keras.layers.RandomFlip("horizontal_and_vertical", seed=seed),
        tf.keras.layers.RandomRotation(factor=0.10, fill_mode="reflect", seed=seed + 1),
        tf.keras.layers.RandomZoom(
            height_factor=(-0.12, 0.12),
            width_factor=(-0.12, 0.12),
            fill_mode="reflect",
            seed=seed + 2,
        ),
        tf.keras.layers.RandomTranslation(
            height_factor=0.06,
            width_factor=0.06,
            fill_mode="reflect",
            seed=seed + 3,
        ),
        tf.keras.layers.RandomContrast(factor=0.15, seed=seed + 4),
    ]
    return tf.keras.Sequential(layers, name="training_augmentation")


def _apply_mixup(images, labels, alpha: float = 0.2):
    """Optional MixUp batch augmentation for regularization experiments."""
    import tensorflow as tf

    batch_size = tf.shape(images)[0]
    gamma_1 = tf.random.gamma(shape=[batch_size], alpha=alpha)
    gamma_2 = tf.random.gamma(shape=[batch_size], alpha=alpha)
    lam = gamma_1 / (gamma_1 + gamma_2 + 1e-8)
    lam_img = tf.reshape(lam, [batch_size, 1, 1, 1])
    lam_lbl = tf.reshape(lam, [batch_size, 1])

    indices = tf.random.shuffle(tf.range(batch_size))
    mixed_images = lam_img * images + (1.0 - lam_img) * tf.gather(images, indices)
    mixed_labels = lam_lbl * labels + (1.0 - lam_lbl) * tf.gather(labels, indices)
    return mixed_images, mixed_labels


def create_tf_dataset(
    df: pd.DataFrame,
    num_classes: int,
    image_size: int = 224,
    batch_size: int = 32,
    training: bool = False,
    seed: int = 42,
    cache_in_memory: bool = False,
    use_mixup: bool = False,
    mixup_alpha: float = 0.2,
    label_smoothing_compat: bool = True,
):
    """Create an optimized tf.data.Dataset from a manifest split DataFrame.

    Preprocessing applies MobileNetV2 normalization EXACTLY ONCE:
      pixel in [0, 255] -> (pixel / 127.5) - 1.0  in [-1.0, 1.0].
    Augmentation runs ONLY when training=True.
    """
    import tensorflow as tf

    filepaths: List[str] = df["filepath"].astype(str).tolist()
    class_indices: List[int] = df["class_index"].astype(int).tolist()

    ds = tf.data.Dataset.from_tensor_slices((filepaths, class_indices))
    if training:
        ds = ds.shuffle(buffer_size=min(len(filepaths), 4096), seed=seed, reshuffle_each_iteration=True)

    def _decode_and_resize(path: tf.Tensor, label: tf.Tensor):
        raw_bytes = tf.io.read_file(path)
        img = tf.io.decode_image(raw_bytes, channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, [image_size, image_size], method="bilinear")
        img = tf.cast(img, tf.float32)  # [0.0, 255.0]
        if label_smoothing_compat:
            y = tf.one_hot(label, depth=num_classes, dtype=tf.float32)
        else:
            y = tf.cast(label, tf.int32)
        return img, y

    autotune = tf.data.AUTOTUNE
    ds = ds.map(_decode_and_resize, num_parallel_calls=autotune)
    if cache_in_memory:
        ds = ds.cache()

    if training:
        aug_layer = build_augmentation_layer(seed=seed)

        def _augment_and_preprocess(img: tf.Tensor, y: tf.Tensor):
            # Mild random crop & resize back (simulates framing variation)
            crop_scale = tf.random.uniform([], 0.88, 1.0, seed=seed + 10)
            crop_h = tf.cast(tf.cast(image_size, tf.float32) * crop_scale, tf.int32)
            crop_w = tf.cast(tf.cast(image_size, tf.float32) * crop_scale, tf.int32)
            img = tf.image.random_crop(img, size=[crop_h, crop_w, 3], seed=seed + 11)
            img = tf.image.resize(img, [image_size, image_size], method="bilinear")

            # Random brightness jitter in [0, 255] space
            img = tf.image.random_brightness(img, max_delta=20.0, seed=seed + 12)
            img = tf.clip_by_value(img, 0.0, 255.0)

            # Geometric + contrast augmentation
            img = aug_layer(tf.expand_dims(img, 0), training=True)[0]

            # Mild Gaussian noise (sensor noise simulation)
            noise = tf.random.normal(tf.shape(img), mean=0.0, stddev=3.0, seed=seed + 13)
            img = tf.clip_by_value(img + noise, 0.0, 255.0)

            # Single MobileNetV2 normalization: [0, 255] -> [-1.0, 1.0]
            img = (img / 127.5) - 1.0
            return img, y

        ds = ds.map(_augment_and_preprocess, num_parallel_calls=autotune)
    else:

        def _preprocess_only(img: tf.Tensor, y: tf.Tensor):
            img = (img / 127.5) - 1.0
            return img, y

        ds = ds.map(_preprocess_only, num_parallel_calls=autotune)

    ds = ds.batch(batch_size, drop_remainder=False)
    if training and use_mixup and label_smoothing_compat:
        ds = ds.map(
            lambda x, y: _apply_mixup(x, y, alpha=mixup_alpha),
            num_parallel_calls=autotune,
        )

    ds = ds.prefetch(autotune)
    return ds


def compute_balanced_class_weights(
    df: pd.DataFrame,
    num_classes: int,
    max_weight: float = 5.0,
) -> Dict[int, float]:
    """Compute clipped inverse-frequency class weights for imbalanced plant disease data."""
    counts = df["class_index"].value_counts().to_dict()
    total = float(len(df))
    weights: Dict[int, float] = {}
    for idx in range(num_classes):
        c = float(counts.get(idx, 1))
        w = total / (num_classes * c)
        weights[idx] = round(float(min(w, max_weight)), 4)
    return weights
