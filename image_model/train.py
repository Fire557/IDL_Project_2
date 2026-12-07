"""Train a texture-aware transfer-learning classifier (MobileNetV2)."""
from pathlib import Path
import csv
import math
import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "processed_data"
MODEL_DIR = HERE / "saved_model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
SEED = 42
EPOCHS_HEAD = 20
AUTOTUNE = tf.data.AUTOTUNE

def read_split(name):
    csv_path = DATA_DIR / f"{name}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"{csv_path} not found. Run preprocessing.py first.")
    with csv_path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No records in {csv_path}")
    paths = [row["image_path"] for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.float32)
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} image paths are missing; rerun preprocessing.py.")
    return paths, labels

def load_image(path, label):
    image_bytes = tf.io.read_file(path)
    image = tf.io.decode_image(image_bytes, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.cast(image, tf.float32)
    # MobileNetV2 preprocessing maps pixels from [0,255] to [-1,1].
    image = tf.keras.applications.mobilenet_v2.preprocess_input(image)
    return image, tf.cast(label, tf.float32)

def make_dataset(paths, labels, training=False):
    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load_image, num_parallel_calls=AUTOTUNE)
    ds = ds.batch(BATCH_SIZE).prefetch(AUTOTUNE)
    return ds

def main():
    tf.keras.utils.set_random_seed(SEED)
    train_paths, y_train = read_split("train")
    val_paths, y_val = read_split("validation")

    train_ds = make_dataset(train_paths, y_train, training=True)
    val_ds = make_dataset(val_paths, y_val)

    classes = np.unique(y_train.astype(int))
    weights = compute_class_weight(
        class_weight="balanced", classes=classes, y=y_train.astype(int)
    )
    class_weights = {int(cls): float(weight) for cls, weight in zip(classes, weights)}
    print("=" * 60)
    print("WRINKLE/TEXTURE-AWARE INFANT EXPRESSION EXPERIMENT")
    print("=" * 60)
    print(f"Train: {len(train_paths)} | Validation: {len(val_paths)}")
    print("Class mapping: 0=Need_to_attend (sad), 1=Not_Need_to_Attend (happy/normal)")
    print(f"Class weights: {class_weights}")
    print("Using local-contrast/edge-enhanced images and MobileNetV2 transfer learning.")

    # Augmentation is performed in exactly one place (inside the model).
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.025),
        tf.keras.layers.RandomZoom(0.06),
        tf.keras.layers.RandomContrast(0.08),
    ], name="light_augmentation")

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3), include_top=False, weights="imagenet"
    )
    backbone.trainable = False

    inputs = tf.keras.Input(shape=(*IMG_SIZE, 3), name="image")
    x = augmentation(inputs)
    x = backbone(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.30)(x)
    x = tf.keras.layers.Dense(
        128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4)
    )(x)
    x = tf.keras.layers.Dropout(0.25)(x)
    outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="not_need_probability")(x)
    model = tf.keras.Model(inputs, outputs)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    model.summary()

    best_path = MODEL_DIR / "best_image_texture_mobilenetv2.keras"
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            str(best_path), monitor="val_loss", save_best_only=True, verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=5, restore_best_weights=True, verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.3, patience=2, min_lr=1e-6, verbose=1
        ),
    ]
    model.fit(
        train_ds, validation_data=val_ds, epochs=EPOCHS_HEAD,
        callbacks=callbacks, class_weight=class_weights, verbose=1
    )

    # Fine-tune only the last portion of the backbone at a low learning rate.
    print("\nFine-tuning the last 30 MobileNetV2 layers...")
    backbone.trainable = True
    for layer in backbone.layers[:-30]:
        layer.trainable = False
    # Keep BatchNorm statistics stable on this small dataset.
    for layer in backbone.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=[
            "accuracy",
            tf.keras.metrics.AUC(name="auc"),
            tf.keras.metrics.Precision(name="precision"),
            tf.keras.metrics.Recall(name="recall"),
        ],
    )
    model.fit(
        train_ds, validation_data=val_ds, epochs=10,
        callbacks=callbacks, class_weight=class_weights, verbose=1
    )

    # Save final current model; best checkpoint remains selected by validation loss.
    model.save(MODEL_DIR / "final_image_texture_mobilenetv2.keras")
    print("\nTraining complete.")
    print(f"Best validation-loss model: {best_path}")
    print("Run evaluate.py next. Do not use the test set to tune the model.")

if __name__ == "__main__":
    main()
