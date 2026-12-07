from pathlib import Path

import numpy as np
import tensorflow as tf
from keras.models import Sequential
from keras.layers import Input, LSTM, Bidirectional, Dense, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "audio_model" / "processed_data"
MODEL_DIR = PROJECT_ROOT / "audio_model" / "saved_model"

BATCH_SIZE = 32
EPOCHS = 40
RANDOM_STATE = 42

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)
MODEL_DIR.mkdir(parents=True, exist_ok=True)


def main():
    print("=" * 60)
    print("LSTM MWP-2 - EXISTING AUDIO TRAINING PIPELINE")
    print("=" * 60)
    print("Loading data from:", DATA_DIR)

    X_train = np.load(DATA_DIR / "X_train.npy")
    y_train = np.load(DATA_DIR / "y_train.npy")
    X_val = np.load(DATA_DIR / "X_val.npy")
    y_val = np.load(DATA_DIR / "y_val.npy")

    print("\nDataset:")
    print("X_train:", X_train.shape)
    print("y_train:", y_train.shape)
    print("X_val  :", X_val.shape)
    print("y_val  :", y_val.shape)
    print("\nClass distribution:")
    print("Train Need_to_attend:", np.sum(y_train == 0))
    print("Train Not_Need_to_Attend:", np.sum(y_train == 1))
    print("Val Need_to_attend:", np.sum(y_val == 0))
    print("Val Not_Need_to_Attend:", np.sum(y_val == 1))

    time_steps, n_features = X_train.shape[1], X_train.shape[2]
    model = Sequential([
        Input(shape=(time_steps, n_features)),
        Bidirectional(LSTM(64, return_sequences=False)),
        Dropout(0.30),
        Dense(32, activation="relu"),
        Dropout(0.30),
        Dense(1, activation="sigmoid"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
        loss="binary_crossentropy",
        metrics=["accuracy", tf.keras.metrics.AUC(name="auc")],
    )
    model.summary()

    best_path = MODEL_DIR / "best_lstm_mwp2.keras"
    early_stopping = EarlyStopping(
        monitor="val_loss", patience=7, restore_best_weights=True, verbose=1
    )
    reduce_lr = ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=3, min_lr=1e-6, verbose=1
    )
    checkpoint = ModelCheckpoint(
        str(best_path), monitor="val_loss", save_best_only=True, verbose=1
    )

    # Balance both classes so the minority class is not ignored during training.
    class_counts = np.bincount(y_train.astype(int), minlength=2)
    if np.any(class_counts == 0):
        raise ValueError(f"Both classes are required; found counts: {class_counts.tolist()}")
    class_weights = {
        cls: float(len(y_train) / (2.0 * class_counts[cls])) for cls in (0, 1)
    }
    print("Class weights:", class_weights)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=[early_stopping, reduce_lr, checkpoint],
        class_weight=class_weights,
        verbose=1,
    )

    model.save(MODEL_DIR / "final_lstm_mwp2.keras")
    best_epoch = int(np.argmin(history.history["val_loss"]) + 1)

    print("\n" + "=" * 60)
    print("AUDIO TRAINING COMPLETE")
    print("=" * 60)
    print("Best validation-loss epoch:", best_epoch)
    print("Best validation loss:", float(min(history.history["val_loss"])))
    print("Best validation accuracy:", float(max(history.history["val_accuracy"])))
    print("Best validation AUC:", float(max(history.history["val_auc"])))
    print("Epochs trained:", len(history.history["loss"]))
    print("Best model saved at:", best_path)


if __name__ == "__main__":
    main()
