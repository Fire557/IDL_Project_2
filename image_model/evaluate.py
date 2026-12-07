"""Evaluate the saved texture-aware model on the held-out test split."""
from pathlib import Path
import csv
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report
)

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "processed_data"
MODEL_PATH = HERE / "saved_model" / "best_image_texture_mobilenetv2.keras"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

def load_test():
    csv_path = DATA_DIR / "test.csv"
    if not csv_path.exists():
        raise FileNotFoundError("test.csv not found. Run preprocessing.py first.")
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    paths = [row["image_path"] for row in rows]
    y = np.asarray([int(row["label"]) for row in rows], dtype=int)
    if not paths:
        raise ValueError("The test split is empty.")
    for path in paths:
        if not Path(path).exists():
            raise FileNotFoundError(f"Missing test image: {path}")
    return paths, y

def load_image(path, label):
    raw = tf.io.read_file(path)
    image = tf.io.decode_image(raw, channels=3, expand_animations=False)
    image.set_shape([None, None, 3])
    image = tf.image.resize(image, IMG_SIZE)
    image = tf.keras.applications.mobilenet_v2.preprocess_input(
        tf.cast(image, tf.float32)
    )
    return image, label

def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train.py first.")
    paths, y_true = load_test()
    ds = tf.data.Dataset.from_tensor_slices((paths, y_true.astype(np.float32)))
    ds = ds.map(load_image, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH_SIZE)
    model = tf.keras.models.load_model(MODEL_PATH)
    probabilities = model.predict(ds, verbose=1).ravel()
    y_pred = (probabilities >= 0.5).astype(int)

    print("\nTEST RESULTS (threshold=0.50)")
    print(f"Accuracy : {accuracy_score(y_true, y_pred):.4f}")
    print(f"Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"Recall   : {recall_score(y_true, y_pred, zero_division=0):.4f}")
    print(f"F1-score : {f1_score(y_true, y_pred, zero_division=0):.4f}")
    try:
        print(f"ROC-AUC  : {roc_auc_score(y_true, probabilities):.4f}")
    except ValueError:
        print("ROC-AUC  : undefined (test set contains only one class)")
    print("\nClass mapping: 0=Need_to_attend (sad), 1=Not_Need_to_Attend (happy/normal)")
    print("\nClassification report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1],
        target_names=["Need_to_attend (sad)", "Not_Need_to_Attend (happy/normal)"],
        zero_division=0
    ))
    print("Confusion matrix [rows=true, columns=predicted], labels=[0,1]:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

if __name__ == "__main__":
    main()
