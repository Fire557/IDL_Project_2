from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score,
    ConfusionMatrixDisplay,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "audio_model" / "processed_data"
MODEL_PATH = PROJECT_ROOT / "audio_model" / "saved_model" / "best_lstm_mwp2.keras"
OUTPUT_DIR = PROJECT_ROOT / "audio_model" / "saved_model"
THRESHOLD = 0.5


def main():
    print("=" * 60)
    print("AUDIO MODEL - FINAL TEST EVALUATION")
    print("=" * 60)
    X_test = np.load(DATA_DIR / "X_test.npy")
    y_test = np.load(DATA_DIR / "y_test.npy")
    print("X_test:", X_test.shape)
    print("y_test:", y_test.shape)

    model = tf.keras.models.load_model(MODEL_PATH)
    y_prob = model.predict(X_test, verbose=1).ravel()
    y_pred = (y_prob >= THRESHOLD).astype(int)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_prob)

    print("\nTEST RESULTS")
    print(f"Accuracy  : {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print("\nCLASSIFICATION REPORT")
    print(classification_report(
        y_test, y_pred,
        target_names=["Need_to_attend", "Not_Need_to_Attend"],
        zero_division=0,
    ))

    cm = confusion_matrix(y_test, y_pred)
    print("CONFUSION MATRIX\n", cm)
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Need_to_attend", "Not_Need_to_Attend"],
    )
    disp.plot()
    plt.title("Audio LSTM - Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "audio_confusion_matrix.png", dpi=150)
    plt.show()

    plt.figure(figsize=(10, 5))
    plt.hist(y_prob[y_test == 0], bins=20, alpha=0.7, label="Need_to_attend")
    plt.hist(y_prob[y_test == 1], bins=20, alpha=0.7, label="Not_Need_to_Attend")
    plt.axvline(THRESHOLD, linestyle="--", label="Decision threshold")
    plt.xlabel("Predicted probability of Not_Need_to_Attend")
    plt.ylabel("Number of samples")
    plt.title("Audio LSTM - Prediction Probability Distribution")
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "audio_probability_distribution.png", dpi=150)
    plt.show()

    print("\nEvaluation complete.")


if __name__ == "__main__":
    main()
