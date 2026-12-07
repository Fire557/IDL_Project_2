from pathlib import Path

import joblib
import librosa
import numpy as np
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = PROJECT_ROOT / "audio_model" / "saved_model" / "best_lstm_mwp2.keras"
SCALER_PATH = PROJECT_ROOT / "audio_model" / "processed_data" / "scaler.pkl"

SAMPLE_RATE = 16000
N_MELS = 64
TARGET_DURATION = 8.0
N_FFT = 1024
HOP_LENGTH = 512
CONFIDENCE_THRESHOLD = 0.80

LABELS = {0: "Need_to_attend", 1: "Not_Need_to_Attend"}


def predict_audio(filepath, confidence_threshold=CONFIDENCE_THRESHOLD):
    """Predict one audio file using the same feature/scaler pipeline as training."""
    audio, _ = librosa.load(str(filepath), sr=SAMPLE_RATE, mono=True)
    if len(audio) == 0:
        raise ValueError("The uploaded audio contains no readable samples.")

    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak

    target_samples = int(SAMPLE_RATE * TARGET_DURATION)
    if len(audio) < target_samples:
        audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")
    else:
        audio = audio[:target_samples]

    mel = librosa.feature.melspectrogram(
        y=audio, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH,
        n_mels=N_MELS, power=2.0,
    )
    feature = librosa.power_to_db(mel, ref=np.max).T.astype(np.float32)

    scaler = joblib.load(SCALER_PATH)
    feature_scaled = scaler.transform(feature).astype(np.float32)
    model = tf.keras.models.load_model(MODEL_PATH)

    probability_class_1 = float(model.predict(feature_scaled[np.newaxis, ...], verbose=0).ravel()[0])
    predicted_id = 1 if probability_class_1 >= 0.5 else 0
    confidence = probability_class_1 if predicted_id == 1 else 1.0 - probability_class_1

    return {
        "predicted_class": LABELS[predicted_id],
        "class_id": predicted_id,
        "confidence": confidence,
        "confidence_percent": confidence * 100.0,
        "is_confident": confidence >= confidence_threshold,
        "probability_not_need_to_attend": probability_class_1,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Predict an audio file.")
    parser.add_argument("audio_path", help="Path to the audio file")
    parser.add_argument("--confidence", type=float, default=CONFIDENCE_THRESHOLD)
    args = parser.parse_args()
    print(predict_audio(args.audio_path, args.confidence))
