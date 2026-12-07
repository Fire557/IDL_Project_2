from pathlib import Path
import os
import uuid

import cv2
import joblib
import librosa
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

BASE_DIR = Path(__file__).resolve().parent
AUDIO_MODEL_PATH = BASE_DIR / "audio_model" / "saved_model" / "best_lstm_mwp2.keras"
AUDIO_SCALER_PATH = BASE_DIR / "audio_model" / "processed_data" / "scaler.pkl"
IMAGE_MODEL_PATH = BASE_DIR / "image_model" / "saved_model" / "best_image_texture_mobilenetv2.keras"

UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
MAX_UPLOAD_MB = 25
ALLOWED_AUDIO = {".wav", ".mp3", ".flac", ".ogg", ".m4a"}
ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CONFIDENCE_THRESHOLD = float(os.environ.get("CONFIDENCE_THRESHOLD", "0.80"))
if not 0.50 <= CONFIDENCE_THRESHOLD <= 0.99:
    CONFIDENCE_THRESHOLD = 0.80

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024

_audio_model = None
_audio_scaler = None
_image_model = None

def get_audio_model():
    global _audio_model, _audio_scaler
    if _audio_model is None:
        if not AUDIO_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Audio model not found: {AUDIO_MODEL_PATH}. "
                "Place best_lstm_mwp2.keras in audio_model/saved_model/."
            )
        if not AUDIO_SCALER_PATH.exists():
            raise FileNotFoundError(
                f"Audio scaler not found: {AUDIO_SCALER_PATH}. "
                "Run your existing audio preprocessing pipeline first."
            )
        _audio_model = tf.keras.models.load_model(AUDIO_MODEL_PATH)
        _audio_scaler = joblib.load(AUDIO_SCALER_PATH)
    return _audio_model, _audio_scaler

def get_image_model():
    global _image_model
    if _image_model is None:
        if not IMAGE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Image model not found: {IMAGE_MODEL_PATH}. "
                "Place best_image_texture_mobilenetv2.keras in image_model/saved_model/."
            )
        _image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH)
    return _image_model

def prepare_audio(file_path, scaler):
    """Inference preprocessing matching the project's described audio feature setup."""
    y, _ = librosa.load(str(file_path), sr=16000, mono=True)
    if y.size == 0:
        raise ValueError("The audio file appears to be empty or unreadable.")

    target_samples = 16000 * 8
    if len(y) > target_samples:
        y = y[:target_samples]
    elif len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)))

    peak = np.max(np.abs(y))
    if peak > 0:
        y = y / peak

    mel = librosa.feature.melspectrogram(
        y=y, sr=16000, n_fft=1024, hop_length=512, n_mels=64, power=2.0
    )
    log_mel = librosa.power_to_db(mel, ref=np.max).T

    # Match the saved model's expected sequence length.
    expected_steps = 251
    if log_mel.shape[0] < expected_steps:
        log_mel = np.pad(log_mel, ((0, expected_steps - log_mel.shape[0]), (0, 0)))
    elif log_mel.shape[0] > expected_steps:
        log_mel = log_mel[:expected_steps]

    transformed = scaler.transform(log_mel.reshape(-1, 64))
    features = transformed.reshape(log_mel.shape).astype(np.float32)
    return features[None, ...]

def enhance_texture(bgr):
    """Same CLAHE and subtle edge overlay used by the texture-aware image pipeline."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    l_channel = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l_channel)
    enhanced = cv2.cvtColor(
        cv2.merge((l_channel, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 100)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(enhanced, 0.96, edge_bgr, 0.04, 0)

def prepare_image(file_path):
    bgr = cv2.imread(str(file_path))
    if bgr is None:
        raise ValueError("The image could not be read. Try a JPG or PNG file.")
    enhanced = enhance_texture(bgr)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224))
    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.asarray(rgb, dtype=np.float32)
    )
    return x[None, ...]

def interpret_probability(probability_class1, kind):
    # Both models use class 0 = Need_to_attend and class 1 = Not_Need_to_Attend.
    predicted_class = 1 if probability_class1 >= 0.5 else 0
    confidence = probability_class1 if predicted_class == 1 else 1.0 - probability_class1

    if kind == "audio":
        labels = {0: "Need to attend", 1: "Not need to attend"}
        detail = {
            0: "Audio model predicts the Need_to_attend class.",
            1: "Audio model predicts the Not_Need_to_Attend class.",
        }
    else:
        labels = {
            0: "Sad-expression class",
            1: "Happy/normal-expression class",
        }
        detail = {
            0: "Image model predicts the sad-expression label (mapped to Need_to_attend in the dataset).",
            1: "Image model predicts the happy/normal-expression label (mapped to Not_Need_to_Attend in the dataset).",
        }

    is_confident = confidence >= CONFIDENCE_THRESHOLD
    return {
        "label": labels[predicted_class],
        "description": detail[predicted_class],
        "confidence": confidence * 100.0,
        "confident": is_confident,
        "status": "Above threshold" if is_confident else "Uncertain",
        "threshold": CONFIDENCE_THRESHOLD * 100.0,
    }

def save_upload(upload, allowed_extensions):
    if not upload or not upload.filename:
        raise ValueError("Both an audio file and an image file are required.")
    filename = secure_filename(upload.filename)
    extension = Path(filename).suffix.lower()
    if extension not in allowed_extensions:
        raise ValueError(f"Unsupported file type: {extension or 'unknown'}.")
    saved_path = UPLOAD_DIR / f"{uuid.uuid4().hex}_{filename}"
    upload.save(saved_path)
    return saved_path

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html", threshold=CONFIDENCE_THRESHOLD * 100.0)

@app.route("/predict", methods=["POST"])
def predict_both():
    audio_path = None
    image_path = None
    try:
        # Both files are required; neither model is run unless both uploads are present.
        audio_upload = request.files.get("audio_file")
        image_upload = request.files.get("image_file")
        if not audio_upload or not audio_upload.filename:
            raise ValueError("Please upload an audio file.")
        if not image_upload or not image_upload.filename:
            raise ValueError("Please upload an image file.")

        audio_path = save_upload(audio_upload, ALLOWED_AUDIO)
        image_path = save_upload(image_upload, ALLOWED_IMAGE)

        audio_model, scaler = get_audio_model()
        image_model = get_image_model()

        audio_features = prepare_audio(audio_path, scaler)
        image_batch = prepare_image(image_path)

        audio_probability = float(audio_model.predict(audio_features, verbose=0).reshape(-1)[0])
        image_probability = float(image_model.predict(image_batch, verbose=0).reshape(-1)[0])

        audio_result = interpret_probability(audio_probability, "audio")
        image_result = interpret_probability(image_probability, "image")
        return render_template(
            "index.html",
            threshold=CONFIDENCE_THRESHOLD * 100.0,
            audio_result=audio_result,
            image_result=image_result,
            audio_filename=audio_path.name,
            image_filename=image_path.name,
        )
    except Exception as exc:
        app.logger.exception("Combined prediction failed")
        return render_template(
            "index.html", threshold=CONFIDENCE_THRESHOLD * 100.0, error=str(exc)
        ), 400
    finally:
        # Delete both temporary uploads after inference.
        for path in (audio_path, image_path):
            if path and path.exists():
                try:
                    path.unlink()
                except OSError:
                    app.logger.warning("Could not delete temporary upload: %s", path)

@app.errorhandler(413)
def too_large(_error):
    return render_template(
        "index.html",
        threshold=CONFIDENCE_THRESHOLD * 100.0,
        error=f"Upload too large. Maximum combined request size is {MAX_UPLOAD_MB} MB.",
    ), 413

if __name__ == "__main__":
    print("IDL Project combined audio + image website")
    print(f"Confidence threshold: {CONFIDENCE_THRESHOLD:.0%}")
    print(f"Audio model expected at: {AUDIO_MODEL_PATH}")
    print(f"Audio scaler expected at: {AUDIO_SCALER_PATH}")
    print(f"Image model expected at: {IMAGE_MODEL_PATH}")
    app.run(host="127.0.0.1", port=5000, debug=False)
