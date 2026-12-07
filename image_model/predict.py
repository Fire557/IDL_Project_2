"""Predict one image using the same texture enhancement as preprocessing."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import tensorflow as tf
from preprocessing import enhance_texture

HERE = Path(__file__).resolve().parent
MODEL_PATH = HERE / "saved_model" / "best_image_texture_mobilenetv2.keras"
IMG_SIZE = (224, 224)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", help="Path to one infant-face image")
    parser.add_argument("--confidence-threshold", type=float, default=0.80,
                        help="Mark prediction uncertain below this confidence (default 0.80)")
    args = parser.parse_args()

    image_path = Path(args.image)
    if not image_path.exists():
        raise FileNotFoundError(image_path)
    if not 0.5 <= args.confidence_threshold <= 1.0:
        raise ValueError("--confidence-threshold must be between 0.5 and 1.0")
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Run train.py first.")

    bgr = cv2.imread(str(image_path))
    if bgr is None:
        raise ValueError(f"Could not read image: {image_path}")
    enhanced = enhance_texture(bgr)
    rgb = cv2.cvtColor(enhanced, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, IMG_SIZE)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(
        np.asarray(rgb, dtype=np.float32)
    )
    probability_class1 = float(
        tf.keras.models.load_model(MODEL_PATH).predict(x[None, ...], verbose=0)[0][0]
    )
    # Class 0 = sad / Need_to_attend; class 1 = happy-or-normal / Not_Need_to_Attend.
    predicted_class = 1 if probability_class1 >= 0.5 else 0
    confidence = probability_class1 if predicted_class == 1 else 1.0 - probability_class1
    names = {
        0: "Need_to_attend (sad-expression class)",
        1: "Not_Need_to_Attend (happy/normal-expression class)",
    }

    print(f"Predicted class: {names[predicted_class]}")
    print(f"Model confidence: {confidence:.2%}")
    print("Confidence status:", "ABOVE THRESHOLD" if confidence >= args.confidence_threshold else "UNCERTAIN")
    print("Caution: facial expression alone cannot determine an infant's actual care needs.")

if __name__ == "__main__":
    main()
