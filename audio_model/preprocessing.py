import os
from pathlib import Path

import joblib
import librosa
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Project root: IDL_Project/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Datasets_audio"
OUTPUT_DIR = PROJECT_ROOT / "audio_model" / "processed_data"

SAMPLE_RATE = 16000
N_MELS = 64
TARGET_DURATION = 8.0
N_FFT = 1024
HOP_LENGTH = 512
RANDOM_STATE = 42

# Label 0 = Need_to_attend; label 1 = Not_Need_to_Attend
CLASS_MAPPING = {
    "need_to_attend_1038": 0,
    "not_need_to_attend_550": 1,
}
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def find_audio_files():
    audio_extensions = (".wav", ".mp3", ".flac", ".ogg", ".m4a")
    files, labels = [], []
    print("\nSearching for audio files...\n")

    for class_name, label in CLASS_MAPPING.items():
        class_path = DATASET_DIR / class_name
        if not class_path.exists():
            print(f"WARNING: Folder not found: {class_path}")
            continue

        class_count = 0
        for root, _, filenames in os.walk(class_path):
            for filename in filenames:
                if filename.lower().endswith(audio_extensions):
                    files.append(str(Path(root) / filename))
                    labels.append(label)
                    class_count += 1
        print(f"{class_name}: {class_count} audio files")

    return np.array(files), np.array(labels)


def load_and_preprocess_audio(filepath):
    try:
        audio, _ = librosa.load(filepath, sr=SAMPLE_RATE, mono=True)
        peak = np.max(np.abs(audio))
        if peak > 0:
            audio = audio / peak

        target_samples = int(SAMPLE_RATE * TARGET_DURATION)
        if len(audio) < target_samples:
            audio = np.pad(audio, (0, target_samples - len(audio)), mode="constant")
        else:
            audio = audio[:target_samples]
        return audio
    except Exception as e:
        print(f"Error loading {filepath}")
        print(e)
        return None


def extract_log_mel(audio):
    mel = librosa.feature.melspectrogram(
        y=audio,
        sr=SAMPLE_RATE,
        n_fft=N_FFT,
        hop_length=HOP_LENGTH,
        n_mels=N_MELS,
        power=2.0,
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    return log_mel.T.astype(np.float32)


def process_dataset(files, labels):
    features, valid_labels, valid_files = [], [], []
    print("\nExtracting Log-Mel features...\n")
    total = len(files)

    for i, (filepath, label) in enumerate(zip(files, labels)):
        audio = load_and_preprocess_audio(filepath)
        if audio is None:
            continue
        features.append(extract_log_mel(audio))
        valid_labels.append(label)
        valid_files.append(filepath)

        if (i + 1) % 100 == 0 or i == 0:
            print(f"Processed {i + 1}/{total}")

    return (
        np.asarray(features, dtype=np.float32),
        np.asarray(valid_labels),
        np.asarray(valid_files),
    )


def scale_features(X_train, X_val, X_test):
    print("\nScaling features...")
    n_train, time_steps, n_features = X_train.shape
    n_val, n_test = X_val.shape[0], X_test.shape[0]

    train_2d = X_train.reshape(-1, n_features)
    scaler = StandardScaler()
    scaler.fit(train_2d)

    X_train_scaled = scaler.transform(train_2d).reshape(n_train, time_steps, n_features)
    X_val_scaled = scaler.transform(X_val.reshape(-1, n_features)).reshape(n_val, time_steps, n_features)
    X_test_scaled = scaler.transform(X_test.reshape(-1, n_features)).reshape(n_test, time_steps, n_features)

    return (
        X_train_scaled.astype(np.float32),
        X_val_scaled.astype(np.float32),
        X_test_scaled.astype(np.float32),
        scaler,
    )


def main():
    print("=" * 60)
    print("LSTM MWP - AUDIO PREPROCESSING")
    print("=" * 60)
    print(f"Dataset path: {DATASET_DIR}")
    print(f"Output path : {OUTPUT_DIR}")

    files, labels = find_audio_files()
    print("\nTotal audio files found:", len(files))
    if len(files) == 0:
        print("\nERROR: No audio files found. Check DATASET_DIR and folder names.")
        return

    print("\nClass distribution:")
    for class_name, label in CLASS_MAPPING.items():
        print(f"{class_name}: {np.sum(labels == label)}")

    train_files, temp_files, train_labels, temp_labels = train_test_split(
        files, labels, test_size=0.30, random_state=RANDOM_STATE, stratify=labels
    )
    val_files, test_files, val_labels, test_labels = train_test_split(
        temp_files, temp_labels, test_size=0.50,
        random_state=RANDOM_STATE, stratify=temp_labels
    )

    print("\n" + "=" * 60)
    print("DATASET SPLIT")
    print("=" * 60)
    print(f"Train      : {len(train_files)}")
    print(f"Validation : {len(val_files)}")
    print(f"Test       : {len(test_files)}")

    print("\nTRAIN FEATURES")
    X_train, y_train, _ = process_dataset(train_files, train_labels)
    print("\nVALIDATION FEATURES")
    X_val, y_val, _ = process_dataset(val_files, val_labels)
    print("\nTEST FEATURES")
    X_test, y_test, _ = process_dataset(test_files, test_labels)

    print("\nRAW FEATURE SHAPES")
    print("X_train:", X_train.shape)
    print("X_val  :", X_val.shape)
    print("X_test :", X_test.shape)

    X_train, X_val, X_test, scaler = scale_features(X_train, X_val, X_test)

    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "X_val.npy", X_val)
    np.save(OUTPUT_DIR / "X_test.npy", X_test)
    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "y_val.npy", y_val)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)
    joblib.dump(scaler, OUTPUT_DIR / "scaler.pkl")
    np.save(OUTPUT_DIR / "train_files.npy", train_files)
    np.save(OUTPUT_DIR / "val_files.npy", val_files)
    np.save(OUTPUT_DIR / "test_files.npy", test_files)

    print("\nPREPROCESSING COMPLETE")
    print("X_train:", X_train.shape)
    print("X_val  :", X_val.shape)
    print("X_test :", X_test.shape)
    print("Saved files to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
