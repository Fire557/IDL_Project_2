"""Prepare leakage-reduced MIND datasets from the repository's raw media.

This script never edits or deletes Datasets_audio/ or Datasets_image/.
It validates media, removes byte-identical duplicates from the working set,
quarantines exact duplicates found under conflicting labels, creates
stratified train/validation/internal-test manifests, and augments TRAIN AUDIO
ONLY. Image augmentation remains in image_model/train.py and is therefore
also applied to training batches only.

Run from repository root:
    python dataset_tools/prepare_dataset.py

Important: no infant/session metadata is currently available to this script.
Splits are file-level and cannot guarantee infant-independent evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path

import cv2
import joblib
import librosa
import numpy as np
import soundfile as sf
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "dataset_tools" / "prepared"
AUDIO_OUT = ROOT / "audio_model" / "processed_data"
IMAGE_OUT = ROOT / "image_model" / "processed_data"
SEED = 42
SR = 16000
DURATION = 8
N_MELS = 64
N_FFT = 1024
HOP = 512
IMAGE_SIZE = (224, 224)

CLASSES = {
    "audio": [
        ("Need_to_attend_1038", 0),
        ("Not_Need_to_Attend_550", 1),
    ],
    "image": [
        ("Need_to_attend_image_336", 0),
        ("Not_Need_to_attend_image_476", 1),
    ],
}
EXTS = {
    "audio": {".wav", ".ogg", ".mp3", ".flac", ".m4a"},
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".webp"},
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_audio(path: Path) -> np.ndarray:
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    if y.size == 0 or not np.all(np.isfinite(y)):
        raise ValueError("empty_or_non_finite_audio")
    target = SR * DURATION
    y = y[:target] if len(y) >= target else np.pad(y, (0, target - len(y)))
    peak = float(np.max(np.abs(y)))
    if peak > 0:
        y = y / peak
    return y.astype(np.float32)


def validate_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise ValueError("unreadable_image")
    if image.shape[0] < 16 or image.shape[1] < 16:
        raise ValueError("image_dimensions_too_small")
    return image


def enhance_texture(image: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(l)
    enhanced = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 100)
    return cv2.addWeighted(
        enhanced, 0.96, cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR), 0.04, 0
    )


def augment_audio(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Conservative waveform augmentation; no pitch/time semantics changed."""
    x = y.copy()
    # Small circular shift with zero-filled boundary (up to 120 ms).
    shift = int(rng.integers(-int(0.12 * SR), int(0.12 * SR) + 1))
    if shift > 0:
        x = np.pad(x[:-shift], (shift, 0))
    elif shift < 0:
        x = np.pad(x[-shift:], (0, -shift))
    # Mild gain change.
    x *= float(rng.uniform(0.90, 1.10))
    # Low-level additive noise at approximately 28-35 dB SNR.
    rms = float(np.sqrt(np.mean(x * x)) + 1e-8)
    snr_db = float(rng.uniform(28.0, 35.0))
    noise_rms = rms / (10 ** (snr_db / 20.0))
    x += rng.normal(0.0, noise_rms, size=x.shape).astype(np.float32)
    return np.clip(x, -1.0, 1.0).astype(np.float32)


def log_mel(y: np.ndarray) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y, sr=SR, n_fft=N_FFT, hop_length=HOP,
        n_mels=N_MELS, power=2.0,
    )
    return librosa.power_to_db(mel, ref=np.max).T.astype(np.float32)


def split_records(records: list[dict]) -> dict[str, list[dict]]:
    labels = [r["label"] for r in records]
    train, rest = train_test_split(
        records, test_size=0.30, random_state=SEED, stratify=labels
    )
    rest_labels = [r["label"] for r in rest]
    val, test = train_test_split(
        rest, test_size=0.50, random_state=SEED, stratify=rest_labels
    )
    return {"train": train, "validation": val, "test": test}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = sorted({key for row in rows for key in row})
    if not fields:
        fields = ["path", "label", "class_folder", "source_path", "sha256"]
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect(modality: str) -> tuple[list[dict], list[dict], list[dict]]:
    base = ROOT / ("Datasets_audio" if modality == "audio" else "Datasets_image")
    candidates = []
    rejected = []
    for folder, label in CLASSES[modality]:
        source_dir = base / folder
        if not source_dir.is_dir():
            rejected.append({"path": str(source_dir), "reason": "missing_class_folder"})
            continue
        for path in sorted(p for p in source_dir.rglob("*")
                           if p.is_file() and p.suffix.lower() in EXTS[modality]):
            try:
                sha = digest(path)
                # Decode now, so corrupt media is not allowed into a split.
                if modality == "audio":
                    load_audio(path)
                else:
                    validate_image(path)
                candidates.append({
                    "source": path,
                    "source_path": path.relative_to(ROOT).as_posix(),
                    "label": label,
                    "class_folder": folder,
                    "sha256": sha,
                    "modality": modality,
                })
            except Exception as exc:
                rejected.append({
                    "path": path.relative_to(ROOT).as_posix(),
                    "reason": f"{type(exc).__name__}: {exc}",
                })

    by_hash = defaultdict(list)
    for row in candidates:
        by_hash[row["sha256"]].append(row)

    accepted = []
    duplicates = []
    conflicts = []
    for sha, group in by_hash.items():
        labels = {r["label"] for r in group}
        if len(labels) > 1:
            conflicts.extend({
                "sha256": sha,
                "label": r["label"],
                "path": r["source_path"],
                "reason": "exact_content_present_in_both_classes",
            } for r in group)
        else:
            # Retain one deterministic representative; list all extra paths.
            accepted.append(group[0])
            for extra in group[1:]:
                duplicates.append({
                    "sha256": sha,
                    "kept_path": group[0]["source_path"],
                    "excluded_path": extra["source_path"],
                    "reason": "exact_duplicate_within_class",
                })
    return accepted, rejected, duplicates + conflicts


def prepare_audio(records: list[dict], splits: dict[str, list[dict]]) -> dict:
    rng = np.random.default_rng(SEED)
    X, y = {}, {}
    manifest = []
    for split, rows in splits.items():
        features, labels = [], []
        for row in rows:
            original = load_audio(row["source"])
            features.append(log_mel(original))
            labels.append(row["label"])
            manifest.append({
                "split": split, "path": row["source_path"],
                "label": row["label"], "sha256": row["sha256"],
                "augmented": False,
            })
            if split == "train":
                augmented = augment_audio(original, rng)
                features.append(log_mel(augmented))
                labels.append(row["label"])
                manifest.append({
                    "split": split, "path": row["source_path"],
                    "label": row["label"], "sha256": row["sha256"],
                    "augmented": True,
                })
        X[split] = np.asarray(features, dtype=np.float32)
        y[split] = np.asarray(labels, dtype=np.int64)

    # Fit scaler on training data only. Apply unchanged to validation/test.
    n, steps, dims = X["train"].shape
    scaler = StandardScaler().fit(X["train"].reshape(-1, dims))
    for split in X:
        count = X[split].shape[0]
        X[split] = scaler.transform(X[split].reshape(-1, dims)).reshape(
            count, steps, dims
        ).astype(np.float32)
        np.save(AUDIO_OUT / f"X_{split}.npy", X[split])
        np.save(AUDIO_OUT / f"y_{split}.npy", y[split])
        # Keep the legacy trainer's expected val filenames.
        if split == "validation":
            np.save(AUDIO_OUT / "X_val.npy", X[split])
            np.save(AUDIO_OUT / "y_val.npy", y[split])
    joblib.dump(scaler, AUDIO_OUT / "scaler.pkl")
    write_csv(AUDIO_OUT / "manifest.csv", manifest)
    return {
        split: {
            "samples": int(len(y[split])),
            "class_0": int(np.sum(y[split] == 0)),
            "class_1": int(np.sum(y[split] == 1)),
            "shape": list(X[split].shape),
        } for split in X
    }


def prepare_images(records: list[dict], splits: dict[str, list[dict]]) -> dict:
    manifest = []
    for split, rows in splits.items():
        for index, row in enumerate(rows):
            image = enhance_texture(validate_image(row["source"]))
            out_dir = IMAGE_OUT / "enhanced_images" / split / row["class_folder"]
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{row['sha256'][:16]}_{index:05d}.jpg"
            if not cv2.imwrite(str(out_path), image):
                raise IOError(f"could_not_write_image: {out_path}")
            manifest.append({
                "path": str(out_path.resolve()),
                "label": row["label"],
                "class_folder": row["class_folder"],
                "source_path": row["source_path"],
                "sha256": row["sha256"],
            })
    for split in ("train", "validation", "test"):
        rows = [r for r in manifest if str(Path(r["path"])).split("/")[-3] == split]
        # Explicit split path selection avoids relying on filename ordering.
        rows = []
        for p in (IMAGE_OUT / "enhanced_images" / split).rglob("*.jpg"):
            source = next((r for r in manifest if r["path"] == str(p.resolve())), None)
            if source:
                rows.append(source)
        with (IMAGE_OUT / f"{split}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_path", "label", "class_name", "source_path"]
            )
            writer.writeheader()
            writer.writerows([{
                "image_path": row["path"],
                "label": row["label"],
                "class_name": row["class_folder"],
                "source_path": row["source_path"],
            } for row in rows])

    return {
        split: sum(1 for r in manifest if f"/{split}/" in r["path"])
        for split in ("train", "validation", "test")
    }


def main() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    AUDIO_OUT.mkdir(parents=True, exist_ok=True)
    IMAGE_OUT.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": SEED,
        "note": (
            "The source corpus is the repository's training data. The test split "
            "is an internal holdout derived from that corpus, not an independent "
            "external or clinical test. File-level splitting is used because "
            "infant/session identifiers are not supplied in the repository."
        ),
        "modalities": {},
        "rejected_media": [],
        "duplicate_and_conflict_exclusions": [],
    }

    for modality in ("audio", "image"):
        records, rejected, exclusions = collect(modality)
        summary["rejected_media"].extend(
            [{"modality": modality, **r} for r in rejected]
        )
        summary["duplicate_and_conflict_exclusions"].extend(
            [{"modality": modality, **r} for r in exclusions]
        )
        if len({r["label"] for r in records}) < 2:
            raise RuntimeError(f"{modality}: fewer than two usable classes remain")
        splits = split_records(records)
        if modality == "audio":
            split_stats = prepare_audio(records, splits)
        else:
            split_stats = prepare_images(records, splits)
        summary["modalities"][modality] = {
            "usable_unique_files": len(records),
            "split_files": {k: len(v) for k, v in splits.items()},
            "prepared_split_stats": split_stats,
        }
        for split, rows in splits.items():
            write_csv(
                OUT / modality / f"{split}_source_manifest.csv",
                [{
                    "path": r["source_path"], "label": r["label"],
                    "class_folder": r["class_folder"],
                    "source_path": r["source_path"], "sha256": r["sha256"],
                } for r in rows],
            )

    summary["excluded_media_count"] = len(summary["rejected_media"])
    summary["duplicate_or_conflict_path_count"] = len(
        summary["duplicate_and_conflict_exclusions"]
    )
    summary["cross_label_conflict_count"] = sum(
        1 for r in summary["duplicate_and_conflict_exclusions"]
        if r.get("reason") == "exact_content_present_in_both_classes"
    )
    (OUT / "preparation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    with (OUT / "excluded_files.csv").open("w", newline="", encoding="utf-8") as f:
        rows = summary["rejected_media"] + summary["duplicate_and_conflict_exclusions"]
        fields = sorted({key for row in rows for key in row}) or ["path", "reason"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
