"""
Wrinkle/texture-aware image preprocessing for infant facial-expression experiments.

Expected project layout:
IDL_Project/
  Datasets_image/
    Need_to_attend_image_336/
    Not_Need_to_attend_image_476/
  image_model/
    preprocessing.py

Class mapping:
  0 = Need_to_attend (sad expression)
  1 = Not_Need_to_Attend (happy/normal expression)

This script enhances local contrast and subtle edges. It does NOT literally count
wrinkles, diagnose distress, or establish that wrinkles reliably indicate crying.
"""
from pathlib import Path
import csv
import random
import cv2
import numpy as np
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = PROJECT_ROOT / "Datasets_image"
OUTPUT_ROOT = Path(__file__).resolve().parent / "processed_data"
IMAGE_OUTPUT = OUTPUT_ROOT / "enhanced_images"
SEED = 42
VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_FOLDERS = [
    ("Need_to_attend_image_336", 0, "Need_to_attend"),
    ("Not_Need_to_attend_image_476", 1, "Not_Need_to_Attend"),
]

def enhance_texture(bgr_image):
    """Apply mild CLAHE and subtle edge overlay while preserving colour."""
    if bgr_image is None or bgr_image.size == 0:
        raise ValueError("Empty or unreadable image.")

    # Local contrast enhancement on luminance; colour information is retained.
    lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
    luminance, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    luminance = clahe.apply(luminance)
    enhanced = cv2.cvtColor(
        cv2.merge((luminance, a_channel, b_channel)), cv2.COLOR_LAB2BGR
    )

    # A subtle edge layer can expose fine texture, but may also emphasize noise.
    gray = cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, threshold1=35, threshold2=100)
    edge_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    enhanced = cv2.addWeighted(enhanced, 0.96, edge_bgr, 0.04, 0)
    return enhanced

def main():
    random.seed(SEED)
    np.random.seed(SEED)
    if not DATA_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATA_ROOT}\n"
            "Place Datasets_image beside image_model, using the two class folders "
            "listed in this script."
        )

    records = []
    IMAGE_OUTPUT.mkdir(parents=True, exist_ok=True)

    for folder_name, label, class_name in CLASS_FOLDERS:
        source_dir = DATA_ROOT / folder_name
        if not source_dir.exists():
            raise FileNotFoundError(f"Expected class folder not found: {source_dir}")

        files = sorted(
            p for p in source_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VALID_EXTENSIONS
        )
        if not files:
            raise ValueError(f"No supported images found in {source_dir}")

        class_output = IMAGE_OUTPUT / class_name
        class_output.mkdir(parents=True, exist_ok=True)
        print(f"{class_name}: found {len(files)} source images")

        for index, source_path in enumerate(files):
            image = cv2.imread(str(source_path))
            if image is None:
                print(f"Skipping unreadable image: {source_path}")
                continue
            enhanced = enhance_texture(image)
            # Stable filename avoids collisions when different folders share names.
            output_name = f"{source_path.stem}_{index:05d}.jpg"
            output_path = class_output / output_name
            if not cv2.imwrite(str(output_path), enhanced):
                print(f"Could not save enhanced image: {output_path}")
                continue
            records.append({
                "image_path": str(output_path.resolve()),
                "label": label,
                "class_name": class_name,
                "source_path": str(source_path.resolve()),
            })

    if len(records) < 10:
        raise ValueError(f"Only {len(records)} readable images found; check the dataset.")

    labels = [r["label"] for r in records]
    train_records, remainder = train_test_split(
        records, test_size=0.30, random_state=SEED, stratify=labels
    )
    remainder_labels = [r["label"] for r in remainder]
    val_records, test_records = train_test_split(
        remainder, test_size=0.50, random_state=SEED, stratify=remainder_labels
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    for split_name, split_records in (
        ("train", train_records), ("validation", val_records), ("test", test_records)
    ):
        csv_path = OUTPUT_ROOT / f"{split_name}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["image_path", "label", "class_name", "source_path"]
            )
            writer.writeheader()
            writer.writerows(split_records)
        print(f"{split_name}: {len(split_records)} images -> {csv_path}")

    print("\nPreprocessing complete.")
    print("Mapping: 0 = sad / Need_to_attend; 1 = happy-or-normal / Not_Need_to_Attend")
    print("Enhanced images and split CSVs are ready.")
    print("Important: inspect random samples from both classes before training.")

if __name__ == "__main__":
    main()
