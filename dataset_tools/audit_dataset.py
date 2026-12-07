#!/usr/bin/env python3
"""Read-only integrity and duplicate audit for the MIND repository datasets.

Run from the repository root:
    python dataset_tools/audit_dataset.py

Original files are never changed or deleted. Reports are written to
dataset_tools/reports/.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(__file__).resolve().parent / "reports"

AUDIO_CLASSES = {
    "Need_to_attend_1038": 0,
    "Not_Need_to_Attend_550": 1,
}
IMAGE_CLASSES = {
    "Need_to_attend_image_336": 0,
    "Not_Need_to_attend_image_476": 1,
}
AUDIO_EXTENSIONS = {".wav", ".ogg", ".mp3", ".flac", ".m4a"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_audio(path: Path) -> tuple[bool, str]:
    try:
        import soundfile as sf
        info = sf.info(str(path))
        if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
            return False, "empty_or_invalid_audio_metadata"
        # Decode all samples to catch truncated/corrupt media, not just headers.
        data, _ = sf.read(str(path), dtype="float32", always_2d=True)
        if data.size == 0:
            return False, "empty_audio"
        return True, ""
    except Exception as first_error:
        try:
            import librosa
            data, sr = librosa.load(str(path), sr=None, mono=False)
            if sr <= 0 or getattr(data, "size", 0) == 0:
                return False, "empty_or_invalid_audio"
            return True, ""
        except Exception as second_error:
            return False, f"audio_decode_failed: {type(second_error).__name__}: {second_error}; soundfile: {first_error}"


def validate_image(path: Path) -> tuple[bool, str]:
    try:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        # Reopen and force pixel decode; verify() alone checks structure only.
        with Image.open(path) as image:
            image.load()
            if image.width <= 0 or image.height <= 0:
                return False, "empty_image_dimensions"
        return True, ""
    except Exception as error:
        return False, f"image_decode_failed: {type(error).__name__}: {error}"


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    inventory: list[dict] = []
    unreadable: list[dict] = []
    hashes: dict[str, list[dict]] = defaultdict(list)

    for modality, class_map, extensions in (
        ("audio", AUDIO_CLASSES, AUDIO_EXTENSIONS),
        ("image", IMAGE_CLASSES, IMAGE_EXTENSIONS),
    ):
        for folder, label in class_map.items():
            class_dir = ROOT / ("Datasets_audio" if modality == "audio" else "Datasets_image") / folder
            if not class_dir.is_dir():
                unreadable.append({
                    "path": str(class_dir.relative_to(ROOT)),
                    "modality": modality,
                    "class_folder": folder,
                    "reason": "class_folder_missing",
                })
                continue

            for path in sorted(p for p in class_dir.rglob("*") if p.is_file() and p.suffix.lower() in extensions):
                rel = path.relative_to(ROOT).as_posix()
                try:
                    digest = sha256_file(path)
                    ok, reason = validate_audio(path) if modality == "audio" else validate_image(path)
                    row = {
                        "path": rel,
                        "modality": modality,
                        "class_folder": folder,
                        "label": label,
                        "bytes": path.stat().st_size,
                        "sha256": digest,
                        "readable": ok,
                        "error": reason,
                    }
                    inventory.append(row)
                    hashes[digest].append(row)
                    if not ok:
                        unreadable.append({
                            "path": rel,
                            "modality": modality,
                            "class_folder": folder,
                            "reason": reason,
                        })
                except Exception as error:
                    unreadable.append({
                        "path": rel,
                        "modality": modality,
                        "class_folder": folder,
                        "reason": f"file_read_failed: {type(error).__name__}: {error}",
                    })

    duplicate_groups = []
    cross_label_groups = []
    for digest, rows in hashes.items():
        if len(rows) < 2:
            continue
        group = {
            "sha256": digest,
            "modality": rows[0]["modality"],
            "labels": sorted({row["label"] for row in rows}),
            "paths": [row["path"] for row in rows],
            "readable": all(row["readable"] for row in rows),
        }
        duplicate_groups.append(group)
        if len(group["labels"]) > 1:
            cross_label_groups.append(group)

    summary = {
        "dataset_root": str(ROOT),
        "files_scanned": len(inventory),
        "readable_files": sum(bool(row["readable"]) for row in inventory),
        "unreadable_files": len(unreadable),
        "exact_duplicate_groups": len(duplicate_groups),
        "exact_duplicate_extra_files": sum(len(group["paths"]) - 1 for group in duplicate_groups),
        "cross_label_duplicate_groups": len(cross_label_groups),
        "class_summary": {},
        "safety_note": (
            "This is a file-integrity and byte-identical duplicate audit. "
            "It does not validate clinical labels, infant identity, or clinical suitability."
        ),
    }
    for modality, class_map in (("audio", AUDIO_CLASSES), ("image", IMAGE_CLASSES)):
        for folder, label in class_map.items():
            rows = [row for row in inventory if row["modality"] == modality and row["label"] == label]
            unique_hashes = {row["sha256"] for row in rows}
            summary["class_summary"][f"{modality}/{folder}"] = {
                "files": len(rows),
                "readable": sum(bool(row["readable"]) for row in rows),
                "unique_contents": len(unique_hashes),
                "duplicate_extra_files": len(rows) - len(unique_hashes),
            }

    write_csv(
        REPORT_DIR / "file_inventory.csv",
        inventory,
        ["path", "modality", "class_folder", "label", "bytes", "sha256", "readable", "error"],
    )
    write_csv(
        REPORT_DIR / "unreadable_files.csv",
        unreadable,
        ["path", "modality", "class_folder", "reason"],
    )
    write_csv(
        REPORT_DIR / "duplicate_groups.csv",
        [
            {
                "sha256": group["sha256"],
                "modality": group["modality"],
                "labels": "|".join(map(str, group["labels"])),
                "cross_label": len(group["labels"]) > 1,
                "readable": group["readable"],
                "paths": " | ".join(group["paths"]),
            }
            for group in duplicate_groups
        ],
        ["sha256", "modality", "labels", "cross_label", "readable", "paths"],
    )
    (REPORT_DIR / "audit_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print(f"\nReports written to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
