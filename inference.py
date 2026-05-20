#!/usr/bin/env python3
"""
Inference module for the COMP6380 SmartFridge project. This module run a trained ResNet50 on a food dataset and print accuracies.

How it works:
1. Load the trained model weights from a specified file.
2. Find images either in per-class subfolders or as flat files in the specified directory.
3. For each class, compare the model's top predictions to the true lable and print the accuracy.

Usage:
- To run inference on the default model weights:
    python inference.py <dataset_folder>
- To run inference on a specific model weight file:
    python inference.py <dataset_folder> --model <path/to/weights.pt>
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image

from smart_fridge.model import (
    class_names_and_indices,
    default_model_path,
    eval_transform,
    load_checkpoint,
    load_resnet_from_checkpoint,
    state_dict_and_num_classes,
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}

STEAM_ALIASES = {"carrotts": "Carrots"}

FLAT_FILENAME = re.compile(
    r"^(\d+)_([^_]+)_\d+.*\.(jpe?g|png|ppm|bmp|pgm|tiff?|webp)$",
    re.IGNORECASE,
)


def normalise_for_compare(text: str) -> str:
    return text.replace("_", "").replace(" ", "").replace("-", "").lower()


def stem_to_class_index(
    stem: str,
    class_names: list[str],
    name_to_index: dict[str, int],
) -> int | None:
    if not stem:
        return None

    stem = STEAM_ALIASES.get(stem.lower(), stem)
    step_cmp = normalise_for_compare(stem)

    for class_name in class_names:
        if class_name.lower() == stem.lower():
            return name_to_index[class_name]
        if normalise_for_compare(class_name) == step_cmp:
            return name_to_index[class_name]
    return None


def subfolder_to_class_index(
    folder_name: str,
    class_names: list[str],
    name_to_index: dict[str, int],
) -> int | None:
    if folder_name in name_to_index:
        return name_to_index[folder_name]

    parts = folder_name.split("_", 1)
    if len(parts) == 2 and parts[0].isdigit():
        stem = parts[1]
    else:
        stem = folder_name

    return stem_to_class_index(stem, class_names, name_to_index)


def is_image_file(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS


def parse_flat_filename(filename: str) -> tuple[str, str] | None:
    match = FLAT_FILENAME.match(filename)
    if not match:
        return None
    return match.group(1), match.group(2)


def list_images_in_subfolder(root: Path, folder_name: str) -> list[Path]:
    folder = root / folder_name
    if not folder.is_dir():
        return []
    return sorted(f for f in folder.iterdir() if is_image_file(f))


def flat_files_grouped_by_class(
    dataset_root: Path,
    class_names: list[str],
    name_to_index: dict[str, int],
) -> tuple[dict[int, list[Path]], dict[int, str]]:
    paths_for_class: dict[int, list[Path]] = defaultdict(list)
    row_title: dict[int, str] = {}

    for path in sorted(dataset_root.iterdir()):
        if not is_image_file(path) or path.name.startswith("."):
            continue

        parsed = parse_flat_filename(path.name)
        if parsed is None:
            continue

        number_prefix, stem = parsed
        class_index = stem_to_class_index(stem, class_names, name_to_index)
        if class_index is None:
            print(f"Warning: unknown class in filename {path.name!r}; skipping.", file=sys.stderr)
            continue

        paths_for_class[class_index].append(path)
        if class_index not in row_title:
            row_title[class_index] = f"{number_prefix}_{stem}"

    return dict(paths_for_class), row_title


def map_label_index_to_subfolder(
    dataset_root: Path, class_names: list[str], name_to_index: dict[str, int]
):
    label_to_subfolder: dict[int, str] = {}

    for entry in dataset_root.iterdir():
        if not entry.is_dir() or entry.name.startswith("."):
            continue

        class_index = subfolder_to_class_index(entry.name, class_names, name_to_index)
        if class_index is None:
            continue

        if class_index in label_to_subfolder and label_to_subfolder[class_index] != entry.name:
            print(
                f"Warning: class index {class_index} has two folders "
                f"({label_to_subfolder[class_index]!r} vs {entry.name!r}); keeping the first.",
                file=sys.stderr,
            )
            continue

        label_to_subfolder[class_index] = entry.name

    return label_to_subfolder


def count_images_in_mapped_subfolders(dataset_root: Path, label_to_subfolder: dict[int, str]) -> int:
    total = 0
    for folder_name in label_to_subfolder.values():
        total += len(list_images_in_subfolder(dataset_root, folder_name))
    return total


def choose_layout_and_collect_paths(
    dataset_root: Path,
    class_names: list[str],
    name_to_index: dict[str, int],
    num_classes: int,
) -> tuple[bool, dict[int, tuple[list[Path], str]]]:
    label_to_subfolder = map_label_index_to_subfolder(dataset_root, class_names, name_to_index)
    images_in_subfolders = count_images_in_mapped_subfolders(dataset_root, label_to_subfolder)

    flat_paths, flat_row_title = flat_files_grouped_by_class(dataset_root, class_names, name_to_index)
    images_flat = sum(len(paths) for paths in flat_paths.values())

    use_flat_layout = images_flat > 0 and images_in_subfolders == 0
    if use_flat_layout:
        print(
            "Note: images are in the dataset root (labels from filenames like 00_Class_001.jpg).",
            file=sys.stderr,
        )

    per_class: dict[int, tuple[list[Path], str]] = {}

    for class_index in range(num_classes):
        if use_flat_layout:
            paths = sorted(flat_paths.get(class_index, []))
            title = flat_row_title.get(class_index, class_names[class_index])
        else:
            sub = label_to_subfolder.get(class_index)
            if sub is not None:
                paths = list_images_in_subfolder(dataset_root, sub)
                title = sub
            else:
                paths = list_images_in_subfolder(dataset_root, class_names[class_index])
                title = class_names[class_index]

        per_class[class_index] = (paths, title)

    return use_flat_layout, per_class


def count_correct_predictions(
    model: nn.Module, image_paths: list[Path], true_index: int, tfm, device
) -> tuple[int, int]:
    if not image_paths:
        return 0, 0

    correct = 0
    with torch.inference_mode():
        for image_path in image_paths:
            try:
                image = Image.open(image_path).convert("RGB")
            except OSError:
                continue

            batch = tfm(image).unsqueeze(0).to(device)
            logits = model(batch)
            predicted = int(logits.argmax(dim=1).item())
            if predicted == true_index:
                correct += 1

    return len(image_paths), correct


def sort_key_for_report_row(row_title: str):
    if "_" in row_title and row_title.split("_", 1)[0].isdigit():
        return (0, int(row_title.split("_", 1)[0]), row_title)
    return (1, row_title)


def print_accuracy_table(dataset_path: str, rows: list[tuple[str, int, int, float]]) -> None:
    print(f"Dataset: {dataset_path}")
    print("Class Samples Correct Accuracy")
    for class_label, samples, correct, accuracy_percent in rows:
        print(f"{class_label} {samples} {correct} {accuracy_percent:.2f}%")

    per_class_accuracies = [row[3] for row in rows]
    if per_class_accuracies:
        mean_over_classes = sum(per_class_accuracies) / len(per_class_accuracies)
        print(f"Mean Class Acc: {mean_over_classes:.2f}%")
    else:
        print("Mean Class Acc: 0.00%")

    total_samples = sum(row[1] for row in rows)
    total_correct = sum(row[2] for row in rows)
    if total_samples:
        overall = 100.0 * total_correct / total_samples
        print(f"Overall Acc: {overall:.2f}%")
    else:
        print("Overall Acc: 0.00%")


def imagefolder_sorted_subfolders(dataset_root: Path) -> list[str]:
    return sorted(p.name for p in dataset_root.iterdir() if p.is_dir())


def main() -> int:
    parser = argparse.ArgumentParser(description="Food classifier: load model, score dataset, print accuracies.")
    parser.add_argument("dataset_folder", help="Dataset root (class subfolders and/or flat JPGs in root).")
    parser.add_argument("--model", default=str(default_model_path()), help="Path to .pt / .pth weights.")
    args = parser.parse_args()

    dataset_root = Path(args.dataset_folder).expanduser().resolve()
    model_path = Path(args.model).expanduser().resolve()

    if not dataset_root.is_dir():
        print(f"Error: dataset folder not found: {dataset_root}", file=sys.stderr)
        return 1
    if not model_path.is_file():
        print(f"Error: model file not found: {model_path}", file=sys.stderr)
        return 1

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = load_checkpoint(model_path, map_location=device)

    if isinstance(checkpoint, nn.Module):
        model = load_resnet_from_checkpoint(checkpoint, None, 0, device)
        num_classes = model.fc.out_features
        class_names = imagefolder_sorted_subfolders(dataset_root)
        name_to_index = {name: i for i, name in enumerate(class_names)}
        if len(class_names) != num_classes:
            print(
                f"Warning: {len(class_names)} subfolders but model has {num_classes} outputs; "
                "prefer saving 'classes' and 'class_to_idx' in the checkpoint.",
                file=sys.stderr,
            )
    else:
        weights, num_classes = state_dict_and_num_classes(checkpoint)
        model = load_resnet_from_checkpoint(checkpoint, weights, num_classes, device)
        class_names, name_to_index = class_names_and_indices(checkpoint, num_classes)

    tfm = eval_transform()
    _, per_class = choose_layout_and_collect_paths(
        dataset_root, class_names, name_to_index, num_classes
    )

    rows: list[tuple[str, int, int, float]] = []
    for class_index in range(num_classes):
        paths, row_title = per_class[class_index]
        samples, correct = count_correct_predictions(model, paths, class_index, tfm, device)
        accuracy = 100.0 * correct / samples if samples else 0.0
        rows.append((row_title, samples, correct, accuracy))

    rows.sort(key=lambda row: sort_key_for_report_row(row[0]))
    print_accuracy_table(args.dataset_folder, rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
