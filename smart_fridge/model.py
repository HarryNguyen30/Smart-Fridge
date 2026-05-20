"""ResNet50 checkpoint loading and single-image prediction."""

from __future__ import annotations

import os
from pathlib import Path

import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

DEFAULT_WEIGHT_NAMES = (
    "best_resnet50.pt",
    "adamw_final.pt",
    "sgd_final.pt",
)


def default_model_path() -> Path:
    env_path = os.environ.get("MODEL_PATH")
    if env_path:
        return Path(env_path).expanduser().resolve()

    root = Path(__file__).resolve().parent.parent
    for name in DEFAULT_WEIGHT_NAMES:
        candidate = root / name
        if candidate.is_file():
            return candidate
    return root / DEFAULT_WEIGHT_NAMES[0]


def load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def build_resnet50(num_classes: int) -> nn.Module:
    try:
        weights = models.ResNet50_Weights.IMAGENET1K_V1
        model = models.resnet50(weights=weights)
    except Exception:
        model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def state_dict_and_num_classes(checkpoint) -> tuple[dict | None, int]:
    if isinstance(checkpoint, nn.Module):
        if hasattr(checkpoint, "fc") and isinstance(checkpoint.fc, nn.Linear):
            return None, checkpoint.fc.out_features
        raise ValueError("Full model in file has no Linear fc layer.")

    if not isinstance(checkpoint, dict):
        raise ValueError(f"Unsupported checkpoint type: {type(checkpoint)}")

    if "model_state_dict" in checkpoint:
        weights = checkpoint["model_state_dict"]
    elif "state_dict" in checkpoint:
        weights = checkpoint["state_dict"]
    else:
        weights = checkpoint
        if "fc.weight" not in weights:
            raise ValueError("Dict checkpoint has no model weights (fc.weight missing).")

    num_classes = int(weights["fc.weight"].shape[0])
    return weights, num_classes


def load_resnet_from_checkpoint(
    checkpoint,
    weights: dict | None,
    num_classes: int,
    device: torch.device,
) -> nn.Module:
    if isinstance(checkpoint, nn.Module):
        model = checkpoint
    else:
        model = build_resnet50(num_classes)
        assert weights is not None
        model.load_state_dict(weights, strict=True)
        model.to(device)
    model.eval()
    return model


def class_names_and_indices(
    checkpoint_dict: dict, num_classes: int
) -> tuple[list[str], dict[str, int]]:
    names = checkpoint_dict.get("classes")
    name_to_index = checkpoint_dict.get("class_to_idx")

    if names is None:
        raise ValueError("Checkpoint missing 'classes' list.")

    names = list(names)
    if name_to_index is not None:
        return names, dict(name_to_index)
    return names, {name: i for i, name in enumerate(names)}


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )


class FoodClassifier:
    """Loads a trained checkpoint once and runs top-k predictions on PIL images."""

    def __init__(self, model_path: Path | str | None = None, device: torch.device | None = None):
        path = Path(model_path).expanduser().resolve() if model_path else default_model_path()
        if not path.is_file():
            raise FileNotFoundError(f"Model file not found: {path}")

        self.model_path = path
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        checkpoint = load_checkpoint(path, map_location=self.device)

        if isinstance(checkpoint, nn.Module):
            self.model = load_resnet_from_checkpoint(checkpoint, None, 0, self.device)
            num_classes = self.model.fc.out_features
            self.class_names = [str(i) for i in range(num_classes)]
            self.name_to_index = {name: i for i, name in enumerate(self.class_names)}
        else:
            weights, num_classes = state_dict_and_num_classes(checkpoint)
            self.model = load_resnet_from_checkpoint(checkpoint, weights, num_classes, self.device)
            self.class_names, self.name_to_index = class_names_and_indices(checkpoint, num_classes)

        self.transform = eval_transform()

    def predict_top_k(self, image: Image.Image, k: int = 5) -> dict[str, float]:
        if image.mode != "RGB":
            image = image.convert("RGB")

        batch = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(batch)
            probs = torch.softmax(logits, dim=1)[0]

        k = min(k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k)
        return {
            self.class_names[int(idx)]: float(prob)
            for prob, idx in zip(top_probs.tolist(), top_indices.tolist())
        }
