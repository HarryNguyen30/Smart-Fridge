#!/usr/bin/env python3
"""Gradio demo for the Smart Fridge food classifier."""

from __future__ import annotations

import os
from pathlib import Path

import gradio as gr

from smart_fridge.model import FoodClassifier, default_model_path

ROOT = Path(__file__).resolve().parent
EXAMPLE_DIR = ROOT / "docs" / "assets" / "examples"

_classifier: FoodClassifier | None = None


def get_classifier() -> FoodClassifier:
    global _classifier
    if _classifier is None:
        _classifier = FoodClassifier()
    return _classifier


def predict(image):
    if image is None:
        return {}
    return get_classifier().predict_top_k(image, k=5)


def example_paths() -> list[str]:
    if not EXAMPLE_DIR.is_dir():
        return []
    paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp"):
        paths.extend(str(p) for p in sorted(EXAMPLE_DIR.glob(ext)))
    return paths[:6]


def build_demo() -> gr.Blocks:
    examples = example_paths()
    description = (
        "Upload a photo of food from a fridge or pantry. "
        "A fine-tuned ResNet50 predicts one of **40 food classes**. "
        "First prediction after idle may take 10–20 seconds on free CPU hosting."
    )

    with gr.Blocks(title="Smart Fridge — Food Classifier") as demo:
        gr.Markdown("# Smart Fridge — Food Classifier")
        gr.Markdown(description)
        with gr.Row():
            image_in = gr.Image(type="pil", label="Food image")
            label_out = gr.Label(num_top_classes=5, label="Top predictions")
        image_in.change(fn=predict, inputs=image_in, outputs=label_out)
        if examples:
            gr.Examples(
                examples=examples,
                inputs=image_in,
                outputs=label_out,
                fn=predict,
                cache_examples=False,
            )
        else:
            gr.Markdown(
                "_Add sample images under `docs/assets/examples/` to enable built-in examples._"
            )
    return demo


if __name__ == "__main__":
    demo = build_demo()
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", "7860")),
    )
