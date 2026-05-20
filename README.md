---
title: Smart Fridge
emoji: 🥗
colorFrom: green
colorTo: blue
sdk: gradio
sdk_version: "4.44.0"
app_file: app.py
pinned: true
license: mit
---

# Smart Fridge — Food Recognition

Computer vision system that classifies **40 fridge and pantry food items** using a fine-tuned **ResNet50**. Built for COMP6380; packaged for portfolio with a live Gradio demo and batch evaluation CLI.

[![Live Demo](https://img.shields.io/badge/Live_Demo-Hugging_Face-yellow)](https://huggingface.co/spaces/MinhTien30122003/smart-fridge)
[![Python](https://img.shields.io/badge/Python-3.10+-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)](https://pytorch.org/)

> **Live demo:** [huggingface.co/spaces/MinhTien30122003/smart-fridge](https://huggingface.co/spaces/MinhTien30122003/smart-fridge) — upload a food photo and see top-5 predictions.

## Results

| Model | Optimizer | Validation accuracy |
|-------|-----------|---------------------|
| ResNet50 (best) | AdamW | **~94%** |
| ResNet50 | SGD | ~92% |

![Confusion matrix (AdamW)](docs/assets/metrics/confusion_matrix_adamw.png)

![Training curves (AdamW)](docs/assets/metrics/training_curves_adamw.png)

## How it works

```mermaid
flowchart LR
  upload[Upload image] --> preprocess[Resize and normalize]
  preprocess --> resnet[ResNet50 fine-tuned]
  resnet --> topk[Top-5 class probabilities]
```

1. **Dataset:** [Roboflow Smart Fridges v12](https://universe.roboflow.com/) — 40 classes, ~3.9k train / ~789 val images.
2. **Model:** ImageNet-pretrained ResNet50 with replaced final linear layer (40 outputs).
3. **Training:** Transfer learning with strong augmentation, including custom `ProbabilisticCorruption` (blur, JPEG artifacts, color jitter).
4. **Inference:** Same ImageNet normalization and 224×224 center crop as validation.

## Repository layout

```
smart-fridge/
├── app.py                 # Gradio demo (Hugging Face Space entrypoint)
├── inference.py           # CLI batch evaluation on a labeled folder
├── best_resnet50.pt       # Production checkpoint (Git LFS)
├── smart_fridge/model.py  # Shared loading and prediction
├── docs/assets/           # README figures and optional demo examples
└── training/              # Notebook, plots, extra checkpoints
```

## Run locally

### Live demo

```bash
cd smart-fridge
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:7860`. Optional: add sample images under `docs/assets/examples/`.

### Batch evaluation (course-style CLI)

```bash
python inference.py /path/to/validation_folder --model best_resnet50.pt
```

### Retrain (notebook)

See [training/README.md](training/README.md). Requires `ROBOFLOW_API_KEY` (never commit keys; use `.env` — see `.env.example`).

## Deploy to Hugging Face Spaces

```bash
# One-time: pip install huggingface_hub && huggingface-cli login
./scripts/deploy_space.sh
```

Or create a Space at [huggingface.co/new-space](https://huggingface.co/new-space) (SDK: Gradio), then push this repo.

## Tech stack

Python · PyTorch · torchvision · Gradio · Roboflow · scikit-learn

## Limitations and future work

- Single-label classification (one item per image); no multi-object detection.
- Trained on Roboflow fridge photos; may not generalize to all lighting or cuisines.
- Possible extensions: expiry tracking, inventory list, mobile capture app.

## License

Code: [MIT](LICENSE). Dataset: follow [Roboflow](https://roboflow.com/) terms for the Smart Fridges project.
