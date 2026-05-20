# Training artifacts

## Folder structure

- `notebooks/ResNet50_train.ipynb` — ResNet50 training notebook (Colab or local Jupyter).
- `models/` — extra checkpoints (gitignored; production weights live at repo root as `best_resnet50.pt`).
- `outputs/` — experiment plots from training runs.

## Requirements

```bash
pip install -r requirements.txt
```

Training-only extras: `numpy`, `matplotlib`, `scikit-learn`, `roboflow`, `jupyter` (see notebook cells).

## Roboflow API key

Set before running the dataset download cell:

```bash
export ROBOFLOW_API_KEY=your_key_here
```

If your key was ever committed to git, rotate it at [Roboflow API settings](https://app.roboflow.com/settings/api).

## How to run

**Colab (recommended):** upload the notebook, set `ROBOFLOW_API_KEY` in Colab Secrets, enable GPU runtime.

**Local:**

```bash
jupyter notebook training/notebooks/ResNet50_train.ipynb
```

Run cells from top to bottom.
