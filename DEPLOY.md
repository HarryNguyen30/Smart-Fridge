# Deployment checklist

## 1. Rotate Roboflow API key

The old key was removed from the training notebook. If it was ever shared, rotate it at https://app.roboflow.com/settings/api and use `.env` / Colab Secrets.

## 2. Initialize Git (first time)

```bash
cd /Users/minhtiennguyen/smart-fridge
git init
git lfs install
git lfs track "*.pt"
git add .
git commit -m "Portfolio-ready Smart Fridge classifier with Gradio demo"
```

## 3. Push to GitHub

```bash
# Create repo: https://github.com/new?name=smart-fridge
git remote add origin https://github.com/HarryNguyen30/smart-fridge.git
git branch -M main
git push -u origin main
```

## 4. Hugging Face Space

```bash
pip install huggingface_hub
huggingface-cli login

# Create Space (Gradio) at https://huggingface.co/new-space
# Name: smart-fridge  |  Owner: MinhTien30122003

git remote add space https://huggingface.co/spaces/MinhTien30122003/smart-fridge
git push space main
```

Or run `./scripts/deploy_space.sh` after login.

## 5. Portfolio site

Project card added to `harrynguyen.github.io/index.html`. Commit and push that repo to update GitHub Pages.

## 6. Verify

- [ ] Gradio demo loads and returns top-5 labels
- [ ] `python inference.py <val_folder> --model best_resnet50.pt` runs
- [ ] No `api_key` strings in `git log -p`
