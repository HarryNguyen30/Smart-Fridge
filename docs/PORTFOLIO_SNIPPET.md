# Portfolio site snippet

Copy this block into your personal site or resume projects section.

---

## Smart Fridge — Food Recognition

**Links:** [Live Demo](https://huggingface.co/spaces/MinhTien30122003/smart-fridge) · [GitHub](https://github.com/HarryNguyen30/smart-fridge)

![Confusion matrix](../docs/assets/metrics/confusion_matrix_adamw.png)

- Built a **40-class** food image classifier for fridge inventory using **ResNet50** transfer learning on a Roboflow dataset (~3.9k training images).
- Reached **~94% validation accuracy** with AdamW; compared optimizers and augmentation strategies (custom corruption pipeline).
- Shipped an interactive **Gradio** demo on Hugging Face Spaces plus a batch **CLI** for per-class accuracy reporting.

**Stack:** Python, PyTorch, torchvision, Gradio, Roboflow

---

### HTML card (optional)

```html
<article class="project-card">
  <h3>Smart Fridge — Food Recognition</h3>
  <p>ResNet50 classifier for 40 fridge food classes (~94% val accuracy).</p>
  <p>
    <a href="https://huggingface.co/spaces/MinhTien30122003/smart-fridge">Live Demo</a>
    ·
    <a href="https://github.com/HarryNguyen30/smart-fridge">GitHub</a>
  </p>
</article>
```

Replace URLs if your Hugging Face username or GitHub repo name differs.
