# Vision Transformer for CIFAR-10 — Built From Scratch

> **No convolutions. No pretrained weights. Pure self-attention from patch to prediction.**

A from-scratch **Vision Transformer (ViT)** implemented in PyTorch and trained entirely on CIFAR-10. Achieves **89.63% test accuracy** using modern training techniques including MixUp/CutMix augmentation, Exponential Moving Average (EMA) weights, Stochastic Depth, and mixed-precision training.

---

## Results

| Metric | Value |
|---|---|
| **Test Accuracy** | **89.63%** |
| Parameters | 13.4M |
| Training Time | ~1h 43m |
| Epochs | 190 / 200 (early stopped) |
| Optimizer | AdamW + Warmup Cosine LR |

<p align="center">
  <img src="assets/train_val_accuracy.png" width="49%"/>
  <img src="assets/train_val_loss.png" width="49%"/>
</p>

---

## Per-Class Accuracy

| Class | Accuracy | | Class | Accuracy |
|---|---|---|---|---|
| Automobile | 95.70% | | Ship | 94.30% |
| Frog | 93.90% | | Truck | 93.30% |
| Horse | 92.80% | | Airplane | 92.50% |
| Bird | 88.00% | | Deer | 87.40% |
| Dog | 81.70% | | Cat | 76.70% |

Cat and dog are the hardest — expected, since they share similar textures and body shapes at CIFAR-10's 32×32 resolution.

<p align="center">
  <img src="assets/confusion_matrix.png" width="70%"/>
</p>

---

## Architecture

```
Input (3×32×32)
  → Patch Embedding   (4×4 patches → 64 tokens, d=384)
  → [CLS] token + Learned Positional Encoding
  → 7× Transformer Encoder Blocks
      Pre-LayerNorm → Multi-Head Self-Attention (12 heads)
      Pre-LayerNorm → Feed-Forward Network (GELU, 1536-dim)
      Stochastic Depth (drop path) per block
  → CLS token → Linear Head → 10 classes
```

**Key implementation details:**
- **Stochastic Depth** — randomly drops entire blocks during training, acts as a strong regularizer
- **EMA weights** — exponential moving average of parameters (decay=0.999) used at eval time for smoother, better-generalizing predictions
- **MixUp + CutMix** — applied randomly 50/50 per batch with soft label targets
- **RandAugment + Random Erasing** — on top of standard flips and crops
- **Mixed precision (AMP)** — automatic float16 on CUDA for ~2× throughput
- **No-decay param groups** — weight decay skipped for biases, LayerNorm, positional embeddings, and cls token
- **Label smoothing (ε=0.1)** — prevents overconfident predictions

---

## What the Model Sees During Training

<p align="center">
  <img src="assets/train_samples.png" width="70%"/>
</p>

---

## Correct & Misclassified Predictions

<p align="center">
  <img src="assets/correct_predictions.png" width="49%"/>
  <img src="assets/misclassified_predictions.png" width="49%"/>
</p>

---

## Quickstart

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO_NAME.git
cd YOUR_REPO_NAME
pip install -r requirements.txt
python train.py
```

CIFAR-10 (~170 MB) downloads automatically. All outputs are saved to `outputs/`.

---

## Project Structure

```
├── model.py          # ViT architecture (patch embed, attention, stochastic depth)
├── train.py          # Training loop, augmentation, EMA, plots, checkpointing
├── visualize.py      # Extra visualizations
├── requirements.txt
└── assets/           # Result plots embedded in this README
```

---

## References

- Dosovitskiy et al. (2020) — [An Image is Worth 16×16 Words](https://arxiv.org/abs/2010.11929)
- Vaswani et al. (2017) — [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

---

MIT License
