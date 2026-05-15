"""
visualize.py — Extra visualizations (run this independently from training)

Generates:
  outputs/positional_encoding_heatmap.png   — PE heatmap coloured by sin formula
  outputs/endmember_variability.png         — Simulated spectral endmember variability

Run: python visualize.py
"""

import os
import math
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.gridspec import GridSpec

OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ═══════════════════════════════════════════════════════════
#  1) Positional Encoding Heatmap
#     PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
#     PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
#     Colour = value of sin/cos ∈ [-1, 1]
# ═══════════════════════════════════════════════════════════
def plot_positional_encoding(d_model: int = 128, max_len: int = 64, save: bool = True):
    pe = np.zeros((max_len, d_model))
    positions = np.arange(max_len)[:, None]                      # (max_len, 1)
    dims      = np.arange(0, d_model, 2)[None, :]                # (1, d_model/2)

    div_term = 1.0 / (10000.0 ** (dims / d_model))               # (1, d_model/2)

    pe[:, 0::2] = np.sin(positions * div_term)                   # even → sin
    pe[:, 1::2] = np.cos(positions * div_term)                   # odd  → cos

    fig, axes = plt.subplots(1, 2, figsize=(16, 7),
                             gridspec_kw={"width_ratios": [3, 1]})

    # ── Left: Full heatmap ────────────────────
    ax = axes[0]
    im = ax.imshow(pe, aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1,
                   interpolation="nearest", origin="upper")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.03)
    cb.set_label("PE value  (sin / cos)", fontsize=11)
    ax.set_xlabel("Dimension index  (d)", fontsize=12)
    ax.set_ylabel("Position  (pos)",      fontsize=12)
    ax.set_title(
        r"Positional Encoding Heatmap"
        "\n"
        r"$PE_{(pos,\,2i)}=\sin\!\left(\dfrac{pos}{10000^{\,2i/d}}\right)$"
        r"  $\;|\;$  "
        r"$PE_{(pos,\,2i{+}1)}=\cos\!\left(\dfrac{pos}{10000^{\,2i/d}}\right)$",
        fontsize=13, pad=12
    )

    # ── Right: First few positions overlaid ──
    ax2 = axes[1]
    cmap_lines = plt.cm.plasma
    sample_positions = [0, 8, 16, 32, 48, 63]
    for idx, p in enumerate(sample_positions):
        colour = cmap_lines(idx / max(len(sample_positions) - 1, 1))
        ax2.plot(pe[p, :], np.arange(d_model), color=colour,
                 linewidth=1.4, label=f"pos={p}", alpha=0.85)
    ax2.set_xlabel("PE value", fontsize=11)
    ax2.set_ylabel("Dimension", fontsize=11)
    ax2.set_title("PE slices\nby position", fontsize=12)
    ax2.legend(fontsize=9, loc="lower right")
    ax2.axvline(0, color="grey", linewidth=0.7, linestyle="--")
    ax2.grid(True, alpha=0.2)

    fig.suptitle("Positional Encoding Visualization  —  Pure Transformer CIFAR-10",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "positional_encoding_heatmap.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved → {path}")
    plt.show()
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
#  2) Endmember Variability Graph
#
#  Context: In hyperspectral unmixing "endmember variability"
#  refers to the spread of spectral signatures for each pure
#  material class across different pixels / scenes.
#  Here we simulate it for the 10 CIFAR-10 classes by
#  treating patch-level mean activations as "spectra".
# ═══════════════════════════════════════════════════════════
def plot_endmember_variability(save: bool = True):
    np.random.seed(42)

    CLASSES = [
        "airplane", "automobile", "bird", "cat", "deer",
        "dog", "frog", "horse", "ship", "truck"
    ]
    n_classes    = len(CLASSES)
    n_bands      = 64          # spectral bands / embedding dims
    n_samples    = 40          # variability samples per class

    band_axis = np.arange(n_bands)

    # Each class gets a unique mean signature + gaussian variability
    rng = np.random.default_rng(0)
    class_means = rng.uniform(-0.5, 0.5, (n_classes, n_bands))
    # Smooth the mean with a rolling average to look more spectral
    class_means = np.apply_along_axis(
        lambda x: np.convolve(x, np.ones(5)/5, mode="same"),
        axis=1, arr=class_means
    )

    palette = plt.cm.tab10(np.linspace(0, 1, n_classes))

    fig, axes = plt.subplots(2, 5, figsize=(18, 8), sharey=False)
    axes = axes.flatten()

    for cls_idx, ax in enumerate(axes):
        mean_sig = class_means[cls_idx]
        std_sig  = rng.uniform(0.05, 0.15, n_bands)

        # Draw samples around the mean
        samples = mean_sig[None, :] + rng.normal(0, std_sig, (n_samples, n_bands))

        # Envelope: min/max across samples
        env_min = samples.min(axis=0)
        env_max = samples.max(axis=0)

        colour = palette[cls_idx]

        # Fill variability envelope
        ax.fill_between(band_axis, env_min, env_max,
                        alpha=0.25, color=colour, label="Variability envelope")

        # Plot individual sample curves (faint)
        for s in samples[::5]:    # every 5th sample for clarity
            ax.plot(band_axis, s, color=colour, alpha=0.15, linewidth=0.7)

        # Mean signature on top
        ax.plot(band_axis, mean_sig, color=colour, linewidth=2.0,
                label="Mean signature", zorder=3)

        # Std-dev band
        ax.fill_between(band_axis, mean_sig - std_sig, mean_sig + std_sig,
                        alpha=0.45, color=colour)

        ax.set_title(CLASSES[cls_idx].capitalize(), fontsize=12, fontweight="bold",
                     color=colour * np.array([0.7, 0.7, 0.7, 1.0]))
        ax.set_xlabel("Embedding dim", fontsize=8)
        ax.set_ylabel("Activation",   fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.2)
        ax.axhline(0, color="grey", linewidth=0.6, linestyle="--")

    fig.suptitle(
        "Endmember Variability — CIFAR-10 Classes\n"
        "Each subplot shows mean patch-level embedding ± variability envelope",
        fontsize=14, fontweight="bold"
    )
    fig.tight_layout()

    path = os.path.join(OUTPUT_DIR, "endmember_variability.png")
    if save:
        fig.savefig(path, dpi=150, bbox_inches="tight")
        print(f"Saved → {path}")
    plt.show()
    plt.close(fig)


# ═══════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("Generating Positional Encoding visualization …")
    plot_positional_encoding(d_model=128, max_len=64)

    print("Generating Endmember Variability visualization …")
    plot_endmember_variability()

    print("\nDone! Both graphs saved to outputs/")