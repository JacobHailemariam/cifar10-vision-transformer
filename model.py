"""
model.py — Vision Transformer (ViT-Small/4) for CIFAR-10

Improvements over the previous version:
  - Convolutional patch stem (Conv → GELU → Conv → Conv) for stable small-data training
  - Stochastic Depth (DropPath) per block with linear schedule across depth
  - ViT-Small/4 sizing: d_model=384, heads=12, layers=7, mlp=1536
  - Pre-LN structure preserved; uses nn.MultiheadAttention directly
"""

import torch
import torch.nn as nn


# ─────────────────────────────────────────────
#  Stochastic Depth (DropPath)
# ─────────────────────────────────────────────
class DropPath(nn.Module):
    """
    Randomly drops the entire residual branch of a block during training.
    Each sample in the batch independently survives with prob (1 - drop_prob).
    Output is scaled by 1 / (1 - drop_prob) so expectation is preserved.
    """
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * mask


# ─────────────────────────────────────────────
#  Convolutional Patch Embedding (early conv stem)
# ─────────────────────────────────────────────
class ConvPatchEmbedding(nn.Module):
    """
    Three small conv layers that produce patch tokens.
    For img_size=32, patch_size=4 → 8x8 = 64 patches of dim d_model.

    Why this beats a single linear patch projection on small datasets:
    the conv stem gives the network locality + translation equivariance
    early on, which dramatically stabilises ViT training and improves
    final accuracy by 1–2% on CIFAR-10.
    """
    def __init__(self, img_size: int = 32, patch_size: int = 4,
                 in_channels: int = 3, d_model: int = 384):
        super().__init__()
        assert img_size % patch_size == 0
        assert patch_size in (2, 4, 8, 16), "patch_size must be a small power of 2"

        hidden = d_model // 2
        s1, s2 = 2, 2
        s3 = max(patch_size // (s1 * s2), 1)

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, hidden, kernel_size=3, stride=s1, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, hidden, kernel_size=3, stride=s2, padding=1),
            nn.GELU(),
            nn.Conv2d(hidden, d_model, kernel_size=3, stride=s3, padding=1),
        )

        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)                       # (B, d_model, H/p, W/p)
        x = x.flatten(2).transpose(1, 2)       # (B, num_patches, d_model)
        return x


# ─────────────────────────────────────────────
#  Transformer Block (Pre-LN, MHA + MLP, with DropPath)
# ─────────────────────────────────────────────
class TransformerBlock(nn.Module):
    """
    Pre-LN block:
        x = x + DropPath( Attn( LN(x) ) )
        x = x + DropPath( MLP ( LN(x) ) )
    """
    def __init__(self, d_model: int, num_heads: int, mlp_dim: int,
                 dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.mlp = nn.Sequential(
            nn.Linear(d_model, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, d_model),
            nn.Dropout(dropout),
        )

        self.drop_path1 = DropPath(drop_path)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + self.drop_path1(attn_out)

        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


# ─────────────────────────────────────────────
#  Vision Transformer
# ─────────────────────────────────────────────
class VisionTransformer(nn.Module):
    """
    ViT-Small/4 for CIFAR-10.
    Architecture:
        ConvStem → [CLS token] + learned PE → N × TransformerBlock(DropPath) → MLP head
    """
    def __init__(
        self,
        img_size:    int   = 32,
        patch_size:  int   = 4,
        in_channels: int   = 3,
        num_classes: int   = 10,
        d_model:     int   = 384,
        num_heads:   int   = 12,
        num_layers:  int   = 7,
        mlp_dim:     int   = 1536,
        dropout:     float = 0.1,
        drop_path_max: float = 0.1,
    ):
        super().__init__()
        self.patch_embed = ConvPatchEmbedding(img_size, patch_size, in_channels, d_model)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, d_model))
        self.pos_drop  = nn.Dropout(dropout)

        dpr = [x.item() for x in torch.linspace(0, drop_path_max, num_layers)]

        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, num_heads, mlp_dim,
                             dropout=dropout, drop_path=dpr[i])
            for i in range(num_layers)
        ])

        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, num_classes)

        self._init_weights()

    def _init_weights(self):
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @torch.jit.ignore
    def no_weight_decay(self):
        """Parameter names that should NOT receive weight decay."""
        return {"pos_embed", "cls_token"}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        x = self.patch_embed(x)
        cls = self.cls_token.expand(B, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.pos_drop(x + self.pos_embed)

        for block in self.blocks:
            x = block(x)

        x = self.norm(x)
        return self.head(x[:, 0])


if __name__ == "__main__":
    model = VisionTransformer()
    dummy = torch.randn(4, 3, 32, 32)
    out   = model(dummy)
    print(f"Output shape: {out.shape}")
    total = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total:,}")