"""A small byte-level GPT with rotary position embeddings.

The model is deliberately ordinary. `GPT.forward` is the no-cache reference
that every engine in this repo is tested against; the engines reuse the same
modules (`Block.qkv`, `Block.proj`, `Block.mlp`, ...) but supply their own
attention over a KV cache.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

EOS = 256
VOCAB_SIZE = 257  # 256 byte values + EOS


@dataclass(frozen=True)
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 256
    n_layer: int = 4
    n_head: int = 4
    max_position: int = 2048
    rope_base: float = 10_000.0

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_head


class Rotary(nn.Module):
    """Precomputed RoPE tables (half-split / GPT-NeoX layout)."""

    def __init__(self, head_dim: int, max_position: int, base: float):
        super().__init__()
        inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
        angles = torch.outer(torch.arange(max_position, dtype=torch.float64), inv_freq)
        self.register_buffer("cos", angles.cos().float(), persistent=False)
        self.register_buffer("sin", angles.sin().float(), persistent=False)

    def forward(self, x: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """x: [..., H, Dh]; positions: x.shape[:-2] (any leading shape)."""
        cos = self.cos[positions].unsqueeze(-2).to(x.dtype)
        sin = self.sin[positions].unsqueeze(-2).to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, 4 * d, bias=False)
        self.fc_out = nn.Linear(4 * d, d, bias=False)

    def mlp(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(F.gelu(self.fc(x)))


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig()):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.rotary = Rotary(cfg.head_dim, cfg.max_position, cfg.rope_base)
        self.apply(self._init)
        # GPT-2 style scaling of residual projections
        for blk in self.blocks:
            nn.init.normal_(blk.proj.weight, std=0.02 / (2 * cfg.n_layer) ** 0.5)
            nn.init.normal_(blk.fc_out.weight, std=0.02 / (2 * cfg.n_layer) ** 0.5)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def lm_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.ln_f(h) @ self.wte.weight.T  # tied embeddings

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Full causal forward with no cache. idx: [B, T] -> logits [B, T, V]."""
        B, T = idx.shape
        H, Dh = self.cfg.n_head, self.cfg.head_dim
        pos = torch.arange(T, device=idx.device)
        x = self.wte(idx)
        for blk in self.blocks:
            q, k, v = blk.qkv(blk.ln1(x)).view(B, T, 3, H, Dh).unbind(2)
            q, k = self.rotary(q, pos), self.rotary(k, pos)
            att = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True
            )
            x = x + blk.proj(att.transpose(1, 2).reshape(B, T, -1))
            x = x + blk.mlp(blk.ln2(x))
        return self.lm_head(x)


def load_model(path: str | None, dtype: torch.dtype = torch.float32, seed: int = 0) -> GPT:
    """Load a checkpoint written by scripts/train.py, or a seeded random init."""
    if path is None:
        torch.manual_seed(seed)
        return GPT().to(dtype).eval()
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict({k: v.float() for k, v in ckpt["model"].items()})
    return model.to(dtype).eval()
