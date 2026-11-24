"""Block-paged KV storage and the PyTorch-level attention that reads it.

Layout is [layer, block, slot, head, head_dim], so one block of one layer is a
contiguous run of block_size * d_model values and a gather by block id is a
sequence of contiguous copies. There is no fused paged-attention kernel here:
blocks are gathered into a reusable workspace and handed to SDPA. That gather
is the main overhead a GPU kernel would not pay (see README).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from fanout.model import ModelConfig


class PagedKVCache:
    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype: torch.dtype = torch.float32):
        self.block_size = block_size
        self.num_blocks = num_blocks
        shape = (cfg.n_layer, num_blocks, block_size, cfg.n_head, cfg.head_dim)
        # Write every page now, at construction, so that timed steps don't pay
        # for first-touch page faults (torch.empty maps nothing until written).
        # The gather workspace can still be regrown, unfilled, by an oversized
        # gather (see gather).
        self.k = torch.empty(shape, dtype=dtype).fill_(0)
        self.v = torch.empty(shape, dtype=dtype).fill_(0)
        ws = (num_blocks, block_size, cfg.n_head, cfg.head_dim)
        self._ws_k = torch.empty(ws, dtype=dtype).fill_(0)
        self._ws_v = torch.empty(ws, dtype=dtype).fill_(0)

    def write(self, layer: int, slots: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        H, Dh = k.shape[-2:]
        self.k[layer].view(-1, H, Dh).index_copy_(0, slots, k)
        self.v[layer].view(-1, H, Dh).index_copy_(0, slots, v)

    def copy_block(self, src: int, dst: int) -> None:
        self.k[:, dst] = self.k[:, src]
        self.v[:, dst] = self.v[:, src]

    def gather(self, layer: int, block_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Copy the given blocks into the workspace; returns views [n, bs, H, Dh].

        The workspace is reused across layers and steps and was written at
        construction, so gathers don't keep allocating and faulting in new
        pages (it grows, unfilled, if one call gathers more blocks than the pool holds,
        which padding or blocks shared between sequences can cause).
        """
        n = block_ids.numel()
        if n > self._ws_k.shape[0]:
            self._ws_k = torch.empty((max(n, 2 * self._ws_k.shape[0]),) + self._ws_k.shape[1:], dtype=self.k.dtype)
            self._ws_v = torch.empty_like(self._ws_k)
        k, v = self._ws_k[:n], self._ws_v[:n]
        torch.index_select(self.k[layer], 0, block_ids, out=k)
        torch.index_select(self.v[layer], 0, block_ids, out=v)
        return k, v

    def bytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


def decode_attention(
    q: torch.Tensor, cache: PagedKVCache, layer: int, block_tables: torch.Tensor, ctx_lens: torch.Tensor
) -> torch.Tensor:
    """One query per sequence. q: [B, H, Dh]; block_tables: [B, max_blocks] (padded)."""
    B, nb = block_tables.shape
    H, Dh = q.shape[1:]
    S = nb * cache.block_size
    k, v = cache.gather(layer, block_tables.reshape(-1))
    k = k.view(B, S, H, Dh).transpose(1, 2)
    v = v.view(B, S, H, Dh).transpose(1, 2)
    mask = (torch.arange(S) < ctx_lens.unsqueeze(-1)).view(B, 1, 1, S)
    return F.scaled_dot_product_attention(q.unsqueeze(2), k, v, attn_mask=mask).squeeze(2)


def prefill_attention(
    q: torch.Tensor,
    k_new: torch.Tensor,
    v_new: torch.Tensor,
    start: int,
    cache: PagedKVCache,
    layer: int,
    block_ids: torch.Tensor,
) -> torch.Tensor:
    """A chunk of n consecutive tokens of one sequence starting at position `start`.

    When nothing precedes the chunk the new keys are all there is, so skip the
    gather. Otherwise the chunk's own K/V are already written to the cache and
    the whole context is read back through the block table.
    """
    n, H, Dh = q.shape
    qh = q.transpose(0, 1).unsqueeze(0)
    if start == 0:
        out = F.scaled_dot_product_attention(
            qh, k_new.transpose(0, 1).unsqueeze(0), v_new.transpose(0, 1).unsqueeze(0), is_causal=True
        )
        return out.squeeze(0).transpose(0, 1)
    k, v = cache.gather(layer, block_ids)
    S = block_ids.numel() * cache.block_size
    k = k.view(1, S, H, Dh).transpose(1, 2)
    v = v.view(1, S, H, Dh).transpose(1, 2)
    mask = torch.arange(S).unsqueeze(0) <= (start + torch.arange(n)).unsqueeze(1)
    out = F.scaled_dot_product_attention(qh, k, v, attn_mask=mask.view(1, 1, n, S))
    return out.squeeze(0).transpose(0, 1)
