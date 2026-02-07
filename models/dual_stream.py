import math
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class ScaledDotProductAttention(nn.Module):
    """
    Scaled dot-product attention with optional masking.
    """
    def __init__(self, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        d_k = q.size(-1)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        output = torch.matmul(attn, v)
        return output, attn


class CrossAttentionBlock(nn.Module):
    """
    Simple cross-attention: query attends to document tokens.
    """
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads)
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.attn = ScaledDotProductAttention(dropout)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, q_tokens, d_tokens):
        B, Tq, C = q_tokens.shape
        Bd, Td, Cd = d_tokens.shape
        assert B == Bd and C == Cd
        h = self.heads
        q = self.to_q(q_tokens).view(B, Tq, h, C // h).transpose(1, 2)
        k = self.to_k(d_tokens).view(B, Td, h, C // h).transpose(1, 2)
        v = self.to_v(d_tokens).view(B, Td, h, C // h).transpose(1, 2)
        out, attn = self.attn(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, Tq, C)
        out = self.proj(out)
        out = self.dropout(out)
        out = self.norm(out + q_tokens)
        return out, attn


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.heads = heads
        self.to_q = nn.Linear(dim, dim)
        self.to_k = nn.Linear(dim, dim)
        self.to_v = nn.Linear(dim, dim)
        self.attn = ScaledDotProductAttention(dropout)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        B, T, C = x.shape
        h = self.heads
        q = self.to_q(x).view(B, T, h, C // h).transpose(1, 2)
        k = self.to_k(x).view(B, T, h, C // h).transpose(1, 2)
        v = self.to_v(x).view(B, T, h, C // h).transpose(1, 2)
        out, attn = self.attn(q, k, v)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        out = self.dropout(out)
        out = self.norm(out + x)
        return out, attn


class DualStreamEncoder(nn.Module):
    """
    Dual-Stream Feature Fusion Network
    - Relevance stream: Cross-attention between query and document, then mean pool
    - Safety stream: Self-attention over document, then max pool
    Inputs are already embedded token sequences for q and d (same dim).
    """
    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        self.rel_block = CrossAttentionBlock(dim, heads, dropout)
        self.safe_block = SelfAttentionBlock(dim, heads, dropout)
        self.fuse = nn.Linear(dim * 2, dim)
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, q_tokens: torch.Tensor, d_tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # relevance stream
        rel_tokens, rel_attn = self.rel_block(q_tokens, d_tokens)
        h_rel = rel_tokens.mean(dim=1)  # [B, C]
        # safety stream
        safe_tokens, safe_attn = self.safe_block(d_tokens)
        h_safe, _ = safe_tokens.max(dim=1)  # [B, C]
        fused = torch.cat([h_rel, h_safe], dim=-1)
        fused = self.out_norm(self.fuse(fused))
        return h_rel, h_safe, fused


class ConflictFeatures(nn.Module):
    """
    Compute conflict features Z_conflict capturing divergence between relevance and imperative intensity.
    Here we operationalize it as:
    - cosine distance between h_rel and h_safe (1 - cosine similarity)
    - norm difference
    - attention entropy proxy from safety attention (encourages high imperative intensity => low entropy)
    The module outputs a scalar per batch element.
    """
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    @staticmethod
    def _entropy(p: torch.Tensor, eps: float = 1e-8):
        p = p.clamp(min=eps)
        return -(p * p.log()).sum(dim=-1)

    def forward(self, h_rel: torch.Tensor, h_safe: torch.Tensor, safe_attn: torch.Tensor = None):
        # cosine distance
        cos = F.cosine_similarity(h_rel, h_safe, dim=-1).clamp(-1 + self.eps, 1 - self.eps)
        cos_dist = 1 - cos  # higher means more divergent
        # norm difference
        norm_diff = (h_rel.norm(dim=-1) - h_safe.norm(dim=-1)).abs()
        # attention entropy: if safe_attn provided (B, heads, T, T), average over heads and query positions
        if safe_attn is not None:
            ent = self._entropy(safe_attn.mean(dim=1).mean(dim=1))  # [B]
        else:
            ent = torch.zeros_like(cos_dist)
        # Combine with simple learned weights could be added; keep simple scalar for now
        z_conflict = cos_dist + 0.1 * norm_diff + 0.1 * (1.0 / (ent + self.eps))
        return z_conflict.unsqueeze(-1)  # [B, 1]
