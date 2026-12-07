#!/usr/bin/env python3
"""patch_regressor.py — HF-free PatchRegressor wrapper.

Generalization of the removed PatchLlamaRegressor inner class: a (B,48,35)
wave window is reshaped into 4 patches of 12x35 = 420 values, projected into
the encoder's hidden dimension, positional-embedded, passed to the encoder as
inputs_embeds, mean-pooled over the sequence, and regressed to a scalar
through hidden->256->1. Being HF-free, this class is fully testable on CPU
with any encoder that accepts (inputs_embeds, output_hidden_states).
"""
import torch
import torch.nn as nn


class PatchRegressor(nn.Module):
    def __init__(self, encoder, n_feat, hidden, seq_len=48, patch_size=12):
        super().__init__()
        self.seq_len = seq_len
        self.patch_size = patch_size
        self.n_patches = seq_len // patch_size
        self.patch_dim = patch_size * n_feat
        self.hidden = hidden
        self.proj = nn.Linear(self.patch_dim, hidden)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, hidden) * 0.02)
        self.norm = nn.LayerNorm(hidden)
        self.encoder = encoder
        self.head = nn.Sequential(
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x):
        B = x.shape[0]
        x = x.view(B, self.n_patches, self.patch_size, -1).reshape(
            B, self.n_patches, self.patch_dim)
        # Windows arrive fp32 from the DataLoader; match the projection dtype
        # (fp32 on the CPU path, bf16 when the CUDA trainer casts the wrapper).
        x = x.to(self.proj.weight.dtype)
        x = self.norm(self.proj(x) + self.pos_emb)
        out = self.encoder(inputs_embeds=x, output_hidden_states=True,
                           use_cache=False)
        # peft keeps kbit norm weights in fp32, so the backbone can return fp32
        # hidden states; align them with the head dtype (no-op on the CPU path).
        h = out.hidden_states[-1].mean(1).to(self.head[-1].weight.dtype)
        # fp32 output: targets arrive fp32 from the DataLoader, and torch>=2.8
        # rejects a mixed-dtype MSE backward. The cast node routes the gradient
        # back into the bf16 head, so training is unchanged numerically.
        return self.head(h).squeeze(-1).float()


class FakeEncoder(nn.Module):
    """Tiny synthetic encoder for CPU tests (Pipeline_libraries_test,
    smoke_test): accepts inputs_embeds and returns hidden states of the
    requested size, without any HF dependency."""

    def __init__(self, hidden=64, num_hidden_layers=2):
        super().__init__()
        self.hidden = hidden
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden), nn.GELU())
            for _ in range(num_hidden_layers)])
        self.final = nn.LayerNorm(hidden)

    def forward(self, inputs_embeds, output_hidden_states=False, use_cache=False, **kw):
        h = inputs_embeds
        states = [h]
        for b in self.blocks:
            h = h + b(h)
            states.append(h)
        h = self.final(h)
        return type("Out", (), {"hidden_states": states + [h]})()
