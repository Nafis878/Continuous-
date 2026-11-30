"""
Deep sequence models for the Continuous RUL Benchmark (CRB).

All networks map windows (B, T, F) -> RUL (B,) in standardized units and are
trained by one shared trainer (``DeepRUL``) so every architecture gets the same
optimizer, early stopping, target scaling and evaluation.

Baselines:  LSTM, BiLSTM-Attn, CNN1D, CNN-LSTM, TCN, Transformer
Published RUL models (re-implemented, shared trainer):
            DAST    - dual-aspect self-attention Transformer (Zhang, Song & Li, IEEE TIM 2022)
            STAR    - two-stage attention hierarchical Transformer (Fan, Li & Chang, Sensors 2024)
            TSMixer - all-MLP time-series mixer (Chen et al., TMLR 2023), best model of CruiseBench
Proposed:   CATT  - Condition-Aware TCN-Transformer (architecture)
            TCT   - Trajectory-Consistent Training (method):
                      * consistency loss: predictions on two windows of the same
                        unit, d cycles apart, must differ like the true RUL
                        (by d, or 0 while capped)
                      * asymmetric loss: late predictions (pred > true) cost more,
                        matching the PHM score
                      * causal trajectory smoothing at inference, strength tuned
                        on validation only
"""

from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #


class CausalConv1d(nn.Module):
    def __init__(self, cin: int, cout: int, kernel: int, dilation: int):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv = nn.Conv1d(cin, cout, kernel, dilation=dilation)

    def forward(self, x):  # (B, C, T)
        return self.conv(F.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    """Residual block of two dilated causal convolutions."""

    def __init__(self, cin: int, cout: int, kernel: int, dilation: int, dropout: float):
        super().__init__()
        self.c1 = CausalConv1d(cin, cout, kernel, dilation)
        self.c2 = CausalConv1d(cout, cout, kernel, dilation)
        self.n1 = nn.GroupNorm(1, cout)
        self.n2 = nn.GroupNorm(1, cout)
        self.drop = nn.Dropout(dropout)
        self.down = nn.Conv1d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x):
        h = self.drop(F.gelu(self.n1(self.c1(x))))
        h = self.drop(F.gelu(self.n2(self.c2(h))))
        return F.gelu(h + self.down(x))


class AttentionPool(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.score = nn.Linear(d, 1)

    def forward(self, h):  # (B, T, D) -> (B, D)
        w = torch.softmax(self.score(h).squeeze(-1), dim=1)
        return (w.unsqueeze(-1) * h).sum(dim=1)


def _transformer(d_model: int, heads: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model, heads, dim_feedforward=4 * d_model, dropout=dropout,
        batch_first=True, norm_first=True, activation="gelu",
    )
    return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)


# --------------------------------------------------------------------------- #
# Baseline networks
# --------------------------------------------------------------------------- #


class LSTMNet(nn.Module):
    def __init__(self, n_features, seq_len, hidden=64, layers=2, dropout=0.2,
                 bidirectional=False, attention=False, **_):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True,
                            dropout=dropout if layers > 1 else 0.0, bidirectional=bidirectional)
        d = hidden * (2 if bidirectional else 1)
        self.pool = AttentionPool(d) if attention else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d, 1))

    def forward(self, x):
        h, _ = self.lstm(x)
        z = self.pool(h) if self.pool is not None else h[:, -1]
        return self.head(z).squeeze(-1)


class CNN1DNet(nn.Module):
    """Deep 1D-CNN over time (in the spirit of Li et al., 2018)."""

    def __init__(self, n_features, seq_len, channels=32, kernel=9, layers=4, dropout=0.2, **_):
        super().__init__()
        blocks, c = [], n_features
        for _ in range(layers):
            blocks += [nn.Conv1d(c, channels, kernel, padding=kernel // 2),
                       nn.BatchNorm1d(channels), nn.ReLU()]
            c = channels
        self.conv = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(channels * seq_len, 100), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(100, 1))

    def forward(self, x):
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


class CNNLSTMNet(nn.Module):
    def __init__(self, n_features, seq_len, channels=64, kernel=5, hidden=64, dropout=0.2, **_):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_features, channels, kernel, padding=kernel // 2), nn.BatchNorm1d(channels), nn.ReLU(),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2), nn.BatchNorm1d(channels), nn.ReLU(),
        )
        self.lstm = nn.LSTM(channels, hidden, 1, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.lstm(h)
        return self.head(h[:, -1]).squeeze(-1)


class TCNNet(nn.Module):
    def __init__(self, n_features, seq_len, channels=64, kernel=3, dilations=(1, 2, 4, 8), dropout=0.1, **_):
        super().__init__()
        blocks, c = [], n_features
        for d in dilations:
            blocks.append(TCNBlock(c, channels, kernel, d, dropout))
            c = channels
        self.tcn = nn.Sequential(*blocks)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, 1))

    def forward(self, x):
        return self.head(self.tcn(x.transpose(1, 2))[:, :, -1]).squeeze(-1)


class TransformerNet(nn.Module):
    def __init__(self, n_features, seq_len, d_model=64, heads=4, layers=2, dropout=0.1, **_):
        super().__init__()
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.enc = _transformer(d_model, heads, layers, dropout)
        self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))

    def forward(self, x):
        h = self.enc(self.inp(x) + self.pos[:, : x.size(1)])
        return self.head(h.mean(dim=1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Proposed architecture: CATT
# --------------------------------------------------------------------------- #


class CATTNet(nn.Module):
    """
    Condition-Aware TCN-Transformer.

    1. Condition-aware embedding: sensor channels are projected and modulated by
       FiLM (scale/shift) computed from the operating-condition channels, so
       the network learns regime-specific normalization (a learned version of
       per-regime clustering + scaling). FiLM starts as the identity.
    2. Multi-scale causal TCN: stacked dilated causal blocks; outputs of all
       scales are summed (skip aggregation) to capture short- and long-range
       degradation patterns.
    3. Transformer encoder over the multi-scale features for global context.
    4. Head on [last step ; attention-pooled summary].
    """

    def __init__(self, n_features, seq_len, cond_idx=(), d_model=64, kernel=3,
                 dilations=(1, 2, 4, 8), heads=4, layers=2, dropout=0.1, **_):
        super().__init__()
        cond = sorted({int(i) for i in cond_idx if 0 <= int(i) < n_features})
        sens = [i for i in range(n_features) if i not in cond] or list(range(n_features))
        self.register_buffer("cond_idx", torch.tensor(cond, dtype=torch.long), persistent=False)
        self.register_buffer("sens_idx", torch.tensor(sens, dtype=torch.long), persistent=False)
        self.inp = nn.Linear(len(sens), d_model)
        self.film = None
        if cond:
            self.film = nn.Sequential(nn.Linear(len(cond), d_model), nn.GELU(), nn.Linear(d_model, 2 * d_model))
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)
        self.tcn = nn.ModuleList([TCNBlock(d_model, d_model, kernel, d, dropout) for d in dilations])
        self.pos = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
        self.enc = _transformer(d_model, heads, layers, dropout)
        self.norm = nn.LayerNorm(d_model)
        self.pool = AttentionPool(d_model)
        self.head = nn.Sequential(nn.Linear(2 * d_model, d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model, 1))

    def forward(self, x):
        h = self.inp(x.index_select(-1, self.sens_idx))
        if self.film is not None:
            gamma, beta = self.film(x.index_select(-1, self.cond_idx)).chunk(2, dim=-1)
            h = h * (1.0 + gamma) + beta
        z = h.transpose(1, 2)
        skip = 0
        for blk in self.tcn:
            z = blk(z)
            skip = skip + z
        h = (skip / len(self.tcn)).transpose(1, 2)
        h = self.norm(self.enc(h + self.pos[:, : h.size(1)]))
        return self.head(torch.cat([h[:, -1], self.pool(h)], dim=-1)).squeeze(-1)


# --------------------------------------------------------------------------- #
# Dual-branch Transformer-GRN backbone (Li, Xia & Liu, Appl. Sci. 2026, 16, 8865)
# --------------------------------------------------------------------------- #


class GRN(nn.Module):
    """Gated residual network: ELU MLP with a sigmoid gate, residual connection and LayerNorm."""

    def __init__(self, d_in: int, d_hidden: int, d_out: int, dropout: float):
        super().__init__()
        self.fc1 = nn.Linear(d_in, d_hidden)
        self.fc2 = nn.Linear(d_hidden, d_out)
        self.gate = nn.Linear(d_hidden, d_out)
        self.skip = nn.Linear(d_in, d_out) if d_in != d_out else nn.Identity()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(d_out)

    def forward(self, x):
        h = self.drop(F.elu(self.fc1(x)))
        return self.norm(self.skip(x) + self.fc2(h) * torch.sigmoid(self.gate(h)))


class SqueezeExcite(nn.Module):
    def __init__(self, d: int, r: int = 4):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(d, max(1, d // r)), nn.ReLU(), nn.Linear(max(1, d // r), d), nn.Sigmoid())

    def forward(self, h):
        return h * self.fc(h)


class TGRNNet(nn.Module):
    """
    Dual-branch Transformer-GRN of the multi-view RUL paper (Section 3.3, Figure 1): non-overlapping
    patches (length p) -> linear embedding + learnable positions -> full-sequence Transformer branch
    (last patch state) and early-period branch on the first N_e patches (mean pooled) -> concat ->
    2 GRNs -> SE recalibration -> MLP head. The paper does not report p, H, L, heads or early_len;
    defaults here: p = 5, H = 64, L = 2, 4 heads, N_e = half of the patches.
    """

    def __init__(self, n_features, seq_len, patch=5, d_model=64, heads=4, layers=2, early_frac=0.5,
                 dropout=0.1, **_):
        super().__init__()
        self.patch = patch
        self.n_patches = math.ceil(seq_len / patch)
        self.n_early = max(1, int(round(self.n_patches * early_frac)))
        self.emb = nn.Linear(patch * n_features, d_model)
        self.pos = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        self.enc_full = _transformer(d_model, heads, layers, dropout)
        self.enc_early = _transformer(d_model, heads, layers, dropout)
        self.grn1 = GRN(2 * d_model, d_model, d_model, dropout)
        self.grn2 = GRN(d_model, d_model, d_model, dropout)
        self.se = SqueezeExcite(d_model)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, x):
        b, t, f = x.shape
        pad = (-t) % self.patch
        if pad:  # left-pad by repeating the first time step (no artificial zeros)
            x = torch.cat([x[:, :1].expand(b, pad, f), x], dim=1)
        z = self.emb(x.reshape(b, -1, self.patch * f))
        z = z + self.pos[:, : z.size(1)]
        h_full = self.enc_full(z)[:, -1]
        h_early = self.enc_early(z[:, : self.n_early]).mean(dim=1)
        h = self.se(self.grn2(self.grn1(torch.cat([h_full, h_early], dim=-1))))
        return self.head(h).squeeze(-1)


# --------------------------------------------------------------------------- #
# Published RUL architectures (re-implemented from the papers; shared CRB trainer and budget)
# --------------------------------------------------------------------------- #


def _sinusoid(n: int, d: int) -> torch.Tensor:
    pos = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
    pe = torch.zeros(n, d)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
    return pe


class _DASTAttention(nn.Module):
    """Multi-head attention as in the official DAST code: each head has its own Q/K (d -> d_attn)
    and V (d -> d) projections without bias; heads are concatenated (h*d) and mapped back to d."""

    def __init__(self, d: int, d_attn: int, heads: int, causal: bool = False):
        super().__init__()
        self.h, self.da, self.d, self.causal = heads, d_attn, d, causal
        self.q = nn.Linear(d, heads * d_attn, bias=False)
        self.k = nn.Linear(d, heads * d_attn, bias=False)
        self.v = nn.Linear(d, heads * d, bias=False)
        self.fc = nn.Linear(heads * d, d, bias=False)

    def forward(self, x, kv=None):
        kv = x if kv is None else kv
        b, lq, _ = x.shape
        lk = kv.shape[1]
        q = self.q(x).view(b, lq, self.h, self.da).transpose(1, 2)
        k = self.k(kv).view(b, lk, self.h, self.da).transpose(1, 2)
        v = self.v(kv).view(b, lk, self.h, self.d).transpose(1, 2)
        att = q @ k.transpose(-1, -2) / math.sqrt(self.da)
        if self.causal:
            att = att.masked_fill(torch.ones(lq, lk, dtype=torch.bool, device=x.device).triu(1), float("-inf"))
        o = (att.softmax(-1) @ v).transpose(1, 2).reshape(b, lq, self.h * self.d)
        return self.fc(o)


class _DASTEncoderLayer(nn.Module):
    """Self-attention + FFN (fc1(elu(fc2(x))), width d), each with residual + LayerNorm (post-LN)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.attn = _DASTAttention(d, d, heads)
        self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = self.n1(x + self.drop(self.attn(x)))
        return self.n2(x + self.drop(self.fc1(F.elu(self.fc2(x)))))


class _DASTDecoderLayer(nn.Module):
    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.self_attn = _DASTAttention(d, d, heads, causal=True)  # masked self-attention (paper Sec. III-C)
        self.cross = _DASTAttention(d, d, heads)
        self.fc1, self.fc2 = nn.Linear(d, d), nn.Linear(d, d)
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, enc):
        x = self.n1(x + self.drop(self.self_attn(x)))
        x = self.n2(x + self.drop(self.cross(x, enc)))
        return self.n3(x + self.drop(self.fc1(F.elu(self.fc2(x)))))


class DASTNet(nn.Module):
    """
    DAST (Zhang, Song & Li, IEEE TIM 71, 2022; arXiv:2106.15842; code github.com/Zzzsdu/DAST).
    Sensor encoder (each sensor's length-T series is a token, Linear(T -> d)) and time-step encoder
    (each time step is a token, Linear(F -> d)) run in parallel, both with sinusoidal positional
    encoding (paper Eqs. 2-3); their token sequences are concatenated and layer-normalised (feature
    fusion as in the official code); a decoder (masked self-attention + attention to the fused
    features) runs on the embedded last ``dec_len`` time steps; flatten -> FC 64 ReLU -> 1.
    Paper Table II: d = 64, N = 2 encoder blocks per encoder, 1 decoder block, H = 4, dropout 0.2.
    Not reported (our choice): dec_len = 4, d_attn = d. Not used: the hand-crafted window mean/slope
    features (all CRB models see the same inputs) and the paper's RAdam / 100 epochs / RMSE loss
    (all CRB models share one trainer). The official code keeps its layers in plain Python lists,
    so they are not registered as parameters; here they are (nn.ModuleList).
    """

    def __init__(self, n_features, seq_len, d_model=64, heads=4, layers=2, dec_layers=1, dec_len=4,
                 dropout=0.2, **_):
        super().__init__()
        self.dec_len = min(dec_len, seq_len)
        self.sens_in = nn.Linear(seq_len, d_model)
        self.time_in = nn.Linear(n_features, d_model)
        self.dec_in = nn.Linear(n_features, d_model)
        self.register_buffer("pe_s", _sinusoid(n_features, d_model), persistent=False)
        self.register_buffer("pe_t", _sinusoid(seq_len, d_model), persistent=False)
        self.sens_enc = nn.ModuleList([_DASTEncoderLayer(d_model, heads, dropout) for _ in range(layers)])
        self.time_enc = nn.ModuleList([_DASTEncoderLayer(d_model, heads, dropout) for _ in range(layers)])
        self.dec = nn.ModuleList([_DASTDecoderLayer(d_model, heads, dropout) for _ in range(dec_layers)])
        self.fuse_norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(self.dec_len * d_model, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        e = self.sens_in(x.transpose(1, 2)) + self.pe_s
        for blk in self.sens_enc:
            e = blk(e)
        o = self.time_in(x) + self.pe_t[: x.size(1)]
        for blk in self.time_enc:
            o = blk(o)
        fused = self.fuse_norm(torch.cat([e, o], dim=1))
        d = self.dec_in(x[:, -self.dec_len:])
        for blk in self.dec:
            d = blk(d, fused)
        return self.head(d.flatten(1)).squeeze(-1)


class _PostLNAttn(nn.Module):
    """x = LN(x + MSA(x, kv)); x = LN(x + FFN(x)) on (N, L, d) token sequences."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.att = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d))
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, kv=None):
        kv = x if kv is None else kv
        x = self.n1(x + self.drop(self.att(x, kv, kv, need_weights=False)[0]))
        return self.n2(x + self.drop(self.ff(x)))


class _TwoStage(nn.Module):
    """STAR two-stage attention on (B, D, K, d): temporal attention over the K patches of every
    sensor, then sensor-wise attention over the D sensors of every patch (paper Sec. 3.2)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.temporal = _PostLNAttn(d, heads, dropout)
        self.sensor = _PostLNAttn(d, heads, dropout)

    def forward(self, x):
        b, dd, k, d = x.shape
        x = self.temporal(x.reshape(b * dd, k, d)).reshape(b, dd, k, d)
        x = x.transpose(1, 2).reshape(b * k, dd, d)
        return self.sensor(x).reshape(b, k, dd, d).transpose(1, 2)


class _STARDecoder(nn.Module):
    """Decoder layer: two-stage attention in place of masked self-attention, then attention from the
    decoder tokens of every sensor to that sensor's encoder tokens at this scale (paper Sec. 3.4)."""

    def __init__(self, d: int, heads: int, dropout: float):
        super().__init__()
        self.tsa = _TwoStage(d, heads, dropout)
        self.cross = _PostLNAttn(d, heads, dropout)

    def forward(self, x, enc):
        x = self.tsa(x)
        b, dd, k, d = x.shape
        kv = enc.reshape(b * dd, enc.shape[2], d)
        return self.cross(x.reshape(b * dd, k, d), kv).reshape(b, dd, k, d)


class STARNet(nn.Module):
    """
    STAR (Fan, Li & Chang, Sensors 24(3):824, 2024). Every sensor's series is cut into K patches of
    length L (left-padded with the first step), embedded by a shared Linear(L -> d) plus a learnable
    position per (patch, sensor) (Eq. 1); a two-stage-attention encoder runs at each scale, and
    adjacent patches are merged between scales (Linear(2d -> d), Eq. 6). The decoder starts from
    sinusoidal positional encodings, runs one decoder layer per scale (attending to that scale's
    encoder output, input = previous scale's decoder output); each scale's output passes its own
    MLP, the results are concatenated and a final MLP gives the RUL (Sec. 3.5).
    Paper Table 4 lists one setting per sub-dataset; we use its FD002 setting (d = 64, 4 heads,
    4 scales) for every dataset, which also matches the width of the other CRB models (d = 64) and
    keeps the T4 budget (the FD001 setting, d = 128, costs ~4x more). Not reported (our choice):
    K = 8 patches (L = ceil(T / 8)), one encoder layer per scale, FFN width 4d, dropout 0.1,
    per-scale MLP width d.
    """

    def __init__(self, n_features, seq_len, d_model=64, heads=4, scales=4, n_patches=8, dropout=0.1, **_):
        super().__init__()
        assert n_patches % (2 ** (scales - 1)) == 0, "n_patches must be divisible by 2^(scales-1)"
        self.k, self.L, self.scales = n_patches, math.ceil(seq_len / n_patches), scales
        self.emb = nn.Linear(self.L, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_features, n_patches, d_model) * 0.02)
        self.enc = nn.ModuleList([_TwoStage(d_model, heads, dropout) for _ in range(scales)])
        self.merge = nn.ModuleList([nn.Linear(2 * d_model, d_model) for _ in range(scales - 1)])
        self.dec = nn.ModuleList([_STARDecoder(d_model, heads, dropout) for _ in range(scales)])
        self.register_buffer("dec_pe", _sinusoid(n_patches, d_model), persistent=False)
        self.mlps = nn.ModuleList([nn.Sequential(nn.Linear(n_features * n_patches * d_model, d_model), nn.GELU(),
                                                 nn.Dropout(dropout)) for _ in range(scales)])
        self.out = nn.Sequential(nn.Linear(scales * d_model, d_model), nn.GELU(), nn.Linear(d_model, 1))

    def forward(self, x):
        b, t, f = x.shape
        pad = self.k * self.L - t
        if pad > 0:
            x = torch.cat([x[:, :1].expand(b, pad, f), x], dim=1)
        z = self.emb(x.transpose(1, 2).reshape(b, f, self.k, self.L)) + self.pos  # (B, D, K, d)
        encs = []
        for s in range(self.scales):
            if s > 0:
                bb, dd, kk, d = z.shape
                z = self.merge[s - 1](z.reshape(bb, dd, kk // 2, 2 * d))
            z = self.enc[s](z)
            encs.append(z)
        dec = self.dec_pe.expand(b, f, self.k, -1)
        outs = []
        for s in range(self.scales):
            dec = self.dec[s](dec, encs[s])
            outs.append(self.mlps[s](dec.flatten(1)))
        return self.out(torch.cat(outs, dim=-1)).squeeze(-1)


class _TSMixerBlock(nn.Module):
    """Time mixing (Linear over time, shared across features) then feature mixing (2-layer MLP over
    features, shared across time), each with a residual; batch norm over (time x feature)."""

    def __init__(self, n_features: int, seq_len: int, ff_dim: int, dropout: float):
        super().__init__()
        self.bn_t = nn.BatchNorm1d(seq_len * n_features)
        self.bn_f = nn.BatchNorm1d(seq_len * n_features)
        self.time = nn.Linear(seq_len, seq_len)
        self.f1, self.f2 = nn.Linear(n_features, ff_dim), nn.Linear(ff_dim, n_features)
        self.drop = nn.Dropout(dropout)

    @staticmethod
    def _bn(bn, x):
        b, t, f = x.shape
        return bn(x.reshape(b, t * f)).view(b, t, f)

    def forward(self, x):
        h = F.relu(self.time(self._bn(self.bn_t, x).transpose(1, 2))).transpose(1, 2)
        x = x + self.drop(h)
        h = self.f2(self.drop(F.relu(self.f1(self._bn(self.bn_f, x)))))
        return x + self.drop(h)


class TSMixerNet(nn.Module):
    """
    TSMixer (Chen, Li, Arik, Yoder & Pfister, TMLR 2023) adapted to scalar RUL regression as in
    CruiseBench (Table 5.1: 2 blocks, feature-MLP width 36, dropout 0.1, batch norm, ReLU; temporal
    projection T -> 1, then a linear head over the features).
    """

    def __init__(self, n_features, seq_len, blocks=2, ff_dim=36, dropout=0.1, **_):
        super().__init__()
        self.blocks = nn.ModuleList([_TSMixerBlock(n_features, seq_len, ff_dim, dropout) for _ in range(blocks)])
        self.proj = nn.Linear(seq_len, 1)
        self.head = nn.Linear(n_features, 1)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.proj(x.transpose(1, 2)).squeeze(-1)).squeeze(-1)


ARCHS = {
    "dast": DASTNet,
    "star": STARNet,
    "tsmixer": TSMixerNet,
    "tgrn": TGRNNet,
    "lstm": LSTMNet,
    "cnn1d": CNN1DNet,
    "cnn_lstm": CNNLSTMNet,
    "tcn": TCNNet,
    "transformer": TransformerNet,
    "catt": CATTNet,
}


# --------------------------------------------------------------------------- #
# Shared trainer
# --------------------------------------------------------------------------- #


class _DeviceWindows:
    """Lazy windows on the device: the row matrix lives on the GPU once, batches are gathered by index."""

    def __init__(self, ws, device):
        self.rows = torch.as_tensor(ws.rows, device=device)
        self.ends = torch.as_tensor(ws.ends, device=device)
        self.off = torch.arange(-ws.T + 1, 1, device=device)
        self.shape = ws.shape

    def __len__(self):
        return len(self.ends)

    def __getitem__(self, idx):
        return self.rows[self.ends[idx].unsqueeze(-1) + self.off]


def _steps(units: np.ndarray, times) -> np.ndarray:
    """Elapsed cycles between consecutive windows (1 per window on cycle data; 0 within a flight and
    the cycle gap between flights on cruise data). The cycle counter is known online."""
    if times is None:
        return np.ones(len(units))
    t = np.asarray(times, dtype=float)
    return np.r_[0.0, np.diff(t)].clip(min=0.0)


def causal_smooth(pred: np.ndarray, units: np.ndarray, alpha: float, cap: float, times=None) -> np.ndarray:
    """
    Causal (online) smoothing along each unit's trajectory.
    prior_t = s_{t-1} - dt (RUL drops by the elapsed cycles dt, 1 per step on cycle data; held while
    at the cap), s_t = alpha * pred_t + (1 - alpha) * prior_t. Uses only past predictions.
    """
    out = np.asarray(pred, dtype=float).copy()
    units = np.asarray(units)
    if len(out) == 0:
        return out
    dt = _steps(units, times)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    ends = np.r_[starts[1:], len(out)]
    for a, b in zip(starts, ends):
        s = out[a]
        for t in range(a + 1, b):
            prior = s - dt[t] if s < cap - 0.5 else s
            s = alpha * out[t] + (1.0 - alpha) * prior
            out[t] = s
    return np.clip(out, 0.0, cap)


def kalman_smooth(pred: np.ndarray, units: np.ndarray, q_level: float, q_rate: float, cap: float,
                  times=None) -> np.ndarray:
    """
    Causal 2-state constant-velocity Kalman filter along each unit's trajectory
    (classical prognostics post-processing). State = [RUL, rate]; RUL_t = RUL_{t-1} + rate,
    rate_t = rate_{t-1} (+ noise). Unlike EWMA it learns the degradation rate online
    (≈0 on the capped plateau, ≈-1 when RUL decreases). Measurement noise is 1
    (q_level, q_rate are relative process noises). Uses only past predictions.
    """
    out = np.asarray(pred, dtype=float).copy()
    units = np.asarray(units)
    if len(out) == 0:
        return out
    Q = np.diag([q_level, q_rate])
    dt = _steps(units, times)
    starts = np.flatnonzero(np.r_[True, units[1:] != units[:-1]])
    ends = np.r_[starts[1:], len(out)]
    for a, b in zip(starts, ends):
        x = np.array([out[a], 0.0])
        P = np.diag([1.0, 1.0])
        for t in range(a + 1, b):
            F = np.array([[1.0, dt[t]], [0.0, 1.0]])  # rate is per elapsed cycle
            x = F @ x
            P = F @ P @ F.T + Q
            S = P[0, 0] + 1.0
            K = P[:, 0] / S
            x = x + K * (out[t] - x[0])
            P = P - np.outer(K, P[0, :])
            out[t] = x[0]
    return np.clip(out, 0.0, cap)


EWMA_GRID = (0.7, 0.5, 0.35, 0.25, 0.15, 0.1)
KALMAN_GRID = tuple((ql, qr) for ql in (0.01, 0.1, 1.0) for qr in (1e-4, 1e-3, 1e-2))


class DeepRUL:
    """
    Sklearn-like wrapper: fit(X, y, X_val, y_val, units=, val_units=) / predict(X).

    consistency  > 0 enables the TCT consistency loss (needs ``units``)
    late_penalty > 0 weights late predictions by (1 + late_penalty)
    monotonic    > 0 temporal-ordering hinge: penalise relu(pred_later - pred_earlier)^2 for
                 windows of the same unit (published monotonicity-constraint baseline)
    multiview    > 0 multi-view consistency: predictions on ``n_views`` perturbed copies of each
                 window (Gaussian jitter, per-feature amplitude scaling, random time masking)
                 must match the prediction on the original window
    smoothing    = "auto"/"ewma": causal exponential smoothing, strength tuned on validation;
                 "kalman": causal 2-state Kalman filter, noise ratios tuned on validation;
                 None: no post-processing
    """

    uses_units = True

    def __init__(self, arch: str, arch_kwargs: dict | None = None, epochs: int = 40,
                 batch_size: int = 256, lr: float = 1e-3, weight_decay: float = 1e-4,
                 patience: int = 8, seed: int = 42, consistency: float = 0.0,
                 max_offset: int = 10, late_penalty: float = 0.0, smoothing: str | None = None,
                 monotonic: float = 0.0, multiview: float = 0.0, n_views: int = 2,
                 view_jitter: float = 0.03, view_scale: float = 0.05, view_mask: float = 0.1,
                 mvc_shift: int = 0, mvc_cons: float = 0.1, mvc_order: float = 0.2, mvc_margin: float = 0.5,
                 max_train_per_epoch: int | None = None, amp: bool = False, warmup_epochs: float = 0.0,
                 device: str | None = None, verbose: bool = False):
        # warmup_epochs > 0: the learning rate rises linearly from lr / steps to lr over that many
        # epochs' worth of optimizer steps (standard for deep post-LN Transformer stacks)
        self.warmup_epochs = warmup_epochs
        # amp: float16 autocast + gradient scaling on CUDA (used for the native-resolution cruise track only)
        self.amp = amp
        # max_train_per_epoch: if set, every epoch visits a fresh random subset of that many training
        # windows (used for the dense native-resolution cruise windows; None = all windows)
        self.max_train_per_epoch = max_train_per_epoch
        # Multi-view temporal structure-aware learning (Li, Xia & Liu, Appl. Sci. 2026, 16, 8865),
        # enabled by mvc_shift = k > 0: views = the same trajectory's windows shifted by -k / +k
        # cycles (samples without both shifted windows are excluded from the view losses);
        # L = L_reg(view 0) + mvc_cons * mean Var(mu_-k, mu_0, mu_+k)
        #   + mvc_order * mean[ReLU(mu_0 - mu_-k + m) + ReLU(mu_+k - mu_0 + m)].
        # Paper values: k = 3, lambda1 = 0.1, lambda2 = 0.2, m = 0.5 (Table 10; Sec. 3.5 states 0.1).
        # Losses are expressed in RUL cycles as in the paper; the trainer works on standardized
        # targets, so they are rescaled to keep the paper's relative weighting.
        self.mvc_shift, self.mvc_cons, self.mvc_order, self.mvc_margin = mvc_shift, mvc_cons, mvc_order, mvc_margin
        self.monotonic = monotonic
        self.multiview = multiview
        self.n_views = n_views
        self.view_jitter, self.view_scale, self.view_mask = view_jitter, view_scale, view_mask
        self.kalman_: tuple | None = None
        if arch not in ARCHS:
            raise ValueError(f"unknown arch {arch!r}; choose from {sorted(ARCHS)}")
        self.arch = arch
        self.arch_kwargs = dict(arch_kwargs or {})
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.patience = patience
        self.seed = seed
        self.consistency = consistency
        self.max_offset = max_offset
        self.late_penalty = late_penalty
        self.smoothing = smoothing
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.verbose = verbose
        self.net: nn.Module | None = None
        self.y_mean, self.y_std, self.cap = 0.0, 1.0, float("inf")
        self.alpha_: float | None = None
        self.history_: list[dict] = []

    # -- helpers ---------------------------------------------------------- #
    def _seed(self):
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.seed)

    def _tensor(self, a, dtype=torch.float32):
        return torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=self.device)

    def _windows(self, X):
        if getattr(X, "is_lazy", False):
            return _DeviceWindows(X, self.device)
        return self._tensor(np.asarray(X, dtype=np.float32))

    @torch.no_grad()
    def _forward_all(self, X_t: torch.Tensor) -> torch.Tensor:
        self.net.eval()
        bs = max(self.batch_size * 8, 1024)
        if not len(X_t):
            return torch.zeros(0, device=self.device)
        use_amp = bool(self.amp) and self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
            return torch.cat([self.net(X_t[i : i + bs]).float() for i in range(0, len(X_t), bs)])

    # -- API ---------------------------------------------------------------- #
    def fit(self, X, y, X_val=None, y_val=None, units=None, val_units=None, val_times=None):
        self._seed()
        y = np.asarray(y, dtype=np.float32).ravel()
        n, seq_len, n_feat = X.shape
        self.y_mean = float(y.mean())
        self.y_std = float(y.std()) or 1.0
        self.cap = float(y.max())

        self.net = ARCHS[self.arch](n_feat, seq_len, **self.arch_kwargs).to(self.device)
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=max(1, self.patience // 3))

        X_t = self._windows(X)
        y_t = self._tensor((y - self.y_mean) / self.y_std)
        u_t = None
        if (self.consistency > 0 or self.monotonic > 0 or self.mvc_shift > 0) and units is not None:
            u_t = self._tensor(np.asarray(units).astype(np.int64), dtype=torch.long)
        has_val = X_val is not None and y_val is not None and len(y_val) > 0
        if has_val:
            Xv_t = self._windows(X_val)
            yv = np.asarray(y_val, dtype=np.float32).ravel()
            yv_t = self._tensor((yv - self.y_mean) / self.y_std)

        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        use_amp = bool(self.amp) and self.device.type == "cuda"
        scaler = torch.amp.GradScaler(self.device.type, enabled=use_amp)
        best, best_state, stale = float("inf"), None, 0
        n_epoch = min(n, self.max_train_per_epoch) if self.max_train_per_epoch else n
        warm = int(round(self.warmup_epochs * math.ceil(n_epoch / self.batch_size)))
        step = 0
        for epoch in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, generator=gen).to(self.device)
            if self.max_train_per_epoch and n > self.max_train_per_epoch:
                perm = perm[: self.max_train_per_epoch]
            tot, cnt = 0.0, 0
            for s in range(0, len(perm), self.batch_size):
                idx = perm[s : s + self.batch_size]
                if len(idx) < 2:
                    continue
                if step < warm:
                    for g in opt.param_groups:
                        g["lr"] = self.lr * (step + 1) / warm
                step += 1
                with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_amp):
                    pred = self.net(X_t[idx])
                    err = pred - y_t[idx]
                    w = 1.0 + self.late_penalty * (err > 0).float() if self.late_penalty > 0 else 1.0
                    loss = (w * err.pow(2)).mean()
                    if u_t is not None:
                        d = torch.randint(1, self.max_offset + 1, (len(idx),), generator=gen).to(self.device)
                        j = torch.clamp(idx + d, max=n - 1)
                        ok = u_t[j] == u_t[idx]
                        if ok.any():
                            i2, j2 = idx[ok], j[ok]
                            pj = self.net(X_t[j2])
                            if self.consistency > 0:
                                dp = pj - pred[ok]
                                dy = y_t[j2] - y_t[i2]
                                loss = loss + self.consistency * (dp - dy).pow(2).mean()
                            if self.monotonic > 0:  # later window must not predict more RUL
                                loss = loss + self.monotonic * torch.relu(pj - pred[ok]).pow(2).mean()
                    if self.mvc_shift > 0 and u_t is not None:
                        k = self.mvc_shift
                        im, ip = idx - k, idx + k
                        ok = (im >= 0) & (ip <= n - 1)
                        im, ip = im.clamp(min=0), ip.clamp(max=n - 1)
                        ok = ok & (u_t[im] == u_t[idx]) & (u_t[ip] == u_t[idx])
                        if ok.any():
                            mu0 = pred[ok]
                            mu_m = self.net(X_t[im[ok]])  # earlier window -> larger RUL
                            mu_p = self.net(X_t[ip[ok]])  # later window -> smaller RUL
                            s = self.y_std
                            # in cycles: Var scales with s^2 (like the MSE) -> same weight; ReLU terms scale with s
                            l_cons = torch.stack([mu_m, mu0, mu_p]).var(dim=0, unbiased=False).mean()
                            l_order = (torch.relu((mu0 - mu_m) * s + self.mvc_margin)
                                       + torch.relu((mu_p - mu0) * s + self.mvc_margin)).mean()
                            loss = loss + self.mvc_cons * l_cons + self.mvc_order * l_order / (s * s)
                    if self.multiview > 0:
                        xb = X_t[idx]
                        mv = 0.0
                        for _ in range(self.n_views):
                            xv = xb + self.view_jitter * torch.randn(xb.shape, generator=gen).to(self.device)
                            xv = xv * (1.0 + self.view_scale * (2 * torch.rand((xb.shape[0], 1, xb.shape[2]),
                                                                                  generator=gen) - 1).to(self.device))
                            keep = (torch.rand(xb.shape[:2], generator=gen) >= self.view_mask).to(self.device)
                            xv = xv * keep.unsqueeze(-1)
                            mv = mv + (self.net(xv) - pred).pow(2).mean()
                        loss = loss + self.multiview * mv / self.n_views
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot += float(loss.detach()) * len(idx)
                cnt += len(idx)

            if not has_val:
                continue
            val_mse = float((self._forward_all(Xv_t) - yv_t).pow(2).mean())
            sched.step(val_mse)
            self.history_.append({"epoch": epoch, "train_loss": tot / max(cnt, 1), "val_mse": val_mse})
            if self.verbose:
                print(f"    epoch {epoch:3d} train={tot / max(cnt, 1):.4f} val_rmse={math.sqrt(val_mse) * self.y_std:.3f}")
            if val_mse < best - 1e-6:
                best, stale = val_mse, 0
                best_state = copy.deepcopy({k: v.detach() for k, v in self.net.state_dict().items()})
            else:
                stale += 1
                if stale >= self.patience:
                    break
        if best_state is not None:
            self.net.load_state_dict(best_state)

        # Tune causal post-processing on validation only (kept only if it lowers validation RMSE)
        self.alpha_, self.kalman_ = None, None
        if self.smoothing in ("auto", "ewma", "kalman") and has_val and val_units is not None:
            pv = np.maximum(self.predict(X_val), 0.0)
            best_rmse = float(np.sqrt(np.mean((pv - yv) ** 2)))
            if self.smoothing == "kalman":
                for qs in KALMAN_GRID:
                    ps = kalman_smooth(pv, val_units, qs[0], qs[1], self.cap, val_times)
                    r = float(np.sqrt(np.mean((ps - yv) ** 2)))
                    if r < best_rmse - 1e-9:
                        best_rmse, self.kalman_ = r, qs
            else:
                for a in EWMA_GRID:
                    ps = causal_smooth(pv, val_units, a, self.cap, val_times)
                    r = float(np.sqrt(np.mean((ps - yv) ** 2)))
                    if r < best_rmse - 1e-9:
                        best_rmse, self.alpha_ = r, a
        return self

    def predict(self, X):
        assert self.net is not None, "call fit() first"
        X_t = self._windows(X)
        out = self._forward_all(X_t).float().cpu().numpy() * self.y_std + self.y_mean
        del X_t
        return out

    def postprocess(self, pred, units, times=None):
        """Causal trajectory post-processing (only if tuned on validation)."""
        if units is None:
            return pred
        if self.kalman_ is not None:
            return kalman_smooth(pred, units, self.kalman_[0], self.kalman_[1], self.cap, times)
        if self.alpha_ is not None:
            return causal_smooth(pred, units, self.alpha_, self.cap, times)
        return pred

    def n_params(self) -> int:
        return sum(p.numel() for p in self.net.parameters()) if self.net is not None else 0
