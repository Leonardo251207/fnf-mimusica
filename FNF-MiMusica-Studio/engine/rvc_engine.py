"""
Pure-PyTorch RVC v2 (Retrieval-based Voice Conversion) Inference Engine (v11.0).

Brings authentic AI voice cloning (like the viral "California pero la canta Boyfriend"
RVC v2 covers!) directly into FNF MiMusica Studio — working natively on BOTH Windows
Python 3.12 CPU and Google Colab GPU with ZERO `fairseq` dependency headaches!

Architecture:
  - Content Encoder : `lengyue233/content-vec-best` via `transformers.HubertModel`
                      (extracts real words, syllables, breaths & vocal expression)
  - Pitch Extractor : `TorchFCPE` Lynx-Net neural F0 (already installed!)
  - Retrieval Index : `faiss-cpu` `.index` blending (`index_rate`, `protect`)
  - Neural Vocoder  : Exact RVC v1/v2 `SynthesizerTrnMs768NSFsid` / `256` (VITS +
                      ResidualCouplingBlock + GeneratorNSF SineGen harmonic vocoder)
  - Chunked Overlap : Silence-aware chunked inference (skips silent instrumental breaks,
                      zero RAM spikes, smooth crossfades, crisp breath preservation!)

All downloaded RVC models & ContentVec weights live in git-ignored `models/rvc/`
(ZERO large model binaries committed to git!). Users can also upload ANY custom
RVC v2 `.zip` (from Weights.gg / HuggingFace) or `.pth` voice model!
"""

import json
import math
import os
import re
import shutil
import threading
import time
import urllib.parse
import urllib.request
import warnings
import zipfile

import numpy as np
from scipy import signal

from .config import SR, STUDIO_DIR, MOD_DIR, slugify_song_id

warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*", category=FutureWarning)
warnings.filterwarnings("ignore", message=".*weight_norm.*deprecated.*", category=UserWarning)

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.nn import Conv1d, ConvTranspose1d
    from torch.nn.utils import weight_norm, remove_weight_norm
    HAS_TORCH = True
except Exception:
    torch = None
    nn = None
    F = None
    HAS_TORCH = False

try:
    from transformers import HubertModel
    HAS_TRANSFORMERS = True
except Exception:
    HubertModel = None
    HAS_TRANSFORMERS = False

try:
    import faiss
    HAS_FAISS = True
except Exception:
    faiss = None
    HAS_FAISS = False

try:
    from torchfcpe import spawn_bundled_infer_model as _spawn_fcpe
    HAS_TORCHFCPE = True
except Exception:
    _spawn_fcpe = None
    HAS_TORCHFCPE = False


RVC_MODELS_DIR = os.path.join(STUDIO_DIR, "models", "rvc")
CONTENTVEC_DIR = os.path.join(RVC_MODELS_DIR, "contentvec")

_RVC_LOCK = threading.Lock()
_CONTENTVEC_CACHE = None
_FCPE_CACHE = None
_SYNTH_CACHE: dict = {}

# =============================================================================
# 1) PUBLIC COMMUNITY RVC v2 VOICE CATALOG (Downloaded on demand, git-ignored!)
# =============================================================================
COMMUNITY_RVC_MODELS = {
    "rvc_bf_kits": {
        "id": "rvc_bf_kits",
        "name": "🔥 Boyfriend IA RVC v2 (Kits.AI · Canta la letra real)",
        "role": "bf",
        "dir_name": "bf_kits_earthza",
        "url": "https://huggingface.co/Earthza/FNF_Boyfriend_Ver._1.0_-Recreation_from_Kits_AI_by_Earthza-_/resolve/main/Model.zip",
        "default_pitch": 0,
        "index_rate": 0.65,
        "protect": 0.33,
        "target_median_midi": 64.0,
    },
    "rvc_bf_weights": {
        "id": "rvc_bf_weights",
        "name": "🔥 Boyfriend IA RVC v2 (Weights.gg · Estilo California)",
        "role": "bf",
        "dir_name": "bf_weights_gg",
        "url": "https://huggingface.co/jajca/rvc_v2/resolve/main/" + urllib.parse.quote("Boyfriend (FNF) - Weights.gg Model.zip"),
        "default_pitch": 0,
        "index_rate": 0.68,
        "protect": 0.33,
        "target_median_midi": 64.0,
    },
    "rvc_bf_funkadelix": {
        "id": "rvc_bf_funkadelix",
        "name": "🔥 Boyfriend IA RVC v2 (Funkadelix · Voz Cantada)",
        "role": "bf",
        "dir_name": "bf_funkadelix",
        "url": "https://huggingface.co/AshKetchupMustard/BoyfriendFunkadelix/resolve/main/Funkadelix.zip",
        "default_pitch": 0,
        "index_rate": 0.65,
        "protect": 0.33,
        "target_median_midi": 62.0,
    },
    "rvc_bf_fnf": {
        "id": "rvc_bf_fnf",
        "name": "🔥 Boyfriend IA RVC v2 (FNF Original · Ligero)",
        "role": "bf",
        "dir_name": "bf_david_fnf",
        "url": "https://huggingface.co/DavidDalson/BoyfriendFNF/resolve/main/BoyFNF.zip",
        "default_pitch": 0,
        "index_rate": 0.65,
        "protect": 0.33,
        "target_median_midi": 64.0,
    },
}


def is_rvc_available() -> bool:
    return bool(HAS_TORCH and HAS_TRANSFORMERS)


def _custom_rvc_dir() -> str:
    """Persist user-uploaded custom RVC v2 models inside MOD_DIR/data/rvc_models (Drive-safe on Colab!)."""
    d = os.path.join(MOD_DIR, "data", "rvc_models")
    os.makedirs(d, exist_ok=True)
    return d


def list_rvc_models() -> list[dict]:
    """Return built-in Boyfriend RVC v2 models + user-uploaded custom RVC `.zip`/`.pth` models."""
    items = []
    for mid, spec in COMMUNITY_RVC_MODELS.items():
        items.append({
            "id": mid,
            "name": spec["name"],
            "role": spec["role"],
            "kind": "rvc",
            "builtin": True,
        })
    cdir = _custom_rvc_dir()
    meta_p = os.path.join(cdir, "index.json")
    if os.path.isfile(meta_p):
        try:
            saved = json.load(open(meta_p, "r", encoding="utf-8"))
            for e in (saved.get("models") or []):
                pth_p = os.path.join(cdir, e.get("pth", ""))
                if e.get("id") and os.path.isfile(pth_p):
                    items.append({
                        "id": e["id"],
                        "name": e.get("name") or e["id"],
                        "role": e.get("role", "any"),
                        "kind": "rvc",
                        "notes": int(e.get("sr", 48000) // 1000),
                        "builtin": False,
                    })
        except Exception:
            pass
    return items


def _download_with_progress(url: str, dst: str, label: str = "", progress_cb=None, p0: int = 20, p1: int = 34, timeout: int = 180) -> bool:
    """Download a model file with HTTP Range resume support on `.part` files."""
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp_p = dst + ".part"
    try:
        existing_sz = os.path.getsize(tmp_p) if os.path.isfile(tmp_p) else 0
        headers = {"User-Agent": "FNF-MiMusica-Studio/11.0"}
        if existing_sz > 0:
            headers["Range"] = f"bytes={existing_sz}-"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            resuming = (status == 206 and existing_sz > 0)
            clen = int(resp.headers.get("Content-Length") or 0)
            total = (existing_sz + clen) if (resuming and clen > 0) else clen
            got = existing_sz if resuming else 0
            mode = "ab" if resuming else "wb"
            last_rep = 0.0
            with open(tmp_p, mode) as f:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    f.write(chunk)
                    got += len(chunk)
                    now = time.time()
                    if progress_cb and (now - last_rep >= 0.4):
                        last_rep = now
                        mb = got / (1024 * 1024)
                        if total > 0:
                            frac = min(1.0, got / float(total))
                            pct = p0 + int(frac * max(1, p1 - p0))
                            tot_mb = total / (1024 * 1024)
                            progress_cb(pct, f"Descargando {label} ({mb:.1f}/{tot_mb:.1f} MB)...")
                        else:
                            progress_cb(p0, f"Descargando {label} ({mb:.1f} MB)...")
        if os.path.isfile(tmp_p) and os.path.getsize(tmp_p) > 4096:
            os.replace(tmp_p, dst)
            return True
    except Exception as exc:
        print(f"[RVC] Error descargando {url}: {exc}")
    return False


# =============================================================================
# 2) EXACT RVC v1/v2 PYTORCH ARCHITECTURE (VITS + NSF-HiFiGAN SineGen)
# =============================================================================
if HAS_TORCH:
    def _init_weights(m, mean=0.0, std=0.01):
        if m.__class__.__name__.find("Conv") != -1:
            m.weight.data.normal_(mean, std)

    def _get_padding(kernel_size, dilation=1):
        return int((kernel_size * dilation - dilation) / 2)

    def _sequence_mask(length, max_length=None):
        if max_length is None:
            max_length = length.max()
        x = torch.arange(max_length, dtype=length.dtype, device=length.device)
        return x.unsqueeze(0) < length.unsqueeze(1)

    def _fused_add_tanh_sigmoid_multiply(input_a, input_b, n_channels):
        n_ch = n_channels[0]
        in_act = input_a + input_b
        return torch.tanh(in_act[:, :n_ch, :]) * torch.sigmoid(in_act[:, n_ch:, :])

    def _convert_pad_shape(pad_shape):
        return [item for sublist in pad_shape[::-1] for item in sublist]

    class _LayerNorm(nn.Module):
        def __init__(self, channels, eps=1e-5):
            super().__init__()
            self.channels = channels
            self.eps = eps
            self.gamma = nn.Parameter(torch.ones(channels))
            self.beta = nn.Parameter(torch.zeros(channels))

        def forward(self, x):
            x = x.transpose(1, -1)
            x = F.layer_norm(x, (self.channels,), self.gamma, self.beta, self.eps)
            return x.transpose(1, -1)

    class _MultiHeadAttention(nn.Module):
        def __init__(self, channels, out_channels, n_heads, p_dropout=0.0, window_size=10):
            super().__init__()
            assert channels % n_heads == 0
            self.channels = channels
            self.out_channels = out_channels
            self.n_heads = n_heads
            self.k_channels = channels // n_heads
            self.window_size = window_size

            self.conv_q = nn.Conv1d(channels, channels, 1)
            self.conv_k = nn.Conv1d(channels, channels, 1)
            self.conv_v = nn.Conv1d(channels, channels, 1)
            self.conv_o = nn.Conv1d(channels, out_channels, 1)
            self.drop = nn.Dropout(p_dropout)

            if window_size is not None:
                rel_stddev = self.k_channels ** -0.5
                self.emb_rel_k = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)
                self.emb_rel_v = nn.Parameter(torch.randn(1, window_size * 2 + 1, self.k_channels) * rel_stddev)

        def forward(self, x, c, attn_mask=None):
            q = self.conv_q(x)
            k = self.conv_k(c)
            v = self.conv_v(c)
            b, d, t_s = k.size()
            t_t = q.size(2)
            q = q.view(b, self.n_heads, self.k_channels, t_t).transpose(2, 3)
            k = k.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)
            v = v.view(b, self.n_heads, self.k_channels, t_s).transpose(2, 3)

            scores = torch.matmul(q / math.sqrt(self.k_channels), k.transpose(-2, -1))
            if self.window_size is not None:
                key_rel = self._get_rel_emb(self.emb_rel_k, t_s)
                rel_logits = torch.matmul(q / math.sqrt(self.k_channels), key_rel.unsqueeze(0).transpose(-2, -1))
                scores = scores + self._rel_to_abs(rel_logits)

            if attn_mask is not None:
                scores = scores.masked_fill(attn_mask == 0, -1e4)
            p_attn = self.drop(F.softmax(scores, dim=-1))
            out = torch.matmul(p_attn, v)
            if self.window_size is not None:
                rel_weights = self._abs_to_rel(p_attn)
                val_rel = self._get_rel_emb(self.emb_rel_v, t_s)
                out = out + torch.matmul(rel_weights, val_rel.unsqueeze(0))
            out = out.transpose(2, 3).contiguous().view(b, d, t_t)
            return self.conv_o(out)

        def _get_rel_emb(self, rel_emb, length):
            pad_len = max(length - (self.window_size + 1), 0)
            sl_start = max((self.window_size + 1) - length, 0)
            sl_end = sl_start + 2 * length - 1
            if pad_len > 0:
                padded = F.pad(rel_emb, _convert_pad_shape([[0, 0], [pad_len, pad_len], [0, 0]]))
            else:
                padded = rel_emb
            return padded[:, sl_start:sl_end]

        def _rel_to_abs(self, x):
            b, h, l, _ = x.size()
            x = F.pad(x, _convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, 1]]))
            x_flat = x.view(b, h, l * 2 * l)
            x_flat = F.pad(x_flat, _convert_pad_shape([[0, 0], [0, 0], [0, l - 1]]))
            x_final = x_flat.view(b, h, l + 1, 2 * l - 1)[:, :, :l, l - 1:]
            return x_final

        def _abs_to_rel(self, x):
            b, h, l, _ = x.size()
            x = F.pad(x, _convert_pad_shape([[0, 0], [0, 0], [0, 0], [0, l - 1]]))
            x_flat = x.view(b, h, l * l + l * (l - 1))
            x_flat = F.pad(x_flat, _convert_pad_shape([[0, 0], [0, 0], [l, 0]]))
            x_final = x_flat.view(b, h, l, 2 * l)[:, :, :, 1:]
            return x_final

    class _FFN(nn.Module):
        def __init__(self, in_ch, out_ch, filter_ch, kernel_size, p_dropout=0.0):
            super().__init__()
            self.kernel_size = kernel_size
            self.conv_1 = nn.Conv1d(in_ch, filter_ch, kernel_size)
            self.conv_2 = nn.Conv1d(filter_ch, out_ch, kernel_size)
            self.drop = nn.Dropout(p_dropout)

        def _pad(self, x):
            if self.kernel_size == 1:
                return x
            pl = (self.kernel_size - 1) // 2
            pr = self.kernel_size // 2
            return F.pad(x, [pl, pr])

        def forward(self, x, x_mask):
            x = self.conv_1(self._pad(x * x_mask))
            x = torch.relu(x)
            x = self.drop(x)
            x = self.conv_2(self._pad(x * x_mask))
            return x * x_mask

    class _Encoder(nn.Module):
        def __init__(self, hidden_channels, filter_channels, n_heads, n_layers, kernel_size=1, p_dropout=0.0, window_size=10):
            super().__init__()
            self.n_layers = n_layers
            self.drop = nn.Dropout(p_dropout)
            self.attn_layers = nn.ModuleList()
            self.norm_layers_1 = nn.ModuleList()
            self.ffn_layers = nn.ModuleList()
            self.norm_layers_2 = nn.ModuleList()
            for _ in range(n_layers):
                self.attn_layers.append(_MultiHeadAttention(hidden_channels, hidden_channels, n_heads, p_dropout, window_size))
                self.norm_layers_1.append(_LayerNorm(hidden_channels))
                self.ffn_layers.append(_FFN(hidden_channels, hidden_channels, filter_channels, kernel_size, p_dropout))
                self.norm_layers_2.append(_LayerNorm(hidden_channels))

        def forward(self, x, x_mask):
            attn_mask = x_mask.unsqueeze(2) * x_mask.unsqueeze(-1)
            x = x * x_mask
            for i in range(self.n_layers):
                y = self.attn_layers[i](x, x, attn_mask)
                x = self.norm_layers_1[i](x + self.drop(y))
                y = self.ffn_layers[i](x, x_mask)
                x = self.norm_layers_2[i](x + self.drop(y))
            return x * x_mask

    class _TextEncoder(nn.Module):
        def __init__(self, in_channels, out_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=True):
            super().__init__()
            self.out_channels = out_channels
            self.hidden_channels = hidden_channels
            self.emb_phone = nn.Linear(in_channels, hidden_channels)
            self.lrelu = nn.LeakyReLU(0.1, inplace=True)
            self.emb_pitch = nn.Embedding(256, hidden_channels) if f0 else None
            self.encoder = _Encoder(hidden_channels, filter_channels, n_heads, n_layers, kernel_size, float(p_dropout))
            self.proj = nn.Conv1d(hidden_channels, out_channels * 2, 1)

        def forward(self, phone, pitch, lengths):
            if pitch is not None and self.emb_pitch is not None:
                x = self.emb_phone(phone) + self.emb_pitch(pitch)
            else:
                x = self.emb_phone(phone)
            x = x * math.sqrt(self.hidden_channels)
            x = self.lrelu(x)
            x = torch.transpose(x, 1, -1)
            x_mask = torch.unsqueeze(_sequence_mask(lengths, x.size(2)), 1).to(x.dtype)
            x = self.encoder(x * x_mask, x_mask)
            stats = self.proj(x) * x_mask
            m, logs = torch.split(stats, self.out_channels, dim=1)
            return m, logs, x_mask

    class _WN(nn.Module):
        def __init__(self, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=0, p_dropout=0.0):
            super().__init__()
            self.hidden_channels = hidden_channels
            self.n_layers = n_layers
            self.gin_channels = gin_channels
            self.in_layers = nn.ModuleList()
            self.res_skip_layers = nn.ModuleList()
            self.drop = nn.Dropout(p_dropout)
            if gin_channels != 0:
                self.cond_layer = weight_norm(nn.Conv1d(gin_channels, 2 * hidden_channels * n_layers, 1), name="weight")
            for i in range(n_layers):
                dilation = dilation_rate ** i
                padding = int((kernel_size * dilation - dilation) / 2)
                self.in_layers.append(weight_norm(nn.Conv1d(hidden_channels, 2 * hidden_channels, kernel_size, dilation=dilation, padding=padding), name="weight"))
                res_skip_ch = 2 * hidden_channels if i < n_layers - 1 else hidden_channels
                self.res_skip_layers.append(weight_norm(nn.Conv1d(hidden_channels, res_skip_ch, 1), name="weight"))

        def forward(self, x, x_mask, g=None):
            output = torch.zeros_like(x)
            n_ch_t = torch.IntTensor([self.hidden_channels])
            if g is not None:
                g = self.cond_layer(g)
            for i in range(self.n_layers):
                x_in = self.in_layers[i](x)
                g_l = g[:, i * 2 * self.hidden_channels:(i + 1) * 2 * self.hidden_channels, :] if g is not None else torch.zeros_like(x_in)
                acts = _fused_add_tanh_sigmoid_multiply(x_in, g_l, n_ch_t)
                acts = self.drop(acts)
                res_skip = self.res_skip_layers[i](acts)
                if i < self.n_layers - 1:
                    x = (x + res_skip[:, :self.hidden_channels, :]) * x_mask
                    output = output + res_skip[:, self.hidden_channels:, :]
                else:
                    output = output + res_skip
            return output * x_mask

        def remove_weight_norm(self):
            if self.gin_channels != 0:
                remove_weight_norm(self.cond_layer)
            for l in self.in_layers:
                remove_weight_norm(l)
            for l in self.res_skip_layers:
                remove_weight_norm(l)

    class _Flip(nn.Module):
        def forward(self, x, *args, reverse=False, **kwargs):
            return torch.flip(x, [1])

    class _ResidualCouplingLayer(nn.Module):
        def __init__(self, channels, hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=0.0, gin_channels=0):
            super().__init__()
            self.half_channels = channels // 2
            self.pre = nn.Conv1d(self.half_channels, hidden_channels, 1)
            self.enc = _WN(hidden_channels, kernel_size, dilation_rate, n_layers, p_dropout=p_dropout, gin_channels=gin_channels)
            self.post = nn.Conv1d(hidden_channels, self.half_channels, 1)

        def forward(self, x, x_mask, g=None, reverse=False):
            x0, x1 = torch.split(x, [self.half_channels, self.half_channels], 1)
            h = self.pre(x0) * x_mask
            h = self.enc(h, x_mask, g=g)
            m = self.post(h) * x_mask
            x1 = (x1 - m) * x_mask if reverse else (m + x1) * x_mask
            return torch.cat([x0, x1], 1)

        def remove_weight_norm(self):
            self.enc.remove_weight_norm()

    class _ResidualCouplingBlock(nn.Module):
        def __init__(self, channels, hidden_channels, kernel_size, dilation_rate, n_layers, n_flows=4, gin_channels=0):
            super().__init__()
            self.flows = nn.ModuleList()
            for _ in range(n_flows):
                self.flows.append(_ResidualCouplingLayer(channels, hidden_channels, kernel_size, dilation_rate, n_layers, gin_channels=gin_channels))
                self.flows.append(_Flip())

        def forward(self, x, x_mask, g=None, reverse=False):
            if not reverse:
                for flow in self.flows:
                    x = flow(x, x_mask, g=g, reverse=False)
            else:
                for flow in reversed(self.flows):
                    x = flow(x, x_mask, g=g, reverse=True)
            return x

        def remove_weight_norm(self):
            for i in range(0, len(self.flows), 2):
                self.flows[i].remove_weight_norm()

    class _ResBlock1(nn.Module):
        def __init__(self, channels, kernel_size=3, dilation=(1, 3, 5)):
            super().__init__()
            self.convs1 = nn.ModuleList([
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=_get_padding(kernel_size, dilation[0]))),
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=_get_padding(kernel_size, dilation[1]))),
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[2], padding=_get_padding(kernel_size, dilation[2]))),
            ])
            self.convs2 = nn.ModuleList([
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=1, padding=_get_padding(kernel_size, 1))),
            ])

        def forward(self, x):
            for c1, c2 in zip(self.convs1, self.convs2):
                xt = F.leaky_relu(x, 0.1)
                xt = c1(xt)
                xt = F.leaky_relu(xt, 0.1)
                xt = c2(xt)
                x = xt + x
            return x

        def remove_weight_norm(self):
            for l in self.convs1:
                remove_weight_norm(l)
            for l in self.convs2:
                remove_weight_norm(l)

    class _ResBlock2(nn.Module):
        def __init__(self, channels, kernel_size=3, dilation=(1, 3)):
            super().__init__()
            self.convs = nn.ModuleList([
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[0], padding=_get_padding(kernel_size, dilation[0]))),
                weight_norm(Conv1d(channels, channels, kernel_size, 1, dilation=dilation[1], padding=_get_padding(kernel_size, dilation[1]))),
            ])

        def forward(self, x):
            for c in self.convs:
                xt = F.leaky_relu(x, 0.1)
                xt = c(xt)
                x = xt + x
            return x

        def remove_weight_norm(self):
            for l in self.convs:
                remove_weight_norm(l)

    class _SineGen(nn.Module):
        def __init__(self, samp_rate, harmonic_num=0, sine_amp=0.1, noise_std=0.003, voiced_threshold=0.0):
            super().__init__()
            self.sine_amp = sine_amp
            self.noise_std = noise_std
            self.harmonic_num = harmonic_num
            self.dim = harmonic_num + 1
            self.sampling_rate = samp_rate
            self.voiced_threshold = voiced_threshold

        def forward(self, f0, upp):
            with torch.no_grad():
                f0 = f0[:, None].transpose(1, 2)
                f0_buf = torch.zeros(f0.shape[0], f0.shape[1], self.dim, device=f0.device)
                f0_buf[:, :, 0] = f0[:, :, 0]
                for idx in range(self.harmonic_num):
                    f0_buf[:, :, idx + 1] = f0_buf[:, :, 0] * (idx + 2)

                rad_values = (f0_buf / self.sampling_rate) % 1.0
                rand_ini = torch.rand(f0_buf.shape[0], f0_buf.shape[2], device=f0.device)
                rand_ini[:, 0] = 0.0
                rad_values[:, 0, :] = rad_values[:, 0, :] + rand_ini
                tmp_over_one = torch.cumsum(rad_values, 1)
                tmp_over_one *= upp
                tmp_over_one = F.interpolate(tmp_over_one.transpose(2, 1), scale_factor=float(upp), mode="linear", align_corners=True).transpose(2, 1)
                rad_values = F.interpolate(rad_values.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
                tmp_over_one %= 1.0
                tmp_over_one_idx = (tmp_over_one[:, 1:, :] - tmp_over_one[:, :-1, :]) < 0
                cum_shift = torch.zeros_like(tmp_over_one)
                cum_shift[:, 1:, :] = tmp_over_one_idx * -1.0
                sines = torch.sin(torch.cumsum(rad_values + cum_shift, dim=1) * 2.0 * math.pi) * self.sine_amp

                uv = (f0 > self.voiced_threshold).float()
                uv = F.interpolate(uv.transpose(2, 1), scale_factor=float(upp), mode="nearest").transpose(2, 1)
                noise_amp = uv * self.noise_std + (1.0 - uv) * self.sine_amp / 3.0
                noise = noise_amp * torch.randn_like(sines)
                return sines * uv + noise, uv, noise

    class _SourceModuleHnNSF(nn.Module):
        def __init__(self, sampling_rate, harmonic_num=0, sine_amp=0.1, add_noise_std=0.003, voiced_threshold=0.0):
            super().__init__()
            self.l_sin_gen = _SineGen(sampling_rate, harmonic_num, sine_amp, add_noise_std, voiced_threshold)
            self.l_linear = nn.Linear(harmonic_num + 1, 1)
            self.l_tanh = nn.Tanh()

        def forward(self, x, upp=1):
            sine_wavs, uv, _ = self.l_sin_gen(x, upp)
            sine_wavs = sine_wavs.to(dtype=self.l_linear.weight.dtype)
            sine_merge = self.l_tanh(self.l_linear(sine_wavs))
            return sine_merge, None, None

    class _GeneratorNSF(nn.Module):
        def __init__(self, initial_channel, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels, sr):
            super().__init__()
            self.num_kernels = len(resblock_kernel_sizes)
            self.num_upsamples = len(upsample_rates)
            self.upp = int(np.prod(upsample_rates))
            self.m_source = _SourceModuleHnNSF(sampling_rate=sr, harmonic_num=0)
            self.noise_convs = nn.ModuleList()
            self.conv_pre = Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
            resblk_cls = _ResBlock1 if str(resblock) == "1" else _ResBlock2
            self.ups = nn.ModuleList()
            self.resblocks = nn.ModuleList()

            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                c_cur = upsample_initial_channel // (2 ** (i + 1))
                self.ups.append(weight_norm(ConvTranspose1d(upsample_initial_channel // (2 ** i), c_cur, k, u, padding=(k - u) // 2)))
                if i + 1 < len(upsample_rates):
                    stride_f0 = int(np.prod(upsample_rates[i + 1:]))
                    self.noise_convs.append(Conv1d(1, c_cur, kernel_size=stride_f0 * 2, stride=stride_f0, padding=stride_f0 // 2))
                else:
                    self.noise_convs.append(Conv1d(1, c_cur, kernel_size=1))
                for k_r, d_r in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(resblk_cls(c_cur, k_r, d_r))

            self.conv_post = Conv1d(c_cur, 1, 7, 1, padding=3, bias=False)
            if gin_channels != 0:
                self.cond = Conv1d(gin_channels, upsample_initial_channel, 1)

        def forward(self, x, f0, g=None):
            har_source, _, _ = self.m_source(f0, self.upp)
            har_source = har_source.transpose(1, 2)
            x = self.conv_pre(x)
            if g is not None:
                x = x + self.cond(g)
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, 0.1)
                x = self.ups[i](x)
                x = x + self.noise_convs[i](har_source)
                xs = None
                for j in range(self.num_kernels):
                    rb_out = self.resblocks[i * self.num_kernels + j](x)
                    xs = rb_out if xs is None else (xs + rb_out)
                x = xs / self.num_kernels
            x = F.leaky_relu(x)
            x = self.conv_post(x)
            return torch.tanh(x)

        def remove_weight_norm(self):
            for l in self.ups:
                remove_weight_norm(l)
            for l in self.resblocks:
                l.remove_weight_norm()

    class _GeneratorNoF0(nn.Module):
        def __init__(self, initial_channel, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels):
            super().__init__()
            self.num_kernels = len(resblock_kernel_sizes)
            self.num_upsamples = len(upsample_rates)
            self.conv_pre = Conv1d(initial_channel, upsample_initial_channel, 7, 1, padding=3)
            resblk_cls = _ResBlock1 if str(resblock) == "1" else _ResBlock2
            self.ups = nn.ModuleList()
            self.resblocks = nn.ModuleList()
            for i, (u, k) in enumerate(zip(upsample_rates, upsample_kernel_sizes)):
                c_cur = upsample_initial_channel // (2 ** (i + 1))
                self.ups.append(weight_norm(ConvTranspose1d(upsample_initial_channel // (2 ** i), c_cur, k, u, padding=(k - u) // 2)))
                for k_r, d_r in zip(resblock_kernel_sizes, resblock_dilation_sizes):
                    self.resblocks.append(resblk_cls(c_cur, k_r, d_r))
            self.conv_post = Conv1d(c_cur, 1, 7, 1, padding=3, bias=False)
            if gin_channels != 0:
                self.cond = Conv1d(gin_channels, upsample_initial_channel, 1)

        def forward(self, x, g=None):
            x = self.conv_pre(x)
            if g is not None:
                x = x + self.cond(g)
            for i in range(self.num_upsamples):
                x = F.leaky_relu(x, 0.1)
                x = self.ups[i](x)
                xs = None
                for j in range(self.num_kernels):
                    rb_out = self.resblocks[i * self.num_kernels + j](x)
                    xs = rb_out if xs is None else (xs + rb_out)
                x = xs / self.num_kernels
            x = F.leaky_relu(x)
            x = self.conv_post(x)
            return torch.tanh(x)

        def remove_weight_norm(self):
            for l in self.ups:
                remove_weight_norm(l)
            for l in self.resblocks:
                l.remove_weight_norm()

    class _SynthesizerRVC(nn.Module):
        """Universal RVC v1 (256-dim) & v2 (768-dim) inference Synthesizer (F0 and non-F0)."""
        def __init__(self, spec_channels, segment_size, inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, spk_embed_dim, gin_channels, sr, version="v2", use_f0=True):
            super().__init__()
            self.version = version
            self.use_f0 = bool(use_f0)
            in_ch = 768 if version == "v2" else 256
            self.enc_p = _TextEncoder(in_ch, inter_channels, hidden_channels, filter_channels, n_heads, n_layers, kernel_size, p_dropout, f0=self.use_f0)
            if self.use_f0:
                self.dec = _GeneratorNSF(inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels=gin_channels, sr=sr)
            else:
                self.dec = _GeneratorNoF0(inter_channels, resblock, resblock_kernel_sizes, resblock_dilation_sizes, upsample_rates, upsample_initial_channel, upsample_kernel_sizes, gin_channels=gin_channels)
            self.flow = _ResidualCouplingBlock(inter_channels, hidden_channels, 5, 1, 3, gin_channels=gin_channels)
            self.emb_g = nn.Embedding(spk_embed_dim, gin_channels)

        def infer(self, phone, phone_lengths, pitch, nsff0, sid):
            g = self.emb_g(sid).unsqueeze(-1)
            m_p, logs_p, x_mask = self.enc_p(phone, pitch, phone_lengths)
            z_p = (m_p + torch.exp(logs_p) * torch.randn_like(m_p) * 0.66666) * x_mask
            z = self.flow(z_p, x_mask, g=g, reverse=True)
            if self.use_f0:
                o = self.dec(z * x_mask, nsff0, g=g)
            else:
                o = self.dec(z * x_mask, g=g)
            return o

        def remove_weight_norm(self):
            self.dec.remove_weight_norm()
            self.flow.remove_weight_norm()

    if HAS_TRANSFORMERS:
        class _HubertWithFinalProj(HubertModel):
            def __init__(self, config):
                super().__init__(config)
                self.final_proj = nn.Linear(config.hidden_size, config.classifier_proj_size)


# =============================================================================
# 3) CONTENTVEC, TORCHFCPE & RVC MODEL DOWNLOAD / LOAD MANAGERS
# =============================================================================
def _get_device() -> str:
    if HAS_TORCH and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def ensure_contentvec(progress_cb=None):
    """Download once (if needed) and cache `lengyue233/content-vec-best` in `models/rvc/contentvec/`."""
    global _CONTENTVEC_CACHE
    if not is_rvc_available():
        raise RuntimeError("Faltan librerías PyTorch/Transformers para el motor RVC v2.")
    with _RVC_LOCK:
        if _CONTENTVEC_CACHE is not None:
            return _CONTENTVEC_CACHE

    os.makedirs(CONTENTVEC_DIR, exist_ok=True)
    cfg_p = os.path.join(CONTENTVEC_DIR, "config.json")
    bin_p = os.path.join(CONTENTVEC_DIR, "pytorch_model.bin")
    if not os.path.isfile(cfg_p):
        _download_with_progress(
            "https://huggingface.co/lengyue233/content-vec-best/resolve/main/config.json",
            cfg_p, label="ContentVec config", progress_cb=progress_cb, p0=16, p1=18, timeout=45,
        )
    if not (os.path.isfile(bin_p) and os.path.getsize(bin_p) > 50_000_000):
        ok = _download_with_progress(
            "https://huggingface.co/lengyue233/content-vec-best/resolve/main/pytorch_model.bin",
            bin_p, label="ContentVec HuBERT IA (una sola vez)", progress_cb=progress_cb, p0=18, p1=30, timeout=300,
        )
        if not ok:
            raise RuntimeError("No se pudo descargar ContentVec desde HuggingFace. Revisa tu conexión a internet.")

    if progress_cb:
        progress_cb(31, "Cargando codificador vocal ContentVec...")
    dev = _get_device()
    model = _HubertWithFinalProj.from_pretrained(CONTENTVEC_DIR)
    model.eval().to(dev)
    with _RVC_LOCK:
        _CONTENTVEC_CACHE = (model, dev)
    return _CONTENTVEC_CACHE


def _get_fcpe_rvc():
    global _FCPE_CACHE
    if not HAS_TORCHFCPE:
        return None, "cpu"
    with _RVC_LOCK:
        if _FCPE_CACHE is not None:
            return _FCPE_CACHE
        dev = _get_device()
        _FCPE_CACHE = (_spawn_fcpe(device=dev), dev)
        return _FCPE_CACHE


def _find_pth_and_index(folder: str) -> tuple[str, str]:
    pth_best, idx_best = "", ""
    for root, _, files in os.walk(folder):
        for fn in sorted(files):
            low = fn.lower()
            fp = os.path.join(root, fn)
            if low.endswith(".pth") and not low.startswith("g_") and not low.startswith("d_"):
                if not pth_best or os.path.getsize(fp) > os.path.getsize(pth_best):
                    pth_best = fp
            elif low.endswith(".index") and "trained" not in low:
                if not idx_best or os.path.getsize(fp) > os.path.getsize(idx_best):
                    idx_best = fp
    if not pth_best:
        for root, _, files in os.walk(folder):
            for fn in sorted(files):
                if fn.lower().endswith(".pth"):
                    pth_best = os.path.join(root, fn)
                    break
    return pth_best, idx_best


def ensure_rvc_model(model_id: str, progress_cb=None) -> tuple[str, str, dict]:
    """Return `(pth_path, index_path, meta_spec)` for a built-in or custom uploaded RVC v2 model."""
    mid = str(model_id or "").strip()

    # 1) Custom uploaded RVC model
    if mid.startswith("rvccustom-"):
        cdir = _custom_rvc_dir()
        meta_p = os.path.join(cdir, "index.json")
        if os.path.isfile(meta_p):
            saved = json.load(open(meta_p, "r", encoding="utf-8"))
            entry = next((e for e in (saved.get("models") or []) if e.get("id") == mid), None)
            if entry:
                pth_p = os.path.join(cdir, entry.get("pth", ""))
                idx_p = os.path.join(cdir, entry.get("index", "")) if entry.get("index") else ""
                if os.path.isfile(pth_p):
                    return pth_p, (idx_p if os.path.isfile(idx_p) else ""), {
                        "name": entry.get("name", mid),
                        "default_pitch": 0,
                        "index_rate": 0.65,
                        "protect": 0.33,
                        "target_median_midi": 64.0,
                    }
        raise FileNotFoundError(f"Modelo RVC personalizado '{mid}' no encontrado.")

    # 2) Built-in community Boyfriend RVC v2 model
    spec = COMMUNITY_RVC_MODELS.get(mid)
    if not spec:
        spec = COMMUNITY_RVC_MODELS["rvc_bf_kits"]

    mdir = os.path.join(RVC_MODELS_DIR, spec["dir_name"])
    os.makedirs(mdir, exist_ok=True)
    pth_p, idx_p = _find_pth_and_index(mdir)
    if not (pth_p and os.path.isfile(pth_p)):
        zp = os.path.join(mdir, "model.zip")
        ok = _download_with_progress(
            spec["url"], zp, label=spec["name"], progress_cb=progress_cb, p0=31, p1=40, timeout=240,
        )
        if not ok:
            raise RuntimeError(f"No se pudo descargar el modelo RVC '{spec['name']}'.")
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(mdir)
        try:
            os.remove(zp)
        except OSError:
            pass
        pth_p, idx_p = _find_pth_and_index(mdir)

    if not pth_p:
        raise RuntimeError(f"El paquete RVC '{spec['name']}' no contenía ningún archivo .pth válido.")
    return pth_p, idx_p, spec


def _load_rvc_synthesizer(pth_path: str, index_path: str = ""):
    key = f"{os.path.abspath(pth_path)}::{int(os.path.getmtime(pth_path))}"
    with _RVC_LOCK:
        if key in _SYNTH_CACHE:
            return _SYNTH_CACHE[key]

    cpt = torch.load(pth_path, map_location="cpu", weights_only=False)
    cfg = list(cpt["config"])
    tgt_sr = int(cfg[-1])
    # Fix speaker embedding size to actual checkpoint shape
    emb_w = cpt["weight"].get("emb_g.weight")
    if emb_w is not None:
        cfg[-3] = int(emb_w.shape[0])
    version = str(cpt.get("version", "v1")).lower()
    if "enc_p.emb_phone.weight" in cpt["weight"]:
        version = "v2" if int(cpt["weight"]["enc_p.emb_phone.weight"].shape[1]) == 768 else "v1"
    use_f0 = bool(int(cpt.get("f0", 1)))

    dev = _get_device()
    net_g = _SynthesizerRVC(*cfg, version=version, use_f0=use_f0)
    net_g.load_state_dict(cpt["weight"], strict=False)
    net_g.eval()
    try:
        net_g.remove_weight_norm()
    except Exception:
        pass
    net_g.to(dev)

    # Load optional FAISS .index for authentic voice timbre retrieval!
    faiss_index = None
    big_npy = None
    if HAS_FAISS and index_path and os.path.isfile(index_path):
        try:
            faiss_index = faiss.read_index(index_path)
            big_npy = faiss_index.reconstruct_n(0, faiss_index.ntotal)
        except Exception as exc:
            print(f"[RVC] Aviso cargando índice FAISS ({index_path}): {exc}")
            faiss_index = None
            big_npy = None

    bundle = {
        "net_g": net_g,
        "tgt_sr": tgt_sr,
        "version": version,
        "use_f0": use_f0,
        "device": dev,
        "faiss_index": faiss_index,
        "big_npy": big_npy,
    }
    with _RVC_LOCK:
        _SYNTH_CACHE[key] = bundle
    return bundle


def install_custom_rvc_model(name: str, raw_bytes: bytes, orig_filename: str = "model.zip", role: str = "any") -> dict:
    """Install a user-uploaded RVC v2 `.zip` (Weights.gg / HuggingFace) or `.pth` file into MOD_DIR/data/rvc_models/."""
    if not is_rvc_available():
        raise RuntimeError("Faltan PyTorch o Transformers en este entorno para instalar modelos RVC v2.")

    cdir = _custom_rvc_dir()
    clean_name = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ()]", "", str(name or "").strip())[:32].strip()
    if not clean_name:
        clean_name = os.path.splitext(os.path.basename(orig_filename))[0][:28] or "Mi Voz RVC"
    cid = f"rvccustom-{slugify_song_id(clean_name)[:22] or 'voice'}"
    mdir = os.path.join(cdir, cid)
    if os.path.isdir(mdir):
        shutil.rmtree(mdir, ignore_errors=True)
    os.makedirs(mdir, exist_ok=True)

    ext = os.path.splitext(orig_filename or "")[1].lower()
    if ext == ".zip" or (len(raw_bytes) >= 4 and raw_bytes[:2] == b"PK"):
        tmp_z = os.path.join(mdir, "_upload.zip")
        with open(tmp_z, "wb") as f:
            f.write(raw_bytes)
        try:
            with zipfile.ZipFile(tmp_z, "r") as zf:
                zf.extractall(mdir)
        finally:
            try:
                os.remove(tmp_z)
            except OSError:
                pass
    elif ext == ".pth":
        with open(os.path.join(mdir, f"{cid}.pth"), "wb") as f:
            f.write(raw_bytes)
    else:
        shutil.rmtree(mdir, ignore_errors=True)
        raise ValueError("Sube un archivo .zip (de Weights.gg / HuggingFace) o un archivo .pth de RVC v2.")

    pth_p, idx_p = _find_pth_and_index(mdir)
    if not pth_p:
        shutil.rmtree(mdir, ignore_errors=True)
        raise ValueError("El archivo subido no contiene ningún modelo RVC (.pth) válido.")

    # Validate checkpoint immediately so corrupted/non-RVC files fail gracefully!
    try:
        cpt = torch.load(pth_p, map_location="cpu", weights_only=False)
        if not isinstance(cpt, dict) or "weight" not in cpt or "config" not in cpt:
            raise ValueError("El archivo .pth no tiene el formato estándar de RVC v1/v2.")
        tgt_sr = int(cpt["config"][-1])
    except Exception as exc:
        shutil.rmtree(mdir, ignore_errors=True)
        raise ValueError(f"No se pudo validar el modelo RVC: {exc}") from exc

    meta_p = os.path.join(cdir, "index.json")
    cur = {"models": []}
    if os.path.isfile(meta_p):
        try:
            cur = json.load(open(meta_p, "r", encoding="utf-8"))
        except Exception:
            cur = {"models": []}

    entries = [e for e in (cur.get("models") or []) if e.get("id") != cid]
    entry = {
        "id": cid,
        "name": f"{clean_name} (RVC v2)",
        "role": role if role in ("bf", "rival", "any") else "any",
        "kind": "rvc",
        "pth": os.path.relpath(pth_p, cdir).replace("\\", "/"),
        "index": os.path.relpath(idx_p, cdir).replace("\\", "/") if idx_p else "",
        "sr": tgt_sr,
        "notes": tgt_sr // 1000,
        "createdAt": int(time.time()),
    }
    entries.insert(0, entry)
    json.dump({"models": entries}, open(meta_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return entry


# =============================================================================
# 4) CHUNKED SILENCE-AWARE RVC v2 VOICE CONVERSION PIPELINE
# =============================================================================
def _f0_to_coarse(f0: np.ndarray, f0_min: float = 50.0, f0_max: float = 1100.0) -> np.ndarray:
    f0_mel_min = 1127.0 * math.log(1.0 + f0_min / 700.0)
    f0_mel_max = 1127.0 * math.log(1.0 + f0_max / 700.0)
    f0_mel = 1127.0 * np.log(1.0 + np.maximum(f0, 0.0) / 700.0)
    mask = f0_mel > 0.0
    f0_mel[mask] = (f0_mel[mask] - f0_mel_min) * 254.0 / (f0_mel_max - f0_mel_min) + 1.0
    f0_mel[f0_mel <= 1.0] = 1.0
    f0_mel[f0_mel > 255.0] = 255.0
    return np.rint(f0_mel).astype(np.int64)


def _extract_f0_16k(y16: np.ndarray, p_len: int, f0_up_key: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Extract 100 Hz F0 via TorchFCPE (or WORLD dio fallback) and apply semitone transposition."""
    fcpe_model, fcpe_dev = _get_fcpe_rvc()
    f0 = None
    if fcpe_model is not None:
        try:
            x = y16.astype(np.float32)
            pk = float(np.max(np.abs(x))) + 1e-8
            if pk > 0.95:
                x = x * (0.94 / pk)
            t_in = torch.from_numpy(x).unsqueeze(0).unsqueeze(-1).to(fcpe_dev)
            with torch.no_grad():
                f0_t = fcpe_model.infer(
                    t_in, sr=16000, decoder_mode="local_argmax", threshold=0.006,
                    f0_min=55.0, f0_max=1100.0, interp_uv=False, output_interp_target_length=p_len,
                )
            f0 = f0_t.squeeze().cpu().numpy().astype(np.float64)
        except Exception:
            f0 = None

    if f0 is None:
        import pyworld as pw
        f0_d, t = pw.dio(y16.astype(np.float64), 16000, f0_floor=55.0, f0_ceil=1100.0, frame_period=10.0, speed=2)
        f0 = pw.stonemask(y16.astype(np.float64), f0_d, t, 16000)
        if len(f0) != p_len:
            f0 = np.interp(np.linspace(0, max(0, len(f0) - 1), p_len), np.arange(len(f0)), f0)

    if len(f0) < p_len:
        f0 = np.pad(f0, (0, p_len - len(f0)))
    else:
        f0 = f0[:p_len]

    f0 = np.where(f0 > 45.0, f0 * (2.0 ** (float(f0_up_key) / 12.0)), 0.0)
    f0 = np.clip(f0, 0.0, 1200.0)
    f0_coarse = _f0_to_coarse(f0)
    return f0_coarse, f0.astype(np.float32)


def _convert_chunk_rvc(
    chunk_16k: np.ndarray,
    hubert_model,
    hubert_dev: str,
    synth_bundle: dict,
    f0_up_key: float = 0.0,
    index_rate: float = 0.65,
    protect: float = 0.33,
) -> np.ndarray:
    """Convert one voiced 16 kHz mono chunk through ContentVec -> FAISS -> RVC v2 -> tgt_sr."""
    net_g = synth_bundle["net_g"]
    tgt_sr = synth_bundle["tgt_sr"]
    version = synth_bundle["version"]
    use_f0 = synth_bundle["use_f0"]
    dev = synth_bundle["device"]
    faiss_index = synth_bundle["faiss_index"]
    big_npy = synth_bundle["big_npy"]

    # Pad chunk edges by 0.25s so ContentVec & NSF-HiFiGAN have zero edge boundary artifacts!
    pad_16 = 4000
    x_pad = np.pad(chunk_16k.astype(np.float32), (pad_16, pad_16), mode="reflect")
    p_len = len(x_pad) // 160

    # 1) ContentVec HuBERT feature extraction (50 Hz -> 2x upsampled to 100 Hz)
    feats_t = torch.from_numpy(x_pad).float().unsqueeze(0).to(hubert_dev)
    with torch.no_grad():
        if version == "v2":
            out = hubert_model(feats_t)
            feats = out.last_hidden_state  # [1, T_50, 768]
        else:
            out = hubert_model(feats_t, output_hidden_states=True)
            feats = hubert_model.final_proj(out.hidden_states[9])  # [1, T_50, 256]

    feats0 = feats.clone() if (protect < 0.5 and use_f0) else None

    # 2) Optional FAISS .index retrieval (blends target character's exact vocal timbre & pronunciation!)
    if faiss_index is not None and big_npy is not None and index_rate > 0.0:
        try:
            npy = feats[0].cpu().numpy().astype(np.float32)
            if npy.shape[1] == big_npy.shape[1]:
                score, ix = faiss_index.search(npy, k=8)
                weight = np.square(1.0 / np.maximum(score, 1e-6))
                weight /= np.sum(weight, axis=1, keepdims=True)
                npy_ret = np.sum(big_npy[ix] * np.expand_dims(weight, axis=2), axis=1)
                feats_ret = torch.from_numpy(npy_ret).unsqueeze(0).to(dev, dtype=feats.dtype)
                feats = feats_ret * float(index_rate) + feats.to(dev) * (1.0 - float(index_rate))
        except Exception:
            pass

    # Upsample features 50 Hz -> 100 Hz to match F0 frame rate
    feats = F.interpolate(feats.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1)
    if feats0 is not None:
        feats0 = F.interpolate(feats0.permute(0, 2, 1), scale_factor=2, mode="nearest").permute(0, 2, 1).to(dev)

    # 3) Extract exact 100 Hz F0 via TorchFCPE
    f0_coarse_np, f0_np = _extract_f0_16k(x_pad, feats.shape[1], f0_up_key=f0_up_key)
    p_len = min(feats.shape[1], len(f0_np))
    feats = feats[:, :p_len, :].to(dev)

    # Protect voiceless consonants & crisp breaths (keeps lyrics crystal clear!)
    if feats0 is not None and protect < 0.5 and use_f0:
        feats0 = feats0[:, :p_len, :]
        pitchff = torch.from_numpy(f0_np[:p_len]).to(dev)
        pitchff = torch.where(pitchff > 0.0, torch.ones_like(pitchff), torch.full_like(pitchff, float(protect))).unsqueeze(0).unsqueeze(-1)
        feats = feats * pitchff + feats0 * (1.0 - pitchff)

    phone_lengths = torch.LongTensor([p_len]).to(dev)
    pitch_t = torch.LongTensor(f0_coarse_np[:p_len]).unsqueeze(0).to(dev) if use_f0 else None
    nsff0_t = torch.from_numpy(f0_np[:p_len]).float().unsqueeze(0).to(dev) if use_f0 else None
    sid_t = torch.LongTensor([0]).to(dev)

    with torch.no_grad():
        audio_out = net_g.infer(feats, phone_lengths, pitch_t, nsff0_t, sid_t)[0, 0].cpu().float().numpy()

    # Trim edge padding cleanly back to exact chunk length at `tgt_sr`
    pad_out = int(round(pad_16 * (tgt_sr / 16000.0)))
    want_len = int(round(len(chunk_16k) * (tgt_sr / 16000.0)))
    if len(audio_out) > pad_out * 2:
        audio_out = audio_out[pad_out:pad_out + want_len]
    if len(audio_out) < want_len:
        audio_out = np.pad(audio_out, (0, want_len - len(audio_out)))
    else:
        audio_out = audio_out[:want_len]

    # Gentle RMS envelope matching so RVC preserves original singer's soft/loud dynamics!
    hop_in = 320  # 20ms at 16k
    hop_out = max(1, int(round(0.020 * tgt_sr)))
    n_b = min(len(chunk_16k) // hop_in, len(audio_out) // hop_out)
    if n_b >= 4:
        r_in = np.sqrt(np.mean(chunk_16k[:n_b * hop_in].reshape(n_b, hop_in) ** 2, axis=1) + 1e-10)
        r_out = np.sqrt(np.mean(audio_out[:n_b * hop_out].reshape(n_b, hop_out) ** 2, axis=1) + 1e-10)
        # Gate pure silence strictly to 0.0 so zero background hiss leaks during pauses
        p95_in = float(np.percentile(r_in, 95)) + 1e-6
        gate = np.clip((r_in - p95_in * 0.03) / max(1e-5, p95_in * 0.06), 0.0, 1.0)
        # Blend 40% original dynamics ratio for lively expressive phrasing
        ratio = np.clip(r_in / np.maximum(r_out, 0.015), 0.45, 2.2)
        env_blk = (0.60 + 0.40 * ratio) * gate
        xs = (np.arange(n_b) + 0.5) * hop_out
        env_sr = np.interp(np.arange(len(audio_out)), xs, env_blk)
        audio_out = audio_out * env_sr

    return np.clip(audio_out, -0.98, 0.98).astype(np.float32)


def convert_vocal_track_rvc(
    voc_mono: np.ndarray,
    model_id: str = "rvc_bf_kits",
    f0_up_key=None,
    index_rate: float = None,
    protect: float = None,
    sr: int = SR,
    progress_cb=None,
    p_start: int = 38,
    p_end: int = 76,
    label: str = "Boyfriend IA (RVC v2)",
) -> np.ndarray:
    """
    Convert an entire mono 44.1 kHz vocal stem (`voc_mono`) into the target RVC v2 voice!
    - Automatically skips silent instrumental breaks (massive speed boost & zero hiss!).
    - Splits long voiced sections into ~14s chunks with smooth 120ms overlap-add crossfades.
    - Returns a 44.1 kHz mono float32 array of exact length `len(voc_mono)`.
    """
    n_samp = len(voc_mono)
    if n_samp < 1024 or float(np.max(np.abs(voc_mono))) < 1e-4:
        return np.zeros(n_samp, dtype=np.float32)

    hubert_model, hubert_dev = ensure_contentvec(progress_cb=progress_cb)
    pth_p, idx_p, spec = ensure_rvc_model(model_id, progress_cb=progress_cb)
    if progress_cb:
        progress_cb(max(p_start - 2, 36), f"Cargando red neuronal {spec.get('name', label)}...")
    bundle = _load_rvc_synthesizer(pth_p, idx_p)
    tgt_sr = int(bundle["tgt_sr"])

    eff_idx_rate = float(spec.get("index_rate", 0.65) if index_rate is None else index_rate)
    eff_protect = float(spec.get("protect", 0.33) if protect is None else protect)

    # Clean 80 Hz HPF before resampling to 16 kHz (removes Demucs low-end rumble!)
    sos_hp = signal.butter(2, 80.0 / (sr * 0.5), btype="high", output="sos")
    voc_clean = signal.sosfiltfilt(sos_hp, voc_mono.astype(np.float64)).astype(np.float32)

    g16 = math.gcd(int(sr), 16000)
    y16 = signal.resample_poly(voc_clean.astype(np.float64), 16000 // g16, int(sr) // g16).astype(np.float32)
    n16 = len(y16)

    # Auto-detect optimal pitch shift if `f0_up_key` is None or "auto" (e.g. deep male vocals -> +3..+6 st for Boyfriend!)
    if isinstance(f0_up_key, str) and f0_up_key.strip().lower() in ("", "auto", "none"):
        f0_up_key = None
    if f0_up_key is None:
        pitch_shift = float(spec.get("default_pitch", 0.0))
        try:
            # Measure quick median pitch on middle active 45s to see if singer is way too low/high for BF!
            mid_a = max(0, (n16 - 16000 * 45) // 2)
            sub = y16[mid_a:min(n16, mid_a + 16000 * 45)]
            _, f0_probe = _extract_f0_16k(sub, max(10, len(sub) // 160), f0_up_key=0.0)
            v_f0 = f0_probe[f0_probe > 65.0]
            if len(v_f0) >= 30:
                med_midi = float(np.median(69.0 + 12.0 * np.log2(v_f0 / 440.0)))
                tgt_med = float(spec.get("target_median_midi", 64.0))
                # Only shift if singer is far outside BF's natural vocal range (keep subtle & musical!)
                if med_midi < tgt_med - 9.0:
                    pitch_shift = float(round(min(12.0, tgt_med - med_midi - 4.0)))
                elif med_midi > tgt_med + 10.0:
                    pitch_shift = float(round(max(-12.0, tgt_med - med_midi + 4.0)))
        except Exception:
            pitch_shift = 0.0
    else:
        pitch_shift = float(np.clip(float(f0_up_key), -12.0, 12.0))

    # Find active voiced intervals in 16 kHz (50ms blocks) so we skip pure instrumental silences!
    blk = 800  # 50ms at 16k
    n_blk = n16 // blk
    if n_blk < 2:
        return np.zeros(n_samp, dtype=np.float32)
    rms_b = np.sqrt(np.mean(y16[:n_blk * blk].reshape(n_blk, blk) ** 2, axis=1) + 1e-12)
    p95 = float(np.percentile(rms_b, 95)) + 1e-6
    act = rms_b > max(0.004, p95 * 0.045)

    # Merge voiced blocks separated by < 0.75s into contiguous vocal regions
    regions = []
    i = 0
    while i < n_blk:
        if not act[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j < n_blk:
            if act[j]:
                gap = 0
            else:
                gap += 1
                if gap > 15:  # > 0.75s silence -> split region
                    break
            j += 1
        end_b = j - gap
        s0_16 = max(0, (i - 3) * blk)
        s1_16 = min(n16, (end_b + 4) * blk)
        if s1_16 - s0_16 >= 3200:
            regions.append((s0_16, s1_16))
        i = max(end_b + 1, i + 1)

    if not regions:
        return np.zeros(n_samp, dtype=np.float32)

    # Split any long region (> 14s) into overlapping 14s chunks (0.20s overlap) for bounded RAM & smooth progress!
    max_chunk_16 = 14 * 16000
    ov_16 = int(0.20 * 16000)
    chunks = []
    for r0, r1 in regions:
        if (r1 - r0) <= max_chunk_16:
            chunks.append((r0, r1, False, False))
        else:
            pos = r0
            while pos < r1:
                c1 = min(r1, pos + max_chunk_16)
                has_prev = (pos > r0)
                has_next = (c1 < r1)
                chunks.append((pos, c1, has_prev, has_next))
                if c1 >= r1:
                    break
                pos = c1 - ov_16

    out_tgt_len = int(round(n_samp * (tgt_sr / float(sr))))
    out_tgt = np.zeros(out_tgt_len, dtype=np.float32)
    ov_tgt = int(round(0.20 * tgt_sr))
    fade_edge = int(round(0.025 * tgt_sr))

    total_c = len(chunks)
    for idx, (c0, c1, has_prev, has_next) in enumerate(chunks):
        if progress_cb:
            pct = p_start + int((idx / float(max(1, total_c))) * max(1, p_end - p_start))
            progress_cb(pct, f"Clonando voz {label} ({idx + 1}/{total_c} fragmentos)...")

        conv = _convert_chunk_rvc(
            y16[c0:c1], hubert_model, hubert_dev, bundle,
            f0_up_key=pitch_shift, index_rate=eff_idx_rate, protect=eff_protect,
        )
        # Apply smooth overlap-add window at chunk boundaries
        fl = ov_tgt if has_prev else min(fade_edge, len(conv) // 6)
        fr = ov_tgt if has_next else min(fade_edge, len(conv) // 6)
        if fl > 4 and fl < len(conv):
            conv[:fl] *= np.linspace(0.0, 1.0, fl, dtype=np.float32)
        if fr > 4 and fr < len(conv):
            conv[-fr:] *= np.linspace(1.0, 0.0, fr, dtype=np.float32)

        t0_out = int(round(c0 * (tgt_sr / 16000.0)))
        t1_out = min(out_tgt_len, t0_out + len(conv))
        if t1_out > t0_out:
            out_tgt[t0_out:t1_out] += conv[:t1_out - t0_out]

    # Resample cleanly from model `tgt_sr` (e.g. 48000) -> Studio `SR` (44100)!
    if tgt_sr != sr:
        gr = math.gcd(int(sr), int(tgt_sr))
        out_44 = signal.resample_poly(out_tgt.astype(np.float64), int(sr) // gr, int(tgt_sr) // gr).astype(np.float32)
    else:
        out_44 = out_tgt

    if len(out_44) < n_samp:
        out_44 = np.pad(out_44, (0, n_samp - len(out_44)))
    else:
        out_44 = out_44[:n_samp]
    return np.clip(out_44, -0.98, 0.98).astype(np.float32)
