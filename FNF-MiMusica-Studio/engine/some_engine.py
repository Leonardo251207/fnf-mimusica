"""
Standalone, zero-bloat PyTorch inference engine for OpenVPI SOME
(Singing-Oriented MIDI Extractor, MIT/Apache open-source singing AST model).
Trained exclusively on human singing voices to detect exact note onsets,
offsets (true sustained holds ignoring vibrato!), and continuous MIDI pitch.
"""
import os
import threading
import urllib.request
import zipfile
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from einops import rearrange
from librosa.filters import mel as librosa_mel

from .config import STUDIO_DIR

SOME_DIR = os.path.join(STUDIO_DIR, "models", "some")
SOME_CKPT_SUBDIR = os.path.join(SOME_DIR, "0119_continuous256_5spk")
SOME_CKPT_PATH = os.path.join(SOME_CKPT_SUBDIR, "model_ckpt_steps_100000_simplified.ckpt")
SOME_CFG_PATH = os.path.join(SOME_CKPT_SUBDIR, "config.yaml")
SOME_RELEASE_URL = "https://github.com/openvpi/SOME/releases/download/v1.0.0-baseline/0119_continuous128_5spk.zip"

_LOCK = threading.Lock()
_SOME_INSTANCE = None


# ---------------------------------------------------------------------------
# Compact SOME Conformer Architecture (exact state_dict match with official ckpt)
# ---------------------------------------------------------------------------
class _GLU(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        out, gate = x.chunk(2, dim=self.dim)
        return out * gate.sigmoid()


class _Attention(nn.Module):
    def __init__(self, dim, heads=4, dim_head=32, conditiondim=None):
        super().__init__()
        if conditiondim is None:
            conditiondim = dim
        self.scale = dim_head ** -0.5
        self.heads = heads
        hidden_dim = dim_head * heads
        self.to_q = nn.Linear(dim, hidden_dim, bias=False)
        self.to_kv = nn.Linear(conditiondim, hidden_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(hidden_dim, dim))

    def forward(self, q, kv=None, mask=None):
        if kv is None:
            kv = q
        q = self.to_q(q)
        k, v = self.to_kv(kv).chunk(2, dim=2)
        q, k, v = map(lambda t: rearrange(t, "b t (h c) -> b h t c", h=self.heads), (q, k, v))
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = rearrange(out, "b h t c -> b t (h c)", h=self.heads)
        return self.to_out(out)


class _ConformConv(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 31, DropoutL=0.1, bias: bool = True):
        super().__init__()
        self.act2 = nn.SiLU()
        self.act1 = _GLU(1)
        self.pointwise_conv1 = nn.Conv1d(channels, 2 * channels, kernel_size=1, stride=1, padding=0, bias=bias)
        padding = (kernel_size - 1) // 2
        self.depthwise_conv = nn.Conv1d(channels, channels, kernel_size, stride=1, padding=padding, groups=channels, bias=bias)
        self.norm = nn.BatchNorm1d(channels)
        self.pointwise_conv2 = nn.Conv1d(channels, channels, kernel_size=1, stride=1, padding=0, bias=bias)
        self.drop = nn.Dropout(DropoutL) if DropoutL > 0.0 else nn.Identity()

    def forward(self, x):
        x = x.transpose(1, 2)
        x = self.act1(self.pointwise_conv1(x))
        x = self.depthwise_conv(x)
        x = self.norm(x)
        x = self.act2(x)
        x = self.pointwise_conv2(x)
        return self.drop(x).transpose(1, 2)


class _ConformFFN(nn.Module):
    def __init__(self, dim, DropoutL1: float = 0.1, DropoutL2: float = 0.1):
        super().__init__()
        self.ln1 = nn.Linear(dim, dim * 4)
        self.ln2 = nn.Linear(dim * 4, dim)
        self.drop1 = nn.Dropout(DropoutL1) if DropoutL1 > 0.0 else nn.Identity()
        self.drop2 = nn.Dropout(DropoutL2) if DropoutL2 > 0.0 else nn.Identity()
        self.act = nn.SiLU()

    def forward(self, x):
        return self.drop2(self.ln2(self.drop1(self.act(self.ln1(x)))))


class _ConformBlock(nn.Module):
    def __init__(self, dim: int, kernel_size: int = 31, conv_drop: float = 0.1, ffn_latent_drop: float = 0.1,
                 ffn_out_drop: float = 0.1, attention_drop: float = 0.1, attention_heads: int = 4,
                 attention_heads_dim: int = 64):
        super().__init__()
        self.ffn1 = _ConformFFN(dim, ffn_latent_drop, ffn_out_drop)
        self.ffn2 = _ConformFFN(dim, ffn_latent_drop, ffn_out_drop)
        self.att = _Attention(dim, heads=attention_heads, dim_head=attention_heads_dim)
        self.attdrop = nn.Dropout(attention_drop) if attention_drop > 0.0 else nn.Identity()
        self.conv = _ConformConv(dim, kernel_size=kernel_size, DropoutL=conv_drop)
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.norm3 = nn.LayerNorm(dim)
        self.norm4 = nn.LayerNorm(dim)
        self.norm5 = nn.LayerNorm(dim)

    def forward(self, x, mask=None):
        x = self.ffn1(self.norm1(x)) * 0.5 + x
        x = self.attdrop(self.att(self.norm2(x), mask=mask)) + x
        x = self.conv(self.norm3(x)) + x
        x = self.ffn2(self.norm4(x)) * 0.5 + x
        return self.norm5(x)


class _Gcf(nn.Module):
    def __init__(self, **kw):
        super().__init__()
        self.att1 = _ConformBlock(**kw)
        self.att2 = _ConformBlock(**kw)
        dim = kw["dim"]
        self.glu1 = nn.Sequential(nn.Linear(dim, dim * 2), _GLU(2))
        self.glu2 = nn.Sequential(nn.Linear(dim, dim * 2), _GLU(2))

    def forward(self, midi, bound):
        midi = self.att1(midi)
        bound = self.att2(bound)
        return midi + self.glu2(bound), bound + self.glu1(midi)


class _GmidiConform(nn.Module):
    def __init__(self, lay: int, dim: int, indim: int, outdim: int, use_lay_skip: bool, **kw):
        super().__init__()
        self.inln = nn.Linear(indim, dim)
        self.inln1 = nn.Linear(indim, dim)
        self.outln = nn.Linear(dim, outdim)
        self.cutheard = nn.Linear(dim, 1)
        self.lay = lay
        self.use_lay_skip = use_lay_skip
        self.cf_lay = nn.ModuleList([_Gcf(dim=dim, **kw) for _ in range(lay)])
        self.att1 = _ConformBlock(dim=dim, **kw)
        self.att2 = _ConformBlock(dim=dim, **kw)

    def forward(self, x, pitch, mask=None):
        x1 = x.clone()
        x = self.inln(x)
        x1 = self.inln1(x1)
        if mask is not None:
            x = x.masked_fill(~mask.unsqueeze(-1), 0)
        for layer in self.cf_lay:
            x, x1 = layer(x, x1)
            if mask is not None:
                x = x.masked_fill(~mask.unsqueeze(-1), 0)
        x, x1 = self.att1(x), self.att2(x1)
        cutprp = torch.sigmoid(self.cutheard(x1)).squeeze(-1)
        midiout = self.outln(x)
        return midiout, cutprp


class _MidiConformsWrapper(nn.Module):
    def __init__(self, config):
        super().__init__()
        cfg = dict(config["midi_extractor_args"])
        cfg.update({"indim": config["units_dim"], "outdim": config["midi_num_bins"]})
        self.model = _GmidiConform(**cfg)

    def forward(self, x, f0, mask=None):
        midi, bound = self.model(x, f0, mask)
        return torch.sigmoid(midi), bound


class _MelSpec(nn.Module):
    def __init__(self, n_mels, sr, win_len, hop_len, fmin, fmax, clamp=1e-5):
        super().__init__()
        basis = librosa_mel(sr=sr, n_fft=win_len, n_mels=n_mels, fmin=fmin, fmax=fmax, htk=True)
        self.register_buffer("mel_basis", torch.from_numpy(basis).float())
        self.register_buffer("hann", torch.hann_window(win_len))
        self.win_len = win_len
        self.hop_len = hop_len
        self.clamp = clamp

    def forward(self, audio):
        pad_l = self.win_len // 2
        pad_r = (self.win_len + 1) // 2
        audio = F.pad(audio, (pad_l, pad_r))
        fft = torch.stft(audio, n_fft=self.win_len, hop_length=self.hop_len, win_length=self.win_len,
                         window=self.hann, center=False, return_complex=True)
        mel_out = torch.matmul(self.mel_basis, fft.abs())
        return torch.log(torch.clamp(mel_out, min=self.clamp))


def _decode_probs(probs, vmin, vmax, deviation, threshold):
    num_bins = int(probs.shape[-1])
    interval = (vmax - vmin) / (num_bins - 1)
    width = int(3 * deviation / interval)
    idx = torch.arange(num_bins, device=probs.device)[None, None, :]
    idx_values = idx * interval + vmin
    center = torch.argmax(probs, dim=-1, keepdim=True)
    start = torch.clip(center - width, min=0)
    end = torch.clip(center + width + 1, max=num_bins)
    mask = (idx >= start) & (idx < end)
    weights = probs * mask
    w_sum = weights.sum(dim=2)
    vals = (weights * idx_values).sum(dim=2) / (w_sum + (w_sum == 0))
    rest = probs.max(dim=-1)[0] < threshold
    return vals, rest


def _decode_bounds(bounds):
    b_step = bounds.cumsum(dim=1).round().long()
    b_inc = torch.diff(
        b_step, dim=1,
        prepend=torch.full((bounds.shape[0], 1), -1, dtype=b_step.dtype, device=b_step.device),
    ) > 0
    return b_inc.long().cumsum(dim=1)


def _decode_notes(frame2item, values, masks, threshold=0.5):
    b = frame2item.shape[0]
    space = frame2item.max() + 1
    item_dur = frame2item.new_zeros(b, space).scatter_add(1, frame2item, torch.ones_like(frame2item))[:, 1:]
    item_unmasked = frame2item.new_zeros(b, space).scatter_add(1, frame2item, masks.long())[:, 1:]
    item_masks = (item_unmasked / item_dur.clamp(min=1)) >= threshold

    v_q = values.round().long().clamp(0, 127)
    hist = frame2item.new_zeros(b, space * 128).scatter_add(
        1, frame2item * 128 + v_q, torch.ones_like(frame2item) * masks.long()
    ).unflatten(1, [space, 128])[:, 1:, :]
    center = hist.float().argmax(dim=2).to(dtype=values.dtype)
    v_center = torch.gather(F.pad(center, [1, 0]), 1, frame2item)
    near = masks & (values >= v_center - 0.5) & (values <= v_center + 0.5)
    valid_dur = frame2item.new_zeros(b, space).scatter_add(1, frame2item, near.long())[:, 1:]
    item_vals = values.new_zeros(b, space).scatter_add(1, frame2item, values * near)[:, 1:] / (valid_dur + (valid_dur == 0))
    return item_vals, item_dur, item_masks


def _slice_audio_by_silence(wav: np.ndarray, sr: int = 44100, max_chunk_s: float = 18.0):
    """Slice vocal track into active singing chunks <= 18s (keeps Conformer attention fast on CPU!)."""
    hop = int(0.02 * sr)
    n_fr = max(1, len(wav) // hop)
    rms = np.array([float(np.sqrt(np.mean(wav[k * hop:(k + 1) * hop] ** 2))) for k in range(n_fr)], dtype=np.float32)
    sil_thr = max(0.008, float(np.percentile(rms, 90)) * 0.04) if len(rms) else 0.01

    chunks = []
    max_fr = int(max_chunk_s / 0.02)
    cur = 0
    while cur < n_fr:
        # Skip leading silence
        while cur < n_fr and rms[cur] < sil_thr:
            cur += 1
        if cur >= n_fr:
            break
        start_f = max(0, cur - 6)
        # Advance until long silence (>= 0.4s) or max_chunk_s
        end_f = start_f
        sil_run = 0
        while end_f < n_fr and (end_f - start_f) < max_fr:
            if rms[end_f] < sil_thr:
                sil_run += 1
                if sil_run >= 20 and (end_f - start_f) >= 40:
                    break
            else:
                sil_run = 0
            end_f += 1
        # If hit max_chunk_s without silence, cut at quietest frame in last 4s
        if end_f < n_fr and sil_run < 10 and (end_f - start_f) >= max_fr:
            back = max(start_f + 40, end_f - 200)
            end_f = back + int(np.argmin(rms[back:end_f]))

        s0 = start_f * hop
        s1 = min(len(wav), (end_f + 6) * hop)
        if s1 - s0 >= int(0.25 * sr):
            chunks.append((s0 / float(sr), wav[s0:s1]))
        cur = max(end_f + 1, cur + 1)
    return chunks


def ensure_some_checkpoint() -> bool:
    if os.path.exists(SOME_CKPT_PATH) and os.path.exists(SOME_CFG_PATH):
        return True
    try:
        os.makedirs(SOME_DIR, exist_ok=True)
        zip_p = os.path.join(SOME_DIR, "_some_ckpt.zip")
        urllib.request.urlretrieve(SOME_RELEASE_URL, zip_p)
        with zipfile.ZipFile(zip_p, "r") as zf:
            zf.extractall(SOME_DIR)
        os.remove(zip_p)
        return os.path.exists(SOME_CKPT_PATH) and os.path.exists(SOME_CFG_PATH)
    except Exception as exc:
        print(f"[SOME] No se pudo descargar checkpoint (usando fallback Basic Pitch): {exc}")
        return False


class _SomeEngine:
    def __init__(self):
        self.config = yaml.safe_load(open(SOME_CFG_PATH, "r", encoding="utf-8"))
        self.model = _MidiConformsWrapper(self.config).eval()
        raw_sd = torch.load(SOME_CKPT_PATH, map_location="cpu", weights_only=False)["state_dict"]
        sd = {k[6:]: v for k, v in raw_sd.items() if k.startswith("model.")}
        self.model.load_state_dict(sd, strict=True)
        self.mel = _MelSpec(
            n_mels=self.config["units_dim"],
            sr=self.config["audio_sample_rate"],
            win_len=self.config["win_size"],
            hop_len=self.config["hop_size"],
            fmin=self.config["fmin"],
            fmax=self.config["fmax"],
        )
        self.timestep = float(self.config["hop_size"]) / float(self.config["audio_sample_rate"])

    def transcribe(self, voc_st: np.ndarray, sr: int = 44100):
        mono = voc_st.mean(axis=1).astype(np.float32) if voc_st.ndim > 1 else voc_st.astype(np.float32)
        if sr != self.config["audio_sample_rate"]:
            import librosa
            mono = librosa.resample(mono, orig_sr=sr, target_sr=self.config["audio_sample_rate"]).astype(np.float32)
            sr = self.config["audio_sample_rate"]

        # Mild loudness normalize if quiet
        pk = float(np.max(np.abs(mono)))
        if pk < 1e-4:
            return []
        if pk < 0.45:
            mono = mono * (0.70 / pk)

        chunks = _slice_audio_by_silence(mono, sr=sr, max_chunk_s=16.0)
        out = []
        with torch.no_grad():
            for offset_s, chunk in chunks:
                wt = torch.from_numpy(chunk).unsqueeze(0)
                units = self.mel(wt).transpose(1, 2)
                if units.shape[1] < 4:
                    continue
                pitch = torch.zeros(units.shape[:2], dtype=torch.float32)
                masks = torch.ones_like(pitch, dtype=torch.bool)
                probs, bounds = self.model(units, pitch, mask=masks)
                probs *= masks[..., None]
                bounds *= masks
                u2n = _decode_bounds(bounds) * masks
                m_pred, r_pred = _decode_probs(
                    probs,
                    vmin=self.config["midi_min"],
                    vmax=self.config["midi_max"],
                    deviation=self.config["midi_prob_deviation"],
                    threshold=self.config["rest_threshold"],
                )
                nm, nd, nmask = _decode_notes(u2n, m_pred, (~r_pred) & masks)
                nm_np = nm.squeeze(0).numpy()
                nd_np = nd.squeeze(0).numpy() * self.timestep
                nr_np = (~nmask).squeeze(0).numpy()
                cur = offset_s
                for mv, dv, rv in zip(nm_np, nd_np, nr_np):
                    d_f = float(dv)
                    if not rv and d_f >= 0.045 and 36.0 <= float(mv) <= 92.0:
                        out.append({
                            "t0": round(cur, 4),
                            "t1": round(cur + d_f, 4),
                            "midi": round(float(mv), 2),
                            "amp": 0.72,
                            "engine": "some",
                        })
                    cur += d_f
        out.sort(key=lambda x: x["t0"])
        return out


def get_some_engine():
    global _SOME_INSTANCE
    with _LOCK:
        if _SOME_INSTANCE is not None:
            return _SOME_INSTANCE
        if not ensure_some_checkpoint():
            return None
        try:
            _SOME_INSTANCE = _SomeEngine()
            return _SOME_INSTANCE
        except Exception as exc:
            print(f"[SOME] Error cargando modelo SOME: {exc}")
            return None


def transcribe_singing_some(voc_st: np.ndarray, sr: int = 44100):
    eng = get_some_engine()
    if eng is None:
        return []
    return eng.transcribe(voc_st, sr=sr)
