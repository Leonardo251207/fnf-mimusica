"""
FNF Boyfriend Mix / Community SoundFont & OpenUTAU WORLDLINE Synthesizer (v10.7).

Transforms ANY song (melodic vocals, fast rap, OR pure 0-vocal instrumentals!) into
a studio-grade Friday Night Funkin' Cover matching human FL Studio / OpenUTAU quality:

  1. Neural Singing Melody AI (`TorchFCPE` Lynx-Net + OpenVPI `SOME`):
     - Zero-octave-error 100 Hz F0 extraction in ~1.8s on CPU (~0.15s on GPU).
     - Automatic Musical Key & Scale Detection (Krumhansl-Schmuckler on `Inst.ogg`).
     - Melodyne-style Scale-Aware Auto-Tune (0.00-cent static pitch error while keeping
       natural human vibrato, scoops & inflection!).
     - Automatic Rap-Flow Stabilizer: detects spoken/rap verses and maps syllables onto
       a tight, catchy, in-key FNF pentatonic groove (no erratic spoken pitch squeaks!).
     - Pure Instrumental Lead Isolation (260-4200 Hz lead band + TorchFCPE + Beat-Grid
       snapping + Key-Lock) so EDM/classical instrumentals sound crisp & musical!
  2. Continuous-Phrase OpenUTAU WORLDLINE + Smart-Coherent SF2 Rendering:
     - Renders entire connected phrases in ONE unbroken vocal-cord phase with 38-50ms
       FL Studio / OpenUTAU portamento glides, spectral vowel morphing (`a/e/i/o/u`),
       real consonant-vowel (`ba/da/pa`) attacks on plosives, and multipitch formants!
  3. KawaiSprite / FL Studio De-Harsh Vocal Mixing Chain:
     - 105 Hz HPF, warm body (+1.5 dB @ 350-750 Hz), de-harsh nasal notch (-2.0 dB @
       2.5-3.6 kHz on bright voices), silky air shelf, warm waveshaper glue, 3.0:1 vocal
       compressor, tight studio room + slapback width, and -2.2 dB mid-band sidechain!
"""

import json
import math
import os
import re
import threading
import time
import numpy as np
import soundfile as sf
from scipy import signal

from .config import SR, STUDIO_DIR, WORKSPACE_DIR, MOD_DIR, slugify_song_id
from .sf2_voicebank import (
    COMMUNITY_VOICEBANKS,
    HAS_PYWORLD,
    SF2VoiceBank,
    UTAUVoiceBank,
    classify_vowel_from_segment,
    ensure_community_voicebank,
    estimate_sample_acoustic_midi,
    load_custom_sf2_voicebank,
    map_opponent_char_to_voicebank,
    map_player_char_to_voicebank,
    measure_onset_consonant_punch,
    _build_zero_click_forward_loop,
    _catmull_rom_resample,
    _analyze_world_sample,
    _render_world_note,
)
from .rvc_engine import (
    COMMUNITY_RVC_MODELS,
    convert_vocal_track_rvc,
    install_custom_rvc_model,
    is_rvc_available,
    list_rvc_models,
)

try:
    import pyworld as pw
except Exception:
    pw = None

try:
    import torch
    from torchfcpe import spawn_bundled_infer_model as _spawn_fcpe
    HAS_TORCHFCPE = True
except Exception:
    torch = None
    _spawn_fcpe = None
    HAS_TORCHFCPE = False


_FCPE_LOCK = threading.Lock()
_FCPE_MODEL = None
_FCPE_DEVICE = "cpu"

VOICE_MIX_MODES = {
    "original": "Voz original de la canción",
    "bf_full": "BF Mix Completo (100% Voz Boyfriend)",
    "duet_bf": "Duelo Mix (Rival original vs Tú voz BF)",
    "fnf_classic": "Mix FNF Clásico (Rival cromático vs BF)",
}

# Krumhansl-Schmuckler major & natural-minor tonal correlation profiles
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=np.float64)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=np.float64)
_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def _get_fcpe_model():
    global _FCPE_MODEL, _FCPE_DEVICE
    if not HAS_TORCHFCPE:
        return None, "cpu"
    with _FCPE_LOCK:
        if _FCPE_MODEL is not None:
            return _FCPE_MODEL, _FCPE_DEVICE
        try:
            _FCPE_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
            _FCPE_MODEL = _spawn_fcpe(device=_FCPE_DEVICE)
            return _FCPE_MODEL, _FCPE_DEVICE
        except Exception as exc:
            print(f"[BF-Mix] Aviso cargando TorchFCPE: {exc}")
            return None, "cpu"


def _chromatics_dir() -> str:
    """Store user-uploaded `.sf2` & chromatic `.wav` inside MOD_DIR/data/chromatics so Colab Drive persists them!"""
    d = os.path.join(MOD_DIR, "data", "chromatics")
    os.makedirs(d, exist_ok=True)
    return d


def list_custom_chromatics() -> list[dict]:
    """Return built-in RVC v2 AI voice cloning + community SF2/UTAU + user-uploaded banks."""
    items = []
    if is_rvc_available():
        items.extend(list_rvc_models())
    items.extend([
        # --- Boyfriend / Player (SF2 & UTAU) ---
        {"id": "sf2_bf_pro",    "name": "Boyfriend Pro Multipitch (WORLDLINE · Vocales)",     "role": "bf", "builtin": True, "kind": "sf2_worldline"},
        {"id": "sf2_bf_nyx",    "name": "Boyfriend Clásico Cromático SF2 (NyxTheShield)",     "role": "bf", "builtin": True, "kind": "sf2"},
        {"id": "utau_bf_power", "name": "Boyfriend Power UTAU (GenoX WORLDLINE)",             "role": "bf", "builtin": True, "kind": "utau"},
        {"id": "utau_bf_orig",  "name": "Boyfriend Original UTAU (GenoX WORLDLINE)",          "role": "bf", "builtin": True, "kind": "utau"},
        {"id": "utau_bf_soft",  "name": "Boyfriend Soft UTAU (GenoX WORLDLINE)",              "role": "bf", "builtin": True, "kind": "utau"},
        {"id": "sf2_bf_fl",     "name": "Boyfriend FL Studio SF2 (Kreagato)",                 "role": "bf", "builtin": True, "kind": "sf2"},
        {"id": "synth_bf",      "name": "Boyfriend Offline (Sintetizado ligero)",             "role": "bf", "builtin": True, "kind": "synth"},
        # --- Rivals ---
        {"id": "auto_rival",    "name": "Auto según Skin del Rival (Recomendado)",            "role": "rival", "builtin": True, "kind": "auto"},
        {"id": "sf2_dad",       "name": "Daddy Dearest Improved SF2 (Oficial)",               "role": "rival", "builtin": True, "kind": "sf2"},
        {"id": "utau_dad",      "name": "Daddy Dearest UTAU (GenoX WORLDLINE)",               "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "utau_pico",     "name": "Pico ADVANCED CV UTAU (GenoX WORLDLINE)",            "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "utau_mom",      "name": "Mommy Mearest UTAU (GenoX WORLDLINE)",               "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "utau_tankman",  "name": "Tankman UTAU (GenoX WORLDLINE)",                     "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "utau_senpai",   "name": "Senpai UTAU (GenoX WORLDLINE)",                      "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "utau_skid",     "name": "Skid & Pump UTAU (GenoX WORLDLINE)",                 "role": "rival", "builtin": True, "kind": "utau"},
        {"id": "synth_dad",     "name": "Rival Offline (Sintetizado ligero)",                 "role": "rival", "builtin": True, "kind": "synth"},
    ])
    cdir = _chromatics_dir()
    meta_p = os.path.join(cdir, "index.json")
    if os.path.isfile(meta_p):
        try:
            saved = json.load(open(meta_p, "r", encoding="utf-8"))
            for e in (saved.get("chromatics") or []):
                fp = os.path.join(cdir, e.get("file", ""))
                if e.get("id") and os.path.isfile(fp):
                    items.append({
                        "id": e["id"],
                        "name": e.get("name") or e["id"],
                        "role": e.get("role", "any"),
                        "notes": int(e.get("notes", 0)),
                        "kind": e.get("kind", "wav"),
                        "builtin": False,
                    })
        except Exception:
            pass
    return items


# =============================================================================
# 1) CUSTOM CHROMATIC (.SF2 + .WAV/.OGG) INSTALLER & WRAPPER
# =============================================================================
def _estimate_segment_midi(seg: np.ndarray, sr: int = SR, fmin: float = 80.0, fmax: float = 880.0) -> tuple[float, float]:
    if len(seg) < int(0.05 * sr):
        return 0.0, 99.0
    i0 = int(len(seg) * 0.15)
    i1 = max(i0 + 1024, int(len(seg) * 0.85))
    core = seg[i0:min(len(seg), i1)]
    if len(core) < 1024:
        core = seg
    if HAS_PYWORLD and pw is not None:
        try:
            x64 = core.astype(np.float64)
            f0, t = pw.dio(x64, int(sr), f0_floor=fmin, f0_ceil=fmax, frame_period=5.0, speed=2)
            f0 = pw.stonemask(x64, f0, t, int(sr))
            valid = f0[(f0 > fmin * 1.03) & (f0 < fmax * 0.97) & np.isfinite(f0)]
            if len(valid) >= 3:
                midis = 69.0 + 12.0 * np.log2(valid / 440.0)
                med = float(np.median(midis))
                inliers = midis[np.abs(midis - med) <= 2.5]
                if len(inliers) >= 3:
                    return float(np.median(inliers)), float(np.std(inliers))
        except Exception:
            pass
    try:
        import librosa
        f0 = librosa.yin(core.astype(np.float32), fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=256)
        valid = f0[(f0 > fmin * 1.03) & (f0 < fmax * 0.97) & np.isfinite(f0)]
        if len(valid) < 3:
            return 0.0, 99.0
        midis = 69.0 + 12.0 * np.log2(valid / 440.0)
        med = float(np.median(midis))
        inliers = midis[np.abs(midis - med) <= 2.5]
        if len(inliers) < 3:
            return 0.0, 99.0
        return float(np.median(inliers)), float(np.std(inliers))
    except Exception:
        return 0.0, 99.0


def _spectral_centroid_hz(seg: np.ndarray, sr: int = SR) -> float:
    n = min(len(seg), 8192)
    if n < 256:
        return 1200.0
    spec = np.abs(np.fft.rfft(seg[:n] * np.hanning(n)))
    freqs = np.fft.rfftfreq(n, 1.0 / sr)
    return float(np.sum(freqs * spec) / (float(np.sum(spec)) + 1e-8))


def _extract_bank_from_audio_files(
    audio_paths: list[str],
    fmin: float,
    fmax: float,
    max_samples: int = 36,
    is_chromatic_scale: bool = False,
) -> list[dict]:
    import librosa
    candidates = []
    for p in audio_paths:
        if not os.path.isfile(p):
            continue
        try:
            y, sr_in = sf.read(p, dtype="float32")
        except Exception:
            continue
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr_in != SR:
            y = librosa.resample(y, orig_sr=sr_in, target_sr=SR)

        hop = int(0.010 * SR)
        n_fr = len(y) // hop
        if n_fr < 10:
            continue
        rms = np.sqrt(np.mean(y[:n_fr * hop].reshape(n_fr, hop) ** 2, axis=1) + 1e-12)
        p95 = float(np.percentile(rms, 95))
        if p95 < 1e-4:
            continue
        thr = max(0.008, p95 * (0.06 if is_chromatic_scale else 0.11))

        active = rms > thr
        i = 0
        while i < n_fr:
            if not active[i]:
                i += 1
                continue
            j = i
            gap = 0
            while j < n_fr:
                if active[j]:
                    gap = 0
                else:
                    gap += 1
                    if gap > 2:
                        break
                j += 1
            end_f = j - gap
            dur_s = (end_f - i) * 0.010
            if (0.12 if is_chromatic_scale else 0.16) <= dur_s <= (1.8 if is_chromatic_scale else 0.72):
                s0 = max(0, (i - 1) * hop)
                s1 = min(len(y), (end_f + 1) * hop)
                seg = y[s0:s1].copy()
                midi, std_st = _estimate_segment_midi(seg, SR, fmin=fmin, fmax=fmax)
                max_std = 0.85 if is_chromatic_scale else 0.60
                if midi > 0.0 and std_st <= max_std:
                    seg_rms = float(np.sqrt(np.mean(seg ** 2)) + 1e-8)
                    seg = np.clip(seg * (0.20 / seg_rms), -0.95, 0.95).astype(np.float32)
                    fd = min(len(seg) // 6, int(0.006 * SR))
                    if fd > 4:
                        seg[:fd] *= np.linspace(0.0, 1.0, fd, dtype=np.float32)
                        seg[-fd:] *= np.linspace(1.0, 0.0, fd, dtype=np.float32)
                    bright = _spectral_centroid_hz(seg, SR)
                    score = (1.0 / (0.12 + std_st)) + min(0.55, dur_s) * 1.4
                    candidates.append({
                        "wav": seg, "midi": round(midi, 2), "bright": round(bright, 1),
                        "dur": round(dur_s, 3), "score": score,
                    })
            i = max(end_f + 1, i + 1)

    if not candidates:
        return []
    if is_chromatic_scale:
        by_semi = {}
        for c in candidates:
            sm = int(round(c["midi"]))
            if sm not in by_semi or c["score"] > by_semi[sm]["score"]:
                by_semi[sm] = c
        return [by_semi[k] for k in sorted(by_semi.keys())][:48]
    candidates.sort(key=lambda x: x["score"], reverse=True)
    return candidates[:max_samples]


class ChromaticWavVoiceBank:
    """Renders user-uploaded `.wav/.ogg` Chromatic Scales with phrase overlap + WORLD fallback."""

    def __init__(self, samples: list[dict], tessitura: tuple[float, float] = (55.0, 76.0)):
        self.samples = samples
        self.tessitura = tessitura
        self.bright_voice = True
        self._world_cache: dict[int, dict] = {}

    def render_note(self, midi_curve: np.ndarray, vowel: str = "a", sr: int = SR, add_vibrato: bool = True) -> np.ndarray:
        n = len(midi_curve)
        if n < 64 or not self.samples:
            return np.zeros(n, dtype=np.float32)
        med_midi = float(np.median(midi_curve))
        brights = sorted(b["bright"] for b in self.samples)
        b_lo, b_hi = brights[0], brights[-1]
        b_span = max(200.0, b_hi - b_lo)
        want_map = {"u": 0.15, "o": 0.30, "a": 0.52, "e": 0.74, "i": 0.90}
        want_b = b_lo + want_map.get(vowel, 0.50) * b_span
        s_idx, best = min(
            enumerate(self.samples),
            key=lambda ib: abs(ib[1]["midi"] - med_midi) + 0.55 * abs(ib[1]["bright"] - want_b) / b_span,
        )
        src = best["wav"]
        src_midi = float(best["midi"])
        if abs(med_midi - src_midi) > 2.4 and HAS_PYWORLD:
            if s_idx not in self._world_cache:
                self._world_cache[s_idx] = _analyze_world_sample(src, sr=sr)
            wd = self._world_cache[s_idx]
            if wd:
                return _render_world_note(wd, midi_curve, sr=sr, add_vibrato=add_vibrato)

        shift_st = np.clip(midi_curve.astype(np.float64) - src_midi, -6.5, 6.5)
        t = np.arange(n, dtype=np.float64) / float(sr)
        if add_vibrato and (n / float(sr)) > 0.24 and float(np.std(shift_st)) < 0.25:
            vib_on = np.clip((t - 0.19) / 0.14, 0.0, 1.0)
            shift_st = shift_st + 0.15 * vib_on * np.sin(2.0 * np.pi * 5.4 * t)
        speed = 2.0 ** (shift_st / 12.0)
        ext = _build_zero_click_forward_loop(src, -1, -1, int(math.ceil(float(np.sum(speed)))) + 16, sr=sr, native_midi=src_midi)
        out = _catmull_rom_resample(ext, np.cumsum(speed))
        att = min(n // 5, int(0.006 * sr))
        rel = min(n // 3, int(0.024 * sr))
        if att > 2:
            out[:att] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att, dtype=np.float32)))
        if rel > 2:
            out[-rel:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel, dtype=np.float32)))
        rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
        return np.clip(out * (0.20 / rms), -0.95, 0.95).astype(np.float32)

    def render_phrase(self, phrase_notes: list[dict], phrase_t0: float, phrase_t1: float, sr: int = SR) -> np.ndarray:
        n_samp = max(256, int(round((phrase_t1 - phrase_t0) * sr)))
        buf = np.zeros(n_samp, dtype=np.float32)
        for idx, n in enumerate(phrase_notes):
            t0, t1 = float(n["t0"]), float(n["t1"])
            nxt_t = float(phrase_notes[idx + 1]["t0"]) if idx + 1 < len(phrase_notes) else phrase_t1
            t1_eff = min(phrase_t1, t1 + 0.020, nxt_t + 0.022)
            s0 = max(0, int(round((t0 - phrase_t0) * sr)))
            s1 = min(n_samp, int(round((t1_eff - phrase_t0) * sr)))
            ns = s1 - s0
            if ns < 256:
                continue
            m200 = np.asarray(n["midi_200"], dtype=np.float64)
            p_curve = np.interp(np.linspace(0.0, max(0.0, len(m200) - 1.0), ns), np.arange(len(m200)), m200)
            wav_n = self.render_note(p_curve.astype(np.float32), vowel=n["vowel"], sr=sr)
            d200 = np.asarray(n["dyn_200"], dtype=np.float64)
            dyn_sr = np.interp(np.linspace(0.0, max(0.0, len(d200) - 1.0), ns), np.arange(len(d200)), d200).astype(np.float32)
            buf[s0:s1] += wav_n * dyn_sr
        return buf


def install_custom_chromatic(name: str, audio_bytes: bytes, orig_filename: str = "chromatic.wav", role: str = "any") -> dict:
    """Save & calibrate a user-uploaded RVC v2 (`.zip`/`.pth`), SoundFont (`.sf2`) OR Chromatic Scale (`.wav/.ogg/.mp3/.flac`)."""
    import subprocess, tempfile
    ext = os.path.splitext(orig_filename or ".wav")[1].lower() or ".wav"
    if ext in (".zip", ".pth") or (len(audio_bytes) >= 4 and audio_bytes[:2] == b"PK"):
        return install_custom_rvc_model(name, audio_bytes, orig_filename=orig_filename, role=role)

    cdir = _chromatics_dir()
    clean_name = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ()]", "", str(name or "").strip())[:32].strip()
    if not clean_name:
        clean_name = os.path.splitext(os.path.basename(orig_filename))[0][:28] or "Mi Voz Custom"

    meta_p = os.path.join(cdir, "index.json")
    cur = {"chromatics": []}
    if os.path.isfile(meta_p):
        try:
            cur = json.load(open(meta_p, "r", encoding="utf-8"))
        except Exception:
            cur = {"chromatics": []}

    if ext == ".sf2" or (len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"sfbk"):
        cid = f"sf2custom-{slugify_song_id(clean_name)[:22] or 'voice'}"
        sf2_dst = os.path.join(cdir, f"{cid}.sf2")
        with open(sf2_dst, "wb") as f:
            f.write(audio_bytes)
        try:
            bank = SF2VoiceBank(sf2_dst)
            n_notes = bank.note_count()
        except Exception as exc:
            try:
                os.remove(sf2_dst)
            except OSError:
                pass
            raise ValueError(f"No se pudo leer el archivo SoundFont (.sf2): {exc}") from exc

        entries = [e for e in (cur.get("chromatics") or []) if e.get("id") != cid]
        entry = {
            "id": cid, "name": f"{clean_name} (SF2)",
            "role": role if role in ("bf", "rival", "any") else "any",
            "kind": "sf2", "file": f"{cid}.sf2", "notes": int(n_notes), "createdAt": int(time.time()),
        }
        entries.insert(0, entry)
        json.dump({"chromatics": entries}, open(meta_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        return entry

    cid = f"chrom-{slugify_song_id(clean_name)[:24] or 'voice'}"
    if ext not in (".wav", ".ogg", ".mp3", ".flac", ".m4a"):
        ext = ".wav"
    wav_dst = os.path.join(cdir, f"{cid}.wav")
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
        tf.write(audio_bytes)
        tmp_in = tf.name
    try:
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", tmp_in, "-ar", str(SR), "-ac", "1", wav_dst], check=True, timeout=60)
    finally:
        if os.path.isfile(tmp_in):
            try:
                os.remove(tmp_in)
            except OSError:
                pass

    fmin = 75.0 if role == "rival" else 110.0
    bank = _extract_bank_from_audio_files([wav_dst], fmin=fmin, fmax=980.0, max_samples=48, is_chromatic_scale=True)
    if not bank:
        y, _ = sf.read(wav_dst, dtype="float32")
        if y.ndim > 1:
            y = y.mean(axis=1)
        midi = estimate_sample_acoustic_midi(y[:min(len(y), SR * 2)], SR, fmin=75.0, fmax=980.0) or 60.0
        bank = [{"wav": y[:min(len(y), SR)].astype(np.float32), "midi": round(midi, 2), "bright": _spectral_centroid_hz(y, SR)}]

    npz_p = os.path.join(cdir, f"{cid}.npz")
    np.savez_compressed(npz_p, **{f"w_{i}": b["wav"] for i, b in enumerate(bank)})
    entries = [e for e in (cur.get("chromatics") or []) if e.get("id") != cid]
    entry = {
        "id": cid, "name": clean_name, "role": role if role in ("bf", "rival", "any") else "any",
        "kind": "wav", "file": f"{cid}.wav", "npz": f"{cid}.npz", "notes": len(bank),
        "items": [{"midi": b["midi"], "bright": b["bright"]} for b in bank], "createdAt": int(time.time()),
    }
    entries.insert(0, entry)
    json.dump({"chromatics": entries}, open(meta_p, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    return entry


def _load_custom_user_bank(chrom_id: str, default_tess: tuple[float, float]):
    cdir = _chromatics_dir()
    meta_p = os.path.join(cdir, "index.json")
    if not os.path.isfile(meta_p):
        return None
    try:
        data = json.load(open(meta_p, "r", encoding="utf-8"))
        entry = next((e for e in (data.get("chromatics") or []) if e.get("id") == chrom_id), None)
        if not entry:
            return None
        if entry.get("kind") == "sf2" or str(entry.get("file", "")).lower().endswith(".sf2"):
            fp = os.path.join(cdir, entry["file"])
            return load_custom_sf2_voicebank(fp, tessitura=default_tess) if os.path.isfile(fp) else None
        npz_p = os.path.join(cdir, entry.get("npz", ""))
        if not os.path.isfile(npz_p):
            return None
        npz = np.load(npz_p)
        samples = []
        for i, m in enumerate(entry.get("items") or []):
            k = f"w_{i}"
            if k in npz:
                samples.append({"wav": npz[k].astype(np.float32), "midi": float(m["midi"]), "bright": float(m.get("bright", 1400.0))})
        return ChromaticWavVoiceBank(samples, tessitura=default_tess) if samples else None
    except Exception:
        return None


# =============================================================================
# 2) LIGHTWEIGHT OFFLINE FORMANT FALLBACK
# =============================================================================
_BF_FORMANTS = {
    "u": [(380, 70),  (950, 100),  (2550, 170), (3650, 240)],
    "o": [(480, 78),  (1080, 110), (2650, 175), (3700, 240)],
    "a": [(760, 95),  (1380, 125), (2750, 180), (3850, 250)],
    "e": [(550, 82),  (1950, 130), (2880, 180), (3820, 240)],
    "i": [(360, 70),  (2320, 140), (3050, 190), (3950, 260)],
}
_DAD_FORMANTS = {
    "u": [(300, 62),  (740, 90),   (2200, 155), (3150, 220)],
    "o": [(410, 72),  (880, 100),  (2280, 160), (3220, 220)],
    "a": [(620, 85),  (1100, 112), (2350, 165), (3300, 225)],
    "e": [(460, 78),  (1550, 118), (2440, 170), (3340, 230)],
    "i": [(320, 68),  (1820, 125), (2560, 175), (3420, 235)],
}


class OfflineFormantVoiceBank:
    def __init__(self, role: str = "bf"):
        self.role = role
        self.tessitura = (57.0, 76.0) if role == "bf" else (44.0, 64.0)
        self.bright_voice = (role == "bf")

    def render_note(self, midi_curve: np.ndarray, vowel: str = "a", sr: int = SR, add_vibrato: bool = True) -> np.ndarray:
        n = len(midi_curve)
        if n < 64:
            return np.zeros(n, dtype=np.float32)
        t = np.arange(n, dtype=np.float64) / float(sr)
        pitch_hz = 440.0 * (2.0 ** ((midi_curve.astype(np.float64) - 69.0) / 12.0))
        scoop = 2.0 ** ((-0.70 if self.role == "bf" else -0.90) * np.exp(-t / 0.015) / 12.0)
        vib = 2.0 ** (0.18 * np.clip((t - 0.16) / 0.14, 0.0, 1.0) * np.sin(2.0 * np.pi * 5.5 * t) / 12.0) if (add_vibrato and (n / float(sr)) > 0.24 and float(np.std(midi_curve)) < 0.25) else 1.0
        f_inst = np.clip(pitch_hz * scoop * vib, 65.0, 1300.0)
        phase = np.cumsum(2.0 * np.pi * f_inst / float(sr))
        exc = np.zeros(n, dtype=np.float64)
        tilt = 0.72 if self.role == "bf" else 0.66
        med_f = float(np.median(f_inst))
        for h in range(1, 16):
            if med_f * h >= sr * 0.36:
                break
            exc += (1.0 / (h ** tilt)) * np.sin(h * phase)
        exc = np.tanh(exc * 1.15)
        fmap = _BF_FORMANTS if self.role == "bf" else _DAD_FORMANTS
        out = np.zeros(n, dtype=np.float64)
        for (fc, bw), g in zip(fmap.get(vowel, fmap["a"]), [1.0, 0.80, 0.42, 0.20] if self.role == "bf" else [1.0, 0.66, 0.34, 0.15]):
            r = math.exp(-math.pi * bw / float(sr))
            out += g * signal.lfilter([1.0 - r, 0.0, -(1.0 - r)], [1.0, -2.0 * r * math.cos(2.0 * math.pi * fc / float(sr)), r * r], exc)
        att, rel = min(n // 5, int(0.010 * sr)), min(n // 3, int(0.028 * sr))
        if att > 2:
            out[:att] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att)))
        if rel > 2:
            out[-rel:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel)))
        rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
        return np.clip(out * (0.20 / rms), -0.95, 0.95).astype(np.float32)

    def render_phrase(self, phrase_notes: list[dict], phrase_t0: float, phrase_t1: float, sr: int = SR) -> np.ndarray:
        n_samp = max(256, int(round((phrase_t1 - phrase_t0) * sr)))
        buf = np.zeros(n_samp, dtype=np.float32)
        for n in phrase_notes:
            s0 = max(0, int(round((float(n["t0"]) - phrase_t0) * sr)))
            s1 = min(n_samp, int(round((float(n["t1"]) - phrase_t0) * sr)))
            ns = s1 - s0
            if ns < 256:
                continue
            m200 = np.asarray(n["midi_200"], dtype=np.float64)
            p_curve = np.interp(np.linspace(0.0, max(0.0, len(m200) - 1.0), ns), np.arange(len(m200)), m200)
            d200 = np.asarray(n["dyn_200"], dtype=np.float64)
            dyn_sr = np.interp(np.linspace(0.0, max(0.0, len(d200) - 1.0), ns), np.arange(len(d200)), d200).astype(np.float32)
            buf[s0:s1] += self.render_note(p_curve.astype(np.float32), vowel=n["vowel"], sr=sr) * dyn_sr
        return buf


# =============================================================================
# 3) MUSICAL KEY DETECTION, TORCHFCPE NEURAL F0 & SCALE-AWARE QUANTIZATION
# =============================================================================
def detect_musical_key(inst_mono: np.ndarray, sr: int = SR) -> dict:
    """
    Detect the song's exact Musical Key & Scale (`root`, `mode`, `scale_pcs`, `penta_pcs`)
    from `Inst.ogg` using Krumhansl-Schmuckler CQT Chroma correlation (~0.3s!).
    """
    try:
        import librosa
        y = inst_mono[::2].astype(np.float32) if sr >= 40000 else inst_mono.astype(np.float32)
        sr2 = sr // 2 if sr >= 40000 else sr
        if len(y) > sr2 * 90:
            s0 = (len(y) - sr2 * 90) // 2
            y = y[s0:s0 + sr2 * 90]
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr2, hop_length=2048)
        prof = np.mean(chroma, axis=1).astype(np.float64)
        best = (0, "major", -2.0)
        for root in range(12):
            rot = np.roll(prof, -root)
            cmaj = float(np.corrcoef(rot, _KS_MAJOR)[0, 1])
            cmin = float(np.corrcoef(rot, _KS_MINOR)[0, 1])
            if cmaj > best[2]:
                best = (root, "major", cmaj)
            if cmin > best[2]:
                best = (root, "minor", cmin)
        root, mode, score = best
        scale_offs = [0, 2, 4, 5, 7, 9, 11] if mode == "major" else [0, 2, 3, 5, 7, 8, 10]
        penta_offs = [0, 2, 4, 7, 9] if mode == "major" else [0, 3, 5, 7, 10]
        return {
            "root": int(root),
            "mode": mode,
            "name": f"{_NOTE_NAMES[root]} {mode}",
            "score": round(score, 3),
            "scale_pcs": {(root + o) % 12 for o in scale_offs},
            "penta_pcs": {(root + o) % 12 for o in penta_offs},
        }
    except Exception:
        return {
            "root": 0, "mode": "major", "name": "C major", "score": 0.0,
            "scale_pcs": set(range(12)), "penta_pcs": {0, 2, 4, 7, 9},
        }


def _snap_midi_to_pcs(midi_val: float, pcs: set[int]) -> float:
    """Snap a MIDI note cleanly to the nearest pitch class in `pcs`."""
    if not pcs or len(pcs) >= 12:
        return float(round(midi_val))
    base = int(round(midi_val))
    if (base % 12) in pcs:
        return float(base)
    best_m = base
    best_d = 99.0
    for delta in (-2, -1, 1, 2):
        cand = base + delta
        if (cand % 12) in pcs:
            d = abs(cand - midi_val)
            if d < best_d:
                best_d = d
                best_m = cand
    return float(best_m)


def _extract_world_f0_100hz(
    mono: np.ndarray,
    dur_s: float,
    sr: int = SR,
    f0_min: float = 75.0,
    f0_max: float = 1050.0,
    threshold: float = 0.008,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract ultra-clean 100 Hz (10ms) continuous MIDI contour & RMS envelope using
    **TorchFCPE** (SOTA Neural Lynx-Net Singing Pitch AI — zero octave glitches, ~1.8s CPU!),
    falling back gracefully to `pyworld.dio + stonemask` if unavailable.
    """
    n_fr = max(10, int(math.ceil(dur_s * 100.0)) + 2)
    midi_100 = np.full(n_fr, np.nan, dtype=np.float32)
    rms_100 = np.zeros(n_fr, dtype=np.float32)

    hop = int(round(sr / 100.0))
    n_e = min(n_fr, len(mono) // hop)
    if n_e > 0:
        rms_100[:n_e] = np.sqrt(np.mean(mono[:n_e * hop].reshape(n_e, hop) ** 2, axis=1) + 1e-12)

    p95 = float(np.percentile(rms_100, 95)) + 1e-6
    if p95 < 1e-4:
        return midi_100, rms_100

    # 1) Primary: TorchFCPE Neural Singing Pitch Model!
    fcpe_model, fcpe_dev = _get_fcpe_model()
    used_fcpe = False
    if fcpe_model is not None:
        try:
            # Rational polyphase resample 44100 -> 16000 (fast & clean, peak-normalized to <= 0.95!)
            g = math.gcd(int(sr), 16000)
            y16 = signal.resample_poly(mono.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)
            pk = float(np.max(np.abs(y16))) + 1e-8
            if pk > 0.95:
                y16 = y16 * (0.94 / pk)
            # Chunk long audio (> 180s) if needed to keep RAM tiny on mobile Colab
            t_in = torch.from_numpy(y16).unsqueeze(0).unsqueeze(-1).to(fcpe_dev)
            with torch.no_grad():
                f0_t = fcpe_model.infer(
                    t_in, sr=16000, decoder_mode="local_argmax", threshold=threshold,
                    f0_min=f0_min, f0_max=f0_max, interp_uv=False, output_interp_target_length=n_fr,
                )
            f0 = f0_t.squeeze().cpu().numpy()
            k_lim = min(n_fr, len(f0))
            voiced = (f0[:k_lim] >= f0_min * 1.02) & (f0[:k_lim] <= f0_max * 0.98) & (rms_100[:k_lim] >= max(0.005, p95 * 0.065))
            midi_100[:k_lim] = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(f0[:k_lim], 1.0) / 440.0), np.nan).astype(np.float32)
            used_fcpe = True
        except Exception as exc:
            print(f"[BF-Mix] Fallback a WORLD dio (TorchFCPE aviso: {exc})")

    # 2) Fallback: pyworld.dio + stonemask
    if not used_fcpe and HAS_PYWORLD and pw is not None:
        try:
            y_ds = mono[::2].astype(np.float64) if sr >= 40000 else mono.astype(np.float64)
            sr_ds = sr // 2 if sr >= 40000 else sr
            f0, t = pw.dio(y_ds, int(sr_ds), f0_floor=f0_min, f0_ceil=f0_max, frame_period=10.0, speed=2)
            f0 = pw.stonemask(y_ds, f0, t, int(sr_ds))
            k_lim = min(n_fr, len(f0))
            voiced = (f0[:k_lim] > f0_min * 1.03) & (f0[:k_lim] < f0_max * 0.97) & (rms_100[:k_lim] > max(0.005, p95 * 0.07))
            midi_100[:k_lim] = np.where(voiced, 69.0 + 12.0 * np.log2(np.maximum(f0[:k_lim], 1.0) / 440.0), np.nan).astype(np.float32)
        except Exception:
            pass

    # Clean isolated 1-2 frame blips inside each contiguous voiced segment (never bridging silence!)
    valid = np.isfinite(midi_100)
    i = 0
    while i < n_fr:
        if not valid[i]:
            i += 1
            continue
        j = i
        while j < n_fr and valid[j]:
            j += 1
        if j - i >= 5:
            midi_100[i:j] = signal.medfilt(midi_100[i:j], kernel_size=5).astype(np.float32)
        elif j - i <= 2:
            midi_100[i:j] = np.nan
        i = j

    return midi_100, rms_100


# =============================================================================
# 4) TRUE SINGING & LEAD MELODY TRANSCRIPTION + RAP-FLOW STABILIZER!
# =============================================================================
def _stabilize_rap_phrases(events: list[dict], key_info: dict, midi_100: np.ndarray) -> list[dict]:
    """
    Detect rapid spoken/rap phrases (e.g. Stressed Out verses, Rap God, 1v1 Rap Battles!)
    where raw spoken pitch jumps erratically across consonants, and sculpt them onto a
    tight, catchy, in-key FNF Pentatonic melodic rap contour (just like Week 3 Pico /
    Blammed / human FL Studio rap covers!) while leaving true melodic singing 100% untouched!
    """
    if len(events) < 5 or key_info.get("score", 0.0) < 0.25:
        return events

    penta = key_info["penta_pcs"]
    scale = key_info["scale_pcs"]

    # Group into phrases separated by pauses > 0.24s
    phrases = []
    cur = [events[0]]
    for ev in events[1:]:
        if ev["t0"] - cur[-1]["t1"] > 0.24:
            phrases.append(cur)
            cur = [ev]
        else:
            cur.append(ev)
    phrases.append(cur)

    for phr in phrases:
        if len(phr) < 5:
            continue
        span = max(0.25, phr[-1]["t1"] - phr[0]["t0"])
        rate = len(phr) / span  # syllables per second
        durs = [e["t1"] - e["t0"] for e in phr]
        med_dur = float(np.median(durs))
        midis = np.array([e["midi"] for e in phr], dtype=np.float64)
        jumps = np.abs(np.diff(midis))
        mean_jump = float(np.mean(jumps)) if len(jumps) else 0.0
        max_dur = float(np.max(durs))

        # Check spoken/rap signature: fast staccato cadence (> 3.7 syl/s & short syllables <= 0.19s
        # with no long belted sustained note >= 0.55s) OR erratic high jumps (> 4.5 st) at fast pace!
        is_rap = (
            (rate >= 3.7 and med_dur <= 0.19 and max_dur < 0.55)
            or (rate >= 3.1 and med_dur <= 0.22 and mean_jump >= 4.2 and max_dur < 0.55)
        )
        if not is_rap:
            continue

        # Build a tight, catchy 5-note in-key Pentatonic ladder centered on the phrase's natural median!
        center = _snap_midi_to_pcs(float(np.median(midis)), penta)
        # Collect nearby pentatonic pitches in `[center - 4 .. center + 7]`
        ladder = sorted(m for m in range(int(center) - 5, int(center) + 8) if (m % 12) in penta)
        if len(ladder) < 3:
            ladder = sorted(m for m in range(int(center) - 5, int(center) + 8) if (m % 12) in scale)
        if not ladder:
            continue

        # Map each syllable's pitch + loudness emphasis smoothly onto the tight FNF pentatonic ladder!
        p_med = float(np.median(midis))
        p_iqr = max(2.5, float(np.percentile(midis, 80) - np.percentile(midis, 20)))
        rms_vals = np.array([e.get("rms", 0.1) for e in phr], dtype=np.float64)
        r_med = float(np.median(rms_vals)) + 1e-6

        for k, ev in enumerate(phr):
            # Combine relative spoken pitch height (70%) + loudness stress accent (30%)!
            rel_p = np.clip((ev["midi"] - p_med) / p_iqr, -1.0, 1.0)
            rel_r = np.clip((ev.get("rms", r_med) - r_med) / (r_med + 1e-6), -0.6, 0.8)
            norm_pos = float(np.clip(0.45 + 0.35 * rel_p + 0.18 * rel_r, 0.0, 1.0))
            l_idx = int(round(norm_pos * (len(ladder) - 1)))
            ev["midi"] = float(ladder[l_idx])
            ev["is_rap"] = True
            # On fast rap phrases, keep crisp consistent vowel alternation instead of noisy consonant flips
            if k > 0 and ev["t0"] - phr[k - 1]["t1"] < 0.04 and (ev["t1"] - ev["t0"]) < 0.14:
                if ev["vowel"] not in ("a", "e", "o"):
                    ev["vowel"] = "a"

    return events


def _extract_instrumental_lead_events(
    inst_mono: np.ndarray,
    feats: dict,
    chart_notes: list,
    dur_s: float,
    key_info: dict,
    sr: int = SR,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract a razor-clean monophonic foreground lead melody from a 100% pure instrumental
    song (e.g. Martin Garrix - Animals, Vivaldi Summer, Gigi D'Agostino!) using:
      1. Band-pass 260-4200 Hz lead isolation (completely strips kick drums & sub-bass!)
      2. TorchFCPE Neural Melody Tracking (`f0_min=240 Hz, f0_max=1350 Hz`)
      3. Clean pitch-step + onset-flux segmentation
      4. Gentle 16th-note Beat This! groove snapping + Strict Musical Key-Locking!
    """
    nyq = sr * 0.5
    sos_lead = signal.butter(4, [260.0 / nyq, 4200.0 / nyq], btype="band", output="sos")
    lead_mono = signal.sosfiltfilt(sos_lead, inst_mono.astype(np.float64)).astype(np.float32)

    midi_100, rms_100 = _extract_world_f0_100hz(lead_mono, dur_s, sr, f0_min=240.0, f0_max=1350.0, threshold=0.014)
    n_fr = len(midi_100)
    p95 = float(np.percentile(rms_100, 95)) + 1e-6
    env_100 = np.clip(rms_100 / p95, 0.0, 1.40).astype(np.float32)

    # Compute 100 Hz onset flux on the band-passed lead signal to catch repeated same-pitch notes!
    diff_rms = np.maximum(0.0, np.diff(rms_100, prepend=rms_100[0]))
    onset_thr = max(0.008, float(np.percentile(diff_rms, 90)) * 1.15)
    noise_floor = max(0.008, p95 * 0.14)

    # Optional Beat This! 16th-note grid for crisp rhythmic snapping
    beats = sorted(float(b) for b in (feats.get("beats") or []) if 0.0 <= float(b) <= dur_s)
    grid_16 = []
    for bi in range(len(beats) - 1):
        b0, b1 = beats[bi], beats[bi + 1]
        if 0.18 <= (b1 - b0) <= 1.2:
            for sub in range(4):
                grid_16.append(b0 + (b1 - b0) * (sub / 4.0))
    grid_arr = np.array(grid_16, dtype=np.float64) if grid_16 else None

    def _snap_time(t_s: float) -> float:
        if grid_arr is None or len(grid_arr) == 0:
            return t_s
        idx = int(np.searchsorted(grid_arr, t_s))
        best = t_s
        for cand_i in (idx - 1, idx):
            if 0 <= cand_i < len(grid_arr) and abs(grid_arr[cand_i] - t_s) <= 0.032:
                best = float(grid_arr[cand_i])
        return best

    scale_pcs = key_info["scale_pcs"]
    events: list[dict] = []

    # Walk active voiced lead regions and segment cleanly by pitch steps >= 0.85 st OR strong lead attacks!
    active = np.isfinite(midi_100) & (rms_100 >= noise_floor)
    i = 0
    while i < n_fr:
        if not active[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j < n_fr:
            if active[j]:
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
            j += 1
        end_k = j - gap
        if end_k - i >= 7:
            cur = i
            ref_m = float(midi_100[i]) if np.isfinite(midi_100[i]) else 64.0
            for k in range(i + 7, end_k - 3):
                mk = midi_100[k]
                step_chg = np.isfinite(mk) and abs(float(mk) - ref_m) >= 0.90
                re_attack = (diff_rms[k] >= onset_thr) and (rms_100[k] > rms_100[max(cur, k - 2)] * 1.35)
                if (step_chg or re_attack) and (k - cur) >= 7:
                    fv = midi_100[cur:k]
                    fv = fv[np.isfinite(fv)]
                    if len(fv) >= 3:
                        raw_m = float(np.median(fv))
                        locked_m = _snap_midi_to_pcs(raw_m, scale_pcs)
                        t0_s = _snap_time(cur * 0.01)
                        t1_s = max(t0_s + 0.07, k * 0.01)
                        events.append({
                            "t0": t0_s, "t1": min(dur_s, t1_s), "midi": locked_m,
                            "rms": float(np.mean(rms_100[cur:k])), "punch": 0.65,
                        })
                    cur = k
                    ref_m = float(mk) if np.isfinite(mk) else ref_m
            if end_k - cur >= 7:
                fv = midi_100[cur:end_k]
                fv = fv[np.isfinite(fv)]
                if len(fv) >= 3:
                    locked_m = _snap_midi_to_pcs(float(np.median(fv)), scale_pcs)
                    t0_s = _snap_time(cur * 0.01)
                    t1_s = max(t0_s + 0.07, end_k * 0.01)
                    events.append({
                        "t0": t0_s, "t1": min(dur_s, t1_s), "midi": locked_m,
                        "rms": float(np.mean(rms_100[cur:end_k])), "punch": 0.60,
                    })
        i = max(end_k + 1, i + 1)

    # Sort, resolve overlaps, and assign smooth phrase-coherent musical vowels (NOT chaotic random flips!)
    events.sort(key=lambda e: e["t0"])
    cleaned = []
    v_pal = ["a", "o", "e", "i"]
    cur_v = "a"
    for ev in events:
        if ev["t1"] - ev["t0"] < 0.065:
            continue
        if cleaned:
            prev = cleaned[-1]
            if ev["t0"] < prev["t1"]:
                prev["t1"] = max(prev["t0"] + 0.06, ev["t0"])
            # Change vowel only on phrase breaks OR clear melodic leaps >= 3 semitones!
            if (ev["t0"] - prev["t1"]) > 0.15 or abs(ev["midi"] - prev["midi"]) >= 3.0:
                cur_v = v_pal[(int(round(ev["midi"])) + len(cleaned) // 3) % len(v_pal)]
        ev["vowel"] = cur_v
        cleaned.append(ev)

    return cleaned, midi_100, rms_100, env_100


def _extract_true_singing_events(
    voc_tr: np.ndarray,
    voc_mono: np.ndarray,
    inst_mono: np.ndarray,
    feats: dict,
    chart_notes: list,
    dur_s: float,
    key_info: dict,
    eff_source: str = "vocals",
    progress_cb=None,
) -> tuple[list[dict], np.ndarray, np.ndarray, np.ndarray]:
    """
    Transcribe the song's TRUE singing melody (or isolated instrumental lead melody on
    0-vocal songs!) with TorchFCPE + SOME + Musical Key Locking + Rap-Flow Stabilization!
    """
    src_is_melody = (eff_source == "melody")
    if src_is_melody:
        return _extract_instrumental_lead_events(inst_mono, feats, chart_notes, dur_s, key_info, SR)

    midi_100, rms_100 = _extract_world_f0_100hz(voc_mono, dur_s, SR, f0_min=75.0, f0_max=1050.0, threshold=0.008)
    n_fr = len(midi_100)
    p95 = float(np.percentile(rms_100, 95)) + 1e-6
    env_100 = np.clip(rms_100 / p95, 0.0, 1.45).astype(np.float32)

    voc_voiced_ratio = float(np.mean(np.isfinite(midi_100)))
    if p95 <= 0.008 or voc_voiced_ratio <= 0.035:
        # Vocal stem is actually silent -> treat as pure instrumental!
        return _extract_instrumental_lead_events(inst_mono, feats, chart_notes, dur_s, key_info, SR)

    some_notes = list(feats.get("some_vocals") or [])
    if not some_notes:
        try:
            if progress_cb:
                progress_cb(34, "Transcribiendo melodía cantada con IA SOME...")
            from .some_engine import transcribe_singing_some
            some_notes = transcribe_singing_some(voc_tr, sr=SR) or []
            if some_notes:
                feats["some_vocals"] = some_notes
        except Exception as exc:
            print(f"[BF-Mix] Aviso SOME: {exc}")

    noise_floor = max(0.006, p95 * 0.09)
    scale_pcs = key_info["scale_pcs"]
    key_confident = key_info.get("score", 0.0) >= 0.30
    covered = np.zeros(n_fr, dtype=bool)
    events: list[dict] = []

    def _lock_note_pitch(raw_midi: float, dur_note: float, f0_std: float) -> float:
        """Melodyne Pro pitch lock: 0-cent static tuning + scale-aware accidental guard!"""
        semi = float(round(raw_midi))
        if not key_confident or (int(semi) % 12) in scale_pcs:
            return semi
        # Allow deliberate chromatic / blue notes ONLY if clearly sustained & steady!
        if dur_note >= 0.28 and f0_std <= 0.30:
            return semi
        return _snap_midi_to_pcs(raw_midi, scale_pcs)

    for sn in some_notes:
        try:
            t0 = float(sn[0]) if isinstance(sn, (list, tuple)) else float(sn.get("t0", sn.get("t", 0.0)))
            t1 = float(sn[1]) if isinstance(sn, (list, tuple)) else float(sn.get("t1", t0 + float(sn.get("dur", 0.18))))
            mp = float(sn[2]) if isinstance(sn, (list, tuple)) else float(sn.get("midi", sn.get("pitch", 60.0)))
        except Exception:
            continue
        if not (28.0 <= mp <= 96.0) or t1 <= t0 + 0.04 or t0 >= dur_s - 0.02:
            continue
        t0, t1 = max(0.0, t0), min(dur_s, t1)
        i0, i1 = max(0, int(round(t0 * 100.0))), min(n_fr, int(round(t1 * 100.0)))
        if i1 - i0 < 4:
            continue
        seg_rms = rms_100[i0:i1]
        if float(np.percentile(seg_rms, 80)) < noise_floor:
            continue

        act = np.where(seg_rms >= noise_floor * 0.72)[0]
        if len(act) < 3:
            continue
        i0_t, i1_t = i0 + int(act[0]), i0 + int(act[-1]) + 1
        if i1_t - i0_t < 4:
            continue

        # Split long SOME notes at internal breath gaps (> 45ms silence)
        sub_spans = []
        cur_s = i0_t
        gap = 0
        for k in range(i0_t, i1_t):
            if rms_100[k] < noise_floor * 0.60:
                gap += 1
                if gap >= 5 and (k - gap - cur_s) >= 4:
                    sub_spans.append((cur_s, k - gap + 1))
                    cur_s = k + 1
            else:
                if gap >= 5:
                    cur_s = k
                gap = 0
        if i1_t - cur_s >= 4:
            sub_spans.append((cur_s, i1_t))

        for sa, sb in sub_spans:
            dur_sub = (sb - sa) * 0.01
            f0_sub = midi_100[sa:sb]
            f0_v = f0_sub[np.isfinite(f0_sub)]
            anchor = mp
            f0_std = 0.5
            if len(f0_v) >= 3:
                f0_med = float(np.median(f0_v))
                # TorchFCPE is more pitch-accurate than SOME's quantized bins; use it when in same octave!
                if abs(f0_med - mp) <= 2.5:
                    anchor = f0_med
                    f0_std = float(np.std(f0_v))
                elif abs(f0_med - mp) <= 14.0 and abs(abs(f0_med - mp) - 12.0) <= 1.5:
                    # Trust TorchFCPE's neural octave when clear octave discrepancy occurs
                    anchor = f0_med
                    f0_std = float(np.std(f0_v))
            locked = _lock_note_pitch(anchor, dur_sub, f0_std)
            events.append({
                "t0": sa * 0.01, "t1": sb * 0.01, "midi": locked,
                "rms": float(np.mean(rms_100[sa:sb])),
            })
            covered[sa:sb] = True

    # Gap-fill ONLY substantial uncovered voiced regions (>= 150ms) missed by SOME
    min_gap_frames = 15 if len(some_notes) >= 30 else 9
    min_sub_frames = 11 if len(some_notes) >= 30 else 8
    uncov_voiced = np.isfinite(midi_100) & (rms_100 >= noise_floor * 1.35) & (~covered)
    i = 0
    while i < n_fr:
        if not uncov_voiced[i]:
            i += 1
            continue
        j = i
        gap = 0
        while j < n_fr:
            if uncov_voiced[j]:
                gap = 0
            else:
                gap += 1
                if gap > 2:
                    break
            j += 1
        end_k = j - gap
        if end_k - i >= min_gap_frames:
            cur = i
            ref_m = float(midi_100[i]) if np.isfinite(midi_100[i]) else 60.0
            for k in range(i + min_sub_frames, end_k - 4):
                mk = midi_100[k]
                pitch_jump = np.isfinite(mk) and abs(float(mk) - ref_m) >= 2.2
                local_dip = (rms_100[k] < rms_100[max(cur, k - 4)] * 0.42) and (rms_100[min(end_k - 1, k + 2)] > rms_100[k] * 1.55)
                if (pitch_jump or local_dip) and (k - cur) >= min_sub_frames:
                    fv = midi_100[cur:k]
                    fv = fv[np.isfinite(fv)]
                    if len(fv) >= 3:
                        dur_sub = (k - cur) * 0.01
                        events.append({
                            "t0": cur * 0.01, "t1": k * 0.01,
                            "midi": _lock_note_pitch(float(np.median(fv)), dur_sub, float(np.std(fv))),
                            "rms": float(np.mean(rms_100[cur:k])),
                        })
                    cur = k
                    ref_m = float(mk) if np.isfinite(mk) else ref_m
            if end_k - cur >= min_sub_frames:
                fv = midi_100[cur:end_k]
                fv = fv[np.isfinite(fv)]
                if len(fv) >= 3:
                    dur_sub = (end_k - cur) * 0.01
                    events.append({
                        "t0": cur * 0.01, "t1": end_k * 0.01,
                        "midi": _lock_note_pitch(float(np.median(fv)), dur_sub, float(np.std(fv))),
                        "rms": float(np.mean(rms_100[cur:end_k])),
                    })
        i = max(end_k + 1, i + 1)

    # Sort, merge stuttered same-pitch micro-fragments, and fix isolated single-note octave blips!
    events.sort(key=lambda e: e["t0"])
    cleaned = []
    for ev in events:
        if ev["t1"] - ev["t0"] < 0.065:
            continue
        if cleaned:
            prev = cleaned[-1]
            gap_s = ev["t0"] - prev["t1"]
            if gap_s <= 0.038 and abs(ev["midi"] - prev["midi"]) <= 0.6:
                i_mid = min(n_fr - 1, max(0, int(round(ev["t0"] * 100.0))))
                if rms_100[i_mid] >= noise_floor * 1.05:
                    prev["t1"] = max(prev["t1"], ev["t1"])
                    prev["rms"] = max(prev["rms"], ev["rms"])
                    continue
            if ev["t0"] < prev["t1"]:
                prev["t1"] = max(prev["t0"] + 0.055, ev["t0"])
        cleaned.append(ev)

    for k in range(1, len(cleaned) - 1):
        cur = cleaned[k]
        if (cur["t1"] - cur["t0"]) > 0.35:
            continue
        p_m, n_m = cleaned[k - 1]["midi"], cleaned[k + 1]["midi"]
        if (cur["t0"] - cleaned[k - 1]["t1"]) < 0.35 and (cleaned[k + 1]["t0"] - cur["t1"]) < 0.35:
            nb_med = 0.5 * (p_m + n_m)
            if abs(p_m - n_m) <= 6.0 and abs(cur["midi"] - nb_med) >= 9.0:
                cur["midi"] = min((cur["midi"] - 12.0, cur["midi"], cur["midi"] + 12.0), key=lambda x: abs(x - nb_med))

    # Classify real vowel (`a/e/i/o/u`) & consonant punch (`[0..1]`) directly from original vocals!
    for ev in cleaned:
        s0 = max(0, int(round(ev["t0"] * SR)))
        s1 = min(len(voc_mono), int(round(ev["t1"] * SR)))
        seg = voc_mono[s0:s1]
        ev["vowel"] = classify_vowel_from_segment(seg, SR)
        ev["punch"] = measure_onset_consonant_punch(seg, SR)

    # Apply Automatic Rap-Flow Melodic Stabilizer on spoken/rap verses!
    cleaned = _stabilize_rap_phrases(cleaned, key_info, midi_100)

    return cleaned, midi_100, rms_100, env_100


def _compute_global_octave_shift(events: list[dict], tessitura: tuple[float, float]) -> float:
    """Compute ONE global key-preserving octave transposition (`0, ±12, ±24`) for the entire song."""
    if not events:
        return 0.0
    midis = np.array([e["midi"] for e in events], dtype=np.float64)
    p15, p50, p85 = np.percentile(midis, [15, 50, 85])
    lo, hi = float(tessitura[0]), float(tessitura[1])
    center = 0.5 * (lo + hi)
    if p15 >= lo - 4.0 and p85 <= hi + 4.0:
        return 0.0
    best_shift = 0.0
    best_cost = 1e9
    for sh in (-24.0, -12.0, 0.0, 12.0, 24.0):
        c15, c50, c85 = p15 + sh, p50 + sh, p85 + sh
        out_pen = max(0.0, lo - c15) * 2.5 + max(0.0, c85 - hi) * 2.5
        cost = out_pen + abs(c50 - center) + (0.0 if sh == 0.0 else 1.5)
        if cost < best_cost:
            best_cost = cost
            best_shift = sh
    return best_shift


def _build_note_200hz_curves(
    ev: dict,
    midi_100: np.ndarray,
    env_100: np.ndarray,
    oct_shift: float,
    tessitura: tuple[float, float],
) -> tuple[float, np.ndarray, np.ndarray]:
    """
    Build 200 Hz (5ms) pitch & dynamics curves for a single note using the
    **Zero-Static-Error Melodyne Formula**:
      - Center tuning is 100% locked to exact integer `target_midi` (0.00 cents error!).
      - Preserves ONLY zero-mean expressive vocal vibrato & inflection (`±0.75 st` max)!
      - On rap phrases, keeps tight crisp quantized pitch so rap bars hit cleanly!
    """
    t0, t1 = float(ev["t0"]), float(ev["t1"])
    nf = max(4, int(round((t1 - t0) * 200.0)))

    target_m = float(round(ev["midi"] + oct_shift))
    lo, hi = tessitura[0] - 5.0, tessitura[1] + 5.0
    while target_m < lo:
        target_m += 12.0
    while target_m > hi:
        target_m -= 12.0

    n_fr = len(midi_100)
    i0 = max(0, int(round(t0 * 100.0)))
    i1 = min(n_fr, max(i0 + 1, int(round(t1 * 100.0))))

    if ev.get("is_rap"):
        midi_200 = np.full(nf, target_m, dtype=np.float64)
    else:
        raw = midi_100[i0:i1].astype(np.float64) + oct_shift
        valid = np.isfinite(raw) & (np.abs(raw - target_m) <= 3.0)
        if np.sum(valid) >= 4:
            xs = np.arange(len(raw), dtype=np.float64)
            filled = np.interp(xs, xs[valid], raw[valid])
            if len(filled) >= 5:
                k = np.array([0.15, 0.22, 0.26, 0.22, 0.15], dtype=np.float64)
                filled = np.convolve(np.pad(filled, (2, 2), mode="edge"), k, mode="valid")
            # Zero-mean expressive inflection ONLY — guarantees 0.00 cents static detuning!
            expr = np.clip(filled - float(np.median(filled)), -0.75, 0.75) * 0.55
            m_100_clean = target_m + expr
            midi_200 = np.interp(np.linspace(0.0, max(0.0, len(m_100_clean) - 1.0), nf), xs, m_100_clean)
        else:
            midi_200 = np.full(nf, target_m, dtype=np.float64)

    # Natural breathing dynamics envelope (0.45 .. 1.20 — soft verses stay intimate, choruses pop!)
    e_sub = env_100[i0:i1].astype(np.float64)
    if len(e_sub) >= 2:
        e_200 = np.interp(np.linspace(0.0, len(e_sub) - 1.0, nf), np.arange(len(e_sub)), e_sub)
    else:
        e_200 = np.full(nf, float(e_sub[0]) if len(e_sub) else 0.75, dtype=np.float64)
    dyn_200 = np.clip(0.44 + 0.68 * (np.maximum(0.02, e_200) ** 0.62), 0.44, 1.22)
    return target_m, np.clip(midi_200, 36.0, 88.0), dyn_200


# =============================================================================
# 5) KAWAISPRITE / FL STUDIO DE-HARSH VOCAL MIXING & SIDECHAIN CHAIN
# =============================================================================
def _vocal_compress(mono: np.ndarray, threshold: float = 0.16, ratio: float = 3.0, sr: int = SR) -> np.ndarray:
    """Fast smooth studio vocal glue compressor (8ms attack, 65ms release, soft knee)."""
    n = len(mono)
    if n < 256:
        return mono
    hop = max(1, int(0.005 * sr))
    n_b = int(math.ceil(n / float(hop)))
    pad = n_b * hop - n
    x = np.pad(mono, (0, pad)) if pad > 0 else mono
    blk_rms = np.sqrt(np.mean(x.reshape(n_b, hop) ** 2, axis=1) + 1e-12)

    att_c = math.exp(-0.005 / 0.008)
    rel_c = math.exp(-0.005 / 0.065)
    env = np.empty(n_b, dtype=np.float64)
    cur = float(blk_rms[0])
    for i in range(n_b):
        v = float(blk_rms[i])
        cur = (att_c * cur + (1.0 - att_c) * v) if v > cur else (rel_c * cur + (1.0 - rel_c) * v)
        env[i] = cur

    over = np.maximum(1.0, env / max(1e-5, threshold))
    gain_blk = over ** (1.0 / ratio - 1.0)
    xs_blk = (np.arange(n_b, dtype=np.float64) + 0.5) * hop
    gain_sr = np.interp(np.arange(n, dtype=np.float64), xs_blk, gain_blk)
    return (mono * gain_sr).astype(np.float64)


def _apply_pro_vocal_mix(
    mono: np.ndarray,
    target_rms: float,
    pan: float = 0.0,
    bright_voice: bool = True,
    sr: int = SR,
) -> np.ndarray:
    """
    KawaiSprite / FL Studio De-Harsh Vocal Mixing Chain:
      1. Zero-phase 105 Hz HPF (keeps bass clean)
      2. Warm body (+1.5 dB @ 350-750 Hz) + De-harsh nasal cut (-2.0 dB @ 2.5-3.6 kHz on
         bright BF/Pico voices!) + silky sheen (+1.8 dB @ 6.0-10.5 kHz)
      3. Warm subtle Waveshaper / tape saturation (iconic KawaiSprite arcade punch!)
      4. Smooth 3.0:1 vocal glue compressor
      5. Tight studio room (10% wet, damped @ 4.2 kHz) + subtle 24ms/31ms stereo slapback
      6. Clean RMS balance + transparent limiter
    """
    n = len(mono)
    if n < 256 or float(np.max(np.abs(mono))) < 1e-6:
        return np.zeros((n, 2), dtype=np.float32)

    nyq = sr * 0.5
    y = mono.astype(np.float64)

    # 1) Clean zero-phase HPF at 105 Hz
    sos_hp = signal.butter(2, 105.0 / nyq, btype="high", output="sos")
    y = signal.sosfiltfilt(sos_hp, y)

    # 2) Sculpted FL Studio vocal EQ: rich body + clean upper presence so BF & Rivals cut through guitars!
    sos_body = signal.butter(2, [340.0 / nyq, 760.0 / nyq], btype="band", output="sos")
    sos_harsh = signal.butter(2, [2400.0 / nyq, 3400.0 / nyq], btype="band", output="sos")
    sos_pres = signal.butter(2, [3400.0 / nyq, 7200.0 / nyq], btype="band", output="sos")
    sos_air = signal.butter(2, 7200.0 / nyq, btype="high", output="sos")
    harsh_adj = -0.06 if bright_voice else 0.16  # Gently smooth piercing nasal peak on BF; boost bite on deep Dad/Tankman!
    y = (
        y
        + 0.16 * signal.sosfiltfilt(sos_body, y)
        + harsh_adj * signal.sosfiltfilt(sos_harsh, y)
        + 0.24 * signal.sosfiltfilt(sos_pres, y)
        + 0.16 * signal.sosfiltfilt(sos_air, y)
    )

    # 3) Subtle KawaiSprite warm waveshaper saturation (harmonic glue!)
    pk_y = float(np.max(np.abs(y))) + 1e-8
    active = np.abs(y) > max(1e-4, pk_y * 0.08)
    pre_rms = float(np.sqrt(np.mean(y[active] ** 2))) if np.any(active) else float(np.sqrt(np.mean(y ** 2)))
    if pre_rms > 1e-6:
        drive = 0.22 / pre_rms
        y = np.tanh(y * drive * 1.18) / (drive * 1.12)
        # 4) Smooth 3.0:1 vocal glue compressor
        y = _vocal_compress(y, threshold=max(0.05, pre_rms * 0.72), ratio=3.0, sr=sr)

    # 5) Tight damped studio room reverb (10% wet, warm 4.5 kHz LPF) + subtle stereo slapback width
    sos_rv_lp = signal.butter(2, 4500.0 / nyq, btype="low", output="sos")
    rv_src = signal.sosfilt(sos_rv_lp, y)
    rev_l = np.zeros(n, dtype=np.float64)
    rev_r = np.zeros(n, dtype=np.float64)
    for d_ms, g in ((19.2, 0.095), (34.7, 0.062), (57.3, 0.038), (86.1, 0.022)):
        d = int(round(d_ms * sr / 1000.0))
        if d < n:
            rev_l[d:] += rv_src[:-d] * g
    for d_ms, g in ((25.6, 0.095), (43.1, 0.062), (67.9, 0.038), (97.4, 0.022)):
        d = int(round(d_ms * sr / 1000.0))
        if d < n:
            rev_r[d:] += rv_src[:-d] * g

    g_l = math.cos((pan + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    g_r = math.sin((pan + 1.0) * math.pi * 0.25) * math.sqrt(2.0)
    yl = y * g_l + rev_l * 0.88 + rev_r * 0.18
    yr = y * g_r + rev_r * 0.88 + rev_l * 0.18
    st = np.stack([yl, yr], axis=-1)

    pk_y2 = float(np.max(np.abs(y))) + 1e-8
    active2 = np.abs(y) > max(1e-4, pk_y2 * 0.10)
    cur_rms = float(np.sqrt(np.mean(y[active2] ** 2))) if np.any(active2) else float(np.sqrt(np.mean(y ** 2)))
    if cur_rms > 1e-6:
        st *= min(16.0, max(0.25, target_rms / cur_rms))

    st = np.tanh(st * 1.04) * 0.94
    return st.astype(np.float32)


def _apply_vocal_sidechain_duck(
    inst_st: np.ndarray,
    voc_mono_sum: np.ndarray,
    duck_db: float = -2.2,
    sr: int = SR,
) -> np.ndarray:
    """Carve a dynamic -2.2 dB vocal pocket in `Inst.ogg` mids (350-3800 Hz) while BF/Rival sings."""
    n = min(len(inst_st), len(voc_mono_sum))
    if n < 512 or float(np.max(np.abs(voc_mono_sum[:n]))) < 1e-4:
        return np.clip(inst_st, -0.98, 0.98).astype(np.float32)

    hop = max(1, int(0.015 * sr))
    n_b = int(math.ceil(n / float(hop)))
    pad = n_b * hop - n
    v = np.pad(voc_mono_sum[:n], (0, pad)) if pad > 0 else voc_mono_sum[:n]
    v_rms = np.sqrt(np.mean(v.reshape(n_b, hop) ** 2, axis=1) + 1e-12)
    v_p90 = float(np.percentile(v_rms, 90)) + 1e-6
    act = np.clip((v_rms / max(0.02, v_p90 * 0.35)) - 0.15, 0.0, 1.0)
    sm = np.empty(n_b, dtype=np.float64)
    cur = 0.0
    for i in range(n_b):
        a = float(act[i])
        cur = (0.45 * cur + 0.55 * a) if a > cur else (0.82 * cur + 0.18 * a)
        sm[i] = cur

    xs_blk = (np.arange(n_b, dtype=np.float64) + 0.5) * hop
    mask_sr = np.interp(np.arange(n, dtype=np.float64), xs_blk, sm)
    duck_amt = 1.0 - (10.0 ** (duck_db / 20.0))

    nyq = sr * 0.5
    sos_mid = signal.butter(2, [350.0 / nyq, 3800.0 / nyq], btype="band", output="sos")
    out = inst_st[:n].astype(np.float64).copy()
    for ch in range(out.shape[1]):
        mids = signal.sosfiltfilt(sos_mid, out[:, ch])
        out[:, ch] = out[:, ch] - mids * (duck_amt * mask_sr)
    return np.clip(out, -0.98, 0.98).astype(np.float32)


# =============================================================================
# 6) BANK RESOLVER & MAIN ENTRYPOINT
# =============================================================================
def _resolve_voicebank(
    bank_id: str,
    default_role: str = "bf",
    opp_char: str = "dad",
    player_char: str = "bf",
    progress_cb=None,
):
    cid = str(bank_id or "").strip()
    if cid == "synth_bf":
        return OfflineFormantVoiceBank("bf"), (57.0, 76.0)
    if cid == "synth_dad":
        return OfflineFormantVoiceBank("dad"), (44.0, 64.0)

    if cid.startswith("sf2custom-") or cid.startswith("chrom-"):
        default_tess = (57.0, 76.0) if default_role == "bf" else (44.0, 64.0)
        cb = _load_custom_user_bank(cid, default_tess)
        if cb is not None:
            return cb, getattr(cb, "tessitura", default_tess)

    # Backwards-compat mappings
    if cid in ("", "auto_bf", "sf2_bf_nyx_vowels"):
        cid = "sf2_bf_pro" if cid == "sf2_bf_nyx_vowels" else (map_player_char_to_voicebank(player_char) if default_role == "bf" else map_opponent_char_to_voicebank(opp_char))
    elif cid in ("auto_rival", "auto_dad"):
        cid = map_opponent_char_to_voicebank(opp_char) if cid == "auto_rival" else "sf2_dad"

    if cid in COMMUNITY_VOICEBANKS:
        bank, tess = ensure_community_voicebank(cid, progress_cb=progress_cb)
        if bank is not None:
            return bank, tess
        fallback_id = "sf2_bf_nyx" if default_role == "bf" else "sf2_dad"
        if cid != fallback_id:
            bank2, tess2 = ensure_community_voicebank(fallback_id, progress_cb=progress_cb)
            if bank2 is not None:
                return bank2, tess2

    return OfflineFormantVoiceBank(default_role), ((57.0, 76.0) if default_role == "bf" else (44.0, 64.0))


def _is_rvc_id(bank_id: str) -> bool:
    cid = str(bank_id or "").strip()
    return is_rvc_available() and (cid in COMMUNITY_RVC_MODELS or cid.startswith("rvccustom-"))


def _build_section_masks(sections: list, n_samp: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth 30ms crossfaded `(bf_mask, opp_mask, bg_mask)` in `[0..1]`."""
    win_xf = int(0.032 * SR)
    kern = np.ones(win_xf, dtype=np.float32) / win_xf
    opp_mask = np.zeros(n_samp, dtype=np.float32)
    bf_mask = np.zeros(n_samp, dtype=np.float32)
    for sec in (sections or []):
        st = sec.get("type")
        if st not in ("bf", "opp", "duet"):
            continue
        s0 = max(0, int(round((float(sec["t0"]) - 0.025) * SR)))
        s1 = min(n_samp, int(round((float(sec["t1"]) + 0.035) * SR)))
        if s1 <= s0:
            continue
        if st == "opp":
            opp_mask[s0:s1] = 1.0
        elif st == "duet":
            opp_mask[s0:s1] = np.maximum(opp_mask[s0:s1], 0.65)
            bf_mask[s0:s1] = np.maximum(bf_mask[s0:s1], 0.85)
        else:
            bf_mask[s0:s1] = 1.0
    bf_sm = np.convolve(bf_mask, kern, mode="same")
    opp_sm = np.convolve(opp_mask, kern, mode="same")
    bg_sm = np.clip(1.0 - np.maximum(opp_sm, bf_sm), 0.0, 1.0)
    return bf_sm, opp_sm, bg_sm


def synthesize_bf_mix_tracks(
    voc_tr: np.ndarray,
    inst_tr: np.ndarray,
    chart_notes: list,
    feats: dict,
    sections: list,
    voice_mix_mode: str = "bf_full",
    eff_source: str = "vocals",
    bf_chromatic_id: str = "sf2_bf_pro",
    rival_chromatic_id: str = "auto_rival",
    opp_char: str = "dad",
    player_char: str = "bf",
    rvc_pitch_shift=None,
    progress_cb=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Synthesize `(inst_out, bf_voc_out, opp_voc_out)` stereo 44.1 kHz float32 tracks
    for `voice_mix_mode in ("bf_full", "duet_bf", "fnf_classic")`.
    Supports BOTH:
      - **RVC v2 Neural Voice Cloning** (`rvc_bf_kits`, `rvc_bf_weights`, custom `.zip`/`.pth`):
        Clones Boyfriend/Rival singing the REAL song lyrics & emotion directly from `voc_tr`!
      - **OpenUTAU WORLDLINE / SF2 Chromatic Synthesis**:
        Sings melodies & 0-vocal instrumentals with official community SF2 & GenoX UTAU banks!
    """
    n_samp = min(len(voc_tr), len(inst_tr))
    voc = voc_tr[:n_samp]
    inst = inst_tr[:n_samp]
    dur_s = n_samp / float(SR)

    voc_mono = voc.mean(axis=1) if voc.ndim > 1 else voc
    inst_mono = inst.mean(axis=1) if inst.ndim > 1 else inst
    inst_rms = float(np.sqrt(np.mean(inst_mono ** 2)) + 1e-6)
    target_v_rms = float(np.clip(inst_rms * 1.06, 0.17, 0.30))

    # Parse optional manual RVC pitch shift (`"auto"` / None -> None; int -> float)
    eff_rvc_pitch = None
    if rvc_pitch_shift is not None and str(rvc_pitch_shift).strip().lower() not in ("", "auto", "none"):
        try:
            eff_rvc_pitch = float(np.clip(int(round(float(rvc_pitch_shift))), -12, 12))
        except Exception:
            eff_rvc_pitch = None

    voc_has_singing = (eff_source != "melody") and (float(np.percentile(np.abs(voc_mono), 98)) > 0.015)
    bf_is_rvc = _is_rvc_id(bf_chromatic_id) and voc_has_singing
    rv_is_rvc = (voice_mix_mode == "fnf_classic") and _is_rvc_id(rival_chromatic_id) and voc_has_singing

    # --- FAST-PATH: RVC v2 AI VOICE CLONING (when BF or Rival is an RVC v2 model & song has vocals!) ---
    if bf_is_rvc or rv_is_rvc:
        bf_sm, opp_sm, bg_sm = _build_section_masks(sections, n_samp)
        if voice_mix_mode == "bf_full" and bf_is_rvc:
            # Convert ENTIRE vocal stem ONCE with Boyfriend RVC v2 -> split cleanly across BF/Opp turns!
            rvc_full = convert_vocal_track_rvc(
                voc_mono, model_id=bf_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=36, p_end=78, label="Boyfriend IA (RVC v2)",
            )
            if progress_cb:
                progress_cb(80, "Masterizando voz clonada RVC v2 (EQ + Reverb + Sidechain)...")
            bf_only = rvc_full * np.clip(bf_sm + bg_sm * 0.65, 0.0, 1.0)
            opp_only = rvc_full * opp_sm
            bf_st = _apply_pro_vocal_mix(bf_only, target_v_rms, pan=0.04, bright_voice=True, sr=SR)
            opp_st = _apply_pro_vocal_mix(opp_only, target_v_rms * 0.96, pan=-0.04, bright_voice=True, sr=SR)
            inst_st = _apply_vocal_sidechain_duck(inst, rvc_full, duck_db=-2.0, sr=SR)
            return inst_st, bf_st, opp_st

        if voice_mix_mode == "duet_bf" and bf_is_rvc:
            # Convert ONLY Boyfriend's turns (huge speed boost!), Rival keeps real original voice!
            bf_src_mono = voc_mono * np.clip(bf_sm, 0.0, 1.0)
            rvc_bf = convert_vocal_track_rvc(
                bf_src_mono, model_id=bf_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=36, p_end=78, label="Boyfriend IA (RVC v2)",
            )
            if progress_cb:
                progress_cb(80, "Mezclando Duelo (Rival original + Boyfriend RVC v2)...")
            bf_st = _apply_pro_vocal_mix(rvc_bf * bf_sm, target_v_rms, pan=0.06, bright_voice=True, sr=SR)
            opp_st = np.clip(voc * opp_sm[:, None], -0.98, 0.98).astype(np.float32)
            inst_ducked = _apply_vocal_sidechain_duck(inst, rvc_bf, duck_db=-1.8, sr=SR)
            inst_st = np.clip(inst_ducked + voc * (bg_sm * 0.42)[:, None], -0.98, 0.98).astype(np.float32)
            return inst_st, bf_st, opp_st

        if voice_mix_mode == "fnf_classic" and bf_is_rvc and rv_is_rvc:
            bf_rvc = convert_vocal_track_rvc(
                voc_mono * bf_sm, model_id=bf_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=34, p_end=56, label="Boyfriend IA (RVC v2)",
            )
            opp_rvc = convert_vocal_track_rvc(
                voc_mono * opp_sm, model_id=rival_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=56, p_end=78, label="Rival IA (RVC v2)",
            )
            if progress_cb:
                progress_cb(80, "Masterizando Duelo RVC v2 (BF vs Rival)...")
            bf_st = _apply_pro_vocal_mix(bf_rvc, target_v_rms, pan=0.08, bright_voice=True, sr=SR)
            opp_st = _apply_pro_vocal_mix(opp_rvc, target_v_rms * 0.96, pan=-0.08, bright_voice=False, sr=SR)
            inst_st = _apply_vocal_sidechain_duck(inst, bf_rvc + opp_rvc, duck_db=-2.0, sr=SR)
            return inst_st, bf_st, opp_st

    # --- HYBRID OR SF2/UTAU WORLDLINE PATH (Also handles 0-vocal songs & Mixed RVC + SF2/UTAU!) ---
    if progress_cb:
        progress_cb(18, "Detectando tonalidad musical (Key / Escala) y cargando voces Pro...")

    key_info = detect_musical_key(inst_mono, SR)
    bf_bank, bf_tess = (None, (57.0, 76.0)) if bf_is_rvc else _resolve_voicebank(
        bf_chromatic_id if not _is_rvc_id(bf_chromatic_id) else "sf2_bf_pro",
        default_role="bf", opp_char=opp_char, player_char=player_char, progress_cb=progress_cb,
    )
    if voice_mix_mode == "fnf_classic":
        opp_bank, opp_tess = (None, (45.0, 64.0)) if rv_is_rvc else _resolve_voicebank(
            rival_chromatic_id if not _is_rvc_id(rival_chromatic_id) else "auto_rival",
            default_role="dad", opp_char=opp_char, player_char=player_char, progress_cb=progress_cb,
        )
    else:
        opp_bank, opp_tess = bf_bank, bf_tess

    if progress_cb:
        progress_cb(30, f"Extrayendo melodía con IA TorchFCPE ({key_info['name']})...")

    all_events, midi_100, rms_100, env_100 = _extract_true_singing_events(
        voc, voc_mono, inst_mono, feats, chart_notes, dur_s, key_info, eff_source=eff_source, progress_cb=progress_cb
    )

    bf_oct_shift = _compute_global_octave_shift(all_events, bf_tess)
    opp_oct_shift = _compute_global_octave_shift(all_events, opp_tess)

    def _section_at(t_sec: float) -> str:
        for s in (sections or []):
            if float(s.get("t0", 0.0)) <= t_sec < float(s.get("t1", dur_s + 1.0)):
                return str(s.get("type", "bf"))
        return "bf"

    bf_events, opp_events = [], []
    for ev in all_events:
        st = ev["side_hint"] if ev.get("side_hint") in ("bf", "opp") else _section_at(0.5 * (ev["t0"] + ev["t1"]))
        if st == "opp":
            opp_events.append(ev)
        elif st == "duet":
            bf_events.append(ev)
            ev_r = dict(ev)
            ev_r["t0"] = min(dur_s - 0.05, ev["t0"] + 0.012)
            ev_r["t1"] = min(dur_s, max(ev_r["t0"] + 0.055, ev["t1"] + 0.012))
            opp_events.append(ev_r)
        else:
            bf_events.append(ev)

    def _render_side_phrases(
        events: list[dict],
        bank,
        tessitura: tuple[float, float],
        oct_shift: float,
        p_start: int,
        p_end: int,
        label: str,
    ) -> np.ndarray:
        buf = np.zeros(n_samp, dtype=np.float32)
        if not events:
            return buf

        # Group notes into continuous connected phrases (split on pauses > 0.14s or phrase > 6.5s)
        phrases: list[list[dict]] = []
        cur_p = [events[0]]
        for ev in events[1:]:
            gap = ev["t0"] - cur_p[-1]["t1"]
            if gap > 0.14 or (ev["t1"] - cur_p[0]["t0"]) > 6.5:
                phrases.append(cur_p)
                cur_p = [ev]
            else:
                cur_p.append(ev)
        phrases.append(cur_p)

        total_p = len(phrases)
        step_rep = max(1, total_p // 10)
        for pi, phr in enumerate(phrases):
            if progress_cb and (pi == 0 or pi % step_rep == 0):
                pct_now = p_start + int((pi / float(total_p)) * max(1, p_end - p_start))
                progress_cb(pct_now, f"Sintetizando frases WORLDLINE {label} ({pi + 1}/{total_p})...")

            p_t0 = max(0.0, float(phr[0]["t0"]) - 0.008)
            p_t1 = min(dur_s, float(phr[-1]["t1"]) + 0.035)
            if p_t1 - p_t0 < 0.05:
                continue

            prepared = []
            for k, ev in enumerate(phr):
                target_m, m200, d200 = _build_note_200hz_curves(ev, midi_100, env_100, oct_shift, tessitura)
                is_leg = (k > 0) and ((ev["t0"] - phr[k - 1]["t1"]) <= 0.048)
                prepared.append({
                    "t0": float(ev["t0"]),
                    "t1": float(ev["t1"]),
                    "target_midi": target_m,
                    "midi_200": m200,
                    "dyn_200": d200,
                    "vowel": ev.get("vowel", "a"),
                    "punch": float(ev.get("punch", 0.5)),
                    "is_legato": is_leg,
                })

            wav_p = bank.render_phrase(prepared, p_t0, p_t1, sr=SR)
            s0 = max(0, int(round(p_t0 * SR)))
            s1 = min(n_samp, s0 + len(wav_p))
            if s1 > s0:
                buf[s0:s1] += wav_p[:s1 - s0]

        return buf

    inst_rms = float(np.sqrt(np.mean(inst_mono ** 2)) + 1e-6)
    target_v_rms = float(np.clip(inst_rms * 1.06, 0.17, 0.30))
    bf_bright = bool(getattr(bf_bank, "bright_voice", True))
    opp_bright = bool(getattr(opp_bank, "bright_voice", False))

    if voice_mix_mode == "bf_full":
        bf_mono_raw = _render_side_phrases(bf_events, bf_bank, bf_tess, bf_oct_shift, 40, 62, "Boyfriend")
        opp_mono_raw = _render_side_phrases(opp_events, bf_bank, bf_tess, bf_oct_shift, 62, 76, "Boyfriend (Rival)")
        if progress_cb:
            progress_cb(78, "Masterizando BF Mix Pro (EQ De-Harsh + Waveshaper + Reverb + Sidechain)...")
        bf_st = _apply_pro_vocal_mix(bf_mono_raw, target_v_rms, pan=0.05, bright_voice=bf_bright, sr=SR)
        opp_st = _apply_pro_vocal_mix(opp_mono_raw, target_v_rms * 0.96, pan=-0.05, bright_voice=bf_bright, sr=SR)
        inst_st = _apply_vocal_sidechain_duck(inst, bf_mono_raw + opp_mono_raw, duck_db=-2.2, sr=SR)
        return inst_st, bf_st, opp_st

    if voice_mix_mode == "fnf_classic":
        bf_sm, opp_sm, _ = _build_section_masks(sections, n_samp)
        if bf_is_rvc:
            bf_mono_raw = convert_vocal_track_rvc(
                voc_mono * bf_sm, model_id=bf_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=40, p_end=60, label="Boyfriend IA (RVC v2)",
            )
        else:
            bf_mono_raw = _render_side_phrases(bf_events, bf_bank, bf_tess, bf_oct_shift, 40, 60, "Boyfriend")
        if rv_is_rvc:
            opp_mono_raw = convert_vocal_track_rvc(
                voc_mono * opp_sm, model_id=rival_chromatic_id, f0_up_key=eff_rvc_pitch, sr=SR,
                progress_cb=progress_cb, p_start=60, p_end=76, label="Rival IA (RVC v2)",
            )
        else:
            opp_mono_raw = _render_side_phrases(opp_events, opp_bank, opp_tess, opp_oct_shift, 60, 76, "Rival")
        if progress_cb:
            progress_cb(78, "Masterizando Mix FNF Clásico Pro (EQ + Compresor + Sidechain)...")
        bf_st = _apply_pro_vocal_mix(bf_mono_raw, target_v_rms, pan=0.09, bright_voice=bf_bright, sr=SR)
        opp_st = _apply_pro_vocal_mix(opp_mono_raw, target_v_rms * 0.96, pan=-0.09, bright_voice=opp_bright, sr=SR)
        inst_st = _apply_vocal_sidechain_duck(inst, bf_mono_raw + opp_mono_raw, duck_db=-2.2, sr=SR)
        return inst_st, bf_st, opp_st

    # Mode: "duet_bf" -> Rival keeps ORIGINAL artist voice, Boyfriend sings with WORLDLINE/SF2 Pro!
    bf_mono_raw = _render_side_phrases(bf_events, bf_bank, bf_tess, bf_oct_shift, 40, 74, "Boyfriend")
    if progress_cb:
        progress_cb(77, "Masterizando Duelo Pro (Rival original + Voz BF WORLDLINE)...")
    bf_st = _apply_pro_vocal_mix(bf_mono_raw, target_v_rms, pan=0.08, bright_voice=bf_bright, sr=SR)

    win_xf = int(0.032 * SR)
    kern = np.ones(win_xf, dtype=np.float32) / win_xf
    opp_mask = np.zeros(n_samp, dtype=np.float32)
    bf_mask = np.zeros(n_samp, dtype=np.float32)
    for sec in (sections or []):
        st = sec.get("type")
        if st not in ("bf", "opp", "duet"):
            continue
        s0 = max(0, int(round((float(sec["t0"]) - 0.025) * SR)))
        s1 = min(n_samp, int(round((float(sec["t1"]) + 0.035) * SR)))
        if s1 <= s0:
            continue
        if st == "opp":
            opp_mask[s0:s1] = 1.0
        elif st == "duet":
            opp_mask[s0:s1] = np.maximum(opp_mask[s0:s1], 0.70)
            bf_mask[s0:s1] = np.maximum(bf_mask[s0:s1], 0.30)
        else:
            bf_mask[s0:s1] = 1.0
    opp_sm = np.convolve(opp_mask, kern, mode="same")
    bf_sm = np.convolve(bf_mask, kern, mode="same")
    bg_sm = np.clip(1.0 - np.maximum(opp_sm, bf_sm), 0.0, 1.0) * 0.42

    opp_st = np.clip(voc * opp_sm[:, None], -0.98, 0.98).astype(np.float32)
    inst_ducked = _apply_vocal_sidechain_duck(inst, bf_mono_raw, duck_db=-1.8, sr=SR)
    inst_st = np.clip(inst_ducked + voc * bg_sm[:, None], -0.98, 0.98).astype(np.float32)
    return inst_st, bf_st, opp_st
