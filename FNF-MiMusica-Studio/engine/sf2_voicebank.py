"""
Community SoundFont 2 (.sf2) & GenoX UTAU Continuous-Phrase WORLDLINE Voicebank Engine (v10.7).

Studio-grade FNF vocal synthesis matching human FL Studio & OpenUTAU covers:
  1. Continuous Phrase WORLDLINE Rendering (`render_phrase`):
     - Synthesizes entire connected singing phrases (multiple syllables + breath pauses)
       in ONE continuous `pyworld.synthesize` call — unbroken harmonic vocal-cord phase,
       38-52ms OpenUTAU/FL Studio S-curve portamento pitch glides, smooth spectral vowel
       morphing (`a/e/i/o/u`), real consonant/plosive attacks on accented syllable onsets,
       and multipitch formant scaling (natural bright high belts & warm low notes!).
  2. Pure-Python SoundFont 2 (.sf2) RIFF Engine:
     - Full SF2 2.04 parser, stereo L/R sample pairing, cached acoustic pitch auto-calibration
       (fixes octave-shifted GameBanana SF2s like `Daddy Dearest Improved` -12 st!),
       zero-click pre-loop forward crossfading, Catmull-Rom cubic Hermite interpolation,
       and Smart Legato Phrase Coherence (prevents erratic random-word flipping on fast runs!).
  3. On-Demand Community Voicebanks (downloaded into git-ignored `models/voicebanks/`):
     - Boyfriend Pro Multipitch WORLDLINE (`bf_nyx.sf2` Aah/Eeh/Iih/Ooh/Poh multipitch)
     - Boyfriend Oficial SF2 (`bf_nyx.sf2` Official Chromatics)
     - Boyfriend Power / Original / Soft UTAU (GenoX WORLDLINE)
     - Boyfriend FL Studio SF2 (Kreagato)
     - Rivals: Daddy Dearest Improved SF2, Daddy Dearest UTAU, Pico ADVANCED CV UTAU
       (real `ba/be/bi/bo/da/de/di/do/pa/pe/pi/po` consonant-vowel syllables!),
       Mom, Tankman, Senpai, Skid & Pump UTAU!
  4. Apache 2.0 / Community FNF Credits:
     - KawaiSprite / The Funkin' Crew, NyxTheShield, Kreagato & GenoX.
"""

import json
import math
import os
import re
import struct
import threading
import urllib.parse
import urllib.request
import numpy as np
import soundfile as sf
from scipy import signal

from .config import SR, STUDIO_DIR

try:
    import pyworld as pw
    HAS_PYWORLD = True
except Exception:
    pw = None
    HAS_PYWORLD = False


VOICEBANKS_DIR = os.path.join(STUDIO_DIR, "models", "voicebanks")
_CACHE_LOCK = threading.Lock()
_LOADED_BANKS: dict = {}

# =============================================================================
# 1) COMMUNITY VOICEBANK CATALOG (Auto-downloaded on demand, git-ignored!)
# =============================================================================
COMMUNITY_VOICEBANKS = {
    # --- Boyfriend / Player ---
    "sf2_bf_pro": {
        "id": "sf2_bf_pro",
        "name": "Boyfriend Pro Multipitch (OpenUTAU WORLDLINE · Recomendado)",
        "role": "bf",
        "kind": "sf2_worldline",
        "filename": "bf_nyx.sf2",
        "url": "https://raw.githubusercontent.com/NyxTheShield/FNFSoundfonts/main/SF2/The%20Boyfriend%20Soundfont(by%20NyxTheShield).sf2",
        "credit": "KawaiSprite / NyxTheShield",
        "tessitura": (57.0, 76.0),
        "bright_voice": True,
    },
    "sf2_bf_nyx": {
        "id": "sf2_bf_nyx",
        "name": "Boyfriend Clásico Cromático SF2 (NyxTheShield)",
        "role": "bf",
        "kind": "sf2",
        "filename": "bf_nyx.sf2",
        "url": "https://raw.githubusercontent.com/NyxTheShield/FNFSoundfonts/main/SF2/The%20Boyfriend%20Soundfont(by%20NyxTheShield).sf2",
        "credit": "KawaiSprite / NyxTheShield",
        "tessitura": (57.0, 76.0),
        "use_vowel_presets": False,
        "bright_voice": True,
    },
    "utau_bf_power": {
        "id": "utau_bf_power",
        "name": "Boyfriend Power UTAU (GenoX WORLDLINE)",
        "role": "bf",
        "kind": "utau",
        "folder": "BF FNF Power voicebank",
        "dir_name": "utau_bf_power",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (58.0, 77.0),
        "bright_voice": True,
    },
    "utau_bf_orig": {
        "id": "utau_bf_orig",
        "name": "Boyfriend Original UTAU (GenoX WORLDLINE)",
        "role": "bf",
        "kind": "utau",
        "folder": "BF FNF Original voicebank",
        "dir_name": "utau_bf_orig",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (57.0, 76.0),
        "bright_voice": True,
    },
    "utau_bf_soft": {
        "id": "utau_bf_soft",
        "name": "Boyfriend Soft UTAU (GenoX WORLDLINE)",
        "role": "bf",
        "kind": "utau",
        "folder": "BF FNF Soft voicebank",
        "dir_name": "utau_bf_soft",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (57.0, 75.0),
        "bright_voice": False,
    },
    "sf2_bf_fl": {
        "id": "sf2_bf_fl",
        "name": "Boyfriend FL Studio SF2 (Kreagato)",
        "role": "bf",
        "kind": "sf2",
        "filename": "bf_kreagato.sf2",
        "url": "https://raw.githubusercontent.com/Kreagato/FNF-soundfonts/main/FNF%20Boyfriend.sf2",
        "credit": "KawaiSprite / Kreagato",
        "tessitura": (57.0, 76.0),
        "use_vowel_presets": False,
        "bright_voice": True,
    },
    # --- Rivals ---
    "sf2_dad": {
        "id": "sf2_dad",
        "name": "Daddy Dearest Improved SF2 (Oficial)",
        "role": "rival",
        "kind": "sf2",
        "filename": "dad_improved.sf2",
        "url": "https://raw.githubusercontent.com/Kreagato/FNF-soundfonts/main/Daddy%20Dearest%20Improved%20Soundfont.sf2",
        "credit": "KawaiSprite / Kreagato",
        "tessitura": (45.0, 64.0),
        "use_vowel_presets": False,
        "bright_voice": False,
    },
    "utau_dad": {
        "id": "utau_dad",
        "name": "Daddy Dearest UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Dad FNF voicebank",
        "dir_name": "utau_dad",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (44.0, 63.0),
        "bright_voice": False,
    },
    "utau_pico": {
        "id": "utau_pico",
        "name": "Pico ADVANCED CV UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Pico FNF voicebank ADVANCED",
        "dir_name": "utau_pico_adv",
        "cv_files": ["a", "e", "i", "o", "u", "ba", "be", "bi", "bo", "da", "de", "di", "do", "du", "pa", "pe", "pi", "po", "pu"],
        "credit": "KawaiSprite / GenoX",
        "tessitura": (50.0, 68.0),
        "bright_voice": True,
    },
    "utau_mom": {
        "id": "utau_mom",
        "name": "Mommy Mearest UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Mom FNF voicebank",
        "dir_name": "utau_mom",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (57.0, 76.0),
        "bright_voice": True,
    },
    "utau_tankman": {
        "id": "utau_tankman",
        "name": "Tankman UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Tankman FNF voicebank",
        "dir_name": "utau_tankman",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (45.0, 65.0),
        "bright_voice": False,
    },
    "utau_senpai": {
        "id": "utau_senpai",
        "name": "Senpai UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Senpai FNF voicebank",
        "dir_name": "utau_senpai",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (55.0, 74.0),
        "bright_voice": True,
    },
    "utau_skid": {
        "id": "utau_skid",
        "name": "Skid & Pump UTAU (GenoX WORLDLINE)",
        "role": "rival",
        "kind": "utau",
        "folder": "Skid FNF voicebank",
        "dir_name": "utau_skid",
        "credit": "KawaiSprite / GenoX",
        "tessitura": (56.0, 75.0),
        "bright_voice": True,
    },
}

_UTAU_BASE_URL = "https://raw.githubusercontent.com/GenoX-Fome/funkin-utau/main/1%20Works%20on%20UTAU/"


def map_opponent_char_to_voicebank(opp_char: str) -> str:
    """Auto-pick the matching community voicebank for any selected FNF Rival skin."""
    ch = str(opp_char or "dad").strip().lower()
    if "pico" in ch or "darnell" in ch:
        return "utau_pico"
    if "tankman" in ch:
        return "utau_tankman"
    if "mom" in ch or "parents" in ch:
        return "utau_mom"
    if "senpai" in ch or "spirit" in ch:
        return "utau_senpai"
    if "spooky" in ch or "skid" in ch or "pump" in ch:
        return "utau_skid"
    return "sf2_dad"


def map_player_char_to_voicebank(player_char: str) -> str:
    """Auto-pick the matching community voicebank for a selected Player skin."""
    ch = str(player_char or "bf").strip().lower()
    if "pico" in ch:
        return "utau_pico"
    return "sf2_bf_pro"


def _download_file(url: str, dst_path: str, timeout: int = 45) -> bool:
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp_p = dst_path + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": "FNF-MiMusica-Studio/10.7"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = resp.read()
        if not data or len(data) < 256:
            return False
        with open(tmp_p, "wb") as f:
            f.write(data)
        os.replace(tmp_p, dst_path)
        return True
    except Exception as exc:
        print(f"[VoiceBank] Aviso descargando {url}: {exc}")
        if os.path.isfile(tmp_p):
            try:
                os.remove(tmp_p)
            except OSError:
                pass
        return False


# =============================================================================
# 2) SPECTRAL VOWEL CLASSIFIER, CONSONANT FLUX & DSP RESAMPLING HELPERS
# =============================================================================
def estimate_sample_acoustic_midi(
    wav: np.ndarray,
    sr: int,
    fmin: float = 70.0,
    fmax: float = 950.0,
) -> float:
    """Measure the TRUE physical acoustic MIDI pitch of a vocal sample at 1.0x speed."""
    if len(wav) < int(0.04 * sr):
        return 0.0
    i0 = int(len(wav) * 0.16)
    i1 = min(len(wav), max(i0 + int(0.06 * sr), int(len(wav) * 0.82)))
    core = wav[i0:i1]
    if len(core) < int(0.05 * sr):
        core = wav

    if HAS_PYWORLD and pw is not None:
        try:
            x64 = core.astype(np.float64)
            f0, t = pw.dio(x64, int(sr), f0_floor=fmin, f0_ceil=fmax, frame_period=5.0, speed=2)
            f0 = pw.stonemask(x64, f0, t, int(sr))
            valid = f0[(f0 >= fmin * 1.04) & (f0 <= fmax * 0.96) & np.isfinite(f0)]
            if len(valid) >= 3:
                midis = 69.0 + 12.0 * np.log2(valid / 440.0)
                med = float(np.median(midis))
                inliers = midis[np.abs(midis - med) <= 2.0]
                if len(inliers) >= 2:
                    return float(np.median(inliers))
        except Exception:
            pass

    try:
        import librosa
        f0 = librosa.yin(core.astype(np.float32), fmin=fmin, fmax=fmax, sr=int(sr), frame_length=2048, hop_length=256)
        valid = f0[(f0 >= fmin * 1.04) & (f0 <= fmax * 0.96) & np.isfinite(f0)]
        if len(valid) >= 2:
            midis = 69.0 + 12.0 * np.log2(valid / 440.0)
            return float(np.median(midis))
    except Exception:
        pass
    return 0.0


def classify_vowel_from_segment(seg: np.ndarray, sr: int = SR) -> str:
    """Estimate the closest FNF vowel ('u', 'o', 'a', 'e', 'i') from F1/F2 spectral balance."""
    n = min(len(seg), 8192)
    if n < 512:
        return "a"
    s0 = max(0, (len(seg) - n) // 2)
    win = seg[s0:s0 + n].astype(np.float64) * np.hanning(n)
    spec = np.abs(np.fft.rfft(win)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / float(sr))

    def _band(lo, hi):
        m = (freqs >= lo) & (freqs < hi)
        return float(np.sum(spec[m])) if np.any(m) else 0.0

    b_low = _band(220, 620)
    b_f1a = _band(620, 1050)
    b_f2o = _band(700, 1300)
    b_f2a = _band(1100, 1700)
    b_f2e = _band(1700, 2400)
    b_f2i = _band(2200, 3400)
    tot = b_low + b_f1a + b_f2a + b_f2e + b_f2i + 1e-12

    m_v = (freqs >= 300) & (freqs <= 3600)
    sv = spec[m_v]
    cent = float(np.sum(freqs[m_v] * sv) / (np.sum(sv) + 1e-12))

    if b_f2i / tot > 0.25 or cent > 2100.0:
        return "i"
    if b_f2e / tot > 0.24 or cent > 1600.0:
        return "e"
    if b_f1a / tot > 0.27 and cent > 1040.0:
        return "a"
    if cent < 760.0 and b_low > b_f1a * 1.15:
        return "u"
    if b_f2o > b_f2a and cent < 1120.0:
        return "o"
    return "a"


def measure_onset_consonant_punch(seg: np.ndarray, sr: int = SR) -> float:
    """
    Return `[0.0 .. 1.0]` consonant punch score at the start of a vocal syllable
    (measures high-frequency 2.4-8.0 kHz burst ratio in the first 35ms vs vowel body).
    High score => original singer hit a crisp plosive/fricative (`b, p, d, t, k, s`).
    Low score  => smooth legato vowel glide!
    """
    n_head = min(len(seg), int(0.038 * sr))
    if n_head < 256:
        return 0.5
    head = seg[:n_head].astype(np.float64) * np.hanning(n_head)
    spec = np.abs(np.fft.rfft(head)) ** 2
    freqs = np.fft.rfftfreq(n_head, 1.0 / float(sr))
    hf = float(np.sum(spec[(freqs >= 2400) & (freqs <= 8000)]))
    tot = float(np.sum(spec[freqs >= 120])) + 1e-12
    ratio = hf / tot
    return float(np.clip(ratio * 2.8, 0.0, 1.0))


def _catmull_rom_resample(ext: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """4-point Catmull-Rom cubic Hermite interpolation in vectorized NumPy."""
    n_ext = len(ext)
    pos_c = np.clip(pos, 1.0, float(n_ext - 3.001))
    i1 = pos_c.astype(np.int64)
    t = (pos_c - i1).astype(np.float64)
    y0 = ext[i1 - 1].astype(np.float64)
    y1 = ext[i1].astype(np.float64)
    y2 = ext[i1 + 1].astype(np.float64)
    y3 = ext[i1 + 2].astype(np.float64)

    t2 = t * t
    t3 = t2 * t
    out = 0.5 * (
        (2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t2
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t3
    )
    return out.astype(np.float32)


def _find_pitch_aligned_loop(wav: np.ndarray, sr: int, native_midi: float) -> tuple[int, int]:
    """Find a clean phase-locked forward sustain loop for non-looped samples."""
    L = len(wav)
    a = int(L * 0.30)
    b = max(a + int(0.05 * sr), int(L * 0.78))
    if b >= L - 32:
        b = max(a + 64, L - 32)
    if native_midi > 24.0:
        f0 = 440.0 * (2.0 ** ((native_midi - 69.0) / 12.0))
        period = max(20, int(round(sr / max(60.0, f0))))
        win = min(period, 256)
        if a >= win and b + period + win < L:
            ref = wav[a:a + win]
            ref_n = float(np.linalg.norm(ref)) + 1e-8
            best_b = b
            best_c = -2.0
            for cand in range(max(a + period * 2, b - period), min(L - win - 1, b + period)):
                seg = wav[cand:cand + win]
                c = float(np.dot(ref, seg)) / (ref_n * (float(np.linalg.norm(seg)) + 1e-8))
                if c > best_c:
                    best_c = c
                    best_b = cand
            b = best_b
    return a, b


def _build_zero_click_forward_loop(
    wav: np.ndarray,
    loop_start: int,
    loop_end: int,
    need_samples: int,
    sr: int,
    native_midi: float = 60.0,
) -> np.ndarray:
    """Extend `wav` to at least `need_samples` using a ZERO-CLICK forward sustain loop."""
    L = len(wav)
    if need_samples <= L - 4:
        return wav

    ls = int(loop_start)
    le = int(loop_end)
    if not (0 <= ls < le <= L and (le - ls) >= max(128, int(0.025 * sr))):
        ls, le = _find_pitch_aligned_loop(wav, sr, native_midi)

    loop_len = le - ls
    xf = min(int(0.008 * sr), loop_len // 4, ls)
    if xf >= 16:
        tile = wav[ls:le].copy()
        w = np.linspace(0.0, 1.0, xf, dtype=np.float32)
        tile[-xf:] = tile[-xf:] * (1.0 - w) + wav[ls - xf:ls] * w
        head = wav[:le].copy()
        head[-xf:] = head[-xf:] * (1.0 - w) + wav[ls - xf:ls] * w
    else:
        xf2 = min(int(0.014 * sr), loop_len // 3)
        if xf2 >= 12 and le - xf2 > ls:
            w = np.linspace(0.0, 1.0, xf2, dtype=np.float32)
            head = wav[:le - xf2].copy()
            parts = [head]
            cur = len(head)
            while cur < need_samples + 16:
                seg = wav[ls:le].copy()
                prev = parts[-1]
                if len(prev) >= xf2 and len(seg) >= xf2:
                    prev[-xf2:] = prev[-xf2:] * (1.0 - w) + seg[:xf2] * w
                    parts.append(seg[xf2:])
                    cur += len(seg) - xf2
                else:
                    parts.append(seg)
                    cur += len(seg)
            return np.concatenate(parts)
        head = wav[:le]
        tile = wav[ls:le]

    n_reps = int(math.ceil(max(0, need_samples + 16 - len(head)) / float(max(1, len(tile)))))
    if n_reps <= 0:
        return head
    return np.concatenate([head] + [tile] * n_reps)


# =============================================================================
# 3) WORLDLINE CONTINUOUS PHRASE ANALYZER & SYNTHESIZER (OPENUTAU CORE!)
# =============================================================================
def _analyze_world_sample(wav: np.ndarray, sr: int = SR, frame_period: float = 5.0) -> dict:
    """Run WORLD Vocoder analysis `(f0, sp, ap)` once on a vocal sample (44.1 kHz)."""
    if not HAS_PYWORLD or pw is None:
        return {}
    if sr != SR:
        # Fast rational polyphase resampling (e.g. 48000 -> 44100 = 147 / 160)
        g = math.gcd(int(sr), int(SR))
        wav = signal.resample_poly(wav.astype(np.float64), int(SR) // g, int(sr) // g).astype(np.float32)
        sr = SR

    peak = float(np.max(np.abs(wav))) + 1e-8
    idx = np.where(np.abs(wav) > peak * 0.015)[0]
    if len(idx) > 256:
        s0 = max(0, int(idx[0]) - int(0.004 * sr))
        s1 = min(len(wav), int(idx[-1]) + int(0.015 * sr))
        wav = wav[s0:s1]

    if len(wav) > int(1.4 * sr):
        wav = wav[:int(1.4 * sr)]
    if len(wav) < int(0.06 * sr):
        wav = np.pad(wav, (0, int(0.06 * sr) - len(wav)))

    rms = float(np.sqrt(np.mean(wav ** 2)) + 1e-8)
    x64 = np.clip(wav.astype(np.float64) * (0.20 / rms), -0.95, 0.95)

    f0, t = pw.dio(x64, SR, f0_floor=65.0, f0_ceil=1050.0, frame_period=frame_period, speed=2)
    f0 = pw.stonemask(x64, f0, t, SR)
    sp = pw.cheaptrick(x64, f0, t, SR)
    ap = pw.d4c(x64, f0, t, SR)

    n_fr = len(f0)
    voiced = np.where((f0 > 55.0) & (f0 < 1050.0))[0]
    hop = int(round(SR * frame_period / 1000.0))
    fr_e = np.array([
        float(np.sqrt(np.mean(x64[k * hop:min(len(x64), (k + 1) * hop)] ** 2) + 1e-12))
        for k in range(n_fr)
    ], dtype=np.float32)
    e_peak = float(np.max(fr_e)) + 1e-8

    if len(voiced) >= 6:
        strong = voiced[fr_e[voiced] > e_peak * 0.35]
        if len(strong) < 5:
            strong = voiced
        a_idx = int(strong[max(0, int(len(strong) * 0.22))])
        b_idx = int(strong[min(len(strong) - 1, max(int(len(strong) * 0.22) + 3, int(len(strong) * 0.80)))])
        f0_med = float(np.median(f0[strong]))
        midi_med = float(69.0 + 12.0 * math.log2(max(40.0, f0_med) / 440.0))
    else:
        a_idx = max(2, int(n_fr * 0.25))
        b_idx = max(a_idx + 4, int(n_fr * 0.75))
        midi_med = 60.0

    att_end = min(a_idx, 12)
    if b_idx <= a_idx + 2:
        b_idx = min(n_fr - 1, a_idx + 4)

    return {
        "sp": sp.astype(np.float32),
        "ap": ap.astype(np.float32),
        "f0": f0.astype(np.float32),
        "midi": midi_med,
        "att_end": int(att_end),
        "steady_a": int(a_idx),
        "steady_b": int(b_idx),
        "frame_period": float(frame_period),
    }


def _fill_world_frames_for_note(
    wd: dict,
    n_frames: int,
    use_attack: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build `(sp_note, ap_note)` of length `n_frames` from a WORLD-analyzed sample."""
    sp_src = wd["sp"]
    ap_src = wd["ap"]
    n_src = len(sp_src)
    att_end = max(0, min(n_src - 2, int(wd.get("att_end", 6)))) if use_attack else 0
    sa = max(0, min(n_src - 2, int(wd.get("steady_a", 6))))
    sb = max(sa + 2, min(n_src - 1, int(wd.get("steady_b", n_src - 2))))
    span = max(1, sb - sa)

    idx_f = np.zeros(n_frames, dtype=np.float64)
    n_att = min(n_frames, att_end)
    if n_att > 0:
        idx_f[:n_att] = np.arange(n_att, dtype=np.float64)
    if n_frames > n_att:
        k = np.arange(n_frames - n_att, dtype=np.float64)
        phase = (k * 0.70) % (2.0 * span)
        tri = np.where(phase <= span, phase, 2.0 * span - phase)
        idx_f[n_att:] = sa + tri

    i0 = np.clip(np.floor(idx_f).astype(np.int64), 0, n_src - 2)
    frac = (idx_f - i0)[:, None]
    sp_out = (sp_src[i0] * (1.0 - frac) + sp_src[i0 + 1] * frac).astype(np.float64)
    ap_out = (ap_src[i0] * (1.0 - frac) + ap_src[i0 + 1] * frac).astype(np.float64)
    # Normalize per-frame spectral energy consistently across multipitch / CV samples!
    e_steady = float(np.median(np.sum(sp_src[sa:sb + 1], axis=1))) + 1e-12
    sp_out *= (1.0 / max(1e-6, e_steady)) * 0.25
    return np.maximum(sp_out, 1e-12), np.clip(ap_out, 0.0, 0.88)


def _render_world_continuous_phrase(
    phrase_notes: list[dict],
    pick_world_fn,
    phrase_t0: float,
    phrase_t1: float,
    sr: int = SR,
    frame_period: float = 5.0,
) -> np.ndarray:
    """
    OPENUTAU / WORLDLINE CONTINUOUS PHRASE SYNTHESIZER!
    Renders an ENTIRE connected musical phrase (multiple syllables, glides, vowel morphs,
    vibrato, onset scoops & real vocal dynamics) in ONE SINGLE `pw.synthesize` call!

    Each item in `phrase_notes` has:
      - `t0`, `t1`: absolute seconds inside `[phrase_t0, phrase_t1]`
      - `midi_200`: 200 Hz (5ms) pitch curve in MIDI for this note's duration
      - `target_midi`: center MIDI note (for multipitch zone selection!)
      - `vowel`: `'a' | 'e' | 'i' | 'o' | 'u'`
      - `punch`: `[0..1]` consonant onset punch score from original singer
      - `dyn_200`: 200 Hz smooth dynamics gain curve `[0.4..1.25]`
      - `is_legato`: bool (True if directly connected to previous note < 45ms)
    """
    n_samp = max(256, int(round((phrase_t1 - phrase_t0) * sr)))
    if not HAS_PYWORLD or pw is None or not phrase_notes:
        return np.zeros(n_samp, dtype=np.float32)

    fp = float(frame_period)
    step_s = fp / 1000.0
    n_fr = max(8, int(math.ceil((phrase_t1 - phrase_t0) / step_s)) + 2)

    # Probe spectral bin dimension from first valid sample
    wd0 = pick_world_fn(phrase_notes[0]["target_midi"], phrase_notes[0]["vowel"], phrase_notes[0].get("punch", 0.5))
    if not wd0:
        return np.zeros(n_samp, dtype=np.float32)
    n_bins = wd0["sp"].shape[1]

    f0_midi = np.full(n_fr, np.nan, dtype=np.float64)
    sp_phr = np.full((n_fr, n_bins), 1e-12, dtype=np.float64)
    ap_phr = np.full((n_fr, n_bins), 0.90, dtype=np.float64)
    amp_env = np.zeros(n_fr, dtype=np.float64)

    for idx, n in enumerate(phrase_notes):
        wd = pick_world_fn(n["target_midi"], n["vowel"], n.get("punch", 0.5))
        if not wd:
            continue
        k0 = max(0, int(round((n["t0"] - phrase_t0) / step_s)))
        k1 = min(n_fr, max(k0 + 4, int(round((n["t1"] - phrase_t0) / step_s))))
        nf = k1 - k0
        if nf < 3:
            continue

        # Decide whether this note gets a crisp consonant attack or smooth legato vowel morph!
        legato = bool(n.get("is_legato", False)) and idx > 0
        strong_cons = float(n.get("punch", 0.5)) >= 0.42
        use_att = (not legato) or strong_cons
        sp_n, ap_n = _fill_world_frames_for_note(wd, nf, use_attack=use_att)

        # Build note pitch curve at 200 Hz
        m_in = np.asarray(n["midi_200"], dtype=np.float64)
        if len(m_in) != nf:
            m_n = np.interp(np.linspace(0.0, max(0.0, len(m_in) - 1.0), nf), np.arange(len(m_in)), m_in)
        else:
            m_n = m_in.copy()

        # Crisp FNF onset pitch scoop (-0.75 st sliding into target over 20ms) on phrase starts / crisp attacks!
        if not legato and nf >= 6:
            t_loc = np.arange(nf, dtype=np.float64) * step_s
            m_n -= 0.72 * np.exp(-t_loc / 0.012)

        # Gentle OpenUTAU vibrato on long straight holds (> 260ms) only if singer isn't already vibrating!
        dur_n = nf * step_s
        if dur_n > 0.28 and float(np.std(m_n[min(4, nf - 1):])) < 0.22:
            t_loc = np.arange(nf, dtype=np.float64) * step_s
            vib_on = np.clip((t_loc - 0.20) / 0.14, 0.0, 1.0)
            m_n += 0.18 * vib_on * np.sin(2.0 * np.pi * 5.5 * t_loc)

        # Smooth spectral morphing at boundary when legato (crossfade 4-6 frames = 20-30ms!)
        xf = min(6, nf // 3, k0) if (legato and k0 > 0 and np.isfinite(f0_midi[k0 - 1])) else 0
        if xf >= 2:
            # S-curve blend from previous note's trailing (sp, ap) into new note's (sp, ap)!
            prev_sp = sp_phr[k0 - 1].copy()
            prev_ap = ap_phr[k0 - 1].copy()
            w = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, xf))
            sp_n[:xf] = prev_sp[None, :] * (1.0 - w[:, None]) + sp_n[:xf] * w[:, None]
            ap_n[:xf] = prev_ap[None, :] * (1.0 - w[:, None]) + ap_n[:xf] * w[:, None]

        sp_phr[k0:k1] = sp_n
        ap_phr[k0:k1] = ap_n
        f0_midi[k0:k1] = m_n

        # Smooth OpenUTAU / FL Studio S-curve portamento glide (35-50ms) across legato pitch steps!
        if legato and k0 > 0 and np.isfinite(f0_midi[k0 - 1]):
            prev_m = float(f0_midi[k0 - 1])
            cur_m = float(m_n[0])
            jump = abs(cur_m - prev_m)
            if 0.6 <= jump <= 14.0:
                gl_len = min(int(round((0.036 + 0.0022 * jump) / step_s)), max(3, nf // 2), 11)
                if gl_len >= 3:
                    s_curve = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, gl_len))
                    # Glide smoothly starting 2 frames before onset across into the new note!
                    g0 = max(0, k0 - 2)
                    g1 = min(k1, g0 + gl_len)
                    if g1 - g0 >= 3:
                        sc = 0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, g1 - g0))
                        start_v = float(f0_midi[g0]) if np.isfinite(f0_midi[g0]) else prev_m
                        end_v = float(f0_midi[min(k1 - 1, g1)]) if np.isfinite(f0_midi[min(k1 - 1, g1)]) else cur_m
                        f0_midi[g0:g1] = start_v * (1.0 - sc) + end_v * sc

        # Per-note dynamics + subtle articulation dip (12%) on re-articulated consonants!
        d_in = np.asarray(n["dyn_200"], dtype=np.float64)
        if len(d_in) != nf:
            d_n = np.interp(np.linspace(0.0, max(0.0, len(d_in) - 1.0), nf), np.arange(len(d_in)), d_in)
        else:
            d_n = d_in.copy()
        if not legato:
            att_f = min(3, nf // 3)
            if att_f >= 2:
                d_n[:att_f] *= np.linspace(0.35, 1.0, att_f)
        elif strong_cons and nf >= 5:
            # Subtle consonant micro-dip (20ms) makes fast syllables crisp without breaking vocal phase!
            d_n[0] *= 0.62
            d_n[1] *= 0.85
        amp_env[k0:k1] = np.maximum(amp_env[k0:k1], d_n)

    # Fill tiny unvoiced micro-gaps (<= 45ms = 9 frames) smoothly inside the phrase so vocal phase stays unbroken!
    voiced = np.isfinite(f0_midi)
    if not np.any(voiced):
        return np.zeros(n_samp, dtype=np.float32)

    xs = np.arange(n_fr)
    # Only fill internal micro-gaps between active notes; leave leading/trailing unvoiced as 0 Hz
    v_idx = np.where(voiced)[0]
    first_v, last_v = int(v_idx[0]), int(v_idx[-1])
    f0_hz = np.zeros(n_fr, dtype=np.float64)
    i = first_v
    while i <= last_v:
        if voiced[i]:
            f0_hz[i] = 440.0 * (2.0 ** ((f0_midi[i] - 69.0) / 12.0))
            i += 1
        else:
            j = i
            while j <= last_v and not voiced[j]:
                j += 1
            gap_fr = j - i
            if gap_fr <= 10 and i > 0 and j <= last_v:
                # Smooth bridge across tiny micro-gap with gentle dip in amp_env
                m_bridge = np.linspace(f0_midi[i - 1], f0_midi[j], gap_fr + 2)[1:-1]
                f0_hz[i:j] = 440.0 * (2.0 ** ((m_bridge - 69.0) / 12.0))
                w_sp = np.linspace(0.0, 1.0, gap_fr)[:, None]
                sp_phr[i:j] = sp_phr[i - 1][None, :] * (1.0 - w_sp) + sp_phr[j][None, :] * w_sp
                ap_phr[i:j] = 0.70
                # Dip amplitude during micro-pause so breaths still breathe naturally!
                dip = 1.0 - 0.72 * np.sin(np.linspace(0.0, math.pi, gap_fr))
                amp_env[i:j] = min(amp_env[i - 1], amp_env[j]) * dip
            i = j

    f0_hz = np.where(f0_hz > 0.0, np.clip(f0_hz, 65.0, 1250.0), 0.0)
    y = pw.synthesize(f0_hz, sp_phr, ap_phr, SR, frame_period=fp)
    if len(y) >= n_samp:
        out = y[:n_samp].astype(np.float64)
    else:
        out = np.pad(y.astype(np.float64), (0, n_samp - len(y)))

    # Smoothly interpolate 200 Hz phrase dynamics envelope to sample rate (with smooth 12ms fade at edges!)
    t_fr = np.arange(n_fr, dtype=np.float64) * step_s * SR
    env_sr = np.interp(np.arange(n_samp, dtype=np.float64), t_fr, amp_env)
    # Gentle smoothing filter on sample envelope (6ms) eliminates any step edge
    k_sm = max(3, int(0.006 * SR))
    if len(env_sr) > k_sm * 2:
        env_sr = np.convolve(env_sr, np.ones(k_sm, dtype=np.float64) / k_sm, mode="same")
    out *= env_sr

    # Crisp edge fade-in/out on full phrase
    att = min(n_samp // 6, int(0.008 * SR))
    rel = min(n_samp // 4, int(0.028 * SR))
    if att > 2:
        out[:att] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att)))
    if rel > 2:
        out[-rel:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel)))

    # Normalize phrase cleanly relative to its dynamics (uncapped so WORLDLINE matches SF2 loudness!)
    act = np.abs(out) > max(1e-5, float(np.max(np.abs(out))) * 0.08)
    if np.any(act):
        cur_rms = float(np.sqrt(np.mean(out[act] ** 2)) + 1e-8)
        target_p = 0.22 * float(np.clip(np.mean(amp_env[amp_env > 0.05]), 0.55, 1.25))
        out *= min(36.0, target_p / cur_rms)

    return np.clip(out, -0.95, 0.95).astype(np.float32)


def _render_world_note(
    world_data: dict,
    midi_curve: np.ndarray,
    sr: int = SR,
    add_vibrato: bool = True,
) -> np.ndarray:
    """Single-note WORLD Vocoder renderer (compatibility helper)."""
    n_samp = len(midi_curve)
    if n_samp < 64 or not HAS_PYWORLD or pw is None or not world_data:
        return np.zeros(n_samp, dtype=np.float32)
    fp = float(world_data.get("frame_period", 5.0))
    dur_s = n_samp / float(sr)
    n_fr = max(6, int(math.ceil(dur_s * 1000.0 / fp)) + 2)
    t_fr = np.arange(n_fr, dtype=np.float64) * (fp / 1000.0)
    s_pos = np.clip(t_fr * float(sr), 0.0, max(0.0, float(n_samp - 1)))
    m_fr = np.interp(s_pos, np.arange(n_samp, dtype=np.float64), midi_curve.astype(np.float64))
    if add_vibrato and dur_s > 0.24 and float(np.std(m_fr)) < 0.25:
        vib_on = np.clip((t_fr - 0.18) / 0.14, 0.0, 1.0)
        m_fr = m_fr + 0.16 * vib_on * np.sin(2.0 * np.pi * 5.4 * t_fr)
    f0_out = np.clip(440.0 * (2.0 ** ((m_fr - 69.0) / 12.0)), 65.0, 1250.0).astype(np.float64)
    sp_out, ap_out = _fill_world_frames_for_note(world_data, n_fr, use_attack=True)
    y = pw.synthesize(f0_out, sp_out, ap_out, SR, frame_period=fp)
    out = y[:n_samp].astype(np.float32) if len(y) >= n_samp else np.pad(y.astype(np.float32), (0, n_samp - len(y)))
    att = min(n_samp // 5, int(0.007 * sr))
    rel = min(n_samp // 3, int(0.024 * sr))
    if att > 2:
        out[:att] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att, dtype=np.float32)))
    if rel > 2:
        out[-rel:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel, dtype=np.float32)))
    rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
    return np.clip(out * (0.20 / rms), -0.95, 0.95).astype(np.float32)


# =============================================================================
# 4) PURE-PYTHON SOUNDFONT 2 (.SF2) VOICEBANK + MULTIPITCH WORLDLINE MODE!
# =============================================================================
class SF2VoiceBank:
    """
    Full-featured pure-Python SoundFont 2 vocal instrument with TWO render modes:
      - `worldline_multipitch=True` (Flagship Boyfriend Pro!):
        Pre-analyzes the SoundFont's vowel presets (`Aah/Eeh/Iih/Ooh/Poh` multipitch zones!)
        into a persistent disk `.world_sf2.npz` cache and renders ENTIRE PHRASES continuously
        through OpenUTAU-style WORLDLINE! Zero choppy cuts, zero random semitone word chaos,
        silky FL Studio portamento slides & natural multipitch high/low BF formants!
      - `worldline_multipitch=False` (Classic SF2 Chromatic — BF Nyx, Dad Improved, custom .sf2):
        Direct Catmull-Rom cubic Hermite forward-loop playback + Smart Legato Phrase Coherence
        (holds the same sample across rapid ±2 st runs instead of flipping random words!) +
        equal-power phrase crossfading!
    """

    def __init__(
        self,
        sf2_path: str,
        use_vowel_presets: bool = False,
        worldline_multipitch: bool = False,
        tessitura: tuple[float, float] = (57.0, 76.0),
        bright_voice: bool = True,
    ):
        self.sf2_path = sf2_path
        self.use_vowel_presets = bool(use_vowel_presets)
        self.worldline_multipitch = bool(worldline_multipitch) and HAS_PYWORLD
        self.tessitura = tessitura
        self.bright_voice = bool(bright_voice)
        self.presets: dict[str, list[dict]] = {}
        self.primary_preset: str = ""
        self.vowel_presets: dict[str, str] = {}
        self._world_cache: dict[tuple[str, int], dict] = {}
        self._load_sf2()
        if self.worldline_multipitch:
            self._ensure_multipitch_world_cache()

    def _load_sf2(self):
        with open(self.sf2_path, "rb") as f:
            data = f.read()
        if len(data) < 32 or data[:4] != b"RIFF" or data[8:12] != b"sfbk":
            raise ValueError(f"Archivo SF2 inválido: {os.path.basename(self.sf2_path)}")

        def _parse_chunks(buf, start, end):
            pos = start
            out = {}
            while pos + 8 <= end:
                cid = buf[pos:pos + 4].decode("latin1")
                csz = struct.unpack_from("<I", buf, pos + 4)[0]
                cstart = pos + 8
                cend = min(end, cstart + csz)
                if cid == "LIST" and cstart + 4 <= cend:
                    ltype = buf[cstart:cstart + 4].decode("latin1")
                    out[ltype] = _parse_chunks(buf, cstart + 4, cend)
                else:
                    out[cid] = (cstart, cend)
                pos = cend + (csz & 1)
            return out

        tree = _parse_chunks(data, 12, len(data))
        sdta = tree.get("sdta") or {}
        pdta = tree.get("pdta") or {}
        if "smpl" not in sdta or "phdr" not in pdta or "shdr" not in pdta:
            raise ValueError(f"Estructura SF2 incompleta en {os.path.basename(self.sf2_path)}")

        smpl_a, smpl_b = sdta["smpl"]
        smpl_i16 = np.frombuffer(data, dtype="<i2", count=(smpl_b - smpl_a) // 2, offset=smpl_a)

        def _read_rec(key, fmt):
            a, b = pdta[key]
            sz = struct.calcsize(fmt)
            return [struct.unpack_from(fmt, data, a + i) for i in range(0, (b - a) - sz + 1, sz)]

        phdrs = _read_rec("phdr", "<20sHHHIII")
        pbags = _read_rec("pbag", "<HH")
        pgens = _read_rec("pgen", "<Hh")
        insts = _read_rec("inst", "<20sH")
        ibags = _read_rec("ibag", "<HH")
        igens = _read_rec("igen", "<Hh")
        shdrs = _read_rec("shdr", "<20sIIIIIBbHH")

        def _decode_gens(gen_list, g0, g1):
            g = {}
            for oper, val in gen_list[g0:g1]:
                if oper == 43:
                    u = val & 0xFFFF
                    g[43] = (u & 0xFF, (u >> 8) & 0xFF)
                elif oper in (41, 53, 54, 48):
                    g[oper] = val & 0xFFFF
                else:
                    g[oper] = int(val)
            return g

        preset_order = []
        for pi in range(len(phdrs) - 1):
            pname_raw, pnum, pbank, pbag0, *_ = phdrs[pi]
            pname = pname_raw.split(b"\x00")[0].decode("latin1", errors="ignore").strip() or f"Preset_{pi}"
            pbag1 = phdrs[pi + 1][3]
            if pbag1 <= pbag0 or pbag0 >= len(pbags):
                continue

            p_global = {}
            zones_raw = []
            for bi in range(pbag0, min(pbag1, len(pbags) - 1)):
                g0, g1 = pbags[bi][0], pbags[bi + 1][0]
                pg = _decode_gens(pgens, g0, g1)
                if 41 not in pg:
                    if bi == pbag0:
                        p_global = pg
                    continue
                inst_id = pg[41]
                if inst_id >= len(insts) - 1:
                    continue
                p_eff = dict(p_global)
                p_eff.update(pg)
                ib0, ib1 = insts[inst_id][1], insts[inst_id + 1][1]
                i_global = {}
                for ib in range(ib0, min(ib1, len(ibags) - 1)):
                    ig0, ig1 = ibags[ib][0], ibags[ib + 1][0]
                    ig = _decode_gens(igens, ig0, ig1)
                    if 53 not in ig:
                        if ib == ib0:
                            i_global = ig
                        continue
                    sid = ig[53]
                    if sid >= len(shdrs) - 1:
                        continue
                    eff = dict(i_global)
                    eff.update(ig)
                    sh = shdrs[sid]
                    sname = sh[0].split(b"\x00")[0].decode("latin1", errors="ignore").strip()
                    s_start = int(sh[1]) + eff.get(0, 0) + eff.get(4, 0) * 32768
                    s_end = int(sh[2]) + eff.get(1, 0) + eff.get(12, 0) * 32768
                    l_start = int(sh[3]) + eff.get(2, 0) + eff.get(45, 0) * 32768
                    l_end = int(sh[4]) + eff.get(3, 0) + eff.get(50, 0) * 32768
                    s_rate = max(8000, int(sh[5]))
                    orig_pitch = int(sh[6])
                    pitch_corr = int(sh[7])
                    s_link = int(sh[8])
                    s_type = int(sh[9]) & 0x0F

                    if s_end <= s_start + 64 or s_start < 0 or s_end > len(smpl_i16):
                        continue
                    kr_i = eff.get(43, (0, 127))
                    kr_p = p_eff.get(43, (0, 127))
                    k_lo = max(kr_i[0], kr_p[0])
                    k_hi = min(kr_i[1], kr_p[1])
                    if k_lo > k_hi:
                        continue

                    over_root = eff.get(58, -1)
                    decl_root = float(over_root) if 0 <= over_root <= 127 else float(orig_pitch)
                    coarse = float(eff.get(51, 0) + p_eff.get(51, 0))
                    fine = float(eff.get(52, 0) + p_eff.get(52, 0) + pitch_corr) / 100.0
                    eff_root = decl_root - coarse - fine
                    loop_mode = int(eff.get(54, 0))

                    zones_raw.append({
                        "sid": sid, "name": sname, "s_start": s_start, "s_end": s_end,
                        "l_start": max(0, l_start - s_start), "l_end": max(0, l_end - s_start),
                        "sr": s_rate, "k_lo": k_lo, "k_hi": k_hi, "decl_root": eff_root,
                        "loop_mode": loop_mode, "s_link": s_link, "s_type": s_type,
                    })

            if not zones_raw:
                continue

            by_sid = {z["sid"]: z for z in zones_raw}
            used_right = set()
            clean_zones = []
            for z in zones_raw:
                if z["s_type"] == 2 and z["sid"] in used_right:
                    continue
                wav = smpl_i16[z["s_start"]:z["s_end"]].astype(np.float32) / 32768.0
                if z["s_type"] == 4 and z["s_link"] in by_sid:
                    zr = by_sid[z["s_link"]]
                    if zr["s_type"] == 2:
                        used_right.add(zr["sid"])
                        wr = smpl_i16[zr["s_start"]:zr["s_end"]].astype(np.float32) / 32768.0
                        m_len = min(len(wav), len(wr))
                        if m_len > 64:
                            dot = float(np.dot(wav[:m_len], wr[:m_len]))
                            wav = (0.5 * (wav[:m_len] + wr[:m_len])) if dot >= 0.0 else wav[:m_len]
                if z["s_type"] == 2 and any(
                    cz["k_lo"] == z["k_lo"] and cz["k_hi"] == z["k_hi"] and abs(cz["decl_root"] - z["decl_root"]) < 0.1
                    for cz in clean_zones
                ):
                    continue

                c0, c1 = int(len(wav) * 0.15), max(int(len(wav) * 0.15) + 64, int(len(wav) * 0.85))
                rms = float(np.sqrt(np.mean(wav[c0:min(len(wav), c1)] ** 2)) + 1e-8)
                wav_n = np.clip(wav * min(4.0, 0.20 / rms), -0.96, 0.96).astype(np.float32)

                clean_zones.append({
                    "name": z["name"], "wav": wav_n, "sr": z["sr"],
                    "l_start": z["l_start"], "l_end": min(len(wav_n), z["l_end"]),
                    "loop_on": (z["loop_mode"] in (1, 3)) and (z["l_end"] - z["l_start"] >= int(0.025 * z["sr"])),
                    "k_lo": z["k_lo"], "k_hi": z["k_hi"],
                    "decl_root": z["decl_root"], "native_midi": z["decl_root"],
                })

            if clean_zones:
                key_name = pname
                suffix = 2
                while key_name in self.presets:
                    key_name = f"{pname}_{suffix}"
                    suffix += 1
                self.presets[key_name] = clean_zones
                preset_order.append(key_name)

        if not preset_order:
            raise ValueError(f"El archivo SF2 '{os.path.basename(self.sf2_path)}' no contiene zonas válidas.")

        self.primary_preset = preset_order[0]
        for pn in preset_order:
            low = pn.lower().strip()
            if re.match(r"^aa+h?$", low) or low == "a":
                self.vowel_presets["a"] = pn
            elif re.match(r"^ee+h?$", low) or low in ("e", "eh"):
                self.vowel_presets["e"] = pn
            elif re.match(r"^ii+h?$", low) or low in ("i", "ih"):
                self.vowel_presets["i"] = pn
            elif re.match(r"^oo+h?$", low) or low in ("o", "oh"):
                self.vowel_presets["o"] = pn
            elif re.match(r"^(uu+h?|poh|bop|boop)$", low) or low == "u":
                self.vowel_presets["u"] = pn

        self._calibrate_presets()

    def _calibrate_presets(self):
        cal_path = self.sf2_path + ".cal.json"
        cached = {}
        try:
            if os.path.isfile(cal_path) and os.path.getmtime(cal_path) >= os.path.getmtime(self.sf2_path):
                cached = json.load(open(cal_path, "r", encoding="utf-8"))
        except Exception:
            cached = {}

        changed = False
        for pname, zones in self.presets.items():
            if pname in cached and isinstance(cached[pname], (int, float)):
                offset = float(cached[pname])
            else:
                n_z = len(zones)
                idxs = sorted(set(int(round(i * (n_z - 1) / float(max(1, min(7, n_z) - 1)))) for i in range(min(7, n_z))))
                diffs = []
                for idx in idxs:
                    z = zones[idx]
                    ac = estimate_sample_acoustic_midi(z["wav"], z["sr"], fmin=65.0, fmax=950.0)
                    if ac > 24.0:
                        diffs.append(ac - z["decl_root"])
                offset = 0.0
                if len(diffs) >= 2:
                    med_d = float(np.median(diffs))
                    inliers = [d for d in diffs if abs(d - med_d) <= 2.5]
                    if len(inliers) >= 2 and abs(med_d) >= 1.2:
                        offset = float(round(np.median(inliers)))
                elif len(diffs) == 1 and abs(diffs[0]) >= 1.2:
                    offset = float(round(diffs[0]))
                cached[pname] = offset
                changed = True

            for z in zones:
                z["native_midi"] = z["decl_root"] + offset

        if changed:
            try:
                json.dump(cached, open(cal_path, "w", encoding="utf-8"), indent=2)
            except Exception:
                pass

    def _ensure_multipitch_world_cache(self):
        """Pre-analyze & disk-cache the vocal-range multipitch zones for instant WORLDLINE synthesis."""
        cache_npz = self.sf2_path + ".world_mp_v1.npz"
        cache_json = self.sf2_path + ".world_mp_v1.json"
        target_presets = list(set(self.vowel_presets.values())) if self.vowel_presets else [self.primary_preset]

        if os.path.isfile(cache_npz) and os.path.isfile(cache_json):
            try:
                meta = json.load(open(cache_json, "r", encoding="utf-8"))
                npz = np.load(cache_npz)
                for k_str, m in (meta.get("items") or {}).items():
                    pn, zi = m["preset"], int(m["z_idx"])
                    if f"{k_str}_sp" in npz and f"{k_str}_ap" in npz:
                        self._world_cache[(pn, zi)] = {
                            "sp": npz[f"{k_str}_sp"].astype(np.float32),
                            "ap": npz[f"{k_str}_ap"].astype(np.float32),
                            "f0": npz[f"{k_str}_f0"].astype(np.float32),
                            "midi": float(m["midi"]),
                            "att_end": int(m["att_end"]),
                            "steady_a": int(m["steady_a"]),
                            "steady_b": int(m["steady_b"]),
                            "frame_period": float(m.get("frame_period", 5.0)),
                        }
                if self._world_cache:
                    return
            except Exception:
                self._world_cache = {}

        arrays = {}
        meta_items = {}
        lo_m, hi_m = self.tessitura[0] - 12.0, self.tessitura[1] + 10.0
        for pn in target_presets:
            zones = self.presets.get(pn) or []
            for zi, z in enumerate(zones):
                if not (lo_m <= z["native_midi"] <= hi_m):
                    continue
                wd = _analyze_world_sample(z["wav"], sr=z["sr"], frame_period=5.0)
                if wd:
                    self._world_cache[(pn, zi)] = wd
                    ks = f"k_{len(meta_items)}"
                    arrays[f"{ks}_sp"] = wd["sp"]
                    arrays[f"{ks}_ap"] = wd["ap"]
                    arrays[f"{ks}_f0"] = wd["f0"]
                    meta_items[ks] = {
                        "preset": pn, "z_idx": zi, "midi": wd["midi"],
                        "att_end": wd["att_end"], "steady_a": wd["steady_a"],
                        "steady_b": wd["steady_b"], "frame_period": wd["frame_period"],
                    }
        if meta_items:
            try:
                np.savez_compressed(cache_npz, **arrays)
                json.dump({"items": meta_items}, open(cache_json, "w", encoding="utf-8"), indent=2)
            except Exception:
                pass

    def note_count(self) -> int:
        return sum(len(zs) for zs in self.presets.values())

    def _get_zone_world(self, pname: str, z_idx: int, z: dict) -> dict:
        key = (pname, z_idx)
        if key not in self._world_cache:
            self._world_cache[key] = _analyze_world_sample(z["wav"], sr=z["sr"])
        return self._world_cache[key]

    def _pick_worldline_sample(self, target_midi: float, vowel: str, punch: float = 0.5) -> dict:
        # In multipitch WORLDLINE mode, pick closest multipitch sample inside the matching vowel preset!
        # For crisp plosive attacks (`punch > 0.65`) on 'u'/'o', prefer 'Poh' (natural 'p-' plosive!)
        v_eff = "u" if (punch > 0.68 and vowel in ("o", "u") and "u" in self.vowel_presets) else vowel
        pname = self.vowel_presets.get(v_eff) or self.vowel_presets.get("a") or self.primary_preset
        zones = self.presets.get(pname) or self.presets[self.primary_preset]
        zi, z = min(enumerate(zones), key=lambda iz: abs(iz[1]["native_midi"] - target_midi))
        return self._get_zone_world(pname, zi, z)

    def render_note(
        self,
        midi_curve: np.ndarray,
        vowel: str = "a",
        sr: int = SR,
        add_vibrato: bool = True,
        forced_zone: tuple[str, int] = None,
    ) -> np.ndarray:
        """Render a single note (direct Catmull-Rom or WORLDLINE)."""
        n_samp = len(midi_curve)
        if n_samp < 64:
            return np.zeros(n_samp, dtype=np.float32)

        med_midi = float(np.median(midi_curve))
        if self.worldline_multipitch:
            wd = self._pick_worldline_sample(med_midi, vowel, 0.5)
            return _render_world_note(wd, midi_curve, sr=sr, add_vibrato=add_vibrato)

        dur_s = n_samp / float(sr)
        if forced_zone is not None and forced_zone[0] in self.presets:
            pname, z_idx = forced_zone
            zones = self.presets[pname]
            z = zones[z_idx]
        else:
            pname = (self.vowel_presets.get(vowel) if (self.use_vowel_presets and vowel in self.vowel_presets) else None) or self.primary_preset
            zones = self.presets.get(pname) or self.presets[self.primary_preset]
            z_idx, z = min(enumerate(zones), key=lambda iz: abs(iz[1]["native_midi"] - med_midi))

        shift_med = abs(med_midi - z["native_midi"])
        if shift_med > 2.6 and HAS_PYWORLD:
            wdata = self._get_zone_world(pname, z_idx, z)
            if wdata:
                return _render_world_note(wdata, midi_curve, sr=sr, add_vibrato=add_vibrato)

        shift_st = np.clip(midi_curve.astype(np.float64) - z["native_midi"], -6.5, 6.5)
        t = np.arange(n_samp, dtype=np.float64) / float(sr)
        if add_vibrato and dur_s > 0.25 and float(np.std(shift_st)) < 0.24:
            vib_on = np.clip((t - 0.19) / 0.14, 0.0, 1.0)
            shift_st = shift_st + 0.15 * vib_on * np.sin(2.0 * np.pi * 5.4 * t)

        sr_ratio = float(z["sr"]) / float(sr)
        speed = sr_ratio * (2.0 ** (shift_st / 12.0))
        need_src = int(math.ceil(float(np.sum(speed)))) + 16
        ls = z["l_start"] if z["loop_on"] else -1
        le = z["l_end"] if z["loop_on"] else -1
        ext = _build_zero_click_forward_loop(z["wav"], ls, le, need_src, sr=z["sr"], native_midi=z["native_midi"])
        out = _catmull_rom_resample(ext, np.cumsum(speed))

        att = min(n_samp // 5, int(0.006 * sr))
        rel = min(n_samp // 3, int(0.024 * sr))
        if att > 2:
            out[:att] *= (0.5 - 0.5 * np.cos(np.linspace(0.0, math.pi, att, dtype=np.float32)))
        if rel > 2:
            out[-rel:] *= (0.5 + 0.5 * np.cos(np.linspace(0.0, math.pi, rel, dtype=np.float32)))

        rms = float(np.sqrt(np.mean(out ** 2)) + 1e-8)
        return np.clip(out * (0.20 / rms), -0.95, 0.95).astype(np.float32)

    def render_phrase(
        self,
        phrase_notes: list[dict],
        phrase_t0: float,
        phrase_t1: float,
        sr: int = SR,
    ) -> np.ndarray:
        """Render a connected singing phrase cleanly (WORLDLINE or Legato-Coherent SF2)."""
        if self.worldline_multipitch:
            return _render_world_continuous_phrase(
                phrase_notes, self._pick_worldline_sample, phrase_t0, phrase_t1, sr=sr, frame_period=5.0
            )

        # Classic SF2 Phrase Renderer with Smart Legato Zone Coherence + Equal-Power Crossfade!
        n_samp = max(256, int(round((phrase_t1 - phrase_t0) * sr)))
        buf = np.zeros(n_samp, dtype=np.float32)
        last_zone = None
        last_zone_midi = -999.0

        for idx, n in enumerate(phrase_notes):
            t0, t1 = float(n["t0"]), float(n["t1"])
            legato = bool(n.get("is_legato", False)) and idx > 0
            # Overlap 24ms into next note when legato for silky transitions!
            nxt_t = float(phrase_notes[idx + 1]["t0"]) if idx + 1 < len(phrase_notes) else phrase_t1
            t1_eff = min(phrase_t1, t1 + (0.026 if (nxt_t - t1) < 0.045 else 0.016), nxt_t + 0.024)
            s0 = max(0, int(round((t0 - phrase_t0) * sr)))
            s1 = min(n_samp, int(round((t1_eff - phrase_t0) * sr)))
            ns = s1 - s0
            if ns < 256:
                continue

            m200 = np.asarray(n["midi_200"], dtype=np.float64)
            p_curve = np.interp(np.linspace(0.0, max(0.0, len(m200) - 1.0), ns), np.arange(len(m200)), m200)
            # Subtle onset pitch scoop on phrase starts / crisp attacks
            if not legato:
                t_loc = np.arange(ns, dtype=np.float64) / float(sr)
                p_curve = p_curve - 0.65 * np.exp(-t_loc / 0.012)

            target_m = float(n["target_midi"])
            # Smart Legato Zone Coherence: on rapid legato runs (<= 220ms) within ±2 st of last zone,
            # reuse the SAME sample smoothly so vowels don't flip chaotically on neighboring notes!
            use_forced = None
            if legato and last_zone is not None and (t1 - t0) <= 0.24 and abs(target_m - last_zone_midi) <= 2.1:
                use_forced = last_zone
            else:
                pname = self.primary_preset
                zones = self.presets[pname]
                zi, z = min(enumerate(zones), key=lambda iz: abs(iz[1]["native_midi"] - target_m))
                use_forced = (pname, zi)
                last_zone = use_forced
                last_zone_midi = z["native_midi"]

            wav_n = self.render_note(p_curve.astype(np.float32), vowel=n["vowel"], sr=sr, add_vibrato=True, forced_zone=use_forced)
            d200 = np.asarray(n["dyn_200"], dtype=np.float64)
            dyn_sr = np.interp(np.linspace(0.0, max(0.0, len(d200) - 1.0), ns), np.arange(len(d200)), d200).astype(np.float32)
            buf[s0:s1] += wav_n * dyn_sr

        return buf


# =============================================================================
# 5) GENOX UTAU VOICEBANK CLASS (CONTINUOUS WORLDLINE + CV CONSONANTS!)
# =============================================================================
class UTAUVoiceBank:
    """
    Loads GenoX FNF UTAU voicebanks (5 vowels OR full CV consonant-vowel banks like
    `Pico ADVANCED` with `ba/be/bi/bo/da/de/di/do/pa/pe/pi/po`!), caches WORLD features
    to disk, and renders ENTIRE PHRASES through continuous WORLDLINE!
    """

    def __init__(
        self,
        bank_dir: str,
        tessitura: tuple[float, float] = (50.0, 68.0),
        bright_voice: bool = True,
        cv_files: list[str] = None,
    ):
        self.bank_dir = bank_dir
        self.tessitura = tessitura
        self.bright_voice = bool(bright_voice)
        self.cv_files = cv_files or ["a", "e", "i", "o", "u"]
        self.samples: dict[str, dict] = {}
        self._load_or_analyze()

    def _load_or_analyze(self):
        cache_npz = os.path.join(self.bank_dir, "world_cache_v2.npz")
        cache_meta = os.path.join(self.bank_dir, "world_cache_v2.json")

        if os.path.isfile(cache_npz) and os.path.isfile(cache_meta):
            try:
                meta = json.load(open(cache_meta, "r", encoding="utf-8"))
                npz = np.load(cache_npz)
                for k, m in (meta.get("samples") or {}).items():
                    if f"{k}_sp" in npz and f"{k}_ap" in npz:
                        self.samples[k] = {
                            "sp": npz[f"{k}_sp"].astype(np.float32),
                            "ap": npz[f"{k}_ap"].astype(np.float32),
                            "f0": npz[f"{k}_f0"].astype(np.float32),
                            "midi": float(m["midi"]),
                            "att_end": int(m["att_end"]),
                            "steady_a": int(m["steady_a"]),
                            "steady_b": int(m["steady_b"]),
                            "frame_period": float(m.get("frame_period", 5.0)),
                        }
                if self.samples:
                    return
            except Exception:
                self.samples = {}

        arrays = {}
        meta_out = {}
        for sym in self.cv_files:
            fp = os.path.join(self.bank_dir, f"{sym}.wav")
            if not os.path.isfile(fp):
                continue
            try:
                y, sr_in = sf.read(fp, dtype="float32")
                if y.ndim > 1:
                    y = y.mean(axis=1)
                wd = _analyze_world_sample(y, sr=int(sr_in), frame_period=5.0)
                if wd:
                    self.samples[sym] = wd
                    arrays[f"{sym}_sp"] = wd["sp"]
                    arrays[f"{sym}_ap"] = wd["ap"]
                    arrays[f"{sym}_f0"] = wd["f0"]
                    meta_out[sym] = {
                        "midi": wd["midi"], "att_end": wd["att_end"],
                        "steady_a": wd["steady_a"], "steady_b": wd["steady_b"],
                        "frame_period": wd["frame_period"],
                    }
            except Exception as exc:
                print(f"[UTAU] Error analizando {fp}: {exc}")

        if self.samples and arrays:
            try:
                np.savez_compressed(cache_npz, **arrays)
                json.dump({"samples": meta_out}, open(cache_meta, "w", encoding="utf-8"), indent=2)
            except Exception:
                pass

    def _pick_sample(self, target_midi: float, vowel: str, punch: float = 0.5) -> dict:
        v = vowel if vowel in ("a", "e", "i", "o", "u") else "a"
        # If this bank has real Consonant-Vowel syllables (like Pico ADVANCED: ba/da/pa!),
        # use crisp CV on strong consonant attacks and clean pure vowels on smooth legato holds!
        if punch >= 0.48:
            # Pick musical consonant prefix based on pitch class for natural FNF variety
            prefixes = ["b", "p", "d"]
            pref = prefixes[int(round(target_midi)) % len(prefixes)]
            for cand in (f"{pref}{v}", f"b{v}", f"p{v}", f"d{v}"):
                if cand in self.samples:
                    return self.samples[cand]
        return self.samples.get(v) or self.samples.get("a") or next(iter(self.samples.values()))

    def render_note(
        self,
        midi_curve: np.ndarray,
        vowel: str = "a",
        sr: int = SR,
        add_vibrato: bool = True,
    ) -> np.ndarray:
        if not self.samples:
            return np.zeros(len(midi_curve), dtype=np.float32)
        wd = self._pick_sample(float(np.median(midi_curve)), vowel, 0.5)
        return _render_world_note(wd, midi_curve, sr=sr, add_vibrato=add_vibrato)

    def render_phrase(
        self,
        phrase_notes: list[dict],
        phrase_t0: float,
        phrase_t1: float,
        sr: int = SR,
    ) -> np.ndarray:
        if not self.samples:
            return np.zeros(max(256, int(round((phrase_t1 - phrase_t0) * sr))), dtype=np.float32)
        return _render_world_continuous_phrase(
            phrase_notes, self._pick_sample, phrase_t0, phrase_t1, sr=sr, frame_period=5.0
        )


# =============================================================================
# 6) ON-DEMAND COMMUNITY DOWNLOADER & CACHE LOADER
# =============================================================================
def ensure_community_voicebank(bank_id: str, progress_cb=None):
    """
    Download (if not already in `models/voicebanks/`) and load a community SF2 or UTAU
    voicebank into RAM cache. Returns `(bank_obj | None, tessitura)`.
    """
    spec = COMMUNITY_VOICEBANKS.get(bank_id)
    if not spec:
        return None, (57.0, 76.0)

    with _CACHE_LOCK:
        if bank_id in _LOADED_BANKS:
            return _LOADED_BANKS[bank_id], spec["tessitura"]

    os.makedirs(VOICEBANKS_DIR, exist_ok=True)
    kind = spec["kind"]

    if kind in ("sf2", "sf2_worldline"):
        dst = os.path.join(VOICEBANKS_DIR, spec["filename"])
        if not (os.path.isfile(dst) and os.path.getsize(dst) > 10000):
            if progress_cb:
                progress_cb(22, f"Descargando SoundFont oficial: {spec['name']}...")
            ok = _download_file(spec["url"], dst, timeout=60)
            if not ok:
                return None, spec["tessitura"]
        try:
            if progress_cb:
                progress_cb(26, f"Calibrando banco Pro: {spec['name']}...")
            bank = SF2VoiceBank(
                dst,
                use_vowel_presets=bool(spec.get("use_vowel_presets", False)),
                worldline_multipitch=(kind == "sf2_worldline"),
                tessitura=spec["tessitura"],
                bright_voice=bool(spec.get("bright_voice", True)),
            )
            with _CACHE_LOCK:
                _LOADED_BANKS[bank_id] = bank
            return bank, spec["tessitura"]
        except Exception as exc:
            print(f"[SF2] Error cargando {dst}: {exc}")
            return None, spec["tessitura"]

    if kind == "utau":
        if not HAS_PYWORLD:
            return None, spec["tessitura"]
        bdir = os.path.join(VOICEBANKS_DIR, spec["dir_name"])
        os.makedirs(bdir, exist_ok=True)
        cv_list = spec.get("cv_files") or ["a", "e", "i", "o", "u"]
        need_dl = [v for v in cv_list if not (os.path.isfile(os.path.join(bdir, f"{v}.wav")) and os.path.getsize(os.path.join(bdir, f"{v}.wav")) > 1024)]
        if need_dl:
            if progress_cb:
                progress_cb(22, f"Descargando banco UTAU oficial: {spec['name']}...")
            folder_q = urllib.parse.quote(spec["folder"])
            for v in need_dl:
                url = f"{_UTAU_BASE_URL}{folder_q}/{v}.wav"
                _download_file(url, os.path.join(bdir, f"{v}.wav"), timeout=30)
        have_any = any(os.path.isfile(os.path.join(bdir, f"{v}.wav")) for v in cv_list)
        if not have_any:
            return None, spec["tessitura"]
        try:
            if progress_cb:
                progress_cb(26, f"Preparando formantes WORLDLINE: {spec['name']}...")
            bank = UTAUVoiceBank(
                bdir,
                tessitura=spec["tessitura"],
                bright_voice=bool(spec.get("bright_voice", True)),
                cv_files=cv_list,
            )
            if bank.samples:
                with _CACHE_LOCK:
                    _LOADED_BANKS[bank_id] = bank
                return bank, spec["tessitura"]
        except Exception as exc:
            print(f"[UTAU] Error cargando {bdir}: {exc}")
        return None, spec["tessitura"]

    return None, spec["tessitura"]


def load_custom_sf2_voicebank(sf2_path: str, tessitura: tuple[float, float] = (55.0, 76.0)):
    """Load and cache a user-uploaded GameBanana `.sf2` SoundFont."""
    key = f"custom_sf2::{os.path.abspath(sf2_path)}::{int(os.path.getmtime(sf2_path))}"
    with _CACHE_LOCK:
        if key in _LOADED_BANKS:
            return _LOADED_BANKS[key]
    bank = SF2VoiceBank(sf2_path, use_vowel_presets=False, tessitura=tessitura)
    with _CACHE_LOCK:
        _LOADED_BANKS[key] = bank
    return bank
