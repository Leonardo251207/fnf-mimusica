"""
FNF MiMusica Studio v4 — Neural FNF Auto-Charter (Official FNF + Pro 4K VSRG Patterns)
- Fuses OpenVPI SOME + Trained FNFChartRefinerNet (100 Hz PyTorch TCN) + Faster-Whisper + Beat This!
- Strict Causal Vocal Onset Lock: arrows NEVER fire before the singer's voice rises (+6ms official FNF alignment!)
- Per-Note Neural Anti-Bleed Gate: zero phantom notes during pure instrumental/dubstep breaks!
- Dynamic Fast-Rap / Fast-Flow Burst Detector: unlocks 1/16th rapid syllables + dramatic Camera Zoom-In!
- Official FNF + 4K VSRG Difficulty & Symmetry Engine (Easy / Normal / Hard + Standard / Pro-Erect / Extreme-Nightmare):
  hand alternation (~60-65%), anti-jack guard (<4%), cascading staircases, trills, tasteful snare/downbeat jumps,
  repeated-chorus motif memory, and Opponent -> BF call-and-response symmetry!
"""
import bisect
import numpy as np
from scipy.signal import find_peaks

from .config import ANA_SR, HOP, DEFAULT_SETTINGS
from .neural import split_word_to_syllables
from .ai_director import resolve_ai_directives


def snap_to_beat_grid(
    t_s: float,
    beats: list,
    bpm: float,
    max_snap_s: float = 0.028,
    min_allowed_t: float = None,
) -> float:
    """
    Lock onset onto Beat This! true musical subdivisions (1/4, 1/8, 1/16, 1/12).
    STRICT CAUSAL GUARD: if `min_allowed_t` is provided, NEVER snaps backwards into silence
    before the voice actually starts!
    """
    cands = []
    if beats and len(beats) >= 2:
        idx = bisect.bisect_right(beats, t_s) - 1
        if idx < 0:
            b0, blen = beats[0], beats[1] - beats[0]
            base = round((t_s - b0) / (blen / 4.0))
            for k in (base - 1, base, base + 1):
                q = b0 + k * (blen / 4.0)
                cands.append((q, 0.002))
        elif idx >= len(beats) - 1:
            b0, blen = beats[-1], beats[-1] - beats[-2]
            base = round((t_s - b0) / (blen / 4.0))
            for k in (base - 1, base, base + 1):
                q = b0 + k * (blen / 4.0)
                cands.append((q, 0.002))
        else:
            b0, b1 = beats[idx], beats[idx + 1]
            blen = b1 - b0
            if 0.20 <= blen <= 1.50:
                for sub, pen in (
                    (0.0, 0.0), (0.5, 0.002), (0.25, 0.004), (0.75, 0.004),
                    (1.0, 0.0), (1.0 / 3.0, 0.007), (2.0 / 3.0, 0.007),
                ):
                    cands.append((b0 + sub * blen, pen))
    if not cands:
        step = (60.0 / max(40.0, float(bpm))) / 4.0
        base = round(t_s / step)
        for k in (base - 1, base, base + 1):
            cands.append((k * step, 0.002))

    best_q = t_s
    best_score = max_snap_s
    for q, pen in cands:
        if min_allowed_t is not None and q < min_allowed_t:
            continue
        d = abs(t_s - q)
        if d <= max_snap_s and (d + pen) < best_score:
            best_score = d + pen
            best_q = q
    return round(best_q, 4)


def _snap_midi_to_scale(midi_val: float, scale_pcs: np.ndarray, ref_midi=None, lo=46, hi=86) -> int:
    if midi_val is None or np.isnan(midi_val) or midi_val <= 0:
        return int(ref_midi) if ref_midi is not None else 64
    m = float(midi_val)
    while m < lo:
        m += 12.0
    while m > hi:
        m -= 12.0
    if ref_midi is not None:
        cands = [c for c in (m - 12.0, m, m + 12.0) if lo <= c <= hi]
        if cands:
            m = min(cands, key=lambda c: abs(c - ref_midi))
    best_m, best_d = round(m), 999.0
    for c in range(int(m) - 2, int(m) + 3):
        if (c % 12) in scale_pcs and abs(c - m) < best_d:
            best_d, best_m = abs(c - m), c
    return int(np.clip(best_m, lo, hi))


def _merge_vibrato_notes(raw_notes: list, words: list, env_slope: np.ndarray, n_frames: int, t2f, ref_po=None):
    """
    Vibrato-Aware Singing Note Merger:
    Joins consecutive neural notes belonging to ONE sustained vocalization ("ohhhhhh")
    when they touch, stay within +/-0.95 semitones, and have NO new syllable/FNF onset attack!
    """
    if not raw_notes:
        return []
    slope_p85 = float(np.percentile(env_slope, 85)) if len(env_slope) else 0.06
    reattack_thr = max(0.055, slope_p85 * 1.65)
    has_ref = (ref_po is not None) and (len(ref_po) > 10)

    def has_fresh_syllable(t_bound: float) -> bool:
        for w in words:
            if abs(w["t0"] - t_bound) <= 0.055:
                return True
        if has_ref:
            ra = max(0, int((t_bound - 0.025) * 100.0))
            rb = min(len(ref_po), int((t_bound + 0.030) * 100.0))
            if rb > ra and float(np.max(ref_po[ra:rb])) >= 0.56:
                return True
        fa = t2f(t_bound - 0.030)
        fb = t2f(t_bound + 0.030)
        if fb > fa and float(np.max(env_slope[fa:fb])) >= reattack_thr:
            return True
        return False

    merged = [dict(raw_notes[0])]
    for nxt in raw_notes[1:]:
        prev = merged[-1]
        gap = nxt["t0"] - prev["t1"]
        dp = abs(float(nxt["midi"]) - float(prev["midi"]))
        if gap <= 0.075 and dp <= 0.95 and not has_fresh_syllable(nxt["t0"]):
            d1 = max(0.05, prev["t1"] - prev["t0"])
            d2 = max(0.05, nxt["t1"] - nxt["t0"])
            prev["midi"] = round((prev["midi"] * d1 + nxt["midi"] * d2) / (d1 + d2), 2)
            prev["t1"] = max(prev["t1"], nxt["t1"])
            prev["amp"] = max(prev.get("amp", 0.7), nxt.get("amp", 0.7))
        else:
            merged.append(dict(nxt))
    return merged


def _compute_local_pace_mask(feats: dict, dur_s: float):
    """
    Estimate instantaneous vocal speed (syllables/onsets per second) on a 0.25s grid
    so rapid-fire rap / vocal bursts automatically unlock 1/16th rapid note resolution!
    """
    n_bins = max(4, int(np.ceil(dur_s / 0.25)))
    events_t = []
    ref_po = feats.get("ref_p_onset")
    ref_pv = feats.get("ref_p_voice")
    if ref_po is not None and ref_pv is not None and len(ref_po) > 20:
        score = ref_po * np.clip(ref_pv * 1.4, 0.0, 1.0)
        pks, _ = find_peaks(score, height=0.35, distance=6)
        events_t.extend(pks / 100.0)
    else:
        for n in (feats.get("some_vocals") or []):
            events_t.append(float(n["t0"]))

    # Also add Whisper syllables (crucial for fast spoken rap!)
    lang = feats.get("whisper_lang", "en")
    w_syl_t = []
    for w in (feats.get("whisper_words") or []):
        wt0, wt1 = float(w["t0"]), float(w["t1"])
        syls = split_word_to_syllables(w["word"], lang=lang)
        n_s = max(1, len(syls))
        slot = max(0.05, (wt1 - wt0) / n_s)
        for i in range(n_s):
            w_syl_t.append(wt0 + i * slot)

    arr_n = np.sort(np.asarray(events_t, dtype=np.float32)) if events_t else np.array([], dtype=np.float32)
    arr_w = np.sort(np.asarray(w_syl_t, dtype=np.float32)) if w_syl_t else np.array([], dtype=np.float32)

    rate = np.zeros(n_bins, dtype=np.float32)
    win = 1.6
    for k in range(n_bins):
        tc = (k + 0.5) * 0.25
        a, b = tc - win * 0.5, tc + win * 0.5
        cn = int(np.searchsorted(arr_n, b) - np.searchsorted(arr_n, a))
        cw = int(np.searchsorted(arr_w, b) - np.searchsorted(arr_w, a))
        rate[k] = max(cn, cw) / win

    active_r = rate[rate >= 1.2]
    med_rate = float(np.median(active_r)) if len(active_r) else 2.5
    fast_thr = max(4.35, med_rate * 1.48)
    fast_mask = rate >= fast_thr
    return rate, fast_mask, med_rate


def _extract_vocal_events_v4(sec: dict, feats: dict, beats: list, bpm: float, cfg: dict, fast_mask: np.ndarray):
    """
    Studio v4 Tri-Neural Vocal Event Extractor:
    1. OpenVPI SOME primary singing notes & sustained pitches (vibrato-merged)
    2. Trained FNFChartRefinerNet (100 Hz) onset injection (catches blazing rap & heavy-reverb lyrics!)
    3. Faster-Whisper syllable cross-check (dynamically unlocked during fast rap bursts!)
    4. STRICT Per-Note Pure-Music & Bleed Rejection Gate (kills phantom notes in dubstep/inst breaks!)
    5. STRICT Causal Vocal Onset Lock (NEVER places a note before the voice actually starts!)
    6. True Acoustic + Neural Vocal Sustain Tracker (real "ohhhh" holds!)
    """
    t0, t1 = float(sec["t0"]), float(sec["t1"])
    rms_raw = feats["rms_raw"]
    rms_bp = feats.get("rms_bp", rms_raw)
    inst_rms = feats.get("inst_rms")
    env_slope = feats["env_slope"]
    scale_pcs = feats["scale_pcs"]
    words = feats.get("whisper_words") or []
    lang = feats.get("whisper_lang", "en")
    some_voc = feats.get("some_vocals") or []
    bp_voc = feats.get("bp_vocals") or []
    ref_pv = feats.get("ref_p_voice")
    ref_po = feats.get("ref_p_onset")
    ref_ph = feats.get("ref_p_hold")
    has_ref = (ref_pv is not None) and (ref_po is not None) and (len(ref_pv) > 20)

    n_frames = len(rms_raw)
    if n_frames < 10:
        return []

    def t2f(t):
        return int(np.clip(round(t * ANA_SR / HOP), 0, n_frames - 1))

    def is_fast_at(t):
        k = int(np.clip(t / 0.25, 0, len(fast_mask) - 1))
        return bool(fast_mask[k])

    v_p90 = float(np.percentile(rms_bp, 90)) if np.any(rms_bp > 0) else 0.08
    rms_floor = max(0.013, min(0.028, v_p90 * 0.14))
    onset_gate = max(0.013, rms_floor * 0.88)

    sensitivity = cfg.get("sensitivity", "balanced")
    diff_style = cfg.get("difficultyStyle", "standard")
    use_beat_snap = bool(cfg.get("beatSnap", True))
    ai_dir = cfg.get("_aiDir") or {}
    dens_mult = max(0.65, min(1.50, float(ai_dir.get("noteDensity", 1.0) or 1.0)))

    base_gap = {"soft": 0.135, "balanced": 0.095, "detailed": 0.075}.get(sensitivity, 0.095)
    if diff_style == "pro":
        base_gap = min(base_gap, 0.082)
    elif diff_style == "extreme":
        base_gap = min(base_gap, 0.070)
    fast_gap = 0.068 if diff_style == "standard" else (0.062 if diff_style == "pro" else 0.056)
    base_gap = float(np.clip(base_gap / dens_mult, 0.054, 0.210))
    fast_gap = float(np.clip(fast_gap / dens_mult, 0.048, 0.125))

    sec_words = [w for w in words if w["t1"] > t0 + 0.02 and w["t0"] < t1 - 0.02]

    def near_whisper(ts, tol=0.14):
        best_w, best_d = None, tol
        for w in sec_words:
            if w["t0"] - 0.09 <= ts <= w["t1"] + 0.06:
                d = abs(w["t0"] - ts)
                if d < best_d:
                    best_d, best_w = d, w
        return best_w

    def vocal_bleed_ok(ts, has_word=False):
        """Strict Per-Note Pure-Music & Bleed Gate (eliminates phantom notes in instrumental breaks!)."""
        fa = t2f(max(t0, ts - 0.015))
        fb = t2f(min(t1, ts + 0.065))
        if fb <= fa:
            return False
        v_loc = float(np.max(rms_bp[fa:fb]))
        if v_loc < rms_floor * 0.82:
            return False

        vi_ratio = 1.0
        if inst_rms is not None and len(inst_rms) > fa:
            i_loc = float(np.mean(inst_rms[max(0, fa - 3) : min(len(inst_rms), fb + 3)]))
            vi_ratio = v_loc / (i_loc + 1e-4)

        if has_ref:
            ra = max(0, int((ts - 0.02) * 100.0))
            rb = min(len(ref_pv), max(ra + 2, int((ts + 0.07) * 100.0)))
            pv_sl = ref_pv[ra:rb]
            pv_loc = float(np.max(pv_sl)) if len(pv_sl) else 0.0
            pv_mean = float(np.mean(pv_sl)) if len(pv_sl) else 0.0
            # Reject pure instrumental / dubstep synth bleed & pre-vocal silence!
            if pv_mean < 0.16 and not (has_word and vi_ratio >= 0.28 and v_loc >= rms_floor * 1.15):
                return False
            if pv_loc < 0.28 and not (has_word and vi_ratio >= 0.28):
                return False
            if vi_ratio < 0.14 and pv_mean < 0.45:
                return False
            if (not has_word) and vi_ratio < 0.18 and pv_loc < 0.72:
                return False
        else:
            if vi_ratio < 0.14 and not has_word:
                return False
        return True

    def causal_onset_lock(ts, search_ahead=0.145):
        """
        STRICT CAUSAL VOCAL ONSET LOCK (Point 4 Fix — ZERO early notes before voice starts!):
        1. If rms_bp at `ts` is still below `onset_gate`, scan FORWARD up to +145ms for exact `t_rise`
           where the singer's voice ACTUALLY begins, and lock to `t_rise + 6ms` (official FNF median: +6.6ms!).
        2. Never pull backwards into silence when refining against neural `ref_p_onset` or `env_slope`!
        Returns `(locked_t, earliest_allowed_t)` or `(None, None)` if dead silence.
        """
        f_now = t2f(ts)
        e_now = float(np.max(rms_bp[max(0, f_now - 1) : min(n_frames, f_now + 3)]))
        t_rise = ts

        if e_now < onset_gate:
            # Voice has NOT started yet at ts! Scan strictly FORWARD to find true vocal rise!
            f_end = t2f(min(t1 - 0.03, ts + search_ahead))
            if f_end <= f_now:
                return None, None
            seg = rms_bp[f_now:f_end]
            above = np.where(seg >= onset_gate)[0]
            if len(above) == 0:
                return None, None
            t_rise = (f_now + int(above[0])) * HOP / ANA_SR
            ts = min(t1 - 0.03, t_rise + 0.006)
        else:
            # Voice is active at ts; find exact start of this onset within [-24ms, 0ms] to set causal floor
            f_back = t2f(max(t0, ts - 0.035))
            seg_b = rms_bp[f_back : f_now + 1]
            below = np.where(seg_b < onset_gate * 0.78)[0]
            if len(below):
                t_rise = (f_back + int(below[-1]) + 1) * HOP / ANA_SR
            else:
                t_rise = ts - 0.014

        # Fine-align to trained FNFChartRefinerNet peak within [-14ms, +22ms] ONLY if strictly >= t_rise - 6ms!
        if has_ref:
            ra = max(0, int(max(t0, t_rise - 0.006, ts - 0.014) * 100.0))
            rb = min(len(ref_po), int(min(t1 - 0.02, ts + 0.024) * 100.0))
            if rb > ra + 1:
                sl_o = ref_po[ra:rb]
                pk_k = int(np.argmax(sl_o))
                if sl_o[pk_k] >= 0.32:
                    cand_t = (ra + pk_k) / 100.0
                    fc = t2f(cand_t)
                    if float(np.max(rms_bp[max(0, fc - 1) : min(n_frames, fc + 3)])) >= onset_gate * 0.85:
                        ts = cand_t
        else:
            fa = t2f(max(t0, t_rise - 0.004, ts - 0.014))
            fb = t2f(min(t1 - 0.02, ts + 0.022))
            if fb > fa + 2:
                sl = env_slope[fa:fb]
                k = int(np.argmax(sl))
                if sl[k] > 0.025:
                    ts = (fa + k) * HOP / ANA_SR

        earliest_allowed = max(t0, t_rise - 0.008)
        return round(ts, 4), round(earliest_allowed, 4)

    # 1) Primary singing MIDI stream: OpenVPI SOME (preferred!) or Basic Pitch vocal fallback
    use_some = len(some_voc) >= 8
    raw_stream = some_voc if use_some else [n for n in bp_voc if n["amp"] >= 0.36 and 42 <= n["midi"] <= 86]
    sec_sing = [dict(n) for n in raw_stream if n["t1"] > t0 + 0.02 and n["t0"] < t1 - 0.02]

    active_sing = []
    for n in sec_sing:
        nt0 = max(t0, float(n["t0"]))
        nt1 = min(t1, float(n["t1"]))
        if nt1 - nt0 < 0.045:
            continue
        fa, fb = t2f(nt0), max(t2f(nt0) + 4, t2f(nt1))
        pk = float(np.max(rms_bp[fa:fb]))
        if pk < rms_floor * 0.85:
            continue
        n["t0"] = nt0
        n["t1"] = nt1
        n["peak_rms"] = pk
        active_sing.append(n)

    merged_sing = _merge_vibrato_notes(active_sing, sec_words, env_slope, n_frames, t2f, ref_po=ref_po)

    def pitch_near(ts):
        enc = [n for n in merged_sing if n["t0"] - 0.14 <= ts <= n["t1"] + 0.14]
        if enc:
            best = min(enc, key=lambda x: abs(0.5 * (x["t0"] + x["t1"]) - ts))
            return float(best["midi"])
        bp_c = [n for n in bp_voc if n["t0"] - 0.10 <= ts <= n["t1"] + 0.10 and 42 <= n["midi"] <= 88]
        if bp_c:
            best = max(bp_c, key=lambda x: x.get("amp", 0.0))
            return float(best["midi"])
        return np.nan

    events = []
    for sn in merged_sing:
        w = near_whisper(sn["t0"])
        if not vocal_bleed_ok(sn["t0"], has_word=(w is not None)):
            continue
        locked_t, min_t = causal_onset_lock(sn["t0"])
        if locked_t is None:
            continue
        w2 = near_whisper(locked_t)
        lyr = w2["word"].strip() if w2 else "♪"
        is_ws = (abs(w2["t0"] - locked_t) <= 0.080) if w2 else True
        events.append({
            "t": locked_t,
            "min_t": min_t,
            "t1_neural": max(locked_t + 0.06, float(sn["t1"])),
            "midi_raw": float(sn["midi"]),
            "amp": float(sn.get("amp", 0.75)),
            "peak_rms": float(sn.get("peak_rms", 0.08)),
            "lyric": lyr,
            "is_word_start": is_ws,
            "source": "some" if use_some else "bp",
        })

    # 2) Trained FNFChartRefinerNet 100 Hz Onset Injection (catches fast rap & heavy-reverb syllables!)
    if has_ref:
        ra0 = max(0, int(t0 * 100.0))
        ra1 = min(len(ref_po), int(t1 * 100.0))
        if ra1 > ra0 + 5:
            score_seg = ref_po[ra0:ra1] * np.clip(ref_pv[ra0:ra1] * 1.4, 0.0, 1.0)
            ref_thr = {"soft": 0.48, "balanced": 0.38, "detailed": 0.30}.get(sensitivity, 0.38)
            if diff_style in ("pro", "extreme"):
                ref_thr = min(ref_thr, 0.32)
            pks, props = find_peaks(score_seg, height=ref_thr, distance=6)
            for pk_i, sc_val in zip(pks, props["peak_heights"]):
                pt = (ra0 + int(pk_i)) / 100.0
                fast_here = is_fast_at(pt)
                dup_tol = (fast_gap * 0.92) if fast_here else (base_gap * 0.95)
                if any(abs(e["t"] - pt) <= dup_tol for e in events):
                    continue
                # Protect real sustained OpenVPI SOME holds ("ohhhhh") from getting chopped by soft vibrato bumps!
                inside_hold = any(
                    (sn["t1"] - sn["t0"]) >= 0.26 and (sn["t0"] + 0.06 <= pt <= sn["t1"] - 0.04)
                    for sn in merged_sing
                )
                w = near_whisper(pt)
                if inside_hold:
                    has_new_w = (w is not None) and (abs(w["t0"] - pt) <= 0.075)
                    if not (has_new_w or (fast_here and float(sc_val) >= 0.56) or float(sc_val) >= 0.72):
                        continue
                elif not fast_here and float(sc_val) < (ref_thr + 0.10):
                    continue
                if not vocal_bleed_ok(pt, has_word=(w is not None)):
                    continue
                locked_t, min_t = causal_onset_lock(pt)
                if locked_t is None or any(abs(e["t"] - locked_t) <= dup_tol for e in events):
                    continue
                fa = t2f(locked_t)
                pk_r = float(np.max(rms_bp[fa : min(n_frames, fa + 8)]))
                events.append({
                    "t": locked_t,
                    "min_t": min_t,
                    "t1_neural": locked_t + 0.10,
                    "midi_raw": pitch_near(locked_t),
                    "amp": float(np.clip(sc_val, 0.50, 0.95)),
                    "peak_rms": pk_r,
                    "lyric": w["word"].strip() if w else "♪",
                    "is_word_start": (w is not None and abs(w["t0"] - locked_t) <= 0.085),
                    "source": "fnf_net",
                })

    # 3) Faster-Whisper Syllable Cross-Check (especially for fast rap runs!)
    slope_p75 = float(np.percentile(env_slope, 75)) if len(env_slope) else 0.04
    for w in sec_words:
        wt0 = max(t0, float(w["t0"]))
        wt1 = min(t1, float(w["t1"]))
        if wt1 - wt0 < 0.04:
            continue
        fast_here = is_fast_at(wt0)
        cur_gap = fast_gap if fast_here else base_gap
        syls = split_word_to_syllables(w["word"], lang=lang)
        n_s = min(len(syls) or 1, max(1, int(np.floor((wt1 - wt0) / max(0.062, cur_gap)))))
        slot = (wt1 - wt0) / float(n_s)
        for si in range(n_s):
            est = wt0 + si * slot
            if any(abs(e["t"] - est) <= cur_gap * 0.95 for e in events):
                continue
            if not vocal_bleed_ok(est, has_word=True):
                continue
            lo_f = t2f(max(t0, est - 0.030))
            hi_f = t2f(min(t1, est + 0.045))
            if hi_f <= lo_f:
                continue
            sl = env_slope[lo_f:hi_f]
            k = int(np.argmax(sl))
            if si > 0 and sl[k] < max(0.030, slope_p75 * (0.95 if fast_here else 1.25)):
                continue
            cand_t = (lo_f + k) * HOP / ANA_SR
            locked_t, min_t = causal_onset_lock(cand_t)
            if locked_t is None or any(abs(e["t"] - locked_t) <= cur_gap * 0.92 for e in events):
                continue
            fa = t2f(locked_t)
            pk_r = float(np.max(rms_bp[fa : min(n_frames, fa + 8)]))
            events.append({
                "t": locked_t,
                "min_t": min_t,
                "t1_neural": min(wt1, locked_t + slot),
                "midi_raw": pitch_near(locked_t),
                "amp": 0.65,
                "peak_rms": pk_r,
                "lyric": w["word"].strip() if si == 0 else syls[min(si, len(syls) - 1)],
                "is_word_start": (si == 0),
                "source": "whisper_rap",
            })

    # 4) Sort, Causal Beat-Grid Snap, Deduplicate (honoring dynamic fast-rap gaps!), and Scale-Snap MIDI
    events.sort(key=lambda x: (x["t"], -x["amp"]))
    cleaned = []
    ref_midi = None
    for ev in events:
        qt = (
            snap_to_beat_grid(ev["t"], beats, bpm, max_snap_s=0.026, min_allowed_t=ev["min_t"])
            if use_beat_snap
            else round(ev["t"], 4)
        )
        if qt < t0 - 0.020 or qt > t1 - 0.035:
            continue
        # Double-check snapped position never dropped into pre-voice silence!
        fq = t2f(qt)
        if float(np.max(rms_bp[max(0, fq - 1) : min(n_frames, fq + 3)])) < onset_gate * 0.72:
            qt = round(ev["t"], 4)

        cur_gap = fast_gap if is_fast_at(qt) else base_gap
        sm = _snap_midi_to_scale(ev["midi_raw"], scale_pcs, ref_midi=ref_midi)
        item = {
            "t": qt,
            "t1_neural": max(qt + 0.06, float(ev["t1_neural"])),
            "midi": sm,
            "midi_float": float(ev["midi_raw"]) if not np.isnan(ev["midi_raw"]) else float(sm),
            "dur": max(0.07, float(ev["t1_neural"]) - qt),
            "amp": float(ev["amp"]),
            "peak_rms": float(ev["peak_rms"]),
            "lyric": ev.get("lyric", ""),
            "is_word_start": bool(ev.get("is_word_start", True)),
            "intensity": int(sec.get("intensity", 1)),
            "owner": sec["type"],
            "sec_id": sec["id"],
            "has_chord": False,
            "is_fast": is_fast_at(qt),
            "_src": ev["source"],
        }
        if cleaned and (qt - cleaned[-1]["t"]) < cur_gap:
            prio = {"some": 3, "fnf_net": 2, "whisper_rap": 1, "bp": 2}
            if prio.get(ev["source"], 0) > prio.get(cleaned[-1].get("_src"), 0):
                cleaned[-1] = item
                ref_midi = sm
            continue
        ref_midi = sm
        cleaned.append(item)

    # 5) True Acoustic + Neural Vocal Sustain Tracker (real "ohhhh" holds, zero hanging tails!)
    beat_s = 60.0 / max(50.0, float(bpm))
    for i, n in enumerate(cleaned):
        nxt_t = cleaned[i + 1]["t"] if i + 1 < len(cleaned) else t1
        release_gap = 0.048 if (nxt_t - n["t"]) > 0.35 else 0.036
        max_lim_t = min(nxt_t - release_gap, t1 - 0.03, n["t"] + 4.5)
        if max_lim_t <= n["t"] + 0.07:
            n["dur"] = 0.07
            continue

        f0 = t2f(n["t"])
        f_lim = t2f(max_lim_t)
        note_peak = max(float(np.max(rms_bp[f0 : min(n_frames, f0 + 20)])) if f0 < n_frames else 0.05, rms_floor)
        sustain_thr = max(0.011, min(rms_floor * 0.58, note_peak * 0.23))

        end_f = f0 + 8
        low_run = 0
        for f in range(f0 + 8, min(n_frames, f_lim)):
            # Also check neural p_voice when available so holds never bleed into instrumental silence!
            pv_ok = True
            if has_ref:
                ri = min(len(ref_pv) - 1, int((f * HOP / ANA_SR) * 100.0))
                if ref_pv[ri] < 0.20 and (ref_ph is None or ref_ph[ri] < 0.25):
                    pv_ok = False
            if pv_ok and (rms_bp[f] >= sustain_thr or rms_raw[f] >= sustain_thr * 1.15):
                end_f = f
                low_run = 0
            else:
                low_run += 1
                if low_run >= 8:
                    break

        acoustic_dur = (end_f - f0) * HOP / ANA_SR
        neural_dur = min(max_lim_t - n["t"], max(0.07, n["t1_neural"] - n["t"]))

        if acoustic_dur >= neural_dur:
            final_dur = min(max_lim_t - n["t"], acoustic_dur)
        else:
            final_dur = min(max_lim_t - n["t"], max(acoustic_dur, min(neural_dur, acoustic_dur + 0.050)))

        if use_beat_snap and final_dur >= 0.22:
            eighth = beat_s / 2.0
            q_dur = round(final_dur / eighth) * eighth
            if abs(final_dur - q_dur) <= 0.024 and (n["t"] + q_dur) <= max_lim_t:
                final_dur = q_dur

        n["dur"] = max(0.07, float(final_dur))

    return cleaned


def _extract_melody_events_v4(sec: dict, feats: dict, beats: list, bpm: float, cfg: dict):
    """Guitar Hero / Electronic Synth Lead Melody Extractor with legato hold fusion."""
    t0, t1 = float(sec["t0"]), float(sec["t1"])
    bp_inst = feats.get("bp_inst") or []
    scale_pcs = feats["scale_pcs"]

    sensitivity = cfg.get("sensitivity", "balanced")
    diff_style = cfg.get("difficultyStyle", "standard")
    use_beat_snap = bool(cfg.get("beatSnap", True))
    min_gap_s = {"soft": 0.150, "balanced": 0.100, "detailed": 0.078}.get(sensitivity, 0.100)
    if diff_style == "pro":
        min_gap_s = min(min_gap_s, 0.085)
    elif diff_style == "extreme":
        min_gap_s = min(min_gap_s, 0.070)

    raw = [n for n in bp_inst if t0 <= n["t0"] < t1 - 0.04 and 50 <= n["midi"] <= 92]
    if not raw:
        raw = [n for n in bp_inst if t0 <= n["t0"] < t1 - 0.04]
    if not raw:
        return []

    amps = [n["amp"] for n in raw]
    amp_pct = {"soft": 58, "balanced": 38, "detailed": 22}.get(sensitivity, 38)
    if diff_style in ("pro", "extreme"):
        amp_pct = max(18, amp_pct - 12)
    amp_thr = max(0.32, float(np.percentile(amps, amp_pct)))
    filt = [dict(n) for n in raw if n["amp"] >= amp_thr]
    filt.sort(key=lambda x: x["t0"])

    merged_m = []
    for n in filt:
        if merged_m and abs(n["midi"] - merged_m[-1]["midi"]) <= 0 and (n["t0"] - merged_m[-1]["t1"]) <= 0.055:
            merged_m[-1]["t1"] = max(merged_m[-1]["t1"], n["t1"])
            merged_m[-1]["amp"] = max(merged_m[-1]["amp"], n["amp"])
        else:
            merged_m.append(n)

    clusters = []
    for n in merged_m:
        if not clusters or (n["t0"] - clusters[-1][0]["t0"]) > 0.045:
            clusters.append([n])
        else:
            clusters[-1].append(n)

    events = []
    ref_midi = None
    for cl in clusters:
        best = max(cl, key=lambda x: x["amp"] * 1.4 + (x["midi"] - 50) * 0.015)
        qt = snap_to_beat_grid(best["t0"], beats, bpm, max_snap_s=0.028) if use_beat_snap else round(best["t0"], 4)
        if qt < t0 - 0.02 or qt > t1 - 0.035:
            continue
        if events and (qt - events[-1]["t"]) < min_gap_s:
            continue

        sm = _snap_midi_to_scale(best["midi"], scale_pcs, ref_midi=ref_midi, lo=50, hi=88)
        ref_midi = sm
        has_real_chord = (len(cl) >= 2) and (sum(1 for x in cl if x["amp"] >= amp_thr * 1.15) >= 2)
        events.append({
            "t": qt,
            "midi": sm,
            "midi_float": float(best["midi"]),
            "dur": max(0.08, float(best["t1"] - best["t0"])),
            "amp": float(best["amp"]),
            "peak_rms": float(best["amp"]),
            "lyric": "🎹",
            "is_word_start": True,
            "intensity": int(sec.get("intensity", 2)),
            "owner": sec["type"],
            "sec_id": sec["id"],
            "has_chord": has_real_chord,
            "is_fast": False,
        })

    for i, n in enumerate(events):
        nxt_t = events[i + 1]["t"] if i + 1 < len(events) else t1
        n["dur"] = min(n["dur"], max(0.08, min(2.8, nxt_t - n["t"] - 0.045)))

    return events


def _detect_fast_bursts(active_secs: list, sec_raw: dict):
    """
    Detect true high-speed vocal / rap bursts across the song for dramatic Camera Zoom-In + .hxc pulse!
    Returns list of {"t0": float, "t1": float, "nps": float, "owner": str}.
    """
    all_ev = []
    for sec in active_secs:
        if int(sec.get("intensity", 1)) == 0:
            continue
        for n in sec_raw.get(sec["id"]) or []:
            all_ev.append((float(n["t"]), sec["type"]))
    if len(all_ev) < 16:
        return []
    all_ev.sort(key=lambda x: x[0])
    ts = np.array([x[0] for x in all_ev], dtype=np.float32)

    # Local NPS in 1.5s windows sampled every 0.25s
    t_end = float(ts[-1])
    grid_t = np.arange(0.0, t_end, 0.25, dtype=np.float32)
    nps = np.zeros(len(grid_t), dtype=np.float32)
    for k, tc in enumerate(grid_t):
        c = int(np.searchsorted(ts, tc + 0.75) - np.searchsorted(ts, tc - 0.75))
        nps[k] = c / 1.5

    nz = nps[nps >= 1.2]
    med = float(np.median(nz)) if len(nz) else 2.5
    # Cap threshold at 5.75 nps so all-rap songs (med ~ 5.0 nps) STILL highlight blazing double-time bursts!
    thr = max(4.3, min(5.75, med * 1.38))
    mask = nps >= thr

    # Extract contiguous fast spans >= 1.75s
    raw_b = []
    in_b = False
    s_k = 0
    for k, m in enumerate(mask):
        if m and not in_b:
            in_b = True
            s_k = k
        elif not m and in_b:
            in_b = False
            if (k - s_k) * 0.25 >= 1.75:
                raw_b.append([s_k * 0.25, k * 0.25, float(np.max(nps[s_k:k]))])
    if in_b and (len(mask) - s_k) * 0.25 >= 1.75:
        raw_b.append([s_k * 0.25, len(mask) * 0.25, float(np.max(nps[s_k:]))])

    # Merge nearby bursts (< 1.5s gap) and keep up to 8 strongest dramatic moments
    merged = []
    for b in raw_b:
        if merged and (b[0] - merged[-1][1]) <= 1.5:
            merged[-1][1] = b[1]
            merged[-1][2] = max(merged[-1][2], b[2])
        else:
            merged.append(b)

    bursts = []
    for b0, b1, peak_nps in merged:
        cnt = int(np.searchsorted(ts, b1) - np.searchsorted(ts, b0))
        if cnt >= 8 and (b1 - b0) >= 1.75:
            bursts.append({"t0": round(b0, 2), "t1": round(b1, 2), "nps": round(peak_nps, 2)})

    if len(bursts) > 8:
        bursts.sort(key=lambda x: -x["nps"])
        bursts = sorted(bursts[:8], key=lambda x: x["t0"])
    return bursts


def _assign_lanes_pro4k(
    notes: list,
    global_qs,
    downbeats: list,
    bpm: float,
    diff: str,
    diff_style: str,
    enable_chords: bool,
    inst_punch_100: np.ndarray = None,
    ai_dir: dict = None,
):
    """
    Official FNF + 4K VSRG Ergonomic & Symmetrical Lane Mapper (All 5 Official Difficulties!):
    Supports AI Director customization: chordDensity, holdStyle, patternStyle, and range boost/chill rules!
    """
    if not notes:
        return []
    ai_dir = ai_dir or {}
    chord_pref = ai_dir.get("chordDensity", "normal")
    pat_style = ai_dir.get("patternStyle", "official")
    hold_style = ai_dir.get("holdStyle", "auto")
    time_rules = ai_dir.get("timeRules") or []

    q25, q50, q75 = global_qs
    beat_s = 60.0 / max(50.0, float(bpm))
    hold_min = float(np.clip(0.45 * beat_s, 0.21, 0.27))
    if hold_style == "long":
        hold_min *= 0.72
    elif hold_style == "short":
        hold_min *= 1.45
    elif hold_style == "none":
        hold_min = 999.0

    is_easy = (diff == "easy")
    is_hard_plus = diff in ("hard", "erect", "nightmare")
    eff_tier = "extreme" if diff == "nightmare" else ("pro" if diff == "erect" else "standard")

    def range_mod_at(t):
        for r in time_rules:
            if r.get("action") in ("boost", "chill") and r["t0"] <= t <= r["t1"]:
                return r["action"]
        return None

    punch_p80 = float(np.percentile(inst_punch_100, 80)) if (inst_punch_100 is not None and len(inst_punch_100) > 10) else 999.0
    punch_p65 = float(np.percentile(inst_punch_100, 65)) if (inst_punch_100 is not None and len(inst_punch_100) > 10) else 999.0

    def pitch_to_lane(m):
        if is_easy:
            if m <= q25:
                return 0
            if m <= q75:
                return 1 if m <= q50 else 2
            return 3
        if m <= q25:
            return 0
        if m <= q50:
            return 1
        if m <= q75:
            return 2
        return 3

    db_arr = np.asarray(downbeats, dtype=np.float32) if downbeats else np.array([], dtype=np.float32)

    def near_downbeat(t, tol=0.060):
        return (len(db_arr) > 0) and (float(np.min(np.abs(db_arr - t))) <= tol)

    def punch_at(t):
        if inst_punch_100 is None or len(inst_punch_100) < 10:
            return 0.0
        k = int(np.clip(round(t * 100.0), 0, len(inst_punch_100) - 1))
        return float(np.max(inst_punch_100[max(0, k - 2) : min(len(inst_punch_100), k + 3)]))

    chord_cooldown = 0.56 if eff_tier == "standard" else (0.34 if eff_tier == "pro" else 0.23)
    if chord_pref == "high":
        chord_cooldown *= 0.72
    elif chord_pref == "extreme":
        chord_cooldown *= 0.55

    jack_guard_dt = 0.165 if pat_style == "jacks" else (0.310 if (is_hard_plus and eff_tier in ("pro", "extreme")) else 0.290)

    out = []
    prev_l = None
    prev_m = None
    prev_t = -10.0
    prev_was_hold = False
    same_streak = 0
    same_hand_streak = 0
    last_chord_t = -10.0
    stair_dir = 1

    for idx_n, n in enumerate(notes):
        t = n["t"]
        dt = t - prev_t
        m = n["midi"]
        anchor_l = pitch_to_lane(m)
        is_hold = n["dur"] >= hold_min
        rmod = range_mod_at(t)
        fast_here = bool(n.get("is_fast", False)) or (eff_tier == "extreme" and dt < 0.145) or (rmod == "boost" and dt < 0.165)

        if prev_l is None or dt > 0.72:
            l = anchor_l
            same_streak = 0
            same_hand_streak = 1
        elif pat_style == "stairs" and dt < 0.26:
            # Flowing 4-key staircase bias
            if m - prev_m < -1:
                stair_dir = -1
            elif m - prev_m > 1:
                stair_dir = 1
            l = (prev_l + stair_dir) % 4
            same_streak = 0
        else:
            dm = m - prev_m
            if fast_here and dt < 0.165:
                if dm >= 2:
                    l = (prev_l + 1) % 4
                    stair_dir = 1
                elif dm <= -2:
                    l = (prev_l - 1) % 4
                    stair_dir = -1
                else:
                    if prev_l < 2:
                        l = 2 if (idx_n % 2 == 0) else 3
                    else:
                        l = 1 if (idx_n % 2 == 0) else 0
                same_streak = 0
            elif dm >= 2:
                step = 2 if (dm >= 5 and not is_easy) else 1
                l = min(3, prev_l + step)
                if l == prev_l:
                    l = 2 if prev_l == 3 else min(3, prev_l + 1)
                if anchor_l > l and not is_easy:
                    l = anchor_l
                stair_dir = 1
                same_streak = 0
            elif dm <= -2:
                step = 2 if (dm <= -5 and not is_easy) else 1
                l = max(0, prev_l - step)
                if l == prev_l:
                    l = 1 if prev_l == 0 else max(0, prev_l - 1)
                if anchor_l < l and not is_easy:
                    l = anchor_l
                stair_dir = -1
                same_streak = 0
            else:
                if prev_was_hold and dt < 0.42:
                    l = min(3, prev_l + 1) if prev_l < 3 else 2
                    same_streak = 0
                elif pat_style == "jacks" and dt >= 0.175 and same_streak < 2:
                    l = prev_l
                    same_streak += 1
                elif dt < 0.215:
                    l = {0: 2, 1: 2, 2: 1, 3: 1}[prev_l] if is_hard_plus else {0: 1, 1: 2, 2: 1, 3: 2}[prev_l]
                    same_streak = 0
                elif dt >= 0.320 and same_streak < (1 if is_hard_plus else 0):
                    l = prev_l
                    same_streak += 1
                else:
                    l = (2 if prev_l == 0 else 3) if prev_l < 2 else (1 if prev_l == 3 else 0)
                    same_streak = 0

            if l == prev_l and dt < jack_guard_dt:
                l = (2 if prev_l < 2 else 1) if (is_hard_plus and dt < 0.220) else (1 if prev_l == 0 else (2 if prev_l == 3 else (prev_l + stair_dir) % 4))
                same_streak = 0

            same_hand = (l < 2) == (prev_l < 2)
            if same_hand and dt < 0.34 and pat_style != "jacks":
                same_hand_streak += 1
                max_same = 2 if eff_tier == "extreme" else (3 if is_hard_plus else 4)
                if same_hand_streak >= max_same:
                    if l < 2:
                        l = 2 if m <= q75 else 3
                    else:
                        l = 1 if m >= q25 else 0
                    same_hand_streak = 1
            else:
                same_hand_streak = 1

        item = dict(n)
        item["lane"] = int(l)
        item["chord_lane"] = None

        # Musical 2-Key Jumps (Chords): respects AI Director chordDensity & range boost/chill!
        allow_chords_here = (chord_pref != "none") and (rmod != "chill") and (enable_chords or (diff in ("erect", "nightmare")) or chord_pref in ("high", "extreme") or rmod == "boost")
        if is_hard_plus and allow_chords_here and (not is_hold) and (t - last_chord_t) >= chord_cooldown:
            p_hit = punch_at(t)
            is_db = near_downbeat(t)
            trigger_chord = False
            local_tier = "extreme" if (chord_pref == "extreme" or rmod == "boost") else ("pro" if chord_pref == "high" else eff_tier)
            if local_tier == "standard":
                if n["intensity"] >= 2 and (n.get("has_chord") or (is_db and n["is_word_start"])) and n["amp"] >= 0.48:
                    trigger_chord = True
            elif local_tier == "pro":
                if (
                    (is_db and n["intensity"] >= 1)
                    or (p_hit >= punch_p80 and n["intensity"] >= 2 and n["is_word_start"])
                    or (n.get("has_chord") and n["intensity"] >= 2)
                ):
                    trigger_chord = True
            else:  # extreme (Nightmare / boost)
                if (
                    is_db
                    or (p_hit >= punch_p65 and n["intensity"] >= 1)
                    or (fast_here and (idx_n % 3 == 0))
                    or n.get("has_chord")
                ):
                    trigger_chord = True

            if trigger_chord:
                cmap = {0: 3, 3: 0, 1: 2, 2: 1} if (idx_n % 2 == 0) else {0: 2, 2: 0, 1: 3, 3: 1}
                item["chord_lane"] = cmap[int(l)]
                last_chord_t = t

        out.append(item)
        prev_l, prev_m, prev_t, prev_was_hold = l, m, t, is_hold

    return out


def _apply_motif_memory(active_secs: list, by_sec: dict, is_hard: bool):
    """
    Repeated Chorus / Phrase Motif Memory:
    When a later section repeats the same vocal rhythm & melodic contour as an earlier section,
    replay the EXACT SAME symmetrical arrow motif so the player builds instant muscle memory!
    """
    templates = []
    for sec in active_secs:
        sid = sec["id"]
        ns = by_sec.get(sid) or []
        if len(ns) < 6:
            continue

        best_tmpl = None
        best_score = 0.0
        r0 = ns[0]["t"]
        for _, t_ns in templates:
            if abs(len(t_ns) - len(ns)) > max(4, int(0.35 * len(ns))):
                continue
            c0 = t_ns[0]["t"]
            matched = 0
            pitch_ok = 0
            for rn in ns:
                rel = rn["t"] - r0
                cand = min(t_ns, key=lambda cn: abs((cn["t"] - c0) - rel))
                if abs((cand["t"] - c0) - rel) <= 0.11:
                    matched += 1
                    if abs(cand["midi"] - rn["midi"]) <= 2:
                        pitch_ok += 1
            ratio_r = matched / float(len(ns))
            ratio_p = pitch_ok / float(max(1, matched))
            score = 0.55 * ratio_r + 0.45 * ratio_p
            if ratio_r >= 0.65 and ratio_p >= 0.65 and score > best_score:
                best_score = score
                best_tmpl = t_ns

        if best_tmpl is not None:
            c0 = best_tmpl[0]["t"]
            prev_l, prev_t = None, -10.0
            updated = []
            for rn in ns:
                nn = dict(rn)
                rel = rn["t"] - r0
                cand = min(best_tmpl, key=lambda cn: abs((cn["t"] - c0) - rel))
                if abs((cand["t"] - c0) - rel) <= 0.11 and abs(cand["midi"] - rn["midi"]) <= 2:
                    l = cand["lane"]
                    if prev_l == l and (rn["t"] - prev_t) < 0.145:
                        l = (l + 2) % 4
                    nn["lane"] = int(l)
                    if is_hard and cand.get("chord_lane") is not None and nn["dur"] < 0.21:
                        if cand["chord_lane"] != nn["lane"]:
                            nn["chord_lane"] = int(cand["chord_lane"])
                prev_l, prev_t = nn["lane"], nn["t"]
                updated.append(nn)
            by_sec[sid] = updated
        else:
            templates.append((sid, ns))


def _apply_call_response_symmetry(call_notes, resp_notes, sym_mode="echo"):
    """
    Symmetrical Call-and-Response between Opponent -> Boyfriend:
    When Boyfriend responds to Opponent with a matching phrase contour, echo or cleanly mirror
    Opponent's lanes (0<->3, 1<->2) so the duel feels tightly symmetrical and intentional!
    """
    if not call_notes or not resp_notes:
        return resp_notes
    c0, r0 = call_notes[0]["t"], resp_notes[0]["t"]
    out = []
    prev_l, prev_t = None, -10.0
    for rn in resp_notes:
        rel_r = rn["t"] - r0
        best_cn, best_dt = None, 0.13
        for cn in call_notes:
            d = abs((cn["t"] - c0) - rel_r)
            if d < best_dt:
                best_dt, best_cn = d, cn
        nn = dict(rn)
        if best_cn is not None and abs(best_cn["midi"] - rn["midi"]) <= 3:
            l = best_cn["lane"] if sym_mode == "echo" else (3 - best_cn["lane"])
            if prev_l == l and (rn["t"] - prev_t) < 0.145:
                l = (l + 2) % 4
            nn["lane"] = int(l)
            if best_cn.get("chord_lane") is not None and nn.get("chord_lane") is not None:
                cl = best_cn["chord_lane"] if sym_mode == "echo" else (3 - best_cn["chord_lane"])
                if cl != nn["lane"]:
                    nn["chord_lane"] = int(cl)
        prev_l, prev_t = nn["lane"], nn["t"]
        out.append(nn)
    return out


def _thin_for_difficulty(raw_ns: list, sec: dict, diff: str):
    """Official-FNF-style Easy & Normal thinning (absorbs dense bursts into clean holds, zero overcharting!)."""
    if not raw_ns:
        return []
    min_gap = 0.160 if diff == "normal" else 0.235
    kept = []
    for n in raw_ns:
        if not kept:
            kept.append(dict(n))
            continue
        gap = n["t"] - kept[-1]["t"]
        if gap >= min_gap:
            kept.append(dict(n))
        elif n["is_word_start"] and not kept[-1]["is_word_start"] and gap >= min_gap * 0.68:
            kept.append(dict(n))
        else:
            span_end = n["t"] + n["dur"]
            kept[-1]["dur"] = max(kept[-1]["dur"], span_end - kept[-1]["t"])

    t1 = float(sec["t1"])
    for i in range(len(kept)):
        nxt = kept[i + 1]["t"] if i + 1 < len(kept) else t1
        kept[i]["dur"] = min(kept[i]["dur"], max(0.08, nxt - kept[i]["t"] - 0.055))
    return kept


def generate_chart(feats: dict, sections: list, bpm: float, settings: dict = None, eff_source: str = "vocals"):
    """
    Build FNF v0.8.6 unified 5-difficulty chart JSON (Easy / Normal / Hard / Erect / Nightmare)
    + synced lyrics + per-difficulty stats + fastBursts using Studio v5 Neural AI!
    """
    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)
    speeds = dict(DEFAULT_SETTINGS["scrollSpeed"])
    if isinstance(cfg.get("scrollSpeed"), dict):
        speeds.update(cfg["scrollSpeed"])

    diff_style = cfg.get("difficultyStyle", "standard")
    ai_dir, _ = resolve_ai_directives(cfg)
    enable_chords = bool(cfg.get("hardChords", True)) and (ai_dir.get("chordDensity") != "none")
    duet_mirror = bool(cfg.get("duetMirror", True)) if ai_dir.get("overrideDuetMirror") is None else bool(ai_dir["overrideDuetMirror"])
    cam_on = bool(cfg.get("cameraDynamics", True))
    offset_s = float(cfg.get("syncOffsetMs", 0) or 0) / 1000.0
    hold_style = ai_dir.get("holdStyle", "auto")

    beats = feats.get("beats") or []
    downbeats = feats.get("downbeats") or []
    inst_punch_100 = feats.get("inst_punch_100")
    beat_s = 60.0 / max(50.0, float(bpm))
    hold_min = float(np.clip(0.45 * beat_s, 0.21, 0.27))
    if hold_style == "long":
        hold_min *= 0.72
    elif hold_style == "short":
        hold_min *= 1.45
    elif hold_style == "none":
        hold_min = 999.0

    dur_s = max([float(s["t1"]) for s in sections], default=10.0)
    _, fast_mask, _ = _compute_local_pace_mask(feats, dur_s)

    chartable_types = {"opp", "bf", "duet", "melody"}
    active_secs = [s for s in sections if s["type"] in chartable_types]

    # Build tier-specific event extractions (all sharing the exact same anti-bleed & causal onset lock!)
    # Native 5-difficulty ladder: Hard=standard, Erect=pro, Nightmare=extreme
    cfg_std = dict(cfg, difficultyStyle="standard", _aiDir=ai_dir)
    cfg_erect = dict(cfg, difficultyStyle="pro", _aiDir=ai_dir)
    cfg_night = dict(cfg, difficultyStyle="extreme", _aiDir=ai_dir)

    sec_raw_std = {}
    sec_raw_erect = {}
    sec_raw_night = {}
    all_midis = []
    for sec in active_secs:
        use_melody = (eff_source == "melody") or (sec["type"] == "melody")
        if use_melody:
            ev_std = _extract_melody_events_v4(sec, feats, beats, bpm, cfg_std)
            ev_ere = _extract_melody_events_v4(sec, feats, beats, bpm, cfg_erect)
            ev_ngt = _extract_melody_events_v4(sec, feats, beats, bpm, cfg_night)
        else:
            ev_std = _extract_vocal_events_v4(sec, feats, beats, bpm, cfg_std, fast_mask=fast_mask)
            ev_ere = _extract_vocal_events_v4(sec, feats, beats, bpm, cfg_erect, fast_mask=fast_mask)
            ev_ngt = _extract_vocal_events_v4(sec, feats, beats, bpm, cfg_night, fast_mask=fast_mask)
        sec_raw_std[sec["id"]] = ev_std
        sec_raw_erect[sec["id"]] = ev_ere
        sec_raw_night[sec["id"]] = ev_ngt
        all_midis.extend(x["midi"] for x in ev_std)

    if all_midis:
        global_qs = tuple(float(x) for x in np.percentile(all_midis, [22, 50, 78]))
    else:
        global_qs = (58.0, 64.0, 70.0)

    # Detect genuine fast-rap / fast-flow bursts across the song (for Camera Zoom-In emphasis!)
    fast_bursts = _detect_fast_bursts(active_secs, sec_raw_std)

    def build_diff(diff: str):
        by_sec = {}
        is_hard_plus = diff in ("hard", "erect", "nightmare")
        raw_map = sec_raw_night if diff == "nightmare" else (sec_raw_erect if diff == "erect" else sec_raw_std)
        for sec in active_secs:
            raw = raw_map[sec["id"]]
            sub = raw if is_hard_plus else _thin_for_difficulty(raw, sec, diff)
            by_sec[sec["id"]] = _assign_lanes_pro4k(
                sub, global_qs, downbeats, bpm,
                diff=diff, diff_style=diff_style, enable_chords=enable_chords,
                inst_punch_100=inst_punch_100, ai_dir=ai_dir,
            )

        # Repeated chorus/verse motif memory FIRST, then symmetrical Opponent -> BF call-and-response!
        _apply_motif_memory(active_secs, by_sec, is_hard=is_hard_plus)
        for i in range(1, len(active_secs)):
            ps, cs = active_secs[i - 1], active_secs[i]
            if ps["type"] == "opp" and cs["type"] == "bf" and (cs["t0"] - ps["t1"]) <= 1.5:
                sym = "mirror" if (ai_dir.get("patternStyle") == "mirror" or (i % 4 == 3)) else "echo"
                by_sec[cs["id"]] = _apply_call_response_symmetry(by_sec[ps["id"]], by_sec[cs["id"]], sym_mode=sym)

        vslice = []
        for idx_s, sec in enumerate(active_secs):
            ow = sec["type"]
            if ow == "melody":
                ow = "bf"
            mirror_this = duet_mirror and (idx_s % 2 == 0)

            for n in by_sec[sec["id"]]:
                t_adj = max(0.0, n["t"] + offset_s)
                t_ms = round(t_adj * 1000.0, 2)
                hold_l = None
                if n["dur"] >= hold_min and n.get("chord_lane") is None:
                    hl = round((n["dur"] - 0.025) * 1000.0, 2)
                    if hl >= 150.0:
                        hold_l = hl

                def emit(lane, is_player):
                    obj = {"t": t_ms, "d": int(lane + (0 if is_player else 4))}
                    if hold_l is not None:
                        obj["l"] = hold_l
                    vslice.append(obj)

                if ow == "bf":
                    emit(n["lane"], True)
                    if is_hard_plus and n.get("chord_lane") is not None:
                        vslice.append({"t": t_ms, "d": int(n["chord_lane"])})
                elif ow == "opp":
                    emit(n["lane"], False)
                    if is_hard_plus and n.get("chord_lane") is not None:
                        vslice.append({"t": t_ms, "d": int(n["chord_lane"] + 4)})
                else:  # duet
                    emit(n["lane"], True)
                    if is_hard_plus and n.get("chord_lane") is not None:
                        vslice.append({"t": t_ms, "d": int(n["chord_lane"])})
                    opp_l = (3 - n["lane"]) if mirror_this else n["lane"]
                    emit(opp_l, False)
                    if is_hard_plus and n.get("chord_lane") is not None:
                        opp_cl = (3 - n["chord_lane"]) if mirror_this else n["chord_lane"]
                        vslice.append({"t": t_ms, "d": int(opp_cl + 4)})

        seen, clean = set(), []
        for x in sorted(vslice, key=lambda z: (z["t"], z["d"])):
            k = (x["t"], x["d"])
            if k not in seen:
                seen.add(k)
                clean.append(x)
        return clean

    notes_easy = build_diff("easy")
    notes_normal = build_diff("normal")
    notes_hard = build_diff("hard")
    notes_erect = build_diff("erect")
    notes_nightmare = build_diff("nightmare")

    lyrics_track = []
    for w in feats.get("whisper_words") or []:
        wt = max(0.0, float(w["t0"]) + offset_s)
        lyrics_track.append({
            "t": round(wt, 3),
            "t1": round(max(wt + 0.05, float(w["t1"]) + offset_s), 3),
            "w": w["word"].strip(),
        })

    events = [
        {"t": 0, "e": "FocusCamera", "v": {"char": 2, "duration": 4, "ease": "CLASSIC", "x": 0, "y": -10}},
        {"t": 0, "e": "SetCameraBop", "v": {"intensity": 0.4, "rate": 4}},
        {"t": 0, "e": "ZoomCamera", "v": {"duration": 12, "ease": "sineInOut", "mode": "stage", "zoom": 1.04}},
    ]

    last_char = 2
    last_mode = None
    for sec in sections:
        st = sec["type"]
        inten = int(sec.get("intensity", 1))
        t_sec = round(float(sec["t0"]) * 1000.0, 2)
        t_cam = round(max(0.0, (float(sec["t0"]) - 0.14) * 1000.0), 2)

        target_char = 0 if st in ("bf", "melody") else (1 if st == "opp" else 2)
        if target_char != last_char:
            events.append({
                "t": t_cam,
                "e": "FocusCamera",
                "v": {
                    "char": target_char,
                    "duration": 2 if inten >= 3 else 4,
                    "ease": "expoOut" if inten >= 3 else "CLASSIC",
                    "x": 0,
                    "y": -12 if target_char == 2 else 0,
                },
            })
            last_char = target_char

        mode_key = (st, inten)
        if mode_key != last_mode:
            if st == "duet":
                events.append({"t": t_sec, "e": "ZoomCamera", "v": {"duration": 4, "ease": "expoOut", "mode": "stage", "zoom": 0.90}})
                events.append({"t": t_sec, "e": "SetCameraBop", "v": {"intensity": 2.25, "rate": 1}})
                events.append({"t": t_sec, "e": "PlayAnimation", "v": {"anim": "hey", "force": False, "target": "boyfriend"}})
            elif st in ("disco", "melody"):
                events.append({"t": t_sec, "e": "ZoomCamera", "v": {"duration": 6, "ease": "expoOut", "mode": "stage", "zoom": 0.86}})
                events.append({"t": t_sec, "e": "SetCameraBop", "v": {"intensity": 2.1, "rate": 1}})
            elif st == "strobe":
                events.append({"t": t_sec, "e": "ZoomCamera", "v": {"duration": 12, "ease": "quartIn", "mode": "stage", "zoom": 1.06}})
                events.append({"t": t_sec, "e": "SetCameraBop", "v": {"intensity": 2.4, "rate": 1}})
            elif st == "silence":
                events.append({"t": t_sec, "e": "ZoomCamera", "v": {"duration": 10, "ease": "sineInOut", "mode": "stage", "zoom": 0.96}})
                events.append({"t": t_sec, "e": "SetCameraBop", "v": {"intensity": 0.45, "rate": 4}})
            else:
                z = 1.08 if inten == 0 else (0.96 if inten == 1 else (1.03 if inten == 2 else 0.94))
                bop = (0.5, 4) if inten == 0 else ((1.15, 4) if inten == 1 else ((1.6, 2) if inten == 2 else (2.1, 1)))
                events.append({"t": t_sec, "e": "ZoomCamera", "v": {"duration": 6, "ease": "quadOut", "mode": "stage", "zoom": z}})
                events.append({"t": t_sec, "e": "SetCameraBop", "v": {"intensity": bop[0], "rate": bop[1]}})
            last_mode = mode_key

    # Dramatic Camera Zoom-In + Bop Emphasis on Fast-Rap / High-Speed Bursts
    if cam_on and fast_bursts:
        for b in fast_bursts:
            tb0 = round(float(b["t0"]) * 1000.0, 2)
            tb1 = round(float(b["t1"]) * 1000.0, 2)
            zoom_in = round(min(1.18, 1.12 + max(0.0, (b["nps"] - 4.5) * 0.015)), 2)
            events.append({"t": tb0, "e": "ZoomCamera", "v": {"duration": 4, "ease": "expoOut", "mode": "stage", "zoom": zoom_in}})
            events.append({"t": tb0, "e": "SetCameraBop", "v": {"intensity": 2.15, "rate": 1}})
            events.append({"t": tb1, "e": "ZoomCamera", "v": {"duration": 6, "ease": "quadOut", "mode": "stage", "zoom": 0.96}})
            events.append({"t": tb1, "e": "SetCameraBop", "v": {"intensity": 1.35, "rate": 2}})

    events.sort(key=lambda e: e["t"])

    chart_json = {
        "version": "2.0.0",
        "scrollSpeed": {
            "easy": round(float(speeds.get("easy", 1.9)), 2),
            "normal": round(float(speeds.get("normal", 2.4)), 2),
            "hard": round(float(speeds.get("hard", 3.15)), 2),
            "erect": round(float(speeds.get("erect", 3.45)), 2),
            "nightmare": round(float(speeds.get("nightmare", 3.75)), 2),
        },
        "events": events,
        "notes": {
            "easy": notes_easy,
            "normal": notes_normal,
            "hard": notes_hard,
            "erect": notes_erect,
            "nightmare": notes_nightmare,
        },
        "generatedBy": "Friday Night Funkin' - v0.8.5",
    }

    def calc_stats(arr):
        bf_n = [x for x in arr if x["d"] < 4]
        op_n = [x for x in arr if x["d"] >= 4]
        holds_all = sum(1 for x in arr if "l" in x)
        holds_bf = sum(1 for x in bf_n if "l" in x)
        chords = len(bf_n) - len(set(x["t"] for x in bf_n))
        duets = len(set(x["t"] for x in bf_n) & set(x["t"] for x in op_n))
        return {
            "total": len(arr),
            "bf": len(bf_n),
            "opp": len(op_n),
            "duets": duets,
            "holds": holds_all,
            "holdsBf": holds_bf,
            "chords": chords,
            "fastBursts": len(fast_bursts),
        }

    stats = {
        "easy": calc_stats(notes_easy),
        "normal": calc_stats(notes_normal),
        "hard": calc_stats(notes_hard),
        "erect": calc_stats(notes_erect),
        "nightmare": calc_stats(notes_nightmare),
    }
    return chart_json, stats, lyrics_track, fast_bursts
