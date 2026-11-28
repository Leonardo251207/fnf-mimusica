"""
Multi-Voice Neural Diarizer (CAM++ 3D-Speaker ONNX), Polyphonic Duet Detector,
Electronic Sparse-Vocal Classifier, and Pure-Instrumental Drop/Strobe Detector
for FNF MiMusica Studio v3.5.
"""
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_opening
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from .config import SR, ANA_SR
from .speaker_id import extract_block_embeddings


def _nearest_downbeat(t: float, downbeats: list, max_dist: float = 0.70) -> float:
    if not downbeats:
        return t
    arr = np.asarray(downbeats, dtype=np.float32)
    idx = int(np.argmin(np.abs(arr - t)))
    if abs(float(arr[idx]) - t) <= max_dist:
        return float(arr[idx])
    return t


def compute_polyphonic_duet_curve(bp_vocals: list, n_grid: int, step_s: float = 0.25):
    """
    Detect true simultaneous multi-voice singing (2+ distinct vocal pitches overlapping!)
    using Spotify Basic Pitch's polyphonic vocal MIDI predictions.
    Works EVEN on mono YouTube mixes where stereo width alone cannot spot a duet!
    """
    poly_ratio = np.zeros(n_grid, dtype=np.float32)
    if not bp_vocals:
        return poly_ratio

    bins = [[] for _ in range(n_grid)]
    for n in bp_vocals:
        if n.get("amp", 0.0) < 0.28:
            continue
        m = int(round(float(n["midi"])))
        if not (42 <= m <= 88):
            continue
        k0 = max(0, int(float(n["t0"]) / step_s))
        k1 = min(n_grid, int(np.ceil(float(n["t1"]) / step_s)))
        for k in range(k0, k1):
            bins[k].append((m, float(n["amp"])))

    for k in range(n_grid):
        items = bins[k]
        if len(items) < 2:
            continue
        # >= 2 simultaneous distinct NON-OCTAVE pitches (2..11 or 13..22 semitones apart!)
        has_harmony = False
        for i in range(len(items)):
            mi = items[i][0]
            for j in range(i + 1, len(items)):
                diff = abs(mi - items[j][0])
                if (2 <= diff <= 11) or (13 <= diff <= 22):
                    has_harmony = True
                    break
            if has_harmony:
                break
        if has_harmony:
            poly_ratio[k] = 1.0

    return gaussian_filter1d(poly_ratio, sigma=1.8).astype(np.float32)


def compute_electronic_profile(inst_m: np.ndarray, voc_active: np.ndarray, beats: list, bp_inst: list, dur_s: float):
    """
    Measure how electronic/synth-driven a song is and whether melodies dominate over sparse vocals.
    """
    voc_coverage = float(np.mean(voc_active)) if len(voc_active) else 0.0

    # 1. Tempo steadiness (electronic tracks have rock-solid quantized beat grids!)
    tempo_steadiness = 0.5
    if beats and len(beats) >= 8:
        ibis = np.diff(np.asarray(beats, dtype=np.float32))
        med = float(np.median(ibis))
        if med > 0.15:
            inliers = ibis[np.abs(ibis - med) < med * 0.25]
            if len(inliers) >= 4:
                cv = float(np.std(inliers) / med)
                tempo_steadiness = float(np.clip(1.0 - (cv / 0.085), 0.0, 1.0))

    # 2. Sub-bass + bright synth energy profile
    sos_sub = butter(4, [38, 165], btype="bandpass", fs=ANA_SR, output="sos")
    sos_hi = butter(4, [2400, 9000], btype="bandpass", fs=ANA_SR, output="sos")
    e_tot = float(np.sqrt(np.mean(inst_m ** 2))) + 1e-5
    e_sub = float(np.sqrt(np.mean(sosfiltfilt(sos_sub, inst_m) ** 2)))
    e_hi = float(np.sqrt(np.mean(sosfiltfilt(sos_hi, inst_m) ** 2)))
    elec_spec = float(np.clip((e_sub / e_tot) * 0.95 + (e_hi / e_tot) * 1.15, 0.0, 1.0))

    # 3. Lead instrumental melody density (MIDI 52..90)
    lead_notes = [n for n in (bp_inst or []) if 52 <= n["midi"] <= 90 and n.get("amp", 0.0) >= 0.36]
    melody_density = len(lead_notes) / max(1.0, float(dur_s))
    mel_score = float(np.clip(melody_density / 2.2, 0.0, 1.0))

    electronic_score = round(0.42 * tempo_steadiness + 0.33 * elec_spec + 0.25 * mel_score, 3)

    # Electronic / sparse-vocal track -> follow LEAD MELODIES instead of sparse vocals!
    is_electronic_sparse = (
        (voc_coverage < 0.24 and len(lead_notes) >= 40)
        or (voc_coverage < 0.46 and electronic_score >= 0.52 and melody_density >= 1.05)
    )

    return {
        "electronicScore": electronic_score,
        "vocCoverage": round(voc_coverage, 3),
        "melodyDensity": round(melody_density, 2),
        "tempoSteadiness": round(tempo_steadiness, 3),
        "isElectronicSparse": bool(is_electronic_sparse),
    }


def _diarize_neural_voices(voc_st: np.ndarray, voc_blocks: list, v_p85: float, some_voc: list, voice_mode: str, precomputed_embs: dict = None):
    """
    True Biometric Multi-Voice Diarization using CAM++ 3D-Speaker ONNX (192-dim voiceprints):
    1. Extracts voiceprints for EVERY vocal block (or reuses precomputed embeddings).
    2. Selects clean SOLO anchor blocks (excluding quiet intro/outro & heavy polyphonic choruses)
       so simultaneous duet choruses NEVER blur the two solo singers' voiceprints!
    3. Evaluates k=2, k=3, k=4 distinct voices using spherical Ward clustering & cosine metrics.
    4. Returns speaker centroids (muA, muB), per-block similarity (simA, simB, mix_score),
       detected voice count (1, 2, 3, 4), and clean Rival/BF solo assignments!
    """
    default_out = {
        "detectedVoices": 1,
        "multiVoice": False,
        "labels": {},
        "mixScores": {},
        "silhouette": 0.0,
        "muSim": 1.0,
        "xPair": 1.0,
        "simGap": 0.0,
        "pitchGap": 0.0,
        "neuralUsed": False,
    }
    if len(voc_blocks) < 4:
        return default_out

    embs = precomputed_embs if precomputed_embs is not None else extract_block_embeddings(voc_st, voc_blocks, sr=SR)
    if len(embs) < 4:
        return default_out

    # Filter out tiny/quiet outro speech blocks so a YouTube "suscríbete" outro never fakes Voice #2!
    active_idxs = [
        i for i in sorted(embs.keys())
        if (voc_blocks[i]["t1"] - voc_blocks[i]["t0"]) >= 2.5
        and voc_blocks[i]["e_v"] >= v_p85 * 0.36
    ]
    if len(active_idxs) < 4:
        return default_out

    # Prefer solo-like anchor blocks (not peak polyphonic harmony) so duet choruses sit cleanly between muA & muB!
    poly_vals = [voc_blocks[i]["poly_v"] for i in active_idxs]
    poly_cut = max(0.38, float(np.percentile(poly_vals, 72)))
    anchor_idxs = [i for i in active_idxs if voc_blocks[i]["poly_v"] <= poly_cut]
    if len(anchor_idxs) < max(5, int(len(active_idxs) * 0.55)):
        anchor_idxs = list(active_idxs)

    E = np.stack([embs[i] for i in anchor_idxs], axis=0)
    sim_mat = E @ E.T

    # Ward clustering on L2-normalized embeddings minimizes spherical cosine variance without single-outlier splits!
    ward2 = AgglomerativeClustering(n_clusters=2, linkage="ward").fit(E)
    lbl2 = ward2.labels_
    c0_cnt = int(np.sum(lbl2 == 0))
    c1_cnt = int(np.sum(lbl2 == 1))
    min_cnt = min(c0_cnt, c1_cnt)
    minor_ratio = min_cnt / float(len(anchor_idxs))

    if min_cnt < 2:
        return {**default_out, "neuralUsed": True}

    sil2 = float(silhouette_score(E, lbl2, metric="cosine"))
    mu0 = np.mean(E[lbl2 == 0], axis=0)
    mu0 /= (np.linalg.norm(mu0) + 1e-8)
    mu1 = np.mean(E[lbl2 == 1], axis=0)
    mu1 /= (np.linalg.norm(mu1) + 1e-8)

    mu_sim = float(np.dot(mu0, mu1))
    xpair = float(np.mean(sim_mat[np.ix_(lbl2 == 0, lbl2 == 1)]))
    in0 = float(np.mean(sim_mat[np.ix_(lbl2 == 0, lbl2 == 0)]))
    in1 = float(np.mean(sim_mat[np.ix_(lbl2 == 1, lbl2 == 1)]))
    sim_gap = min(in0, in1) - xpair

    # Median singing pitch of each voice cluster (for lower->opp, higher->bf ordering)
    def cluster_pitch(cl_id):
        ps = []
        for idx_a, cl in zip(anchor_idxs, lbl2):
            if cl == cl_id:
                b = voc_blocks[idx_a]
                ns = [n["midi"] for n in some_voc if b["t0"] <= n["t0"] < b["t1"]]
                if ns:
                    ps.append(float(np.median(ns)))
        return float(np.median(ps)) if ps else 60.0

    p0 = cluster_pitch(0)
    p1 = cluster_pitch(1)
    pitch_gap = abs(p0 - p1)

    # Calibrated on CAM++ 3D-Speaker across single-singer vs real multi-singer songs:
    # Single singers have muSim >= 0.71 & xPair >= 0.50; distinct voices have muSim <= 0.69 & xPair <= 0.48 & simGap >= 0.12!
    if voice_mode == "solo":
        multi_voice = False
    elif voice_mode == "duet":
        multi_voice = (minor_ratio >= 0.14 and mu_sim <= 0.78 and sil2 >= 0.15)
    else:
        multi_voice = (
            minor_ratio >= 0.15
            and (
                (mu_sim <= 0.69 and xpair <= 0.48 and sim_gap >= 0.12 and sil2 >= 0.20)
                or (mu_sim <= 0.58 and sil2 >= 0.18)
                or (mu_sim <= 0.70 and pitch_gap >= 3.5 and sim_gap >= 0.12 and sil2 >= 0.20)
            )
        )

    detected_voices = 1
    if multi_voice:
        detected_voices = 2
        # Check for 3+ distinct human voices (e.g. trio / ensemble / group rap cypher!)
        for k_try in (3, 4):
            if len(anchor_idxs) < k_try * 4:
                break
            try:
                wk = AgglomerativeClustering(n_clusters=k_try, linkage="ward").fit(E)
                lk = wk.labels_
                if min(int(np.sum(lk == c)) for c in range(k_try)) < 3:
                    break
                silk = float(silhouette_score(E, lk, metric="cosine"))
                mus = []
                for c in range(k_try):
                    m = np.mean(E[lk == c], axis=0)
                    mus.append(m / (np.linalg.norm(m) + 1e-8))
                max_pair_mu = max(
                    float(np.dot(mus[a], mus[b]))
                    for a in range(k_try) for b in range(a + 1, k_try)
                )
                if silk >= max(0.28, sil2 + 0.05) and max_pair_mu <= 0.62:
                    detected_voices = k_try
            except Exception:
                break

    # Assign earlier/lower voice -> "opp" (Rival), second voice -> "bf" (Boyfriend)
    if pitch_gap >= 2.0:
        opp_cl = 0 if p0 <= p1 else 1
    else:
        opp_cl = int(lbl2[0])
    mu_opp = mu0 if opp_cl == 0 else mu1
    mu_bf = mu1 if opp_cl == 0 else mu0

    label_map = {}
    mix_scores = {}
    for idx_b, e in embs.items():
        s_opp = float(np.dot(e, mu_opp))
        s_bf = float(np.dot(e, mu_bf))
        label_map[idx_b] = "opp" if s_opp >= s_bf else "bf"
        # Biometric simultaneous-duet signature:
        # When BOTH singers sing together, embedding sits midway -> high similarity to BOTH mu_opp AND mu_bf!
        min_s = min(s_opp, s_bf)
        mix_scores[idx_b] = round(min_s - mu_sim, 3) if min_s >= 0.48 else -1.0

    return {
        "detectedVoices": detected_voices,
        "multiVoice": bool(multi_voice),
        "labels": label_map,
        "mixScores": mix_scores,
        "silhouette": round(sil2, 3),
        "muSim": round(mu_sim, 3),
        "xPair": round(xpair, 3),
        "simGap": round(sim_gap, 3),
        "pitchGap": round(pitch_gap, 2),
        "neuralUsed": True,
    }


def analyze_structure_v35(
    voc_st: np.ndarray,
    inst_st: np.ndarray,
    feats: dict,
    bpm: float,
    voice_mode: str = "auto",
    chart_source: str = "auto",
):
    """
    Full Musical Structure Intelligence v3.5:
    1. Anti-bleed pure-music & electronic drop/strobe detection (zero fake notes in drops!).
    2. Electronic sparse-vocal detection -> auto Melody mode (follows synth/lead melodies + disco breaks!).
    3. CAM++ 3D-Speaker biometric multi-voice diarization (1 vs 2 vs 3+ voices) + exact simultaneous duet detection!
    Returns: (sections, eff_source, analysis_summary_dict)
    """
    dur_s = len(inst_st) / float(SR)
    if dur_s < 2.0:
        return (
            [{"id": "sec_1", "t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 1}],
            "vocals",
            {"detectedVoices": 1, "electronicScore": 0.0, "vocCoverage": 1.0, "duetCount": 0, "discoCount": 0},
        )

    beats = feats.get("beats") or []
    downbeats = feats.get("downbeats") or []
    words = feats.get("whisper_words") or []
    some_voc = feats.get("some_vocals") or []
    bp_voc = feats.get("bp_vocals") or []
    bp_inst = feats.get("bp_inst") or []

    voc_m = librosa.resample(voc_st.mean(axis=1), orig_sr=SR, target_sr=ANA_SR).astype(np.float32)
    inst_m = librosa.resample(inst_st.mean(axis=1), orig_sr=SR, target_sr=ANA_SR).astype(np.float32)

    sos_voc = butter(4, [240, 4200], btype="bandpass", fs=ANA_SR, output="sos")
    sos_bass = butter(4, [38, 175], btype="bandpass", fs=ANA_SR, output="sos")
    voc_bp = sosfiltfilt(sos_voc, voc_m).astype(np.float32)
    inst_bass = sosfiltfilt(sos_bass, inst_m).astype(np.float32)

    inst_oenv = librosa.onset.onset_strength(y=inst_m, sr=ANA_SR, hop_length=512)
    voc_chroma = librosa.feature.chroma_stft(y=voc_bp, sr=ANA_SR, hop_length=512)
    voc_mfcc = librosa.feature.mfcc(y=voc_bp, sr=ANA_SR, n_mfcc=13, hop_length=512)
    voc_cent = librosa.feature.spectral_centroid(y=voc_bp, sr=ANA_SR, hop_length=512)[0]

    step_s = 0.25
    step_44 = int(round(step_s * SR))
    step_22 = int(round(step_s * ANA_SR))
    n_grid = max(4, int(np.floor(dur_s / step_s)))
    frames_per_step = (step_s * ANA_SR) / 512.0

    v_rms = np.zeros(n_grid, dtype=np.float32)
    i_rms = np.zeros(n_grid, dtype=np.float32)
    i_bass_rms = np.zeros(n_grid, dtype=np.float32)
    i_punch = np.zeros(n_grid, dtype=np.float32)
    v_width = np.zeros(n_grid, dtype=np.float32)
    v_harm = np.zeros(n_grid, dtype=np.float32)
    mfcc_grid = np.zeros((n_grid, 13), dtype=np.float32)
    cent_grid = np.zeros(n_grid, dtype=np.float32)
    w_present = np.zeros(n_grid, dtype=bool)
    some_present = np.zeros(n_grid, dtype=bool)
    mel_inst_count = np.zeros(n_grid, dtype=np.float32)

    for w in words:
        a = max(0, int(w["t0"] / step_s))
        b = min(n_grid, int(np.ceil(w["t1"] / step_s)) + 1)
        w_present[a:b] = True
    for n in (some_voc if some_voc else bp_voc):
        if n.get("amp", 0.7) >= 0.36:
            a = max(0, int(n["t0"] / step_s))
            b = min(n_grid, int(np.ceil(n["t1"] / step_s)))
            some_present[a:b] = True
    for n in bp_inst:
        if 52 <= n["midi"] <= 90 and n.get("amp", 0.0) >= 0.36:
            k = min(n_grid - 1, max(0, int(n["t0"] / step_s)))
            mel_inst_count[k] += 1.0

    poly_curve = compute_polyphonic_duet_curve(bp_voc, n_grid, step_s=step_s)

    for k in range(n_grid):
        a22, b22 = k * step_22, min(len(voc_bp), (k + 1) * step_22)
        a44, b44 = k * step_44, min(len(voc_st), (k + 1) * step_44)
        if b22 > a22:
            v_rms[k] = float(np.sqrt(np.mean(voc_bp[a22:b22] ** 2)))
            i_rms[k] = float(np.sqrt(np.mean(inst_m[a22:b22] ** 2)))
            i_bass_rms[k] = float(np.sqrt(np.mean(inst_bass[a22:b22] ** 2)))
        if b44 > a44:
            L, R = voc_st[a44:b44, 0], voc_st[a44:b44, 1]
            mid = np.sqrt(np.mean((0.5 * (L + R)) ** 2))
            side = np.sqrt(np.mean((0.5 * (L - R)) ** 2))
            v_width[k] = float(side / (mid + 1e-4))
        fa = int(k * frames_per_step)
        fb = min(len(inst_oenv), max(fa + 1, int((k + 1) * frames_per_step)))
        if fb > fa:
            i_punch[k] = float(np.mean(inst_oenv[fa:fb]))
        fa_c = min(voc_chroma.shape[1] - 1, fa)
        fb_c = min(voc_chroma.shape[1], max(fa_c + 1, fb))
        c_sl = voc_chroma[:, fa_c:fb_c]
        if c_sl.size:
            cm = c_sl.mean(axis=1)
            cn = cm / (np.sum(cm) + 1e-6)
            v_harm[k] = float(-np.sum(cn * np.log(cn + 1e-6)))
            mfcc_grid[k] = voc_mfcc[:, fa_c:fb_c].mean(axis=1)
            cent_grid[k] = float(np.mean(voc_cent[fa_c:fb_c]))

    v_p85 = float(np.percentile(v_rms, 85)) if np.any(v_rms > 0) else 0.04
    i_p85 = float(np.percentile(i_rms, 85)) if np.any(i_rms > 0) else 0.10
    b_p85 = float(np.percentile(i_bass_rms, 85)) if np.any(i_bass_rms > 0) else 0.06
    p_p85 = float(np.percentile(i_punch, 85)) if np.any(i_punch > 0) else 1.0

    # =========================================================================
    # 1. NEURAL ANTI-BLEED PURE-MUSIC vs REAL-VOCAL MASK (FNFChartRefinerNet + Acoustic!)
    # Kills dubstep/EDM synth bleed in vocals.wav (e.g. i-cant-fix-you drops & outros!)
    # =========================================================================
    voc_to_inst = v_rms / (i_rms + 1e-4)
    has_neural_voc = w_present | some_present

    ref_pv = feats.get("ref_p_voice")
    has_refiner = (ref_pv is not None) and (len(ref_pv) >= 20)
    ref_v_grid = np.ones(n_grid, dtype=np.float32)
    ref_v_p85 = np.ones(n_grid, dtype=np.float32)
    if has_refiner:
        for k in range(n_grid):
            ra = int(k * step_s * 100.0)
            rb = min(len(ref_pv), max(ra + 1, int((k + 1) * step_s * 100.0)))
            if rb > ra:
                sl_r = ref_pv[ra:rb]
                ref_v_grid[k] = float(np.mean(sl_r))
                ref_v_p85[k] = float(np.percentile(sl_r, 85))

    synth_bleed = (voc_to_inst < 0.16) & (~w_present) & (i_rms >= i_p85 * 0.55)
    if has_refiner:
        # FNFChartRefinerNet trained against Demucs synth/dubstep bleed:
        # Reject loud instrumental drops where neural p_voice stays low (kills dubstep wobbles & hallucinated "H-ha!")
        neural_bleed = (
            ((ref_v_grid < 0.28) & (ref_v_p85 < 0.44) & (~w_present) & (voc_to_inst < 0.24))
            | ((ref_v_grid < 0.22) & (ref_v_p85 < 0.36) & (~w_present))
            | ((ref_v_grid < 0.15) & (voc_to_inst < 0.20))
        )
        synth_bleed = synth_bleed | neural_bleed
        has_neural_voc = has_neural_voc | (ref_v_p85 >= 0.54)

    # Relative EDM Vocal-Chop / Synth Drop Detector (general across ALL EDM/pop/dubstep covers!):
    # Catches loud booming electronic drops containing pitched vocal-chops ("ah-ah-oh") that Demucs
    # routes into vocals.wav: ZERO real words (>=2.5s wordless), booming drop energy, vocal RMS
    # drops sharply vs real lyric singing, AND vocal/inst ratio collapses >2x vs real lyrics!
    w_real = np.zeros(n_grid, dtype=bool)
    for w in words:
        if len(w["word"].strip()) >= 2:
            a = max(0, int(w["t0"] / step_s))
            b = min(n_grid, int(np.ceil(w["t1"] / step_s)) + 1)
            w_real[a:b] = True
    lyr_bins = np.where(w_real & (v_rms >= max(0.020, v_p85 * 0.25)))[0]
    v_lyr_med = float(np.median(v_rms[lyr_bins])) if len(lyr_bins) >= 40 else 0.0
    vi_lyr_med = float(np.median(voc_to_inst[lyr_bins])) if len(lyr_bins) >= 40 else 0.0

    if v_lyr_med > 0.0 and vi_lyr_med > 0.0:
        # Find contiguous wordless spans >= 2.5s (10 bins) and evaluate LOCAL 2.0s active windows
        # (never averaging v=0 silence with adjacent real singing like MJ falsetto or I Got No Time!)
        edm_chop_bleed = np.zeros(n_grid, dtype=bool)
        in_wl, sk = False, 0
        wl_spans = []
        for k in range(n_grid):
            if not w_real[k] and not in_wl:
                in_wl, sk = True, k
            elif w_real[k] and in_wl:
                in_wl = False
                if (k - sk) >= 10:
                    wl_spans.append((sk, k))
        if in_wl and (n_grid - sk) >= 10:
            wl_spans.append((sk, n_grid))

        for sa, sb in wl_spans:
            for k in range(sa, sb):
                wa = max(sa, k - 4)
                wb = min(sb, k + 4)
                v_sl = v_rms[wa:wb]
                i_sl = i_rms[wa:wb]
                vi_sl = voc_to_inst[wa:wb]
                # Average strictly over non-silent vocal bins in this local 2.0s window
                act_v = v_sl >= max(0.015, v_p85 * 0.16)
                if not np.any(act_v):
                    continue
                v_loc = float(np.mean(v_sl[act_v]))
                i_loc = float(np.mean(i_sl))
                vi_loc = float(np.median(vi_sl[act_v]))
                if (
                    i_loc >= i_p85 * 0.62
                    and v_loc <= v_lyr_med * 0.68
                    and vi_loc <= vi_lyr_med * 0.48
                    and vi_loc <= 0.56
                ):
                    edm_chop_bleed[k] = True
        synth_bleed = synth_bleed | edm_chop_bleed

    voc_active = (v_rms >= max(0.015, v_p85 * 0.18)) & has_neural_voc & (~synth_bleed)
    # Keep closing tight (0.75s) to preserve slow ballad phrasing without swallowing 3.5s+ drops!
    voc_active = binary_closing(voc_active, structure=np.ones(3))
    voc_active = binary_opening(voc_active, structure=np.ones(5))

    elec_prof = compute_electronic_profile(inst_m, voc_active, beats, bp_inst, dur_s)

    eff_source = chart_source
    if eff_source == "auto":
        if elec_prof["isElectronicSparse"]:
            eff_source = "melody"
        else:
            eff_source = "vocals"

    # Helper: classify pure-music non-vocal span [k0, k1] into 'silence', 'disco', or 'disco'+'strobe'!
    def classify_pure_music_span(k0: int, k1: int, t0: float, t1: float, has_big_next: bool, allow_hybrid_melody: bool = False):
        span_dur = t1 - t0
        e_rel = float(np.mean(i_rms[k0:k1])) / (i_p85 + 1e-5)
        b_rel = float(np.mean(i_bass_rms[k0:k1])) / (b_p85 + 1e-5)
        p_rel = float(np.mean(i_punch[k0:k1])) / (p_p85 + 1e-5)
        m_dens = float(np.sum(mel_inst_count[k0:k1])) / max(0.5, span_dur)

        is_drop = (
            span_dur >= 2.6
            and (e_rel >= 0.44 or b_rel >= 0.48 or (e_rel >= 0.35 and p_rel >= 0.44))
        )
        if t0 < 1.5 and span_dur < 6.0 and e_rel < 0.72:
            is_drop = False
        if t1 >= dur_s - 0.5 and e_rel < 0.50:
            is_drop = False

        if not is_drop:
            return [{"t0": round(t0, 2), "t1": round(t1, 2), "type": "silence", "intensity": 0}]

        if allow_hybrid_melody and m_dens >= 1.25:
            return [{"t0": round(t0, 2), "t1": round(t1, 2), "type": "melody", "intensity": 3}]

        # Trim trailing quiet fade-out at the very end of the song into 'silence' (lights turn OFF gracefully!)
        out_tail = []
        eff_k1, eff_t1 = k1, t1
        is_song_end = (t1 >= dur_s - 1.0)
        if is_song_end and span_dur >= 8.0:
            fade_k = k1
            while fade_k > k0 + 12 and (i_rms[fade_k - 1] / (i_p85 + 1e-5)) < 0.45:
                fade_k -= 1
            if (k1 - fade_k) * step_s >= 2.5:
                fade_t = round(fade_k * step_s, 2)
                out_tail.append({"t0": fade_t, "t1": round(t1, 2), "type": "silence", "intensity": 0})
                eff_k1, eff_t1 = fade_k, fade_t

        eff_dur = eff_t1 - t0
        if eff_dur >= 7.8:
            mid_k = k0 + int((eff_k1 - k0) * 0.58)
            rms_head = float(np.mean(i_rms[k0:mid_k])) + 1e-5
            rms_tail = float(np.mean(i_rms[mid_k:eff_k1]))
            p_head = float(np.mean(i_punch[k0:mid_k])) + 1e-5
            p_tail = float(np.mean(i_punch[mid_k:eff_k1]))
            tail_strong = (rms_tail >= i_p85 * 0.70)
            not_fading = (rms_tail >= rms_head * 0.90)
            is_rising = (
                tail_strong
                and not_fading
                and (
                    (rms_tail >= rms_head * 1.06)
                    or (p_tail >= p_head * 1.12)
                    or (has_big_next and not is_song_end)
                    or (eff_dur >= 14.0 and rms_tail >= i_p85 * 0.80 and not is_song_end)
                )
            )
            if is_rising:
                tail_len = min(7.5, max(3.8, eff_dur * 0.30))
                split_t = round(_nearest_downbeat(eff_t1 - tail_len, downbeats, 0.9), 2)
                if split_t > t0 + 2.5 and split_t < eff_t1 - 2.2:
                    return [
                        {"t0": round(t0, 2), "t1": split_t, "type": "disco", "intensity": 3},
                        {"t0": split_t, "t1": round(eff_t1, 2), "type": "strobe", "intensity": 3},
                    ] + out_tail

        return [{"t0": round(t0, 2), "t1": round(eff_t1, 2), "type": "disco", "intensity": 3}] + out_tail

    # =========================================================================
    # 2. ELECTRONIC / SPARSE-VOCAL MELODY MODE (Notes follow Lead Melodies + Disco on pure breaks!)
    # =========================================================================
    if eff_source == "melody":
        bar_s = 4.0 * 60.0 / max(60.0, bpm)
        db = [d for d in downbeats if 0.2 <= d <= dur_s - 0.5]
        if len(db) < 4:
            db = list(np.arange(0.0, dur_s, bar_s))
        step_bars = 4 if bar_s <= 2.4 else 2
        cuts = [0.0] + [round(float(db[i]), 2) for i in range(0, len(db), step_bars) if db[i] > 1.5]
        if dur_s - cuts[-1] > 1.0:
            cuts.append(round(dur_s, 2))
        else:
            cuts[-1] = round(dur_s, 2)

        mel_blocks = []
        turn_i = 0
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b - a < 0.4:
                continue
            ka = max(0, min(n_grid - 1, int(a / step_s)))
            kb = max(ka + 1, min(n_grid, int(b / step_s)))
            e_rel = float(np.mean(i_rms[ka:kb])) / (i_p85 + 1e-5)
            b_rel = float(np.mean(i_bass_rms[ka:kb])) / (b_p85 + 1e-5)
            m_dens = float(np.sum(mel_inst_count[ka:kb])) / max(0.5, b - a)

            # Silent / speech-only intro or outro (instrumental energy is virtually silent!)
            if e_rel < 0.24 or (e_rel < 0.32 and m_dens < 0.65):
                mel_blocks.append({"t0": a, "t1": b, "type": "silence", "intensity": 0})
            elif m_dens < 0.80 and (e_rel >= 0.40 or b_rel >= 0.48):
                # Pure percussive / bass electronic drop without lead melody -> DISCO LIGHTS!
                mel_blocks.append({"t0": a, "t1": b, "type": "disco", "intensity": 3})
            else:
                inten = 3 if e_rel >= 0.85 else (2 if e_rel >= 0.58 else 1)
                if inten == 3 and (turn_i % 4 == 3) and voice_mode != "solo":
                    tp = "duet"
                else:
                    tp = "opp" if (turn_i % 2 == 0) else "bf"
                turn_i += 1
                mel_blocks.append({"t0": a, "t1": b, "type": tp, "intensity": inten})

        clean_m = []
        for s in mel_blocks:
            if clean_m and clean_m[-1]["type"] == s["type"] and s["type"] in ("silence", "disco", "strobe"):
                clean_m[-1]["t1"] = s["t1"]
            else:
                clean_m.append(s)
        if not clean_m:
            clean_m = [{"t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 2}]
        clean_m[0]["t0"] = 0.0
        clean_m[-1]["t1"] = round(dur_s, 2)
        for i, s in enumerate(clean_m):
            s["id"] = f"sec_{i + 1}"

        summary = {
            **elec_prof,
            "detectedVoices": 0,
            "multiVoice": False,
            "neuralUsed": False,
            "duetCount": sum(1 for s in clean_m if s["type"] == "duet"),
            "discoCount": sum(1 for s in clean_m if s["type"] in ("disco", "strobe")),
        }
        return clean_m, "melody", summary

    # =========================================================================
    # 3. VOCALS / HYBRID MODE: PURE DROPS + CAM++ BIOMETRIC DIARIZATION + EXACT DUETS!
    # =========================================================================
    raw_spans = []
    cur_st = bool(voc_active[0])
    cur_s = 0
    for k in range(1, n_grid):
        st = bool(voc_active[k])
        if st != cur_st:
            raw_spans.append([cur_s, k, cur_st])
            cur_s = k
            cur_st = st
    raw_spans.append([cur_s, n_grid, cur_st])

    # Only merge ultra-brief non-vocal breaths (< 2.2s); preserve EVERY 2.6s+ pure music drop!
    merged_spans = []
    for sp in raw_spans:
        dur_sp = (sp[1] - sp[0]) * step_s
        if not sp[2] and dur_sp < 2.2 and merged_spans and merged_spans[-1][2]:
            merged_spans[-1][1] = sp[1]
        elif merged_spans and merged_spans[-1][2] == sp[2]:
            merged_spans[-1][1] = sp[1]
        else:
            merged_spans.append(sp)

    ref_seq = some_voc if len(some_voc) >= 20 else words
    phrase_gaps = []
    for i in range(len(ref_seq) - 1):
        g = ref_seq[i + 1]["t0"] - ref_seq[i]["t1"]
        if g >= 0.22:
            phrase_gaps.append((0.5 * (ref_seq[i]["t1"] + ref_seq[i + 1]["t0"]), g))

    voiced_idx = np.where(voc_active)[0]
    w_med_all = float(np.median(v_width[voiced_idx])) if len(voiced_idx) else 0.3
    h_med_all = float(np.median(v_harm[voiced_idx])) if len(voiced_idx) else 1.5
    v_med_all = float(np.median(v_rms[voiced_idx])) if len(voiced_idx) else 0.05

    duet_curve = np.zeros(n_grid, dtype=np.float32)
    for k in voiced_idx:
        sc = 0.0
        sc += float(poly_curve[k]) * 1.45
        sc += float(np.clip((v_width[k] / (w_med_all + 1e-4) - 1.0) * 1.3, 0.0, 1.0)) * 0.90
        sc += float(np.clip((v_rms[k] / (v_med_all + 1e-4) - 1.0) * 1.2, 0.0, 1.0)) * 0.65
        sc += float(np.clip((v_harm[k] / (h_med_all + 1e-4) - 1.0) * 2.5, 0.0, 1.0)) * 0.45
        duet_curve[k] = sc
    duet_curve = gaussian_filter1d(duet_curve, sigma=2.4)

    speaker_nov = np.zeros(n_grid, dtype=np.float32)
    win_sp = 8
    for k in range(win_sp, n_grid - win_sp):
        if not (voc_active[k - 2] and voc_active[k + 2]):
            continue
        m_left = np.mean(mfcc_grid[k - win_sp:k, 1:10], axis=0)
        m_right = np.mean(mfcc_grid[k:k + win_sp, 1:10], axis=0)
        denom = (np.linalg.norm(m_left) * np.linalg.norm(m_right)) + 1e-5
        cos_d = 1.0 - float(np.dot(m_left, m_right) / denom)
        c_jump = abs(float(np.mean(cent_grid[k:k + win_sp]) - np.mean(cent_grid[k - win_sp:k]))) / 1200.0
        speaker_nov[k] = cos_d * 2.0 + c_jump * 0.8

    bar_s = 4.0 * 60.0 / max(60.0, bpm)
    target_turn_s = float(np.clip(bar_s * 4.0, 5.2, 11.0))
    min_turn_s = float(np.clip(bar_s * 2.0, 3.0, 5.5))

    blocks = []
    for idx_sp, (k0, k1, is_voc) in enumerate(merged_spans):
        t0 = k0 * step_s
        t1 = dur_s if idx_sp == len(merged_spans) - 1 else min(dur_s, k1 * step_s)
        if t1 - t0 < 0.25:
            continue

        if not is_voc:
            has_big_next = False
            if idx_sp + 1 < len(merged_spans) and merged_spans[idx_sp + 1][2]:
                nk0, nk1, _ = merged_spans[idx_sp + 1]
                if float(np.mean(v_rms[nk0:nk1])) >= v_p85 * 0.70 and float(np.mean(i_rms[nk0:nk1])) >= i_p85 * 0.62:
                    has_big_next = True
            blocks.extend(classify_pure_music_span(k0, k1, t0, t1, has_big_next, allow_hybrid_melody=(eff_source == "hybrid")))
        else:
            cur_t = t0
            while cur_t < t1 - 0.1:
                rem = t1 - cur_t
                if rem <= target_turn_s * 1.42:
                    nxt_t = t1
                else:
                    ideal_t = cur_t + target_turn_s
                    lo_t = cur_t + min_turn_s
                    hi_t = min(t1 - min_turn_s, ideal_t + 3.4)
                    if hi_t <= lo_t:
                        nxt_t = t1
                    else:
                        cands = []
                        for gt, gdur in phrase_gaps:
                            if lo_t <= gt <= hi_t:
                                gk = min(n_grid - 1, max(0, int(gt / step_s)))
                                db_dist = abs(_nearest_downbeat(gt, downbeats, 2.0) - gt)
                                sp_bonus = float(speaker_nov[gk]) * 1.8
                                duet_jump = abs(float(duet_curve[min(n_grid - 1, gk + 4)] - duet_curve[max(0, gk - 4)])) * 1.4
                                score = gdur * 2.2 + sp_bonus + duet_jump - abs(gt - ideal_t) * 0.22 - db_dist * 0.75
                                cands.append((score, gt))
                        if cands:
                            cands.sort(key=lambda x: -x[0])
                            nxt_t = cands[0][1]
                        else:
                            db_cands = [d for d in downbeats if lo_t <= d <= hi_t]
                            if db_cands:
                                nxt_t = max(db_cands, key=lambda d: float(speaker_nov[min(n_grid - 1, int(d / step_s))]) - float(v_rms[min(n_grid - 1, int(d / step_s))]) * 4.0)
                            else:
                                kl, kh = int(lo_t / step_s), min(n_grid, int(hi_t / step_s))
                                nxt_t = (kl + int(np.argmin(v_rms[kl:kh]))) * step_s if kh > kl else ideal_t

                ka = max(0, min(n_grid - 1, int(cur_t / step_s)))
                kb = max(ka + 1, min(n_grid, int(nxt_t / step_s)))
                blocks.append({
                    "t0": round(cur_t, 2),
                    "t1": round(min(dur_s, nxt_t), 2),
                    "ka": ka,
                    "kb": kb,
                    "type": "vocal_pending",
                    "e_v": float(np.mean(v_rms[ka:kb])),
                    "e_i": float(np.mean(i_rms[ka:kb])),
                    "w_v": float(np.mean(v_width[ka:kb])),
                    "h_v": float(np.mean(v_harm[ka:kb])),
                    "poly_v": float(np.mean(poly_curve[ka:kb])),
                    "poly_p85": float(np.percentile(poly_curve[ka:kb], 85)) if kb > ka else 0.0,
                    "duet_c": float(np.mean(duet_curve[ka:kb])),
                })
                cur_t = nxt_t

    # =========================================================================
    # 3B. BIOMETRIC NON-HUMAN DROP-ISLAND REJECTION (Kills dubstep/synth bleed islands inside drops!)
    # Uses CAM++ voiceprints of confirmed lyric blocks (>=5 Whisper words) to verify whether any
    # wordless island sandwiched inside or bordering a pure-music drop is a REAL human singer
    # (like MJ falsetto: camSim ~ 0.67-0.86) vs Demucs dubstep/synth bleed (camSim ~ 0.30-0.44)!
    # =========================================================================
    raw_voc_idxs = [i for i, b in enumerate(blocks) if b["type"] == "vocal_pending"]
    raw_voc_blocks = [blocks[i] for i in raw_voc_idxs]
    all_embs = extract_block_embeddings(voc_st, raw_voc_blocks, sr=SR) if raw_voc_blocks else {}

    # Build confirmed human-voice anchor bank from all blocks with >= 5 real Whisper words
    human_anchors = []
    block_word_cnt = {}
    for local_i, blk_i in enumerate(raw_voc_idxs):
        b = blocks[blk_i]
        wc = sum(1 for w in words if b["t0"] <= w["t0"] < b["t1"])
        block_word_cnt[blk_i] = wc
        if wc >= 5 and local_i in all_embs:
            human_anchors.append(all_embs[local_i])

    if human_anchors:
        H_mat = np.stack(human_anchors, axis=0)  # (N_anchors, 192), L2-normalized
        # Baseline top-3 CAM++ similarity among confirmed lyric blocks
        lyr_sims = []
        for a_i in range(len(human_anchors)):
            row = np.sort(H_mat @ human_anchors[a_i])
            if len(row) >= 2:
                lyr_sims.append(float(np.mean(row[max(0, len(row) - 4) : -1])))
        cam_lyr_med = float(np.median(lyr_sims)) if lyr_sims else 0.80

        rejected_any = False
        for local_i, blk_i in enumerate(raw_voc_idxs):
            b = blocks[blk_i]
            dur_b = b["t1"] - b["t0"]
            wc = block_word_cnt.get(blk_i, 0)
            if wc >= 3:
                continue
            prev_drop = (blk_i > 0) and (blocks[blk_i - 1]["type"] in ("disco", "strobe", "silence"))
            next_drop = (blk_i + 1 < len(blocks)) and (blocks[blk_i + 1]["type"] in ("disco", "strobe", "silence"))
            sandwiched = prev_drop and next_drop

            # Compare to TOP-3 nearest confirmed human lyric blocks (supports 1, 2, 3+ singers seamlessly!)
            if local_i in all_embs:
                sims = np.sort(H_mat @ all_embs[local_i])
                top_k = min(3, len(sims))
                human_sim = float(np.mean(sims[-top_k:]))
            else:
                human_sim = 0.0

            ka, kb = b["ka"], b["kb"]
            pv_mean = float(np.mean(ref_v_grid[ka:kb])) if (has_refiner and kb > ka) else 1.0
            vi_ratio = b["e_v"] / (b["e_i"] + 1e-4)

            # Relative EDM vocal-chop block check (when a loud wordless synth-chop block loses >0.18 CAM++ human match!)
            is_biometric_chop = (
                wc == 0
                and v_lyr_med > 0.0
                and b["e_i"] >= i_p85 * 0.72
                and b["e_v"] <= v_lyr_med * 0.76
                and human_sim <= min(0.62, cam_lyr_med - 0.18)
                and vi_ratio <= vi_lyr_med * 0.55
            )

            is_fake_island = (
                is_biometric_chop
                or (
                    sandwiched
                    and dur_b <= 6.5
                    and wc <= 1
                    and (
                        human_sim < 0.56
                        or (wc == 0 and human_sim <= min(0.62, cam_lyr_med - 0.18))
                        or (pv_mean < 0.50 and vi_ratio < 0.30)
                    )
                )
                or ((prev_drop or next_drop) and dur_b <= 3.8 and wc == 0 and human_sim < 0.50 and vi_ratio < 0.28)
                or (wc == 0 and human_sim < 0.43 and pv_mean < 0.46 and vi_ratio < 0.22)
            )
            if is_fake_island:
                b["type"] = "drop_reclassify"
                rejected_any = True

        # Leading drop-edge riser/scratch trimmer:
        # If a vocal block right after a drop starts with a short wordless riser/scratch FX (<=1.25s)
        # followed by a >=0.50s dead-voice valley (pv < 0.22) before real singing enters,
        # advance t0 past that FIRST valley so the preceding drop absorbs the scratch FX cleanly!
        if has_refiner:
            for blk_i in range(1, len(blocks)):
                b = blocks[blk_i]
                prev_b = blocks[blk_i - 1]
                if b["type"] != "vocal_pending" or prev_b["type"] not in ("disco", "strobe", "silence", "drop_reclassify"):
                    continue
                ka, kb = b["ka"], b["kb"]
                if kb - ka < 8:
                    continue
                # Only inspect a short prefix (first 1.5s = 6 bins) so real chorus lines never get trimmed!
                scan_hi = min(kb - 3, ka + 6)
                valley_end = -1
                for k_v in range(ka + 1, scan_hi):
                    if ref_v_grid[k_v] < 0.22 and ref_v_grid[k_v + 1] < 0.22:
                        t_val_start = k_v * step_s
                        w_pre = sum(1 for w in words if b["t0"] - 0.05 <= w["t0"] < t_val_start - 0.05)
                        if w_pre == 0:
                            ke = k_v + 2
                            while ke < kb - 2 and ref_v_grid[ke] < 0.28:
                                ke += 1
                            if ke < kb - 2:
                                valley_end = ke
                                break
                if valley_end > ka:
                    new_t0 = round(valley_end * step_s, 2)
                    b["t0"] = new_t0
                    b["ka"] = valley_end
                    b["e_v"] = float(np.mean(v_rms[valley_end:kb]))
                    b["e_i"] = float(np.mean(i_rms[valley_end:kb]))
                    prev_b["t1"] = new_t0
                    rejected_any = True

        if rejected_any:
            # Merge any newly adjacent pure-music drops cleanly & re-run disco/strobe/silence classifier!
            rebuilt_blocks = []
            i_b = 0
            while i_b < len(blocks):
                if blocks[i_b]["type"] in ("disco", "strobe", "silence", "drop_reclassify"):
                    j_b = i_b
                    while j_b < len(blocks) and blocks[j_b]["type"] in ("disco", "strobe", "silence", "drop_reclassify"):
                        j_b += 1
                    t0_m = float(blocks[i_b]["t0"])
                    t1_m = float(blocks[j_b - 1]["t1"])
                    k0_m = max(0, min(n_grid - 1, int(round(t0_m / step_s))))
                    k1_m = max(k0_m + 1, min(n_grid, int(round(t1_m / step_s))))
                    has_big_next = False
                    if j_b < len(blocks) and blocks[j_b]["type"] == "vocal_pending":
                        nb = blocks[j_b]
                        if nb["e_v"] >= v_p85 * 0.70 and nb["e_i"] >= i_p85 * 0.62:
                            has_big_next = True
                    rebuilt_blocks.extend(
                        classify_pure_music_span(k0_m, k1_m, t0_m, t1_m, has_big_next, allow_hybrid_melody=(eff_source == "hybrid"))
                    )
                    i_b = j_b
                else:
                    rebuilt_blocks.append(blocks[i_b])
                    i_b += 1
            blocks = rebuilt_blocks
            # Remap surviving precomputed CAM++ embeddings cleanly by object id (works even if t0 was trimmed!)
            old_emb_by_id = {id(blocks_b): all_embs[li] for li, blocks_b in enumerate(raw_voc_blocks) if li in all_embs}
            voc_blocks = [b for b in blocks if b["type"] == "vocal_pending"]
            surv_embs = {idx_v: old_emb_by_id[id(b)] for idx_v, b in enumerate(voc_blocks) if id(b) in old_emb_by_id}
        else:
            voc_blocks = raw_voc_blocks
            surv_embs = all_embs
    else:
        voc_blocks = raw_voc_blocks
        surv_embs = all_embs

    diar_info = {
        "detectedVoices": 1, "multiVoice": False, "labels": {}, "mixScores": {},
        "silhouette": 0.0, "muSim": 1.0, "xPair": 1.0, "simGap": 0.0, "pitchGap": 0.0, "neuralUsed": False,
    }

    if voc_blocks:
        comb = np.array([0.55 * (b["e_v"] / (v_p85 + 1e-5)) + 0.45 * (b["e_i"] / (i_p85 + 1e-5)) for b in voc_blocks])
        q25, q55, q76 = np.percentile(comb, [25, 55, 76])
        for b, c in zip(voc_blocks, comb):
            if c >= q76 and b["e_i"] >= i_p85 * 0.52:
                b["intensity"] = 3
            elif c >= q55:
                b["intensity"] = 2
            elif c >= q25:
                b["intensity"] = 1
            else:
                b["intensity"] = 0

        # 1) Run CAM++ 3D-Speaker Neural Voiceprint Diarization across ALL surviving vocal blocks!
        diar_info = _diarize_neural_voices(voc_st, voc_blocks, v_p85, some_voc, voice_mode, precomputed_embs=surv_embs)

        # 2) Detect TRUE simultaneous DUETS (CAM++ Voiceprint Blend + Polyphonic Vocal Harmony + Chorus Energy!)
        poly_med = float(np.median([b["poly_v"] for b in voc_blocks]))
        dc_vals = np.array([b["duet_c"] for b in voc_blocks], dtype=np.float32)
        dc_q75 = float(np.percentile(dc_vals, 75)) if len(dc_vals) else 1.0

        if voice_mode != "solo":
            for idx_b, b in enumerate(voc_blocks):
                dur_b = b["t1"] - b["t0"]
                if dur_b < 3.0 or b["e_v"] < v_p85 * 0.35:
                    continue
                mix_sc = diar_info["mixScores"].get(idx_b, -1.0)
                # Proof 1: CAM++ sees BOTH singers simultaneously (embedding sits midway between mu_opp & mu_bf!)
                biometric_blend = diar_info["multiVoice"] and (mix_sc >= 0.05) and (b["poly_v"] >= max(0.28, poly_med * 0.95))
                # Proof 2: Strong simultaneous non-octave vocal harmony (Basic Pitch polyphony!)
                poly_strong = (b["poly_v"] >= max(0.36, poly_med * 1.45)) or (b["poly_v"] >= 0.52)
                # Proof 3: Sharp polyphonic clash spike inside a mostly-solo rap battle (e.g. 2.2x song median!)
                poly_clash = (b["poly_v"] >= max(0.26, poly_med * 2.1) and b["poly_p85"] >= 0.45 and b["e_v"] >= v_p85 * 0.65)

                if voice_mode == "duet":
                    is_duet = biometric_blend or (b["intensity"] >= 3) or (b["intensity"] >= 2 and (poly_strong or b["duet_c"] >= dc_q75))
                else:
                    if diar_info["multiVoice"]:
                        is_duet = (
                            biometric_blend
                            or (b["intensity"] >= 2 and poly_strong)
                            or (b["intensity"] >= 3 and b["duet_c"] >= max(1.05, dc_q75))
                        )
                    else:
                        # Single lead singer: trigger duet ONLY on unmistakable layered choir/chorus or clash!
                        is_duet = (
                            (b["intensity"] >= 3 and poly_strong)
                            or (b["poly_v"] >= 0.56 and b["intensity"] >= 2)
                            or poly_clash
                        )
                if is_duet:
                    b["type"] = "duet"

        # 3) Assign remaining solo blocks: by CAM++ speaker identity if 2+ voices, else clean Rival/BF turns!
        if diar_info["multiVoice"]:
            consec_owner = None
            consec_count = 0
            for idx_b, b in enumerate(voc_blocks):
                if b["type"] != "vocal_pending":
                    consec_owner = None
                    consec_count = 0
                    continue
                assigned = diar_info["labels"].get(idx_b, "opp")
                # Fairness guard: allow up to 2 consecutive solo blocks per singer so neither player waits too long!
                if assigned == consec_owner and consec_count >= 2:
                    assigned = "bf" if assigned == "opp" else "opp"
                    consec_count = 1
                elif assigned == consec_owner:
                    consec_count += 1
                else:
                    consec_count = 1
                consec_owner = assigned
                b["type"] = assigned
        else:
            turn_toggle = 0
            for b in voc_blocks:
                if b["type"] != "vocal_pending":
                    continue
                b["type"] = "opp" if (turn_toggle % 2 == 0) else "bf"
                turn_toggle += 1

        if not any(b["type"] in ("bf", "duet") for b in voc_blocks):
            voc_blocks[-1]["type"] = "bf"

    clean = []
    for b in blocks:
        item = {
            "t0": round(float(b["t0"]), 2),
            "t1": round(float(b["t1"]), 2),
            "type": b["type"],
            "intensity": int(b.get("intensity", 1)),
        }
        if item["t1"] <= item["t0"] + 0.08:
            continue
        if clean and clean[-1]["type"] == item["type"] and item["type"] in ("silence", "disco", "strobe", "duet"):
            clean[-1]["t1"] = item["t1"]
            clean[-1]["intensity"] = max(clean[-1]["intensity"], item["intensity"])
        else:
            clean.append(item)

    if not clean:
        clean = [{"t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 1}]
    clean[0]["t0"] = 0.0
    for i in range(1, len(clean)):
        clean[i]["t0"] = clean[i - 1]["t1"]
    clean[-1]["t1"] = round(dur_s, 2)
    for i, s in enumerate(clean):
        s["id"] = f"sec_{i + 1}"

    duet_cnt = sum(1 for s in clean if s["type"] == "duet")
    disco_cnt = sum(1 for s in clean if s["type"] in ("disco", "strobe"))

    # Report REAL detected distinct voices from CAM++ biometrics (never fake 2 voices just from a choir chorus!)
    det_voices = int(diar_info["detectedVoices"])

    summary = {
        **elec_prof,
        "detectedVoices": det_voices,
        "multiVoice": bool(diar_info["multiVoice"]),
        "neuralUsed": bool(diar_info["neuralUsed"]),
        "voiceSilhouette": diar_info.get("silhouette", 0.0),
        "voiceMuSim": diar_info.get("muSim", 1.0),
        "voiceXPair": diar_info.get("xPair", 1.0),
        "voiceSimGap": diar_info.get("simGap", 0.0),
        "voicePitchGap": diar_info.get("pitchGap", 0.0),
        "duetCount": duet_cnt,
        "discoCount": disco_cnt,
    }
    return clean, eff_source, summary
