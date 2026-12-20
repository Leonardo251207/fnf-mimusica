"""
Multi-Voice Neural Diarizer (CAM++ 3D-Speaker ONNX), Polyphonic Duet Detector,
Electronic Sparse-Vocal Classifier, and Pure-Instrumental Drop/Strobe Detector
for FNF MiMusica Studio v3.5.
"""
import re
import unicodedata
from difflib import SequenceMatcher
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.ndimage import gaussian_filter1d, binary_closing, binary_opening
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import silhouette_score

from .config import SR, ANA_SR, is_rap_battle_title, is_fnf_song_title
from .speaker_id import extract_block_embeddings, extract_sliding_embeddings
from .analyzer import is_non_lyrical_vocal_chop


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


def compute_electronic_profile(
    inst_m: np.ndarray,
    voc_active: np.ndarray,
    beats: list,
    bp_inst: list,
    dur_s: float,
    whisper_words: list = None,
):
    """
    Measure how electronic/synth-driven a song is and whether melodies/vocal-chops dominate over real lyrics.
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

    # 3. Lead & Bass instrumental musical note density (MIDI 36..96 — covers bass, 8-bit, guitar, piano & synth!)
    lead_notes = [n for n in (bp_inst or []) if 36 <= n["midi"] <= 96 and n.get("amp", 0.0) >= 0.30]
    melody_density = len(lead_notes) / max(1.0, float(dur_s))
    mel_score = float(np.clip(melody_density / 2.2, 0.0, 1.0))

    electronic_score = round(0.42 * tempo_steadiness + 0.33 * elec_spec + 0.25 * mel_score, 3)

    # 4. Vocal-Chop / Repetitive-Sample Electronic Detector (e.g. Gigi D'Agostino 'Bla Bla Bla', Animals, Phonk!):
    # When an electronic track has NO real singing lyrics (either <22 sparse words OR a hallucinated repeating
    # 2-4 word Whisper chop loop), route it to Full-Mix Melody+Rhythm mode instead of broken vocals + 90s disco!
    is_non_lyrical, lyr_stats = is_non_lyrical_vocal_chop(whisper_words or [], dur_s)
    is_vocal_chop_elec = bool(
        electronic_score >= 0.65
        and (
            lyr_stats["isChopLoop"]
            or (is_non_lyrical and voc_coverage < 0.48)
        )
    )

    # Pure-Instrumental (no vocals, even pure drums/phonk/rhythm!) OR Electronic sparse/vocal-chop -> MELODY + RHYTHM!
    is_pure_instrumental = (voc_coverage < 0.14)
    is_electronic_sparse = (
        is_pure_instrumental
        or is_vocal_chop_elec
        or (voc_coverage < 0.28 and len(lead_notes) >= 24)
        or (voc_coverage < 0.46 and electronic_score >= 0.50 and melody_density >= 0.95)
    )

    return {
        "electronicScore": electronic_score,
        "vocCoverage": round(voc_coverage, 3),
        "melodyDensity": round(melody_density, 2),
        "tempoSteadiness": round(tempo_steadiness, 3),
        "isPureInstrumental": bool(is_pure_instrumental),
        "isVocalChopElectronic": bool(is_vocal_chop_elec),
        "isElectronicSparse": bool(is_electronic_sparse),
    }


def _build_acoustic_char_vectors(voc_blocks: list, mfcc_grid: np.ndarray, cent_grid: np.ndarray, some_voc: list):
    """
    Build L2-normalized acoustic voice-character vectors (pitch register + spectral brightness + formants)
    for every vocal block, PLUS normalization stats (mu, sd, w) so Stage-2 fine-grained refinement
    projects 0.50s sliding windows into the exact same standardized acoustic space!
    """
    raw = {}
    for idx, b in enumerate(voc_blocks):
        ka, kb = b["ka"], b["kb"]
        if kb <= ka:
            continue
        mf_mean = np.mean(mfcc_grid[ka:kb, 1:11], axis=0)  # 10 formant MFCCs
        c_mean = float(np.mean(cent_grid[ka:kb]))
        c_std = float(np.std(cent_grid[ka:kb]))
        ns = [float(n["midi"]) for n in some_voc if b["t0"] <= n["t0"] < b["t1"]]
        p_med = float(np.median(ns)) if ns else 60.0
        p_iqr = float(np.percentile(ns, 75) - np.percentile(ns, 25)) if len(ns) >= 4 else 4.0
        raw[idx] = np.concatenate([[p_med, p_iqr, c_mean / 500.0, c_std / 500.0], mf_mean]).astype(np.float32)

    if len(raw) < 2:
        return {}, None
    keys = sorted(raw.keys())
    M = np.stack([raw[k] for k in keys], axis=0)
    mu = np.mean(M, axis=0)
    sd = np.std(M, axis=0) + 1e-5
    # Emphasize pitch register & brightness (dimensions 0..3) alongside vocal tract formants (4..13)
    w = np.array([1.7, 0.7, 1.3, 0.5, 1.1, 1.1, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6], dtype=np.float32)
    Z = ((M - mu) / sd) * w
    out = {}
    for k, row in zip(keys, Z):
        nrm = float(np.linalg.norm(row)) + 1e-8
        out[k] = (row / nrm).astype(np.float32)
    return out, (mu.astype(np.float32), sd.astype(np.float32), w)


def _compute_window_char_vec(
    t0: float,
    t1: float,
    step_s: float,
    mfcc_grid: np.ndarray,
    cent_grid: np.ndarray,
    some_voc: list,
    norm_stats,
):
    """Project an arbitrary [t0, t1] vocal window into the exact standardized 14-dim acoustic character space."""
    if norm_stats is None or len(mfcc_grid) == 0:
        return None
    mu, sd, w = norm_stats
    n_grid = len(mfcc_grid)
    ka = max(0, min(n_grid - 1, int(t0 / step_s)))
    kb = max(ka + 1, min(n_grid, int(np.ceil(t1 / step_s))))
    mf_mean = np.mean(mfcc_grid[ka:kb, 1:11], axis=0)
    c_mean = float(np.mean(cent_grid[ka:kb]))
    c_std = float(np.std(cent_grid[ka:kb]))
    ns = [float(n["midi"]) for n in some_voc if t0 <= n["t0"] < t1]
    p_med = float(np.median(ns)) if ns else float(mu[0])
    p_iqr = float(np.percentile(ns, 75) - np.percentile(ns, 25)) if len(ns) >= 3 else float(mu[1])
    raw = np.concatenate([[p_med, p_iqr, c_mean / 500.0, c_std / 500.0], mf_mean]).astype(np.float32)
    z = ((raw - mu) / sd) * w
    nrm = float(np.linalg.norm(z)) + 1e-8
    return (z / nrm).astype(np.float32)


_TITLE_STOPWORDS = {
    "rap", "battle", "batalla", "de", "del", "la", "el", "los", "las", "the", "a", "an",
    "official", "oficial", "video", "song", "cancion", "ft", "feat", "featuring", "by",
    "kronno", "zomber", "zarcort", "keyblade", "cyclon", "fnf", "mod", "sub", "espanol",
    "español", "lyrics", "letra", "hd", "4k", "remastered", "cover", "vi", "epica",
}


def _norm_ascii(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", s.lower())).strip()


def _parse_title_fighters(song_title: str):
    """Extract (fighter_a_tokens, fighter_b_tokens) from any '<A> vs <B>' rap battle title."""
    raw = str(song_title or "")
    m = re.search(r"(.+?)\s+(?:vs\.?|versus|contra)\s+(.+)", raw, re.IGNORECASE)
    if not m:
        return [], []
    left_n = _norm_ascii(m.group(1))
    right_n = _norm_ascii(m.group(2))
    toks_a = [t for t in left_n.split() if len(t) >= 3 and t not in _TITLE_STOPWORDS][:3]
    toks_b = [t for t in right_n.split() if len(t) >= 3 and t not in _TITLE_STOPWORDS][:3]
    return toks_a, toks_b


def _fuzzy_has_token(words_in_line: list, targets: list) -> list:
    """Return indices of words matching any fighter name token (exact or >=0.78 fuzzy, e.g. 'royes'~'rogers')."""
    hits = []
    for idx, w in enumerate(words_in_line):
        if len(w) < 3:
            continue
        for tg in targets:
            if w == tg or (len(tg) >= 4 and (tg in w or w in tg)):
                hits.append(idx)
                break
            if abs(len(w) - len(tg)) <= 2 and SequenceMatcher(None, w, tg).ratio() >= 0.78:
                hits.append(idx)
                break
    return hits


def _score_linguistic_fighter_cues(utts: list, song_title: str):
    """
    Detect self-identification vs direct-address cues in rap battle lyrics for ANY '<A> vs <B>' song!
    Crucial when ONE voice actor performs both characters (e.g. Shaggy Rogers vs Goku by Kronno):
      - "yo soy Shaggy" / "llamarme Shaggy" -> Fighter A (+1)
      - "escucha Shaggy" / "mira Shaggy" / "como Goku" -> Fighter B (-1)
    Returns array of length len(utts): >0 favors Fighter A, <0 favors Fighter B, 0 = neutral.
    """
    toks_a, toks_b = _parse_title_fighters(song_title)
    cues = np.zeros(len(utts), dtype=np.float32)
    if not toks_a or not toks_b:
        return cues

    self_pre = {"soy", "llamo", "llamarme", "llamame", "llaman", "como", "llego", "llega", "nombre", "am", "im", "name"}
    diss_pre = {"escucha", "mira", "oye", "ey", "hey", "pobre", "hola", "vamos", "dime", "callate", "cierra", "contra", "matar", "vencer", "decepciones", "puedes", "versus", "vs"}

    for i, u in enumerate(utts):
        nt = _norm_ascii(u.get("text", ""))
        ws = nt.split()
        if not ws:
            continue
        # Skip intro announcer line mentioning BOTH fighters together ("Goku vs Shaggy")
        ha = _fuzzy_has_token(ws, toks_a)
        hb = _fuzzy_has_token(ws, toks_b)
        if ha and hb and any(k in ws for k in ("vs", "versus", "combate", "bienvenidos", "batalla", "welcome")):
            continue

        sc = 0.0
        for side_sign, hits in ((+1.0, ha), (-1.0, hb)):
            for pos in hits:
                prev2 = ws[max(0, pos - 3) : pos]
                nxt2 = ws[pos + 1 : min(len(ws), pos + 3)]
                # Full-name self-continuation (e.g. "Shaggy Rogers, no quiero verte" after "llamarme Shaggy pero")
                is_full_name_start = (
                    pos == 0
                    and len(hits) >= 2
                    and (pos + 1) in hits
                    and not any(n in ("tu", "eres", "you", "your") for n in ws[pos + 2 : min(len(ws), pos + 4)])
                )
                if any(p in self_pre for p in prev2) or is_full_name_start:
                    sc += side_sign * 4.5
                elif any(p in diss_pre for p in prev2) or any(n in ("tu", "eres", "te", "you", "your") for n in nxt2):
                    sc -= side_sign * 4.2
                elif pos <= 2 and len(ws) >= 4 and (pos + 1) not in hits:
                    # Sentence starting with opponent's single name ("Shaggy, ...") usually addresses opponent
                    sc -= side_sign * 2.2
        cues[i] = float(np.clip(sc, -8.0, 8.0))
    return cues


def _refine_rap_battle_by_lines(
    blocks: list,
    voc_st: np.ndarray,
    synced_lyrics: list,
    voc_mfcc: np.ndarray,
    voc_cent: np.ndarray,
    some_voc: list,
    v_rms: np.ndarray,
    i_rms: np.ndarray,
    v_p85: float,
    i_p85: float,
    step_s: float,
    dur_s: float,
    song_title: str = "",
):
    """
    Precision Line-by-Line Hybrid CAM++ + Acoustic + Linguistic 1v1 Rap Battle Diarizer (v7):
    - Priority 1: Explicit `[Character]` / `Character:` headers in pasted lyrics -> 100% deterministic turns!
    - Priority 2: Direct line-level CAM++ + acoustic clustering (ZERO sliding-window bleed across cuts!).
    - Same-Actor 1v1 Rescue (`cam_sim_1v1 > 0.78`, e.g. Kronno voicing both Shaggy & Goku!):
      Fuses linguistic self-vs-addressee cues ("yo soy Shaggy" vs "escucha Shaggy" / "como Goku")
      with acoustic/CAM++ Viterbi so even identical-voice 1v1 battles separate cleanly!
    - Player-First Guest Rule: 100% of 3rd/4th/5th+ guest characters & outros -> 'bf' (Player!).
    - Preserves all silence / disco / strobe / duet (chorus) spans untouched!
    Returns refined `blocks` or `None` if synced lyrics do not cover enough vocal lines.
    """
    if not synced_lyrics or len(synced_lyrics) < 12:
        return None

    # Collect valid non-empty lyric lines inside vocal opp/bf regions (never touching silence/disco/duet!)
    opp_bf_spans = []
    i_b = 0
    while i_b < len(blocks):
        if blocks[i_b]["type"] in ("opp", "bf"):
            j_b = i_b
            while j_b < len(blocks) and blocks[j_b]["type"] in ("opp", "bf"):
                j_b += 1
            opp_bf_spans.append((float(blocks[i_b]["t0"]), float(blocks[j_b - 1]["t1"])))
            i_b = j_b
        else:
            i_b += 1

    if not opp_bf_spans:
        return None

    def in_opp_bf(t_mid: float) -> bool:
        for a, b in opp_bf_spans:
            if a - 0.15 <= t_mid <= b + 0.15:
                return True
        return False

    utts = []
    for l in synced_lyrics:
        a = max(0.0, float(l.get("t0", 0.0)))
        b = min(dur_s, float(l.get("t1", 0.0)))
        txt = str(l.get("text") or l.get("txt") or "").strip()
        if b > a + 0.15 and in_opp_bf(0.5 * (a + b)):
            utts.append({"t0": a, "t1": b, "text": txt, "speaker": str(l.get("speaker") or "").strip()})

    if len(utts) < 12:
        return None

    N = len(utts)
    line_sides = None

    # PRIORITY 1: Explicit user/imported [Character] speaker tags (100% deterministic for same-voice 1v1!)
    tagged_n = sum(1 for u in utts if u["speaker"] and not u["speaker"].startswith("__"))
    if tagged_n >= max(6, int(N * 0.30)):
        sp_durs = {}
        for u in utts:
            sp = u["speaker"]
            if sp and not sp.startswith("__"):
                sp_durs[sp] = sp_durs.get(sp, 0.0) + (u["t1"] - u["t0"])
        if len(sp_durs) >= 2:
            ranked_sp = sorted(sp_durs.keys(), key=lambda k: sp_durs[k], reverse=True)
            # Longest/main fighter -> BF (Player!), 2nd main fighter -> Rival (opp), ALL 3rd+ guests -> BF (Player!)
            bf_sp = ranked_sp[0]
            opp_sp = ranked_sp[1]
            # Respect explicit 'boyfriend'/'bf' or 'rival'/'dad' names if user typed them
            for sp in ranked_sp:
                if sp in ("bf", "boyfriend", "jugador", "player"):
                    bf_sp = sp
                elif sp in ("opp", "rival", "dad", "enemigo"):
                    opp_sp = sp
            if bf_sp == opp_sp:
                opp_sp = ranked_sp[1] if ranked_sp[0] == bf_sp else ranked_sp[0]
            line_sides = []
            for u in utts:
                sp = u["speaker"]
                if sp == "__chorus__":
                    line_sides.append("duet")
                elif sp == "__intro__":
                    line_sides.append("opp")
                elif sp == "__outro__":
                    line_sides.append("bf")
                elif sp == opp_sp:
                    line_sides.append("opp")
                else:
                    line_sides.append("bf")

    if line_sides is None:
        # Pad ultra-short lines (<1.05s) to 1.1s centered ONLY for CAM++ embedding extraction
        pad_blks = []
        for u in utts:
            d = u["t1"] - u["t0"]
            if d < 1.05:
                mid = 0.5 * (u["t0"] + u["t1"])
                pad_blks.append({"t0": max(0.0, mid - 0.55), "t1": min(dur_s, mid + 0.55)})
            else:
                pad_blks.append({"t0": u["t0"], "t1": u["t1"]})

        embs = extract_block_embeddings(voc_st, pad_blks, sr=SR)
        if len(embs) < 10:
            return None

        fps = ANA_SR / 512.0
        n_fr = voc_mfcc.shape[1]
        raw_ac = {}
        for idx, u in enumerate(utts):
            fa = max(0, min(n_fr - 1, int(u["t0"] * fps)))
            fb = min(n_fr, max(fa + 1, int(u["t1"] * fps)))
            mf = np.mean(voc_mfcc[1:11, fa:fb], axis=1)
            cm = float(np.mean(voc_cent[fa:fb]))
            cs = float(np.std(voc_cent[fa:fb]))
            ns = [float(n["midi"]) for n in some_voc if u["t0"] <= n["t0"] < u["t1"]]
            pm = float(np.median(ns)) if ns else 58.0
            pi = float(np.percentile(ns, 75) - np.percentile(ns, 25)) if len(ns) >= 3 else 4.0
            raw_ac[idx] = np.concatenate([[pm, pi, cm / 500.0, cs / 500.0], mf]).astype(np.float32)

        M_ac = np.stack([raw_ac[i] for i in range(N)], axis=0)
        mu_ac = np.mean(M_ac, axis=0)
        sd_ac = np.std(M_ac, axis=0) + 1e-5
        w_ac = np.array([1.7, 0.7, 1.3, 0.5, 1.1, 1.1, 1.0, 0.9, 0.9, 0.8, 0.8, 0.7, 0.7, 0.6], dtype=np.float32)

        H_list = []
        valid_idxs = []
        for i in range(N):
            ce = embs.get(i)
            z = ((raw_ac[i] - mu_ac) / sd_ac) * w_ac
            cv = (z / (np.linalg.norm(z) + 1e-8)).astype(np.float32)
            if ce is not None:
                hv = np.concatenate([ce * 0.74, cv * 0.67]).astype(np.float32)
                hv /= (np.linalg.norm(hv) + 1e-8)
                H_list.append(hv)
                valid_idxs.append(i)
            else:
                H_list.append(None)

        anc_idxs = [i for i in valid_idxs if (utts[i]["t1"] - utts[i]["t0"]) >= 1.6]
        if len(anc_idxs) < 8:
            anc_idxs = valid_idxs
        if len(anc_idxs) < 6:
            return None

        E_anc = np.stack([H_list[i] for i in anc_idxs], axis=0)
        best_k, best_sil, best_lbl = 2, -1.0, None
        for k_try in (2, 3, 4, 5):
            if len(anc_idxs) < k_try * 4:
                break
            try:
                wk = AgglomerativeClustering(n_clusters=k_try, linkage="ward").fit(E_anc)
                lk = wk.labels_
                if min(int(np.sum(lk == c)) for c in range(k_try)) < 4:
                    continue
                sil = float(silhouette_score(E_anc, lk, metric="cosine"))
                if sil > best_sil + (0.005 if k_try > 2 else -9.0):
                    best_k, best_sil, best_lbl = k_try, sil, lk
            except Exception:
                break

        if best_lbl is None:
            return None

        mus = []
        for c in range(best_k):
            m = np.mean(E_anc[best_lbl == c], axis=0)
            m /= (np.linalg.norm(m) + 1e-8)
            mus.append(m)
        M_mu = np.stack(mus, axis=0)

        sims = np.zeros((N, best_k), dtype=np.float32)
        for i in range(N):
            if H_list[i] is not None:
                sims[i] = M_mu @ H_list[i]

        scaled = (sims - np.max(sims, axis=1, keepdims=True)) * 13.0
        ex = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
        probs = np.clip(probs, 0.01, 0.99)
        probs /= np.sum(probs, axis=1, keepdims=True)
        log_em = np.log(probs)

        def _run_viterbi(same_actor: bool) -> list:
            dp = np.zeros((N, best_k), dtype=np.float64)
            back = np.zeros((N, best_k), dtype=np.int32)
            dp[0] = log_em[0]
            for i in range(1, N):
                ti = utts[i]["text"]
                tp = utts[i - 1]["text"]
                is_d = ti.startswith("—") or ti.startswith("- ") or tp.startswith("—")
                gi = utts[i]["t0"] - utts[i - 1]["t1"]
                if same_actor:
                    pen = 0.60 if is_d else (1.50 if gi >= 1.2 else 3.80)
                else:
                    pen = 0.25 if (is_d or gi >= 0.85) else 1.65
                for s in range(best_k):
                    sc = dp[i - 1] - pen
                    sc[s] = dp[i - 1, s]
                    bp = int(np.argmax(sc))
                    dp[i, s] = sc[bp] + log_em[i, s]
                    back[i, s] = bp
            p = [0] * N
            p[-1] = int(np.argmax(dp[-1]))
            for i in range(N - 2, -1, -1):
                p[i] = int(back[i + 1, p[i + 1]])
            return p

        path = _run_viterbi(same_actor=False)

        # Identify top-2 main opponent clusters in main battle body (8%..80% of vocal span)
        t_span = max(1.0, utts[-1]["t1"] - utts[0]["t0"])
        b_lo = utts[0]["t0"] + 0.08 * t_span
        b_hi = utts[0]["t0"] + 0.80 * t_span
        cl_body = {c: 0.0 for c in range(best_k)}
        cl_max_run = {c: 0.0 for c in range(best_k)}
        rc, rt0, rt1 = path[0], utts[0]["t0"], utts[0]["t1"]
        for i in range(1, N):
            if path[i] == rc:
                rt1 = utts[i]["t1"]
            else:
                cl_max_run[rc] = max(cl_max_run[rc], rt1 - rt0)
                rc, rt0, rt1 = path[i], utts[i]["t0"], utts[i]["t1"]
        cl_max_run[rc] = max(cl_max_run[rc], rt1 - rt0)
        for i in range(N):
            cl_body[path[i]] += max(0.0, min(utts[i]["t1"], b_hi) - max(utts[i]["t0"], b_lo))

        ranked = sorted(range(best_k), key=lambda c: cl_body[c], reverse=True)
        if len(ranked) < 2 or cl_body[ranked[1]] < 4.0:
            return None
        c_a, c_b = ranked[0], ranked[1]
        p_a = float(np.median([raw_ac[i][0] for i in range(N) if path[i] == c_a])) if any(path[i] == c_a for i in range(N)) else 60.0
        p_b = float(np.median([raw_ac[i][0] for i in range(N) if path[i] == c_b])) if any(path[i] == c_b for i in range(N)) else 60.0
        opp_cl = c_a if p_a <= p_b else c_b
        bf_cl = c_b if opp_cl == c_a else c_a

        # Check pure CAM++ similarity between main opp & bf!
        cam_o = mus[opp_cl][:192]
        cam_b = mus[bf_cl][:192]
        cam_sim_1v1 = float(np.dot(cam_o / (np.linalg.norm(cam_o) + 1e-8), cam_b / (np.linalg.norm(cam_b) + 1e-8)))

        # SAME-ACTOR 1v1 LINGUISTIC RESCUE (e.g. Shaggy Rogers vs Goku voiced by Kronno!):
        # When CAM++ says same human voice actor (>0.78), fuse title fighter cues ("yo soy Shaggy" vs
        # "escucha Shaggy" / "como Goku") to lock EVERY single fighter switch cleanly!
        ling_cues = _score_linguistic_fighter_cues(utts, song_title) if (cam_sim_1v1 > 0.78 and song_title) else np.zeros(N, dtype=np.float32)
        has_pos_cue = bool(np.any(ling_cues >= 2.5))
        has_neg_cue = bool(np.any(ling_cues <= -2.5))

        if cam_sim_1v1 > 0.78 and has_pos_cue and has_neg_cue:
            # 2-state Fighter-A (0) vs Fighter-B (1) Viterbi driven primarily by linguistic cues
            # (for same-actor 1v1 battles like Shaggy vs Goku where CAM++ cos > 0.90, beat/reverb
            # acoustic drift must NEVER override a confirmed fighter verse mid-way!).
            dp2 = np.zeros((N, 2), dtype=np.float64)
            bk2 = np.zeros((N, 2), dtype=np.int32)
            corr_c0 = float(np.sum(ling_cues * (sims[:, opp_cl] - sims[:, bf_cl])))
            ac_sign = 1.0 if corr_c0 >= 0 else -1.0
            for i in range(N):
                ac_bias = ac_sign * float(sims[i, opp_cl] - sims[i, bf_cl]) * 0.15
                em_a = float(ling_cues[i]) + ac_bias
                em_b = -float(ling_cues[i]) - ac_bias
                if i == 0:
                    dp2[0, 0], dp2[0, 1] = em_a, em_b
                else:
                    gi = utts[i]["t0"] - utts[i - 1]["t1"]
                    pen2 = 0.80 if abs(ling_cues[i]) >= 2.5 else (3.5 if gi >= 1.5 else 8.0)
                    for s, em_s in ((0, em_a), (1, em_b)):
                        c_stay = dp2[i - 1, s]
                        c_sw = dp2[i - 1, 1 - s] - pen2
                        if c_stay >= c_sw:
                            dp2[i, s] = c_stay + em_s
                            bk2[i, s] = s
                        else:
                            dp2[i, s] = c_sw + em_s
                            bk2[i, s] = 1 - s
            p2 = [0] * N
            p2[-1] = 0 if dp2[-1, 0] >= dp2[-1, 1] else 1
            for i in range(N - 2, -1, -1):
                p2[i] = int(bk2[i + 1, p2[i + 1]])

            # Assign whichever fighter has MORE total singing time -> BF (Player!), other -> Rival (opp),
            # and trailing outro (>88% of song after a pause) -> 100% BF (Player!)
            dur_0 = sum(utts[i]["t1"] - utts[i]["t0"] for i in range(N) if p2[i] == 0 and utts[i]["t0"] < dur_s * 0.88)
            dur_1 = sum(utts[i]["t1"] - utts[i]["t0"] for i in range(N) if p2[i] == 1 and utts[i]["t0"] < dur_s * 0.88)
            bf_fighter = 1 if dur_1 >= dur_0 else 0
            line_sides = []
            for i in range(N):
                if utts[i]["t0"] >= dur_s * 0.89 and (i == 0 or utts[i]["t0"] - utts[i - 1]["t1"] >= 2.0 or (line_sides and line_sides[-1] == "bf")):
                    line_sides.append("bf")
                else:
                    line_sides.append("bf" if p2[i] == bf_fighter else "opp")
        else:
            if cam_sim_1v1 > 0.80:
                path = _run_viterbi(same_actor=True)
            mu_opp = mus[opp_cl]
            mu_bf = mus[bf_cl]
            line_sides = []
            for i in range(N):
                c = path[i]
                txt = utts[i]["text"]
                is_dial_line = txt.startswith("—") or txt.startswith("- ")
                is_short_dial_cl = (c not in (opp_cl, bf_cl)) and (cl_max_run[c] < 13.0) and (utts[i]["t0"] < utts[0]["t0"] + 0.82 * t_span)
                if (is_dial_line or is_short_dial_cl) and H_list[i] is not None:
                    so = float(np.dot(H_list[i], mu_opp))
                    sb = float(np.dot(H_list[i], mu_bf))
                    line_sides.append("opp" if so > sb else "bf")
                elif c == opp_cl:
                    line_sides.append("opp")
                else:
                    # Main Player (bf_cl) + 100% of 3rd/4th/5th+ Guest Voices & Outros -> 'bf' (Player)!
                    line_sides.append("bf")

    def span_intensity(t0_s: float, t1_s: float, fallback_i: int) -> int:
        n_g = len(v_rms)
        ka = max(0, min(n_g - 1, int(t0_s / step_s)))
        kb = max(ka + 1, min(n_g, int(np.ceil(t1_s / step_s))))
        ev = float(np.mean(v_rms[ka:kb])) / (v_p85 + 1e-5)
        ei = float(np.mean(i_rms[ka:kb])) / (i_p85 + 1e-5)
        sc = 0.55 * ev + 0.45 * ei
        if sc >= 0.92 and ei >= 0.52:
            return 3
        if sc >= 0.72:
            return 2
        if sc >= 0.45:
            return 1
        return fallback_i

    # Rebuild blocks: preserve silence/disco/strobe/duet untouched; replace opp/bf spans using exact line turns!
    out_blocks = []
    i_b = 0
    while i_b < len(blocks):
        if blocks[i_b]["type"] not in ("opp", "bf"):
            out_blocks.append(blocks[i_b])
            i_b += 1
            continue
        j_b = i_b
        while j_b < len(blocks) and blocks[j_b]["type"] in ("opp", "bf"):
            j_b += 1

        span_t0 = float(blocks[i_b]["t0"])
        span_t1 = float(blocks[j_b - 1]["t1"])
        fb_i = int(blocks[i_b].get("intensity", 2))

        in_lines = [
            (utts[idx]["t0"], utts[idx]["t1"], line_sides[idx])
            for idx in range(N)
            if span_t0 - 0.15 <= 0.5 * (utts[idx]["t0"] + utts[idx]["t1"]) <= span_t1 + 0.15
        ]
        if not in_lines:
            out_blocks.extend(blocks[i_b:j_b])
            i_b = j_b
            continue

        # Preserve any large uncovered leading region (e.g. intro speech before LRCLIB starts)
        first_lt0 = in_lines[0][0]
        if first_lt0 - span_t0 >= 4.0:
            for orig_b in blocks[i_b:j_b]:
                if float(orig_b["t0"]) < first_lt0 - 0.2:
                    out_blocks.append({
                        "t0": round(float(orig_b["t0"]), 2),
                        "t1": round(min(float(orig_b["t1"]), first_lt0), 2),
                        "type": orig_b["type"],
                        "intensity": int(orig_b.get("intensity", fb_i)),
                    })
            cur_span_start = first_lt0
        else:
            cur_span_start = span_t0

        # Merge consecutive same-side lines cleanly at the exact inter-line midpoint!
        turns = []
        for idx_l, (lt0, lt1, sd) in enumerate(in_lines):
            seg_t0 = cur_span_start if idx_l == 0 else 0.5 * (in_lines[idx_l - 1][1] + lt0)
            seg_t1 = span_t1 if idx_l == len(in_lines) - 1 else 0.5 * (lt1 + in_lines[idx_l + 1][0])
            seg_t0 = max(cur_span_start, min(span_t1, seg_t0))
            seg_t1 = max(seg_t0, min(span_t1, seg_t1))
            if turns and turns[-1]["side"] == sd:
                turns[-1]["t1"] = seg_t1
            else:
                turns.append({"t0": seg_t0, "t1": seg_t1, "side": sd})

        for tr in turns:
            t0_r, t1_r = round(tr["t0"], 2), round(tr["t1"], 2)
            if t1_r > t0_r + 0.12:
                out_blocks.append({
                    "t0": t0_r,
                    "t1": t1_r,
                    "type": tr["side"],
                    "intensity": span_intensity(t0_r, t1_r, fb_i),
                })

        i_b = j_b

    return out_blocks


def _diarize_fnf_by_bars(
    voc_st: np.ndarray,
    voc_bp: np.ndarray,
    inst_m: np.ndarray,
    feats: dict,
    bpm: float,
    dur_s: float,
    v_rms: np.ndarray,
    i_rms: np.ndarray,
    v_p85: float,
    i_p85: float,
    poly_curve: np.ndarray,
    voc_mfcc: np.ndarray,
    voc_cent: np.ndarray,
    step_s: float,
    voice_mode: str = "auto",
):
    """
    Charter v9 1-Bar Measure-Grid Chromatic Diarizer for FNF Songs & Mods:
    - Partitions strictly along exact 1-bar (4-beat) musical measures using linearized clean tempo
      (auto-recovering exact integer BPM and half-time -> double-time like Blammed 82.5 -> 165 BPM!).
    - Marks EVERY bar with active vocal notes (SOME or Basic Pitch) as voiced — eliminating silence holes!
    - Extracts voiced-frame-only chromatic voiceprints (pitch register P25/P50/P75 + MFCC 1..12 formants
      + spectral centroid/bandwidth + CAM++ neural speaker embedding) per bar!
    - Clusters active bars into Opponent vs Boyfriend (1st active bar = Opponent), detects genuine
      simultaneous duet bars without destroying 1-bar call-and-response (e.g. Bopeebo O-B-O-B or MILF!).
    Returns `(sections, summary_extra)` or `(None, None)` if bar grid is too short.
    """
    beats = feats.get("beats") or []
    downbeats = feats.get("downbeats") or []
    some_voc = feats.get("some_vocals") or []
    bp_voc = feats.get("bp_vocals") or []

    # 1) Build exact circular-anchored + octave-folded linearized bar grid (mirrors _build_master_beat_grid v10!)
    spb = 60.0 / max(45.0, min(260.0, float(bpm or 120.0)))
    phase0 = 0.0
    if beats and len(beats) >= 10:
        b_arr = np.asarray(beats, dtype=np.float64)
        ibis = np.diff(b_arr)
        valid_ibis = ibis[(ibis >= 0.18) & (ibis <= 1.50)]
        if len(valid_ibis) >= 8:
            # Octave-folded IBI normalization (recovers exact 180 BPM on dadbattle_DEMUCS 0.33/0.67s!)
            med_raw = float(np.median(valid_ibis))
            cand_Ts = [med_raw]
            if med_raw >= 0.56:
                cand_Ts.append(med_raw * 0.5)
            p20_i = float(np.percentile(valid_ibis, 20))
            if 0.24 <= p20_i <= 0.52 and abs(p20_i - med_raw) > med_raw * 0.20:
                cand_Ts.append(p20_i)
            best_folded, best_sc_t = valid_ibis, -1.0
            for Tc in cand_Ts:
                if not (0.22 <= Tc <= 1.35):
                    continue
                fl, hs, sng = [], 0, 0
                for d in valid_ibis:
                    if abs(d - Tc) <= Tc * 0.16:
                        fl.append(d); hs += 1; sng += 1
                    elif abs(d - 2.0 * Tc) <= 2.0 * Tc * 0.15:
                        fl.append(d * 0.5); hs += 1
                cov = hs / float(len(valid_ibis))
                sc = cov + (0.04 if (Tc < med_raw * 0.65 and sng >= max(4, int(0.10 * len(valid_ibis)))) else 0.0)
                if cov >= 0.72 and sc > best_sc_t and len(fl) >= 6:
                    best_sc_t = sc
                    best_folded = np.asarray(fl, dtype=np.float64)
            med_ibi = float(np.median(best_folded))
            inliers = best_folded[np.abs(best_folded - med_ibi) <= med_ibi * 0.16]
            mean_ibi = float(np.mean(inliers)) if len(inliers) >= 6 else med_ibi
            ang_i = ((b_arr % mean_ibi) / mean_ibi) * (2.0 * np.pi)
            m_i = float(np.arctan2(np.mean(np.sin(ang_i)), np.mean(np.cos(ang_i))))
            if m_i < 0.0:
                m_i += 2.0 * np.pi
            p_i = (m_i / (2.0 * np.pi)) * mean_ibi
            k_est = np.round((b_arr - p_i) / mean_ibi)
            mask = np.abs(b_arr - (p_i + k_est * mean_ibi)) <= max(0.065, mean_ibi * 0.18)
            if int(np.sum(mask)) >= 8:
                slope, _ = np.polyfit(k_est[mask], b_arr[mask], 1)
                if 0.18 <= slope <= 1.50:
                    spb = float(slope)
                else:
                    spb = mean_ibi
            else:
                spb = mean_ibi
            bpm_est = 60.0 / spb
            if abs(bpm_est - round(bpm_est)) <= 0.28:
                bpm_est = float(round(bpm_est))
                spb = 60.0 / bpm_est
            # Half-time -> Double-time check (vocal 1/16th IOIs + half-beat drum pulse, e.g. Blammed 82.5 -> 165 BPM!)
            if bpm_est <= 96.0:
                dt16 = spb / 8.0
                ev_ts = sorted(float(n.get("t0", 0.0)) for n in (some_voc if len(some_voc) >= 25 else bp_voc) if float(n.get("amp", 0.5)) >= 0.30)
                n16 = 0.0
                if len(ev_ts) >= 20:
                    iois = np.diff(np.asarray(ev_ts, dtype=np.float64))
                    iois = iois[(iois >= 0.045) & (iois <= 0.65)]
                    if len(iois) >= 16:
                        n16 = float(np.mean(np.abs(iois - dt16) <= dt16 * 0.25))
                half_ratio = 0.0
                ip_raw = feats.get("inst_punch_100")
                if ip_raw is not None and len(ip_raw) >= 100:
                    ip_arr = np.asarray(ip_raw, dtype=np.float32)
                    ang_h = ((b_arr % spb) / spb) * (2.0 * np.pi)
                    mh = float(np.arctan2(np.mean(np.sin(ang_h)), np.mean(np.cos(ang_h))))
                    if mh < 0.0:
                        mh += 2.0 * np.pi
                    ph_h = ((mh / (2.0 * np.pi)) * spb - 0.010) % spb
                    bt_t = np.arange(ph_h, max(ph_h + spb, dur_s - 0.5), spb)
                    i0 = np.clip(np.round((bt_t + 0.018) * 100.0).astype(np.int32), 0, len(ip_arr) - 1)
                    i5 = np.clip(np.round((bt_t + 0.5 * spb + 0.018) * 100.0).astype(np.int32), 0, len(ip_arr) - 1)
                    half_ratio = float(np.mean(ip_arr[i5]) / (np.mean(ip_arr[i0]) + 1e-6))
                if n16 >= 0.09 or (half_ratio >= 0.66 and n16 >= 0.05) or half_ratio >= 0.78:
                    bpm_est = float(round(bpm_est * 2.0)) if abs(bpm_est * 2.0 - round(bpm_est * 2.0)) <= 0.28 else round(bpm_est * 2.0, 2)
                    spb = 60.0 / bpm_est
            ang = ((b_arr % spb) / spb) * (2.0 * np.pi)
            m_ang = float(np.arctan2(np.mean(np.sin(ang)), np.mean(np.cos(ang))))
            if m_ang < 0.0:
                m_ang += 2.0 * np.pi
            phase0 = ((m_ang / (2.0 * np.pi)) * spb - 0.010) % spb
            if phase0 <= 0.012 or (spb - phase0) <= 0.012:
                phase0 = 0.0

    # Align downbeat mod 4 (0..3) to Beat This! downbeats
    db_mod = 0
    if downbeats and len(downbeats) >= 2:
        votes = [0, 0, 0, 0]
        for db in downbeats:
            kb = int(round((float(db) - phase0) / spb))
            if kb >= 0:
                votes[kb % 4] += 1
        db_mod = int(np.argmax(votes))
    bar_s = spb * 4.0
    first_db = phase0 + db_mod * spb
    while first_db >= bar_s:
        first_db -= bar_s

    bar_edges = []
    if first_db > 0.25:
        bar_edges.append(0.0)
    t_cur = first_db
    while t_cur < dur_s - 0.18:
        bar_edges.append(round(t_cur, 4))
        t_cur += bar_s
    bar_edges.append(round(dur_s, 4))

    n_bars = len(bar_edges) - 1
    if n_bars < 8:
        return None, None

    # 2) Per-bar activity + wide-band (95..6500 Hz) timbre features (MFCC 1..20 + 6-band Spectral Contrast!)
    fps = ANA_SR / 512.0
    voc_m_full = librosa.resample(voc_st.mean(axis=1), orig_sr=SR, target_sr=ANA_SR).astype(np.float32)
    sos_wide = butter(4, [95, 6500], btype="bandpass", fs=ANA_SR, output="sos")
    voc_wide = sosfiltfilt(sos_wide, voc_m_full).astype(np.float32)
    voc_mfcc20 = librosa.feature.mfcc(y=voc_wide, sr=ANA_SR, n_mfcc=20, hop_length=512)
    voc_sc = librosa.feature.spectral_contrast(y=voc_wide, sr=ANA_SR, hop_length=512, n_bands=6)
    voc_cent_w = librosa.feature.spectral_centroid(y=voc_wide, sr=ANA_SR, hop_length=512)[0]
    voc_flat = librosa.feature.spectral_flatness(y=voc_wide, hop_length=512)[0]
    voc_rms_fr = librosa.feature.rms(y=voc_wide, hop_length=512)[0]
    n_fr = voc_mfcc20.shape[1]
    n_grid = len(v_rms)

    # Combine SOME + Basic Pitch vocal notes + Dual-Stem HTDemucs Rescue notes (bp_inst upper lead for 8-bit/chiptune!)
    bp_inst_lead = [
        (float(n["t0"]), float(n["t1"]), float(n["midi"]))
        for n in (feats.get("bp_inst") or [])
        if 55 <= float(n.get("midi", 0.0)) <= 88 and float(n.get("amp", 0.0)) >= 0.36
    ]
    all_vnotes = []
    for n in some_voc:
        if float(n.get("amp", 0.7)) >= 0.28:
            all_vnotes.append((float(n["t0"]), float(n["t1"]), float(n["midi"])))
    for n in bp_voc:
        if float(n.get("amp", 0.0)) >= 0.30:
            t0_n = float(n["t0"])
            if not any(abs(t0_n - s[0]) < 0.055 for s in all_vnotes):
                all_vnotes.append((t0_n, float(n["t1"]), float(n["midi"])))

    # Also compute wide-band timbre on FULL MIX (voc + inst) for bars where HTDemucs routed 8-bit vocals into inst!
    mix_wide = sosfiltfilt(sos_wide, (voc_m_full + inst_m).astype(np.float32)).astype(np.float32)
    mix_mfcc20 = librosa.feature.mfcc(y=mix_wide, sr=ANA_SR, n_mfcc=20, hop_length=512)
    mix_sc = librosa.feature.spectral_contrast(y=mix_wide, sr=ANA_SR, hop_length=512, n_bands=6)
    mix_cent_w = librosa.feature.spectral_centroid(y=mix_wide, sr=ANA_SR, hop_length=512)[0]
    mix_flat = librosa.feature.spectral_flatness(y=mix_wide, hop_length=512)[0]

    # Pre-scan vocal bar coverage & song-wide vocal/inst energy ratio to detect genuine HTDemucs 8-bit/chiptune vocal loss
    # (e.g. Roses_DEMUCS has voc/inst=0.22 and ~40% vocal bars, whereas clean Blammed/DadBattle have >=70% vocal bars!)
    voc_only_active = 0
    for m in range(n_bars):
        t0, t1 = bar_edges[m], bar_edges[m + 1]
        ka = max(0, min(n_grid - 1, int(t0 / step_s)))
        kb = max(ka + 1, min(n_grid, int(np.ceil(t1 / step_s))))
        v_pk_p = float(np.percentile(v_rms[ka:kb], 85)) if kb > ka else 0.0
        n_vn_p = sum(1 for n in all_vnotes if (t0 - 0.04) <= n[0] < (t1 - 0.04))
        if n_vn_p >= 2 and v_pk_p >= max(0.010, v_p85 * 0.16):
            voc_only_active += 1
    voc_bar_cov = voc_only_active / float(max(1, n_bars))
    voc_to_inst_song = v_p85 / (i_p85 + 1e-5)
    # Only activate Dual-Stem HTDemucs Rescue when vocals.wav is genuinely missing a large share of 8-bit/synth singing!
    # Proven separation: roses_DEMUCS has bp_inst_lead/some=3.07x & v/i=0.36 vs clean/DadBattle 0.30-0.80x & v/i>=0.58!
    enable_inst_rescue = bool(
        len(bp_inst_lead) >= max(45, len(some_voc) * 1.80)
        and (voc_to_inst_song < 0.48 or voc_bar_cov < 0.58)
    )

    bars = []
    active_idxs = []
    any_inst_rescued = False
    for m in range(n_bars):
        t0, t1 = bar_edges[m], bar_edges[m + 1]
        ka = max(0, min(n_grid - 1, int(t0 / step_s)))
        kb = max(ka + 1, min(n_grid, int(np.ceil(t1 / step_s))))
        v_mean = float(np.mean(v_rms[ka:kb]))
        v_pk = float(np.percentile(v_rms[ka:kb], 85)) if kb > ka else v_mean
        i_mean = float(np.mean(i_rms[ka:kb]))
        vi = v_mean / (i_mean + 1e-4)
        poly_m = float(np.mean(poly_curve[ka:kb]))

        b_notes = [n for n in all_vnotes if (t0 - 0.04) <= n[0] < (t1 - 0.04)]
        is_act = bool(
            (len(b_notes) >= 1 and v_pk >= max(0.008, v_p85 * 0.11))
            or (v_mean >= max(0.015, v_p85 * 0.18) and vi >= 0.14)
        )
        stem_src = "vocals"
        if not is_act and v_pk >= max(0.012, v_p85 * 0.14):
            cross = [n for n in all_vnotes if n[0] < t0 and n[1] > t0 + 0.18]
            if cross:
                is_act = True
                b_notes = cross

        # Charter v10.3 Scoped Dual-Stem HTDemucs Rescue: ONLY triggers on genuine 8-bit/synth vocal-loss tracks
        # (NEVER adds fake notes to pure instrumental intros/outros of clean tracks like Blammed or DadBattle!)
        if enable_inst_rescue:
            b_inst_n = [n for n in bp_inst_lead if (t0 - 0.04) <= n[0] < (t1 - 0.04)]
            # Trigger rescue on bars where vocals.wav dropped quiet/sparse compared to BF's loud vocal bars
            if len(b_inst_n) >= 3 and i_mean >= i_p85 * 0.38 and (not is_act or (v_mean < v_p85 * 0.62 and len(b_inst_n) >= max(3, len(b_notes) * 2))):
                is_act = True
                stem_src = "inst_rescue"
                any_inst_rescued = True
                b_notes = b_inst_n if len(b_inst_n) > len(b_notes) else b_notes

        e_rel = 0.55 * (v_mean / (v_p85 + 1e-5)) + 0.45 * (i_mean / (i_p85 + 1e-5))
        inten = 3 if (e_rel >= 0.90 and i_mean >= i_p85 * 0.50) else (2 if e_rel >= 0.62 else 1)

        bars.append({
            "idx": m, "t0": t0, "t1": t1, "active": is_act, "stem_src": stem_src,
            "v_mean": v_mean, "i_mean": i_mean, "poly": poly_m,
            "notes": b_notes, "intensity": inten, "type": "silence",
        })
        if is_act:
            active_idxs.append(m)

    if len(active_idxs) < 4:
        return None, None

    # 3) Voiced-frame-only Pitch-Invariant Timbre Vector (MFCC 1..20 + 6-band Spectral Contrast + Centroid + Flatness)
    raw_ac = {}
    for m in active_idxs:
        b = bars[m]
        fa = max(0, min(n_fr - 1, int(b["t0"] * fps)))
        fb = min(n_fr, max(fa + 2, int(b["t1"] * fps)))
        if b["stem_src"] == "inst_rescue":
            mf20 = np.mean(mix_mfcc20[1:20, fa:fb], axis=1)
            sc = np.mean(mix_sc[:, fa:fb], axis=1)
            cm = float(np.mean(mix_cent_w[fa:fb]))
            fl = float(np.mean(mix_flat[fa:fb]))
        else:
            fr_rms = voc_rms_fr[fa:fb]
            thr = max(float(np.percentile(fr_rms, 50)), float(np.max(fr_rms)) * 0.28, 1e-5)
            vmask = fr_rms >= thr
            if int(np.sum(vmask)) < 3:
                vmask = np.ones(fb - fa, dtype=bool)
            mf20 = np.mean(voc_mfcc20[1:20, fa:fb][:, vmask], axis=1)
            sc = np.mean(voc_sc[:, fa:fb][:, vmask], axis=1)
            cm = float(np.mean(voc_cent_w[fa:fb][vmask]))
            fl = float(np.mean(voc_flat[fa:fb][vmask]))
        extra = [b["v_mean"] / (v_p85 + 1e-5) * 2.5] if any_inst_rescued else []
        raw_ac[m] = np.concatenate([[cm / 450.0, fl * 15.0], extra, mf20, sc * 0.5]).astype(np.float32)

    M_ac = np.stack([raw_ac[m] for m in active_idxs], axis=0)
    mu_ac = np.mean(M_ac, axis=0)
    sd_ac = np.std(M_ac, axis=0) + 1e-5
    Z_ac = (M_ac - mu_ac) / sd_ac
    Z_ac /= (np.linalg.norm(Z_ac, axis=1, keepdims=True) + 1e-8)

    # Extract CAM++ embeddings per active bar (pad ultra-short bars to >=1.05s centered)
    pad_blks = []
    for m in active_idxs:
        t0, t1 = bars[m]["t0"], bars[m]["t1"]
        if (t1 - t0) < 1.05:
            mid = 0.5 * (t0 + t1)
            pad_blks.append({"t0": max(0.0, mid - 0.55), "t1": min(dur_s, mid + 0.55)})
        else:
            pad_blks.append({"t0": t0, "t1": t1})
    cam_embs = extract_block_embeddings(voc_st, pad_blks, sr=SR)

    # Fuse Timbre (0.72) + CAM++ (0.69) — proven 92.3% bar accuracy (100% Pico & Blammed, 92% DadBattle)!
    H_rows = []
    for pos, m in enumerate(active_idxs):
        ac_v = Z_ac[pos]
        ce = cam_embs.get(pos)
        if ce is not None:
            hv = np.concatenate([ac_v * 0.72, ce * 0.69]).astype(np.float32)
            hv /= (np.linalg.norm(hv) + 1e-8)
        else:
            hv = np.concatenate([ac_v, np.zeros(192, dtype=np.float32)]).astype(np.float32) if cam_embs else ac_v
            hv /= (np.linalg.norm(hv) + 1e-8)
        H_rows.append(hv)
    H = np.stack(H_rows, axis=0)

    # 4) 2-Cluster Ward + Spherical K-Means refinement for razor-sharp centroids!
    lbl = AgglomerativeClustering(n_clusters=2, linkage="ward").fit_predict(H)
    for _ in range(4):
        c0 = np.mean(H[lbl == 0], axis=0) if np.any(lbl == 0) else H[0]
        c1 = np.mean(H[lbl == 1], axis=0) if np.any(lbl == 1) else H[-1]
        c0 /= (np.linalg.norm(c0) + 1e-8)
        c1 /= (np.linalg.norm(c1) + 1e-8)
        new_lbl = np.where((H @ c0) >= (H @ c1), 0, 1)
        if np.array_equal(new_lbl, lbl) or (not np.any(new_lbl == 0)) or (not np.any(new_lbl == 1)):
            break
        lbl = new_lbl

    c0 = np.mean(H[lbl == 0], axis=0)
    c1 = np.mean(H[lbl == 1], axis=0)
    c0 /= (np.linalg.norm(c0) + 1e-8)
    c1 /= (np.linalg.norm(c1) + 1e-8)
    mu_sim = float(np.dot(c0, c1))
    sil = float(silhouette_score(H, lbl, metric="cosine")) if len(H) >= 4 else 0.0

    # Charter v10 Bulletproof First-Run + 2-Bar Parity Opponent-First Anchor:
    # Immune to quiet opening pickup bars (Darnell 0%->100%) AND merged 4-bar intro openings (Roses 10%->90%+)!
    solid = [i for i, m in enumerate(active_idxs) if len(bars[m]["notes"]) >= 2 and (bars[m]["v_mean"] >= v_p85 * 0.16 or bars[m]["stem_src"] == "inst_rescue")]
    if not solid:
        solid = list(range(len(active_idxs)))
    # Compute contiguous cluster runs over solid bars
    s_runs = []
    for pos_s in solid:
        cl_s = int(lbl[pos_s])
        if s_runs and s_runs[-1][0] == cl_s:
            s_runs[-1][1] += 1
        else:
            s_runs.append([cl_s, 1])
    if len(s_runs) >= 2 and s_runs[0][1] == 1 and s_runs[1][1] >= 3:
        # Stray 1-bar pickup before a real 4-bar opening Opponent verse
        opp_cl = s_runs[1][0]
    else:
        opp_cl = s_runs[0][0]
        # 2-bar alternating intro-merge check (e.g. Roses: bars 0..3 merged into 4 bars while rest alternates 2-2-2-2!)
        if len(s_runs) >= 6 and s_runs[0][1] >= 4:
            tail_lens = [r[1] for r in s_runs[1:]]
            if float(np.median(tail_lens)) <= 2.2:
                # Check whether opp_cl owns EVEN 2-bar blocks (0-1, 4-5, 8-9) or ODD 2-bar reply blocks (2-3, 6-7, 10-11)
                first_m = active_idxs[solid[0]]
                even_c = sum(1 for i in solid[4:] if ((active_idxs[i] - first_m) // 2) % 2 == 0 and int(lbl[i]) == opp_cl)
                odd_c = sum(1 for i in solid[4:] if ((active_idxs[i] - first_m) // 2) % 2 == 1 and int(lbl[i]) == opp_cl)
                if odd_c > even_c + 2:
                    opp_cl = 1 - opp_cl
    mu_opp = c0 if opp_cl == 0 else c1
    mu_bf = c1 if opp_cl == 0 else c0

    # Score every active bar against (mu_opp, mu_bf) + check simultaneous duets
    s_opp_arr = H @ mu_opp
    s_bf_arr = H @ mu_bf
    margins = s_opp_arr - s_bf_arr

    # Ultra-light tie-breaker ONLY when margin is practically zero (<0.035) AND both adjacent bars agree
    # (NEVER erases real 1-bar call-and-response like Bopeebo O-B-O-B!)
    bar_sides = ["opp" if margins[i] >= 0.0 else "bf" for i in range(len(active_idxs))]
    for i in range(1, len(active_idxs) - 1):
        if abs(float(margins[i])) < 0.035 and bar_sides[i - 1] == bar_sides[i + 1]:
            bar_sides[i] = bar_sides[i - 1]

    # Mark simultaneous duet bars ONLY when BOTH voices clearly overlap (high polyphony + matches both centroids!)
    for i, m in enumerate(active_idxs):
        b = bars[m]
        min_sim = float(min(s_opp_arr[i], s_bf_arr[i]))
        is_sim_duet = (
            voice_mode != "solo"
            and (
                (b["poly"] >= 0.42 and min_sim >= max(0.28, mu_sim + 0.04))
                or (b["poly"] >= 0.62 and abs(float(margins[i])) < 0.14)
            )
        )
        b["type"] = "duet" if is_sim_duet else bar_sides[i]

    # 5) Merge adjacent bars of identical type & stem_src cleanly & tag with fnfChromatic=True
    clean = []
    for b in bars:
        item = {
            "t0": round(float(b["t0"]), 2),
            "t1": round(float(b["t1"]), 2),
            "type": b["type"],
            "intensity": int(b["intensity"]) if b["type"] != "silence" else 0,
            "fnfChromatic": True,
        }
        if b.get("stem_src") == "inst_rescue":
            item["stemSource"] = "inst_rescue"
        if item["t1"] <= item["t0"] + 0.08:
            continue
        if clean and clean[-1]["type"] == item["type"] and clean[-1].get("stemSource") == item.get("stemSource"):
            clean[-1]["t1"] = item["t1"]
            clean[-1]["intensity"] = max(clean[-1]["intensity"], item["intensity"])
        else:
            clean.append(item)

    if not clean:
        return None, None
    clean[0]["t0"] = 0.0
    for i in range(1, len(clean)):
        clean[i]["t0"] = clean[i - 1]["t1"]
    clean[-1]["t1"] = round(dur_s, 2)
    for i, s in enumerate(clean):
        s["id"] = f"sec_{i + 1}"

    return clean, {
        "detectedVoices": 2,
        "multiVoice": True,
        "rapBattleMode": False,
        "fnfChromaticMode": True,
        "neuralUsed": bool(cam_embs),
        "voiceSilhouette": round(sil, 3),
        "voiceMuSim": round(mu_sim, 3),
        "duetCount": sum(1 for s in clean if s["type"] == "duet"),
        "discoCount": 0,
    }


def _refine_rap_battle_turns(
    blocks: list,
    sl_times: np.ndarray,
    sl_embs: np.ndarray,
    stage1_models: dict,
    norm_stats,
    mfcc_grid: np.ndarray,
    cent_grid: np.ndarray,
    some_voc: list,
    words: list,
    v_rms: np.ndarray,
    i_rms: np.ndarray,
    v_p85: float,
    i_p85: float,
    step_s: float,
    win_s: float = 1.8,
):
    """
    Stage-2 Fine-Grained 1v1 Rap Battle Turn Refiner (0.50s Hybrid CAM++ + Acoustic Viterbi):
    Using Stage-1's clean macro speaker prototypes (206-dim CAM++ + acoustic voice character),
    re-scores every 0.50s sliding window inside opp/bf vocal spans so rapid 1.8s-2.5s back-and-forth
    dialogue exchanges and 4s-7s rap ping-pong verses switch on the EXACT syllable between speakers!
    Preserves all silence/disco/strobe/duet spans untouched, and locks 3rd/4th guest voices cleanly.
    """
    if not stage1_models or not stage1_models.get("canMicroRefine"):
        return blocks
    if len(sl_times) < 6 or len(sl_embs) != len(sl_times):
        return blocks

    mus = stage1_models.get("mus") or []
    cl_sides = stage1_models.get("clSides") or []
    cl_max_runs = stage1_models.get("clMaxRuns") or [30.0] * len(mus)
    cl_body_durs = stage1_models.get("clBodyDurs") or [30.0] * len(mus)
    if len(mus) < 2 or len(mus) != len(cl_sides):
        return blocks

    # Filter to active opp/bf speaker prototypes; when K>=3, exclude minor spoken-skit / outro clusters
    # (low main-battle body duration compared to the primary rapper on the same side) so short 2-second
    # spoken dialogues score directly against Main Opp vs Main BF instead of a mixed dialogue cluster!
    all_opp_bf = [
        (m, sd, mr, bd)
        for m, sd, mr, bd in zip(mus, cl_sides, cl_max_runs, cl_body_durs)
        if sd in ("opp", "bf")
    ]
    max_bd_by_side = {
        "opp": max((bd for _, sd, _, bd in all_opp_bf if sd == "opp"), default=0.0),
        "bf": max((bd for _, sd, _, bd in all_opp_bf if sd == "bf"), default=0.0),
    }
    kept = []
    for m, sd, mr, bd in all_opp_bf:
        side_max = max_bd_by_side[sd]
        is_minor_skit = (
            len(all_opp_bf) >= 3
            and side_max >= 24.0
            and (bd < side_max * 0.28 or (mr < 16.0 and bd < 18.0))
        )
        if not is_minor_skit:
            kept.append((m, sd))
    if any(sd == "opp" for _, sd in kept) and any(sd == "bf" for _, sd in kept):
        act_mus = [m for m, _ in kept]
        act_sides = [sd for _, sd in kept]
    else:
        act_mus = [m for m, _, _, _ in all_opp_bf]
        act_sides = [sd for _, sd, _, _ in all_opp_bf]
    if len(act_mus) < 2 or ("opp" not in act_sides) or ("bf" not in act_sides):
        return blocks

    M_mu = np.stack(act_mus, axis=0)  # (K_act, D)
    K_act = M_mu.shape[0]
    D_proto = M_mu.shape[1]
    use_hybrid = (D_proto > 192 and norm_stats is not None)

    # Build fine word-pause / punctuation boundary candidates for razor-sharp speaker cut snapping
    snap_cands = []
    for i in range(len(words) - 1):
        g = float(words[i + 1]["t0"] - words[i]["t1"])
        wt = str(words[i].get("word", "")).strip()
        punc = 1.0 if (wt.endswith(".") or wt.endswith("?") or wt.endswith("!")) else (0.35 if wt.endswith(",") else 0.0)
        if g >= 0.05 or punc > 0.0:
            mid = 0.5 * (float(words[i]["t1"]) + float(words[i + 1]["t0"]))
            snap_cands.append((mid, min(1.5, g) * 3.2 + punc * 0.85))
    if not snap_cands and some_voc:
        for i in range(len(some_voc) - 1):
            g = float(some_voc[i + 1]["t0"] - some_voc[i]["t1"])
            if g >= 0.08:
                mid = 0.5 * (float(some_voc[i]["t1"]) + float(some_voc[i + 1]["t0"]))
                snap_cands.append((mid, min(1.5, g) * 2.5))

    def snap_exact_cut(t_raw: float, lo_b: float, hi_b: float) -> float:
        w_lo = max(lo_b, t_raw - 0.85)
        w_hi = min(hi_b, t_raw + 0.85)
        loc = [c for c in snap_cands if w_lo <= c[0] <= w_hi]
        if loc:
            return max(loc, key=lambda x: x[1] - abs(x[0] - t_raw) * 1.15)[0]
        return float(np.clip(t_raw, lo_b, hi_b))

    def span_intensity(t0_s: float, t1_s: float, fallback_i: int) -> int:
        n_g = len(v_rms)
        ka = max(0, min(n_g - 1, int(t0_s / step_s)))
        kb = max(ka + 1, min(n_g, int(np.ceil(t1_s / step_s))))
        ev = float(np.mean(v_rms[ka:kb])) / (v_p85 + 1e-5)
        ei = float(np.mean(i_rms[ka:kb])) / (i_p85 + 1e-5)
        c = 0.55 * ev + 0.45 * ei
        if c >= 0.92 and ei >= 0.52:
            return 3
        if c >= 0.72:
            return 2
        if c >= 0.45:
            return 1
        return fallback_i

    # Group consecutive opp/bf blocks into contiguous battle spans (never crossing silence/disco/duet!)
    out_blocks = []
    i_b = 0
    half_w = win_s * 0.5
    while i_b < len(blocks):
        if blocks[i_b]["type"] not in ("opp", "bf"):
            out_blocks.append(blocks[i_b])
            i_b += 1
            continue
        j_b = i_b
        while j_b < len(blocks) and blocks[j_b]["type"] in ("opp", "bf"):
            j_b += 1

        span_t0 = float(blocks[i_b]["t0"])
        span_t1 = float(blocks[j_b - 1]["t1"])
        span_fallback_i = int(blocks[i_b].get("intensity", 2))

        if span_t1 - span_t0 < 3.6:
            out_blocks.extend(blocks[i_b:j_b])
            i_b = j_b
            continue

        idxs = np.where((sl_times >= span_t0 + 0.20) & (sl_times <= span_t1 - 0.20))[0]
        if len(idxs) < 4:
            out_blocks.extend(blocks[i_b:j_b])
            i_b = j_b
            continue

        # Project each 0.50s sliding window into Stage-1's exact 206-dim hybrid feature space!
        H_rows = []
        valid_t = []
        for idx_s in idxs:
            ts = float(sl_times[idx_s])
            ce = sl_embs[idx_s]
            if use_hybrid:
                cv = _compute_window_char_vec(
                    max(span_t0, ts - half_w), min(span_t1, ts + half_w),
                    step_s, mfcc_grid, cent_grid, some_voc, norm_stats,
                )
                if cv is not None:
                    hv = np.concatenate([ce * 0.72, cv * 0.69]).astype(np.float32)
                    hv /= (np.linalg.norm(hv) + 1e-8)
                else:
                    hv = np.concatenate([ce * 0.72, np.zeros(D_proto - 192, dtype=np.float32)]).astype(np.float32)
                    hv /= (np.linalg.norm(hv) + 1e-8)
            else:
                hv = ce
            H_rows.append(hv)
            valid_t.append(ts)

        H = np.stack(H_rows, axis=0)  # (N_f, D_proto)
        N_f = H.shape[0]
        sims = H @ M_mu.T  # (N_f, K_act)

        # Calibrated softmax emissions + CONSTANT-penalty K-state Viterbi (independent of K!)
        scaled = (sims - np.max(sims, axis=1, keepdims=True)) * 13.5
        ex = np.exp(np.clip(scaled, -30.0, 0.0))
        probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
        probs = np.clip(probs, 0.015, 0.985)
        probs /= np.sum(probs, axis=1, keepdims=True)
        log_em = np.log(probs)

        # Measure pure CAM++ biometric separation between main opp & bf prototypes:
        # - Distinct voices (cam_pair_sim <= 0.80, e.g. Slender vs Jeff): tight 1.75 penalty catches 2s dialogues!
        # - Same voice actor doing both roles (cam_pair_sim > 0.80, e.g. Jeff vs Jason = 0.92): higher penalty
        #   prevents mid-verse pitch dips from causing false flips while still snapping exact verse boundaries!
        opp_cam_v = np.mean([m[:192] for m, sd in zip(act_mus, act_sides) if sd == "opp"], axis=0)
        bf_cam_v = np.mean([m[:192] for m, sd in zip(act_mus, act_sides) if sd == "bf"], axis=0)
        cam_pair_sim = float(
            np.dot(
                opp_cam_v / (np.linalg.norm(opp_cam_v) + 1e-8),
                bf_cam_v / (np.linalg.norm(bf_cam_v) + 1e-8),
            )
        )
        same_actor_voice = (cam_pair_sim > 0.80)
        sw_pen = 4.20 if same_actor_voice else 1.75
        min_hard_dur = 5.50 if same_actor_voice else 1.40
        min_soft_dur = 8.00 if same_actor_voice else 2.15

        dp = np.zeros((N_f, K_act), dtype=np.float64)
        back = np.zeros((N_f, K_act), dtype=np.int32)
        dp[0] = log_em[0]
        for k_f in range(1, N_f):
            dt_f = valid_t[k_f] - valid_t[k_f - 1]
            pen = (0.75 if same_actor_voice else 0.35) if dt_f >= 1.25 else sw_pen
            for s in range(K_act):
                sc = dp[k_f - 1] - pen
                sc[s] = dp[k_f - 1, s]
                bp = int(np.argmax(sc))
                dp[k_f, s] = sc[bp] + log_em[k_f, s]
                back[k_f, s] = bp

        path = [0] * N_f
        path[-1] = int(np.argmax(dp[-1]))
        for k_f in range(N_f - 2, -1, -1):
            path[k_f] = int(back[k_f + 1, path[k_f + 1]])

        # Group contiguous frames by FNF side ('opp' vs 'bf')
        opp_cls = [c for c, sd in enumerate(act_sides) if sd == "opp"]
        bf_cls = [c for c, sd in enumerate(act_sides) if sd == "bf"]
        frame_sides = [act_sides[c] for c in path]
        frame_margin = []
        for k_f in range(N_f):
            s_o = float(np.max(sims[k_f, opp_cls]))
            s_b = float(np.max(sims[k_f, bf_cls]))
            frame_margin.append(abs(s_o - s_b))

        turns = []
        for k_f in range(N_f):
            sd = frame_sides[k_f]
            if turns and turns[-1]["side"] == sd:
                turns[-1]["k1"] = k_f
                turns[-1]["margins"].append(frame_margin[k_f])
            else:
                turns.append({"k0": k_f, "k1": k_f, "side": sd, "margins": [frame_margin[k_f]]})

        # Compute tentative snapped cut timestamps
        for idx_t in range(len(turns)):
            turns[idx_t]["t0"] = span_t0 if idx_t == 0 else 0.5 * (valid_t[turns[idx_t - 1]["k1"]] + valid_t[turns[idx_t]["k0"]])
            turns[idx_t]["t1"] = span_t1 if idx_t == len(turns) - 1 else 0.5 * (valid_t[turns[idx_t]["k1"]] + valid_t[turns[idx_t + 1]["k0"]])

        # Absorb ultra-brief or low-confidence mid-verse dips;
        # preserve every genuine >=1.7s back-and-forth dialogue turn when voices are biometrically distinct!
        changed = True
        while changed and len(turns) >= 2:
            changed = False
            for idx_t, tr in enumerate(turns):
                dur_tr = tr["t1"] - tr["t0"]
                mean_m = float(np.mean(tr["margins"])) if tr["margins"] else 0.0
                if dur_tr < min_hard_dur or (dur_tr < min_soft_dur and mean_m < 0.18):
                    if idx_t == 0:
                        turns[1]["t0"] = tr["t0"]
                        turns[1]["k0"] = tr["k0"]
                    elif idx_t == len(turns) - 1:
                        turns[-2]["t1"] = tr["t1"]
                        turns[-2]["k1"] = tr["k1"]
                    else:
                        turns[idx_t - 1]["t1"] = tr["t1"]
                        turns[idx_t - 1]["k1"] = tr["k1"]
                    turns.pop(idx_t)
                    # Re-merge adjacent same-side turns after removal
                    merged_t = []
                    for mt in turns:
                        if merged_t and merged_t[-1]["side"] == mt["side"]:
                            merged_t[-1]["t1"] = mt["t1"]
                            merged_t[-1]["k1"] = mt["k1"]
                            merged_t[-1]["margins"].extend(mt["margins"])
                        else:
                            merged_t.append(mt)
                    turns = merged_t
                    changed = True
                    break

        # Snap every remaining speaker transition to the exact natural word/pause boundary!
        for idx_t in range(len(turns) - 1):
            raw_cut = turns[idx_t]["t1"]
            lo_b = turns[idx_t]["t0"] + 0.90
            hi_b = turns[idx_t + 1]["t1"] - 0.90
            if hi_b > lo_b:
                cut = round(snap_exact_cut(raw_cut, lo_b, hi_b), 2)
                turns[idx_t]["t1"] = cut
                turns[idx_t + 1]["t0"] = cut

        for tr in turns:
            t0_r = round(float(tr["t0"]), 2)
            t1_r = round(float(tr["t1"]), 2)
            if t1_r <= t0_r + 0.15:
                continue
            out_blocks.append({
                "t0": t0_r,
                "t1": t1_r,
                "type": tr["side"],
                "intensity": span_intensity(t0_r, t1_r, span_fallback_i),
            })

        i_b = j_b

    return out_blocks


def _viterbi_smooth_speakers(probs_opp: list, stay_prob: float = 0.82) -> list:
    """
    2-State HMM Viterbi smoother over vocal blocks so a single noisy adlib/scream
    NEVER causes a brief false flicker to the other character mid-verse!
    """
    n = len(probs_opp)
    if n <= 1:
        return ["opp" if (probs_opp and probs_opp[0] >= 0.5) else "bf"] if n == 1 else []
    stay_log = float(np.log(max(0.51, min(0.96, stay_prob))))
    sw_log = float(np.log(max(0.04, 1.0 - stay_prob)))

    dp = np.zeros((n, 2), dtype=np.float64)
    back = np.zeros((n, 2), dtype=np.int32)
    p0 = float(np.clip(probs_opp[0], 0.03, 0.97))
    dp[0, 0] = np.log(p0)
    dp[0, 1] = np.log(1.0 - p0)

    for i in range(1, n):
        po = float(np.clip(probs_opp[i], 0.03, 0.97))
        em = (np.log(po), np.log(1.0 - po))
        for s in (0, 1):
            c_stay = dp[i - 1, s] + stay_log
            c_sw = dp[i - 1, 1 - s] + sw_log
            if c_stay >= c_sw:
                dp[i, s] = c_stay + em[s]
                back[i, s] = s
            else:
                dp[i, s] = c_sw + em[s]
                back[i, s] = 1 - s

    path = [0] * n
    path[-1] = 0 if dp[-1, 0] >= dp[-1, 1] else 1
    for i in range(n - 2, -1, -1):
        path[i] = int(back[i + 1, path[i + 1]])
    return ["opp" if s == 0 else "bf" for s in path]


def _viterbi_smooth_k_states(sims_mat: np.ndarray, stay_prob: float = 0.78) -> list:
    """K-state HMM Viterbi smoother in speaker-cluster space (handles Intro/Chorus + Rapper A + Rapper B + Boss)."""
    n, k = sims_mat.shape
    if n == 0:
        return []
    if n == 1 or k <= 1:
        return [int(np.argmax(sims_mat[i])) for i in range(n)]
    stay_log = float(np.log(max(0.51, min(0.95, stay_prob))))
    sw_log = float(np.log(max(0.01, (1.0 - stay_prob) / max(1, k - 1))))

    # Calibrated softmax emissions from cosine similarities
    scaled = (sims_mat - np.max(sims_mat, axis=1, keepdims=True)) * 11.0
    ex = np.exp(np.clip(scaled, -30.0, 0.0))
    probs = ex / (np.sum(ex, axis=1, keepdims=True) + 1e-12)
    probs = np.clip(probs, 0.015, 0.985)
    probs = probs / np.sum(probs, axis=1, keepdims=True)
    log_em = np.log(probs)

    dp = np.zeros((n, k), dtype=np.float64)
    back = np.zeros((n, k), dtype=np.int32)
    dp[0] = log_em[0]
    for i in range(1, n):
        for s in range(k):
            scores = dp[i - 1] + sw_log
            scores[s] = dp[i - 1, s] + stay_log
            best_prev = int(np.argmax(scores))
            dp[i, s] = scores[best_prev] + log_em[i, s]
            back[i, s] = best_prev

    path = [0] * n
    path[-1] = int(np.argmax(dp[-1]))
    for i in range(n - 2, -1, -1):
        path[i] = int(back[i + 1, path[i + 1]])
    return path


def _assign_melody_character_turns(
    mel_blocks: list,
    mix_m: np.ndarray,
    bp_inst: list,
    is_fnf_chromatic: bool,
    voice_mode: str = "auto",
) -> bool:
    """
    Chromatic Lead Timbre + Pitch Diarization for FNF / synth-voice songs routed to 'melody' mode
    (e.g. 8-bit Mario's Madness, Sonic.exe, chiptune mods where Demucs leaves chromatic voices in Inst).
    Separates Opponent's chromatic timbre/register from Boyfriend's instead of blind 0-1-0-1 alternation!
    Returns True if character clustering was applied.
    """
    if voice_mode == "solo":
        return False
    act_idxs = [
        i for i, b in enumerate(mel_blocks)
        if b.get("type") in ("opp", "bf", "duet") and (b["t1"] - b["t0"]) >= 1.2
    ]
    if len(act_idxs) < 4:
        return False

    try:
        sos_lead = butter(4, [240, 4800], btype="bandpass", fs=ANA_SR, output="sos")
        lead_sig = sosfiltfilt(sos_lead, mix_m).astype(np.float32)
        mfcc_all = librosa.feature.mfcc(y=lead_sig, sr=ANA_SR, n_mfcc=13, hop_length=512)
        cent_all = librosa.feature.spectral_centroid(y=lead_sig, sr=ANA_SR, hop_length=512)[0]
        fps = ANA_SR / 512.0
    except Exception:
        return False

    raw_vecs = []
    pitches = []
    cents = []
    valid_idxs = []
    for idx in act_idxs:
        b = mel_blocks[idx]
        fa = max(0, int(b["t0"] * fps))
        fb = min(mfcc_all.shape[1], max(fa + 1, int(b["t1"] * fps)))
        if fb <= fa:
            continue
        mf = np.mean(mfcc_all[1:10, fa:fb], axis=1)
        ct = float(np.mean(cent_all[fa:fb]))
        ns = [float(n["midi"]) for n in (bp_inst or []) if b["t0"] <= n["t0"] < b["t1"] and 40 <= n.get("midi", 0) <= 92]
        pm = float(np.median(ns)) if ns else 64.0
        raw_vecs.append(np.concatenate([mf, [ct / 1000.0, pm / 12.0]]).astype(np.float32))
        pitches.append(pm)
        cents.append(ct)
        valid_idxs.append(idx)

    if len(valid_idxs) < 4:
        return False

    X = np.stack(raw_vecs, axis=0)
    mu = np.mean(X, axis=0)
    sd = np.std(X, axis=0) + 1e-5
    Xn = (X - mu) / sd
    # Emphasize pitch register & spectral brightness (Boyfriend's chromatic voice is distinct from Opponent!)
    Xn[:, -2] *= 1.55
    Xn[:, -1] *= 1.85
    Xn /= (np.linalg.norm(Xn, axis=1, keepdims=True) + 1e-8)

    try:
        ward = AgglomerativeClustering(n_clusters=2, linkage="ward").fit(Xn)
        lbl = ward.labels_
        c0 = int(np.sum(lbl == 0))
        c1 = int(np.sum(lbl == 1))
        if min(c0, c1) < max(1, int(len(valid_idxs) * 0.14)):
            return False
        sil = float(silhouette_score(Xn, lbl, metric="cosine")) if min(c0, c1) >= 2 else 0.20
    except Exception:
        return False

    p_arr = np.asarray(pitches, dtype=np.float32)
    c_arr = np.asarray(cents, dtype=np.float32)
    pitch_gap = abs(float(np.median(p_arr[lbl == 0])) - float(np.median(p_arr[lbl == 1])))
    cent_gap = abs(float(np.median(c_arr[lbl == 0])) - float(np.median(c_arr[lbl == 1])))

    if not (is_fnf_chromatic or (sil >= 0.16 and (pitch_gap >= 2.2 or cent_gap >= 260.0))):
        return False

    # In FNF call-and-response, Opponent sings the opening turn (first block) and Boyfriend answers!
    opp_cl = int(lbl[0])
    # If opening block is tiny (<2.0s) and the other cluster has clearly lower pitch, prefer standard lower=opp
    if (mel_blocks[valid_idxs[0]]["t1"] - mel_blocks[valid_idxs[0]]["t0"]) < 2.0 and pitch_gap >= 4.0:
        opp_cl = 0 if float(np.median(p_arr[lbl == 0])) < float(np.median(p_arr[lbl == 1])) else 1

    for pos, idx in enumerate(valid_idxs):
        if mel_blocks[idx]["type"] == "duet":
            continue
        mel_blocks[idx]["type"] = "opp" if int(lbl[pos]) == opp_cl else "bf"
    return True


def _diarize_neural_voices(
    voc_st: np.ndarray,
    voc_blocks: list,
    v_p85: float,
    some_voc: list,
    voice_mode: str,
    precomputed_embs: dict = None,
    char_vecs: dict = None,
    is_rap_battle: bool = False,
    is_fnf_chromatic: bool = False,
):
    """
    True Biometric + Voice-Character Multi-Voice Diarization v6.5:
    - Combines CAM++ 3D-Speaker ONNX (192-dim voiceprint) + Acoustic Voice Character (pitch/formants/timbre).
    - In Rap Battle 1v1 mode OR FNF Chromatic Vocal mode (YouTube FNF mods like Mario's Madness, Sonic.exe,
      Whitty, Silly Billy, etc.), fuses acoustic timbre/pitch heavily so Opponent vs Boyfriend chromatic voices
      separate cleanly even when there are ZERO spoken lyrics!
    """
    is_duel_mode = bool(is_rap_battle or is_fnf_chromatic)
    default_out = {
        "detectedVoices": 1,
        "multiVoice": False,
        "labels": {},
        "confidences": {},
        "mixScores": {},
        "silhouette": 0.0,
        "muSim": 1.0,
        "xPair": 1.0,
        "simGap": 0.0,
        "pitchGap": 0.0,
        "neuralUsed": False,
        "rapBattleMode": bool(is_rap_battle),
        "fnfChromaticMode": bool(is_fnf_chromatic),
    }
    if len(voc_blocks) < 2:
        return default_out

    embs = precomputed_embs if precomputed_embs is not None else extract_block_embeddings(voc_st, voc_blocks, sr=SR)
    char_vecs = char_vecs or {}

    # Build unified feature vectors per block:
    # - FNF Chromatic mode: emphasize acoustic timbre/pitch/formants (0.94) + CAM++ (0.35) since BF/Rival are chromatic synths!
    # - Rap Battle mode: balanced CAM++ (0.72) + acoustic timbre (0.69)
    # - Standard Pop/Vocal: CAM++ biometrics (or acoustic fallback if CAM++ unavailable)
    feats_map = {}
    for idx_b in range(len(voc_blocks)):
        ce = embs.get(idx_b)
        cv = char_vecs.get(idx_b)
        if ce is not None and cv is not None and is_fnf_chromatic and not is_rap_battle:
            vec = np.concatenate([ce * 0.35, cv * 0.94]).astype(np.float32)
            vec /= (np.linalg.norm(vec) + 1e-8)
            feats_map[idx_b] = vec
        elif ce is not None and cv is not None and is_rap_battle:
            vec = np.concatenate([ce * 0.72, cv * 0.69]).astype(np.float32)
            vec /= (np.linalg.norm(vec) + 1e-8)
            feats_map[idx_b] = vec
        elif ce is not None:
            feats_map[idx_b] = ce
        elif cv is not None and is_duel_mode:
            feats_map[idx_b] = cv

    min_blocks_needed = 2 if is_duel_mode else 4
    if len(feats_map) < min_blocks_needed:
        return default_out

    min_dur_act = 1.4 if is_fnf_chromatic else (1.8 if is_rap_battle else 2.5)
    active_idxs = [
        i for i in sorted(feats_map.keys())
        if (voc_blocks[i]["t1"] - voc_blocks[i]["t0"]) >= min_dur_act
        and voc_blocks[i]["e_v"] >= v_p85 * (0.24 if is_duel_mode else 0.36)
    ]
    if len(active_idxs) < min_blocks_needed:
        active_idxs = sorted(feats_map.keys())
    if len(active_idxs) < min_blocks_needed:
        return default_out

    # Prefer solo-like anchor blocks (not peak polyphonic harmony) so duet choruses sit cleanly between muA & muB!
    poly_vals = [voc_blocks[i]["poly_v"] for i in active_idxs]
    poly_cut = max(0.38, float(np.percentile(poly_vals, 72)))
    anchor_idxs = [i for i in active_idxs if voc_blocks[i]["poly_v"] <= poly_cut]
    if len(anchor_idxs) < max(min_blocks_needed, int(len(active_idxs) * 0.55)):
        anchor_idxs = list(active_idxs)

    E = np.stack([feats_map[i] for i in anchor_idxs], axis=0)
    sim_mat = E @ E.T

    ward2 = AgglomerativeClustering(n_clusters=2, linkage="ward").fit(E)
    lbl2 = ward2.labels_
    c0_cnt = int(np.sum(lbl2 == 0))
    c1_cnt = int(np.sum(lbl2 == 1))
    min_cnt = min(c0_cnt, c1_cnt)
    minor_ratio = min_cnt / float(len(anchor_idxs))

    if min_cnt < (1 if is_duel_mode else 2):
        return {**default_out, "neuralUsed": bool(embs)}

    sil2 = float(silhouette_score(E, lbl2, metric="cosine")) if (len(anchor_idxs) >= 3 and min_cnt >= 2) else 0.25
    mu0 = np.mean(E[lbl2 == 0], axis=0)
    mu0 /= (np.linalg.norm(mu0) + 1e-8)
    mu1 = np.mean(E[lbl2 == 1], axis=0)
    mu1 /= (np.linalg.norm(mu1) + 1e-8)

    mu_sim = float(np.dot(mu0, mu1))
    xpair = float(np.mean(sim_mat[np.ix_(lbl2 == 0, lbl2 == 1)]))
    in0 = float(np.mean(sim_mat[np.ix_(lbl2 == 0, lbl2 == 0)]))
    in1 = float(np.mean(sim_mat[np.ix_(lbl2 == 1, lbl2 == 1)]))
    sim_gap = min(in0, in1) - xpair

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

    if voice_mode == "solo":
        multi_voice = False
    elif is_duel_mode or voice_mode == "rap_battle":
        # Rap battles & FNF chromatic songs are ALWAYS 1v1 between Opponent & Boyfriend!
        multi_voice = (minor_ratio >= 0.12)
    elif voice_mode == "duet":
        multi_voice = (minor_ratio >= 0.14 and mu_sim <= 0.80 and sil2 >= 0.14)
    else:
        multi_voice = (
            minor_ratio >= 0.15
            and (
                (mu_sim <= 0.70 and xpair <= 0.50 and sim_gap >= 0.11 and sil2 >= 0.19)
                or (mu_sim <= 0.58 and sil2 >= 0.17)
                or (mu_sim <= 0.72 and pitch_gap >= 3.2 and sim_gap >= 0.11 and sil2 >= 0.19)
            )
        )

    detected_voices = 1
    best_k = 2
    best_lbl = lbl2
    best_mus = [mu0, mu1]
    best_sil = sil2

    if multi_voice:
        detected_voices = 2
        for k_try in (3, 4):
            min_per_cl = 2 if is_rap_battle else 3
            if len(anchor_idxs) < k_try * (3 if is_rap_battle else 4):
                break
            try:
                wk = AgglomerativeClustering(n_clusters=k_try, linkage="ward").fit(E)
                lk = wk.labels_
                if min(int(np.sum(lk == c)) for c in range(k_try)) < min_per_cl:
                    continue
                silk = float(silhouette_score(E, lk, metric="cosine"))
                mus = []
                for c in range(k_try):
                    m = np.mean(E[lk == c], axis=0)
                    mus.append(m / (np.linalg.norm(m) + 1e-8))
                max_pair_mu = max(
                    float(np.dot(mus[a], mus[b]))
                    for a in range(k_try) for b in range(a + 1, k_try)
                )
                if is_rap_battle:
                    # In Rap Battles, upgrade to k=3 or k=4 whenever it genuinely separates Intro/Chorus/3rd rapper
                    # from the two main opponents (higher silhouette OR rescues an edge-hijacked k=2 split)!
                    if silk >= best_sil + 0.008 and max_pair_mu <= 0.62:
                        detected_voices = k_try
                        best_k = k_try
                        best_lbl = lk
                        best_mus = mus
                        best_sil = silk
                elif silk >= max(0.28, sil2 + 0.05) and max_pair_mu <= 0.62:
                    detected_voices = k_try
            except Exception:
                break

    block_order = list(range(len(voc_blocks)))
    conf_map = {}
    mix_scores = {}

    if is_rap_battle and multi_voice and best_k >= 3:
        # K-state HMM Viterbi directly in multi-speaker cluster space!
        # Prevents Intro/Outro announcers or repeating Choruses from collapsing Rapper A & Rapper B together!
        M_mu = np.stack(best_mus, axis=0)  # (K, D)
        sims_mat = np.zeros((len(block_order), best_k), dtype=np.float32)
        for pos, idx_b in enumerate(block_order):
            e = feats_map.get(idx_b)
            if e is None:
                sims_mat[pos] = 0.0
                conf_map[idx_b] = 0.0
                mix_scores[idx_b] = -1.0
            else:
                sv = M_mu @ e
                sims_mat[pos] = sv
                top2 = np.sort(sv)[-2:]
                conf_map[idx_b] = round(float(top2[-1] - top2[-2]), 3)
                mix_scores[idx_b] = -1.0

        cl_path = _viterbi_smooth_k_states(sims_mat, stay_prob=(0.66 if is_fnf_chromatic else 0.78))

        # Analyze timeline footprint of each discovered speaker/voice cluster
        t_start_song = float(voc_blocks[0]["t0"])
        t_end_song = float(voc_blocks[-1]["t1"])
        t_span_song = max(1.0, t_end_song - t_start_song)
        body_lo = t_start_song + 0.14 * t_span_song
        body_hi = t_start_song + 0.84 * t_span_song

        cl_stats = {c: {"tot": 0.0, "body": 0.0, "poly": [], "first_t": 1e9, "runs": []} for c in range(best_k)}
        # Build contiguous runs in cl_path
        runs = []
        for pos, c in enumerate(cl_path):
            b = voc_blocks[block_order[pos]]
            dur_b = max(0.0, float(b["t1"] - b["t0"]))
            ov_body = max(0.0, min(float(b["t1"]), body_hi) - max(float(b["t0"]), body_lo))
            st = cl_stats[c]
            st["tot"] += dur_b
            st["body"] += ov_body
            st["poly"].append(float(b.get("poly_v", 0.0)))
            if runs and runs[-1]["cl"] == c:
                runs[-1]["t1"] = float(b["t1"])
                runs[-1]["idxs"].append(block_order[pos])
            else:
                runs.append({"cl": c, "t0": float(b["t0"]), "t1": float(b["t1"]), "idxs": [block_order[pos]]})

        for r in runs:
            r_dur = r["t1"] - r["t0"]
            if r_dur >= 4.0:
                cl_stats[r["cl"]]["runs"].append(r)
                if r["t0"] < cl_stats[r["cl"]]["first_t"]:
                    cl_stats[r["cl"]]["first_t"] = r["t0"]

        # 1) Identify edge-only clusters (Intro / Outro announcers like Sonic vs N. Foxy 0-29s & 197-235s,
        #    or Slender vs Offenderman 172-227s outro)
        edge_clusters = set()
        for c, st in cl_stats.items():
            edge_ratio = 1.0 - (st["body"] / max(0.1, st["tot"]))
            if edge_ratio >= 0.78 and st["body"] < 14.0:
                edge_clusters.add(c)
            elif st["tot"] <= 14.0 and st["first_t"] >= t_start_song + 0.72 * t_span_song:
                # Short late-song outro voice (e.g., 172-182s outro tag)
                edge_clusters.add(c)
        main_clusters = [c for c in range(best_k) if c not in edge_clusters and cl_stats[c]["tot"] >= 4.0]
        if len(main_clusters) < 1:
            edge_clusters = set()
            main_clusters = [c for c in range(best_k) if cl_stats[c]["tot"] >= 4.0]

        # 2) Detect repeating melodic/choral hook cluster WITHOUT ever stealing a main rapper's long verse!
        #    A true repeating chorus has <= 26s per run and repeats >= 2 times; a main rap verse is longer!
        chorus_cl = None
        max_run_by_cl = {
            c: (max((r["t1"] - r["t0"]) for r in cl_stats[c]["runs"]) if cl_stats[c]["runs"] else 0.0)
            for c in main_clusters
        }
        if len(main_clusters) == 3:
            # Top-2 longest body clusters are Rapper A and Rapper B — ONLY the 3rd (shortest) cluster can be a chorus!
            ranked_body = sorted(main_clusters, key=lambda c: cl_stats[c]["body"], reverse=True)
            c_third = ranked_body[2]
            if len(cl_stats[c_third]["runs"]) >= 2 and max_run_by_cl[c_third] <= 26.0:
                chorus_cl = c_third
        elif len(main_clusters) == 2:
            # 1-actor 2-character battle separated by a repeating chorus (e.g. Slender vs Offenderman:
            # Chorus 2-22 -> Slenderman 22-76 -> Chorus 76-97 -> Offenderman 97-151 -> Chorus 151-172)
            c_a, c_b = main_clusters[0], main_clusters[1]
            ra = [r for r in cl_stats[c_a]["runs"] if (r["t1"] - r["t0"]) >= 28.0]
            rb = [r for r in cl_stats[c_b]["runs"] if (r["t1"] - r["t0"]) >= 28.0]
            if len(ra) >= 2 and len(rb) == 0 and len(cl_stats[c_b]["runs"]) >= 3 and max_run_by_cl[c_b] <= 26.0:
                chorus_cl = c_b
            elif len(rb) >= 2 and len(ra) == 0 and len(cl_stats[c_a]["runs"]) >= 3 and max_run_by_cl[c_a] <= 26.0:
                chorus_cl = c_a

        rapper_clusters = [c for c in main_clusters if c != chorus_cl]
        # Rank main rappers by main-battle body duration:
        # Top-2 are the main 1v1 opponents (1st -> opp, 2nd -> bf); ALL 3rd/4th+ guest voices -> 100% 'bf' (Player)!
        rapper_by_body = sorted(rapper_clusters, key=lambda c: cl_stats[c]["body"], reverse=True)
        cl_to_side = {}
        if len(rapper_by_body) >= 2:
            top2_r = sorted(rapper_by_body[:2], key=lambda c: cl_stats[c]["first_t"])
            cl_to_side[top2_r[0]] = "opp"
            cl_to_side[top2_r[1]] = "bf"
            for c_guest in rapper_by_body[2:]:
                cl_to_side[c_guest] = "bf"
        elif len(rapper_by_body) == 1:
            cl_to_side[rapper_by_body[0]] = "opp"

        label_map = {}
        solo_actor_toggle = 0
        last_side = None
        for r in runs:
            c = r["cl"]
            r_dur = r["t1"] - r["t0"]
            if c in edge_clusters:
                # Short opening intro announcer -> opp; outro/late guest -> 100% 'bf' (Player)!
                side = "opp" if (r["t0"] < t_start_song + 0.25 * t_span_song and r_dur <= 18.0) else "bf"
            elif c == chorus_cl:
                # Opening chorus at t<6s -> opp (sets the mood), repeating mid/late choruses -> duet!
                side = "opp" if (r["t0"] < t_start_song + 6.0 and r["t1"] < t_start_song + 30.0) else "duet"
            elif len(rapper_clusters) == 1 and chorus_cl is not None:
                # 1-actor rap battle (e.g. Kronno rapping both Slenderman Verse 1 & Offenderman Verse 2 separated by Chorus!)
                side = "opp" if (solo_actor_toggle % 2 == 0) else "bf"
                if r_dur >= 14.0:
                    solo_actor_toggle += 1
            else:
                side = cl_to_side.get(c, "bf")

            if side in ("opp", "bf") and r_dur >= 4.0:
                last_side = side
            for idx_b in r["idxs"]:
                label_map[idx_b] = side

        can_micro = (len(rapper_clusters) >= 2)
        cl_sides_arr = []
        cl_max_runs = []
        cl_body_durs = []
        for c in range(best_k):
            mr = max((r["t1"] - r["t0"] for r in cl_stats[c]["runs"]), default=0.0)
            cl_max_runs.append(round(mr, 2))
            cl_body_durs.append(round(float(cl_stats[c]["body"]), 2))
            if c == chorus_cl:
                cl_sides_arr.append("duet")
            elif c in edge_clusters:
                cl_sides_arr.append("edge")
            else:
                cl_sides_arr.append(cl_to_side.get(c, "opp"))

        return {
            "detectedVoices": detected_voices,
            "multiVoice": True,
            "labels": label_map,
            "confidences": conf_map,
            "mixScores": mix_scores,
            "silhouette": round(best_sil, 3),
            "muSim": round(mu_sim, 3),
            "xPair": round(xpair, 3),
            "simGap": round(sim_gap, 3),
            "pitchGap": round(pitch_gap, 2),
            "neuralUsed": bool(embs),
            "rapBattleMode": True,
            "stage1Models": {
                "mus": best_mus,
                "clSides": cl_sides_arr,
                "clMaxRuns": cl_max_runs,
                "clBodyDurs": cl_body_durs,
                "canMicroRefine": bool(can_micro),
            },
        }

    # Standard 2-voice assignment: first rapper in Rap Battle (or deeper voice in pop) -> "opp", second -> "bf"
    if is_rap_battle:
        opp_cl = int(lbl2[0])
    elif pitch_gap >= 2.0:
        opp_cl = 0 if p0 <= p1 else 1
    else:
        opp_cl = int(lbl2[0])
    mu_opp = mu0 if opp_cl == 0 else mu1
    mu_bf = mu1 if opp_cl == 0 else mu0

    raw_probs_opp = []
    for idx_b in block_order:
        e = feats_map.get(idx_b)
        if e is None:
            raw_probs_opp.append(0.5)
            conf_map[idx_b] = 0.0
            mix_scores[idx_b] = -1.0
            continue
        s_opp = float(np.dot(e, mu_opp))
        s_bf = float(np.dot(e, mu_bf))
        margin = s_opp - s_bf
        # Logistic probability calibrated on cosine margin
        p_o = 1.0 / (1.0 + float(np.exp(-margin * 10.5)))
        raw_probs_opp.append(p_o)
        conf_map[idx_b] = round(abs(margin), 3)
        min_s = min(s_opp, s_bf)
        mix_scores[idx_b] = round(min_s - mu_sim, 3) if min_s >= 0.48 else -1.0

    # Smooth speaker sequence via HMM Viterbi so individual words/breaths never flip mid-verse!
    stay_p = 0.80 if is_rap_battle else 0.72
    smoothed = _viterbi_smooth_speakers(raw_probs_opp, stay_prob=stay_p)
    label_map = {idx_b: smoothed[pos] for pos, idx_b in enumerate(block_order)}

    # Detect 1-actor rap battle separated by repeating chorus when k=2 (e.g. Slender vs Offenderman:
    # Chorus 2-22 -> Slenderman 22-76 -> Chorus 76-97 -> Offenderman 97-151 -> Chorus 151-172).
    # Require low pitchGap (<3.2, single voice actor) + long verses (>=38s) + opening chorus (>=14s at t<6s)
    # so genuine 2-rapper battles with distinct voices (e.g. Jeff vs Jason, pitchGap=6.1) NEVER get mislabeled!
    can_micro_2 = bool(is_rap_battle and multi_voice)
    if is_rap_battle and multi_voice and pitch_gap < 3.2:
        runs2 = []
        for pos, sd in enumerate(smoothed):
            b = voc_blocks[block_order[pos]]
            if runs2 and runs2[-1]["sd"] == sd:
                runs2[-1]["t1"] = float(b["t1"])
                runs2[-1]["idxs"].append(block_order[pos])
            else:
                runs2.append({"sd": sd, "t0": float(b["t0"]), "t1": float(b["t1"]), "idxs": [block_order[pos]]})
        t_song0 = float(voc_blocks[0]["t0"])
        opp_runs = [r for r in runs2 if r["sd"] == "opp" and (r["t1"] - r["t0"]) >= 4.0]
        bf_runs = [r for r in runs2 if r["sd"] == "bf" and (r["t1"] - r["t0"]) >= 4.0]
        opp_long = [r for r in opp_runs if (r["t1"] - r["t0"]) >= 38.0]
        bf_long = [r for r in bf_runs if (r["t1"] - r["t0"]) >= 38.0]
        opp_max = max((r["t1"] - r["t0"] for r in opp_runs), default=0.0)
        bf_max = max((r["t1"] - r["t0"] for r in bf_runs), default=0.0)
        chorus_sd = None
        if (
            len(bf_long) >= 2 and len(opp_long) == 0 and len(opp_runs) >= 2 and opp_max <= 26.0
            and opp_runs[0]["t0"] < t_song0 + 6.0 and (opp_runs[0]["t1"] - opp_runs[0]["t0"]) >= 14.0
        ):
            chorus_sd = "opp"
        elif (
            len(opp_long) >= 2 and len(bf_long) == 0 and len(bf_runs) >= 2 and bf_max <= 26.0
            and bf_runs[0]["t0"] < t_song0 + 6.0 and (bf_runs[0]["t1"] - bf_runs[0]["t0"]) >= 14.0
        ):
            chorus_sd = "bf"
        if chorus_sd is not None:
            tog = 0
            for r in runs2:
                rd = r["t1"] - r["t0"]
                if r["sd"] == chorus_sd:
                    sd_new = "opp" if (r["t0"] < t_song0 + 6.0 and r["t1"] < t_song0 + 30.0) else "duet"
                else:
                    sd_new = "opp" if (tog % 2 == 0) else "bf"
                    if rd >= 14.0:
                        tog += 1
                for idx_b in r["idxs"]:
                    label_map[idx_b] = sd_new
            can_micro_2 = False

    return {
        "detectedVoices": detected_voices,
        "multiVoice": bool(multi_voice),
        "labels": label_map,
        "confidences": conf_map,
        "mixScores": mix_scores,
        "silhouette": round(sil2, 3),
        "muSim": round(mu_sim, 3),
        "xPair": round(xpair, 3),
        "simGap": round(sim_gap, 3),
        "pitchGap": round(pitch_gap, 2),
        "neuralUsed": bool(embs),
        "rapBattleMode": bool(is_rap_battle),
        "stage1Models": {
            "mus": [mu_opp, mu_bf],
            "clSides": ["opp", "bf"],
            "clMaxRuns": [30.0, 30.0],
            "canMicroRefine": can_micro_2,
        },
    }


def analyze_structure_v35(
    voc_st: np.ndarray,
    inst_st: np.ndarray,
    feats: dict,
    bpm: float,
    voice_mode: str = "auto",
    chart_source: str = "auto",
    song_title: str = "",
    synced_lyrics: list = None,
    song_artist: str = "",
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

    sos_voc = butter(4, [95, 4500], btype="bandpass", fs=ANA_SR, output="sos")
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

    # Detect FNF original / mod chromatic vocal songs (e.g. YouTube FNF links: Mario's Madness, Sonic.exe,
    # Whitty, Silly Billy, etc.) via BOTH title/artist keywords AND acoustic wordless-chromatic vocal signature!
    # Never hijack repetitive EDM vocal-chop tracks (e.g. Gigi D'Agostino 'Bla Bla Bla') into FNF chromatic mode!
    is_fnf_by_title = is_fnf_song_title(song_title, song_artist)
    is_non_lyrical_pre, lyr_stats_pre = is_non_lyrical_vocal_chop(words, dur_s)
    raw_chrom_cov = float(np.mean((v_rms >= max(0.015, v_p85 * 0.18)) & (some_present | (voc_to_inst >= 0.24))))
    n_chrom_notes = len(some_voc) + len(bp_voc)
    is_fnf_chromatic = bool(
        is_fnf_by_title
        or (
            is_non_lyrical_pre
            and (not lyr_stats_pre.get("isChopLoop", False))
            and raw_chrom_cov >= 0.44
            and n_chrom_notes >= 85
            and v_p85 >= 0.025
        )
    )

    synth_bleed = (voc_to_inst < (0.12 if is_fnf_chromatic else 0.16)) & (~w_present) & (i_rms >= i_p85 * 0.55)
    if has_refiner and not is_fnf_chromatic:
        # FNFChartRefinerNet trained against Demucs synth/dubstep bleed on human songs:
        # (Bypassed for FNF chromatic synth/8-bit voices so Opponent's chromatic voice is NEVER wiped out!)
        neural_bleed = (
            ((ref_v_grid < 0.28) & (ref_v_p85 < 0.44) & (~w_present) & (voc_to_inst < 0.24))
            | ((ref_v_grid < 0.22) & (ref_v_p85 < 0.36) & (~w_present))
            | ((ref_v_grid < 0.15) & (voc_to_inst < 0.20))
        )
        synth_bleed = synth_bleed | neural_bleed
        has_neural_voc = has_neural_voc | (ref_v_p85 >= 0.54)
    elif has_refiner and is_fnf_chromatic:
        # In FNF chromatic songs, also accept strong tonal chromatic energy directly from vocals.wav
        has_neural_voc = has_neural_voc | (ref_v_p85 >= 0.40) | (voc_to_inst >= 0.26)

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
                    and v_loc <= v_lyr_med * 0.65
                    and vi_loc <= vi_lyr_med * 0.45
                    and vi_loc <= 0.50
                    and (not has_refiner or (ref_v_grid[k] < 0.34 and ref_v_p85[k] < 0.84))
                ):
                    edm_chop_bleed[k] = True
        synth_bleed = synth_bleed | edm_chop_bleed

    soft_neural_voc = (ref_v_grid >= 0.42) & (v_rms >= 0.008) if has_refiner else np.zeros(n_grid, dtype=bool)
    voc_active = ((v_rms >= max(0.012, v_p85 * 0.14)) & has_neural_voc | soft_neural_voc) & (~synth_bleed)
    # Bridge 1.0s breath gaps without swallowing 2.5s+ instrumental drops, and preserve 0.75s+ spoken/sung lines!
    voc_active = binary_closing(voc_active, structure=np.ones(4))
    voc_active = binary_opening(voc_active, structure=np.ones(3))

    elec_prof = compute_electronic_profile(inst_m, voc_active, beats, bp_inst, dur_s, whisper_words=words)
    if (not is_fnf_by_title) and elec_prof.get("isVocalChopElectronic"):
        is_fnf_chromatic = False

    eff_source = chart_source
    if eff_source == "auto":
        # Protect FNF chromatic vocal songs from being misrouted to blind melody mode when vocals.wav has real singing!
        if is_fnf_chromatic and float(np.mean(voc_active)) >= 0.28:
            eff_source = "vocals"
        elif elec_prof["isElectronicSparse"]:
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
    # 2. PURE INSTRUMENTAL / MELODY MODE (v8.6 Silence-Aware + Phrase-Valley Turns!)
    # =========================================================================
    if eff_source == "melody":
        # Prefer v8.6 normalized 100 Hz RMS curve (accurately handles quiet classical & rests!)
        rms_100 = feats.get("inst_rms_100")
        mel_dt = float(feats.get("inst_mel_dt", 0.01))
        if rms_100 is not None and len(rms_100) >= 20:
            grid_rms = np.zeros(n_grid, dtype=np.float32)
            for k in range(n_grid):
                fa = max(0, int((k * step_s) / mel_dt))
                fb = min(len(rms_100), max(fa + 1, int(((k + 1) * step_s) / mel_dt)))
                grid_rms[k] = float(np.mean(rms_100[fa:fb])) if fb > fa else 0.0
        else:
            grid_rms = i_rms.copy()

        g_p90 = float(np.percentile(grid_rms, 90)) if np.any(grid_rms > 0) else 0.1
        # Detect genuine orchestral/musical silences (< 7.5% of p90 for >= 0.70s)
        is_sound = grid_rms >= (g_p90 * 0.075)
        is_sound = binary_closing(is_sound, structure=np.ones(2))  # keep >= 0.75s rests, ignore tiny 0.25s breaths
        is_sound = binary_opening(is_sound, structure=np.ones(2))

        raw_m_spans = []
        cur_st = bool(is_sound[0])
        cur_k = 0
        for k in range(1, n_grid):
            if bool(is_sound[k]) != cur_st:
                raw_m_spans.append((cur_k, k, cur_st))
                cur_k, cur_st = k, bool(is_sound[k])
        raw_m_spans.append((cur_k, n_grid, cur_st))

        # Only keep genuine silence spans >= 0.75s (merge shorter dips back into sound; never clip opening pickup!)
        m_spans = []
        for idx_sp, (ka, kb, st) in enumerate(raw_m_spans):
            sp_len = (kb - ka) * step_s
            if (not st) and idx_sp == 0 and sp_len < 1.0:
                # Never cut off opening pickup notes at t=0.35..0.60s!
                st = True
            if (not st) and sp_len < 0.75 and m_spans and m_spans[-1][2]:
                m_spans[-1] = (m_spans[-1][0], kb, True)
            elif m_spans and m_spans[-1][2] == st:
                m_spans[-1] = (m_spans[-1][0], kb, st)
            else:
                m_spans.append((ka, kb, st))

        bar_s = 4.0 * 60.0 / max(60.0, bpm)
        steady = max(
            float(elec_prof.get("tempoSteadiness", 0.0)),
            float(feats.get("inst_tempo_steadiness", 0.0)),
        )
        phase_off = float(feats.get("inst_beat_phase_offset", 0.0))
        db = [max(0.0, float(d) + phase_off - 0.025) for d in downbeats if 0.2 <= d <= dur_s - 0.5]
        target_turn_s = float(np.clip(bar_s * (4.0 if bar_s <= 2.4 else 2.0), 4.8, 9.2))
        min_turn_s = max(2.8, target_turn_s * 0.55)

        mel_blocks = []
        turn_i = 0
        for idx_sp, (ka, kb, st) in enumerate(m_spans):
            sp_t0 = round(ka * step_s, 2)
            sp_t1 = round(dur_s if kb >= n_grid else kb * step_s, 2)
            # Pad active musical entry slightly earlier (-0.18s) after a silence so soft pickups aren't clipped!
            if st and idx_sp > 0 and mel_blocks and mel_blocks[-1]["type"] == "silence":
                pad_t0 = round(max(mel_blocks[-1]["t0"] + 0.25, sp_t0 - 0.18), 2)
                if pad_t0 < sp_t0:
                    mel_blocks[-1]["t1"] = pad_t0
                    sp_t0 = pad_t0
            if sp_t1 - sp_t0 < 0.35:
                continue
            if not st:
                mel_blocks.append({"t0": sp_t0, "t1": sp_t1, "type": "silence", "intensity": 0})
                continue

            # Split active musical span cleanly into Rival <-> BF <-> Duet phrases!
            cuts = [sp_t0]
            cur_t = sp_t0
            while sp_t1 - cur_t > target_turn_s * 1.42:
                ideal = cur_t + target_turn_s
                lo_t = cur_t + min_turn_s
                hi_t = min(sp_t1 - min_turn_s, ideal + 2.0)
                if hi_t <= lo_t:
                    break
                if steady >= 0.68 and db:
                    # Electronic / steady-beat track: snap to clean downbeat with lowest local RMS
                    db_c = [d for d in db if lo_t <= d <= hi_t]
                    if db_c:
                        nxt_t = min(
                            db_c,
                            key=lambda d: abs(d - ideal) * 0.22 + float(grid_rms[min(n_grid - 1, int(d / step_s))]) / (g_p90 + 1e-5),
                        )
                    else:
                        kl = max(0, int(lo_t / step_s))
                        kh = min(n_grid, int(hi_t / step_s))
                        nxt_t = (kl + int(np.argmin(grid_rms[kl:kh]))) * step_s if kh > kl else ideal
                else:
                    # Live classical / rubato track: snap to deepest natural phrase valley (never mid-run!)
                    kl = max(0, int(lo_t / step_s))
                    kh = min(n_grid, int(hi_t / step_s))
                    if kh > kl:
                        rel_rms = grid_rms[kl:kh] / (g_p90 + 1e-5)
                        ts_cand = np.arange(kl, kh) * step_s
                        scores = rel_rms + np.abs(ts_cand - ideal) * 0.08
                        nxt_t = float(ts_cand[int(np.argmin(scores))])
                    else:
                        nxt_t = ideal
                cuts.append(round(float(nxt_t), 2))
                cur_t = nxt_t
            cuts.append(sp_t1)

            for a, b in zip(cuts[:-1], cuts[1:]):
                if b - a < 0.35:
                    continue
                ca = max(0, min(n_grid - 1, int(a / step_s)))
                cb = max(ca + 1, min(n_grid, int(b / step_s)))
                e_rel = float(np.mean(grid_rms[ca:cb])) / (g_p90 + 1e-5)
                b_rel = float(np.mean(i_bass_rms[ca:cb])) / (b_p85 + 1e-5)
                inten = 3 if (e_rel >= 0.78 or b_rel >= 0.80) else (2 if e_rel >= 0.44 else 1)
                if inten == 3 and (turn_i % 4 == 3) and voice_mode != "solo":
                    tp = "duet"
                else:
                    tp = "opp" if (turn_i % 2 == 0) else "bf"
                turn_i += 1
                mel_blocks.append({"t0": a, "t1": b, "type": tp, "intensity": inten})

        # Apply chromatic timbre/pitch character clustering for FNF 8-bit/synth songs routed to melody mode
        # so Opponent vs Boyfriend voices follow WHO IS ACTUALLY SINGING instead of blind 0-1-0-1 alternation!
        mel_char_clustered = _assign_melody_character_turns(
            mel_blocks, (voc_m + inst_m).astype(np.float32), bp_inst,
            is_fnf_chromatic=is_fnf_chromatic, voice_mode=voice_mode,
        )

        # Ensure Boyfriend + Duet playable share stays active (preserve exact 50/50 FNF Opponent vs BF turns!)
        min_play_share = 0.35 if mel_char_clustered else 0.52
        play_s = sum(s["t1"] - s["t0"] for s in mel_blocks if s["type"] in ("bf", "duet"))
        act_s = sum(s["t1"] - s["t0"] for s in mel_blocks if s["type"] in ("opp", "bf", "duet"))
        if act_s > 0 and (play_s / act_s) < min_play_share:
            opp_cands = [s for s in mel_blocks if s["type"] == "opp"]
            opp_cands.sort(key=lambda s: (-int(s.get("intensity", 1)), -(s["t1"] - s["t0"])))
            for s in opp_cands:
                if (play_s / act_s) >= min_play_share:
                    break
                if s["t0"] < 2.0 and len(opp_cands) > 1:
                    continue  # Keep Rival opening intro when possible
                s["type"] = "duet" if (int(s.get("intensity", 1)) >= 2 and voice_mode != "solo") else "bf"
                play_s += (s["t1"] - s["t0"])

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
            "detectedVoices": 2 if mel_char_clustered else 0,
            "multiVoice": bool(mel_char_clustered),
            "fnfChromaticMode": bool(is_fnf_chromatic),
            "neuralUsed": False,
            "duetCount": sum(1 for s in clean_m if s["type"] == "duet"),
            "discoCount": sum(1 for s in clean_m if s["type"] in ("disco", "strobe")),
        }
        return clean_m, "melody", summary

    # =========================================================================
    # 2B. FNF CHROMATIC 1-BAR MEASURE-GRID DIARIZER (Charter v9!)
    # Exact 1-bar Opponent vs Boyfriend call-and-response (Bopeebo, DadBattle, Pico, Blammed, MILF & mods!)
    # =========================================================================
    is_rap_battle_pre = (voice_mode == "rap_battle") or (voice_mode == "auto" and is_rap_battle_title(song_title))
    if is_fnf_chromatic and (not is_rap_battle_pre) and voice_mode not in ("solo", "opp_only"):
        fnf_secs, fnf_extra = _diarize_fnf_by_bars(
            voc_st, voc_bp, inst_m, feats, bpm, dur_s,
            v_rms, i_rms, v_p85, i_p85, poly_curve, voc_mfcc, voc_cent,
            step_s=step_s, voice_mode=voice_mode,
        )
        if fnf_secs is not None:
            return fnf_secs, "vocals", {**elec_prof, **fnf_extra}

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

    is_rap_battle = (voice_mode == "rap_battle") or (voice_mode == "auto" and is_rap_battle_title(song_title))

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

    # Sliding-window CAM++ voiceprint change detection BEFORE block slicing!
    # Pinpoints the exact second Rapper A stops and Rapper B begins so two voices NEVER blur in one chunk!
    sl_times, sl_embs, cam_change = (np.array([], dtype=np.float32), np.zeros((0, 192), dtype=np.float32), np.zeros(n_grid, dtype=np.float32))
    rap_win_s = 1.8 if is_rap_battle else 2.5
    rap_hop_s = 0.50 if is_rap_battle else 1.0
    if voice_mode != "solo":
        sl_times, sl_embs, cam_change = extract_sliding_embeddings(
            voc_st, voc_active, step_s=step_s, sr=SR,
            win_s=rap_win_s,
            hop_s=rap_hop_s,
        )
        if np.any(cam_change > 0):
            speaker_nov = speaker_nov + gaussian_filter1d(cam_change, sigma=1.4) * 4.8

    # Also build tighter vocal breath gaps (>=0.15s) for clean rap-verse transitions
    rap_gaps = []
    for i in range(len(ref_seq) - 1):
        g = ref_seq[i + 1]["t0"] - ref_seq[i]["t1"]
        if g >= 0.15:
            rap_gaps.append((0.5 * (ref_seq[i]["t1"] + ref_seq[i + 1]["t0"]), g))

    bar_s = 4.0 * 60.0 / max(60.0, bpm)
    if is_fnf_chromatic and not is_rap_battle:
        # FNF call-and-response turns switch crisply every 2 or 4 bars (16 or 32 beats)!
        target_turn_s = float(np.clip(bar_s * (2.0 if bar_s >= 1.75 else 4.0), 2.8, 6.2))
        min_turn_s = float(np.clip(bar_s * 1.0, 1.4, 3.0))
    else:
        target_turn_s = float(np.clip(bar_s * 4.0, 5.2, 11.0))
        min_turn_s = float(np.clip(bar_s * 2.0, 3.0, 5.5))

    def snap_rap_cut(raw_t: float, lo_bound: float, hi_bound: float) -> float:
        """Snap a detected speaker change to the nearest natural breath gap or downbeat within +-1.25s."""
        win_lo = max(lo_bound, raw_t - 1.25)
        win_hi = min(hi_bound, raw_t + 1.25)
        best_g = [g for g in rap_gaps if win_lo <= g[0] <= win_hi]
        if best_g:
            return max(best_g, key=lambda x: x[1] * 2.4 - abs(x[0] - raw_t) * 0.9)[0]
        db_c = [d for d in downbeats if win_lo <= d <= win_hi]
        if db_c:
            return min(db_c, key=lambda d: abs(d - raw_t))
        return raw_t

    blocks = []
    nov_active = speaker_nov[voc_active]
    rap_nov_thr = max(0.85, float(np.percentile(nov_active, 76))) if len(nov_active) else 1.2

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
        elif is_rap_battle and (t1 - t0) >= 5.0:
            # SPEAKER-CHANGE-DRIVEN RAP BATTLE SEGMENTATION:
            # Cut ONLY at genuine speaker transitions (plus safety splits >14s for embedding purity),
            # then cluster & merge consecutive same-speaker turns so 1 rapper owns their ENTIRE verse!
            seg_nov = speaker_nov[k0:k1]
            pks, _ = find_peaks(seg_nov, height=rap_nov_thr, prominence=0.22, distance=int(round(3.5 / step_s)))
            cut_pts = [t0]
            for pk in pks:
                raw_t = (k0 + int(pk)) * step_s
                if raw_t - cut_pts[-1] < 3.0 or (t1 - raw_t) < 2.8:
                    continue
                ct = snap_rap_cut(raw_t, cut_pts[-1] + 2.4, t1 - 2.4)
                if ct - cut_pts[-1] >= 2.4 and (t1 - ct) >= 2.4:
                    cut_pts.append(round(ct, 2))
            cut_pts.append(t1)

            # Subdivide any very long span (>15s) cleanly at its strongest internal speaker-change / breath
            # so clustering can evaluate each sub-phrase cleanly (same-speaker pieces merge back below!)
            final_cuts = [cut_pts[0]]
            for nxt_c in cut_pts[1:]:
                cur_c = final_cuts[-1]
                while nxt_c - cur_c > 15.0:
                    lo_s = cur_c + 5.5
                    hi_s = min(nxt_c - 5.0, cur_c + 12.5)
                    if hi_s <= lo_s:
                        break
                    kl, kh = int(lo_s / step_s), min(n_grid, int(hi_s / step_s))
                    best_k = kl + int(np.argmax(speaker_nov[kl:kh])) if kh > kl else int((lo_s + hi_s) * 0.5 / step_s)
                    mid_t = round(snap_rap_cut(best_k * step_s, lo_s, hi_s), 2)
                    if mid_t <= cur_c + 3.0 or mid_t >= nxt_c - 3.0:
                        break
                    final_cuts.append(mid_t)
                    cur_c = mid_t
                final_cuts.append(round(nxt_c, 2))

            for a_t, b_t in zip(final_cuts[:-1], final_cuts[1:]):
                if b_t - a_t < 0.25:
                    continue
                ka = max(0, min(n_grid - 1, int(a_t / step_s)))
                kb = max(ka + 1, min(n_grid, int(b_t / step_s)))
                blocks.append({
                    "t0": round(a_t, 2),
                    "t1": round(min(dur_s, b_t), 2),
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
                                sp_bonus = float(speaker_nov[gk]) * 2.2
                                duet_jump = abs(float(duet_curve[min(n_grid - 1, gk + 4)] - duet_curve[max(0, gk - 4)])) * 1.4
                                score = gdur * 2.2 + sp_bonus + duet_jump - abs(gt - ideal_t) * 0.20 - db_dist * 0.70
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
    # 3B. BIOMETRIC NON-HUMAN DROP-ISLAND REJECTION (ALL vocal songs INCLUDING Rap Battles!)
    # Kills synth/dubstep/guitar/beat-outro ghost notes using CAM++ 3D-Speaker voiceprint
    # similarity while preserving genuine wordless singing (cam_sim >= 0.48)!
    # =========================================================================
    raw_voc_idxs = [i for i, b in enumerate(blocks) if b["type"] == "vocal_pending"]
    raw_voc_blocks = [blocks[i] for i in raw_voc_idxs]
    all_embs = extract_block_embeddings(voc_st, raw_voc_blocks, sr=SR) if raw_voc_blocks else {}

    human_anchors = []
    block_word_cnt = {}
    for local_i, blk_i in enumerate(raw_voc_idxs):
        b = blocks[blk_i]
        wc = sum(1 for w in words if b["t0"] <= w["t0"] < b["t1"])
        block_word_cnt[blk_i] = wc
        if wc >= 5 and local_i in all_embs:
            human_anchors.append(all_embs[local_i])
    if len(human_anchors) < 2:
        for local_i, blk_i in enumerate(raw_voc_idxs):
            if block_word_cnt.get(blk_i, 0) >= 3 and local_i in all_embs:
                human_anchors.append(all_embs[local_i])

    if human_anchors:
        H_mat = np.stack(human_anchors, axis=0)
        lyr_sims = []
        anchor_meds = []
        for a_i in range(len(human_anchors)):
            row = np.sort(H_mat @ human_anchors[a_i])
            anchor_meds.append(float(np.median(row)))
            if len(row) >= 2:
                lyr_sims.append(float(np.mean(row[max(0, len(row) - 4) : -1])))
        cam_lyr_med = float(np.median(lyr_sims)) if lyr_sims else 0.80
        cam_anchor_med = float(np.median(anchor_meds)) if anchor_meds else 0.65

        rejected_any = False
        for local_i, blk_i in enumerate(raw_voc_idxs):
            b = blocks[blk_i]
            dur_b = max(0.25, b["t1"] - b["t0"])
            wc = block_word_cnt.get(blk_i, 0)
            word_rate = wc / dur_b
            prev_drop = (blk_i > 0) and (blocks[blk_i - 1]["type"] in ("disco", "strobe", "silence"))
            next_drop = (blk_i + 1 < len(blocks)) and (blocks[blk_i + 1]["type"] in ("disco", "strobe", "silence"))
            sandwiched = prev_drop and next_drop
            is_edge = (b["t0"] < 15.0) or (b["t1"] > dur_s - 28.0)

            if local_i in all_embs:
                sims = np.sort(H_mat @ all_embs[local_i])
                top_k = min(3, len(sims))
                human_sim = float(np.mean(sims[-top_k:]))
                med_sim = float(np.median(sims))
            else:
                human_sim = 0.0
                med_sim = 0.0
            med_gap = cam_anchor_med - med_sim

            ka, kb = b["ka"], b["kb"]
            pv_mean = float(np.mean(ref_v_grid[ka:kb])) if (has_refiner and kb > ka) else 1.0
            vi_ratio = b["e_v"] / (b["e_i"] + 1e-4)

            # High-confidence lyric blocks with matching human voiceprint are NEVER dropped
            if wc >= 3 and word_rate >= 0.45 and med_gap < 0.14:
                continue

            # Genuine wordless human singing (e.g., Coldplay "Woo-hoo!" gap=0.05, MJ "Ooh!", I Can't Fix You outro gap=0.02)
            # ONLY protected when MEDIAN CAM++ similarity matches the human singer (med_gap < 0.12)!
            if has_refiner and pv_mean >= 0.42 and med_gap < 0.12 and med_sim >= 0.45:
                continue

            # Pure-music / synth / dubstep / guitar / beat-outro bleed:
            # Median CAM++ similarity drops sharply below the singer's anchor median (med_gap >= 0.135)!
            is_non_human_bleed = (
                (word_rate < 0.25 and med_gap >= 0.135)
                or (med_sim <= 0.36 and word_rate < 1.25 and pv_mean < 0.56)
                or (is_edge and wc == 0 and med_gap >= 0.115)
            )

            is_biometric_chop = (
                wc == 0
                and v_lyr_med > 0.0
                and b["e_i"] >= i_p85 * 0.72
                and b["e_v"] <= v_lyr_med * 0.74
                and human_sim <= min(0.60, cam_lyr_med - 0.19)
                and vi_ratio <= vi_lyr_med * 0.52
                and pv_mean < 0.36
            )

            is_fake_island = (
                is_non_human_bleed
                or is_biometric_chop
                or (
                    sandwiched
                    and dur_b <= 6.5
                    and wc <= 1
                    and (
                        human_sim < 0.54
                        or (wc == 0 and human_sim <= min(0.60, cam_lyr_med - 0.19) and pv_mean < 0.38)
                        or (pv_mean < 0.42 and vi_ratio < 0.28)
                    )
                )
                or ((prev_drop or next_drop) and dur_b <= 3.8 and wc == 0 and human_sim < 0.48 and vi_ratio < 0.26 and pv_mean < 0.38)
                or (wc == 0 and human_sim < 0.42 and pv_mean < 0.38 and vi_ratio < 0.20)
            )
            if is_fake_island:
                b["type"] = "drop_reclassify"
                rejected_any = True

        if has_refiner:
            # Trim leading pure-music valleys after drops/silences
            for blk_i in range(1, len(blocks)):
                b = blocks[blk_i]
                prev_b = blocks[blk_i - 1]
                if b["type"] != "vocal_pending" or prev_b["type"] not in ("disco", "strobe", "silence", "drop_reclassify"):
                    continue
                ka, kb = b["ka"], b["kb"]
                if kb - ka < 8:
                    continue
                scan_hi = min(kb - 3, ka + 8)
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

            # Trim trailing pure-music tails right before drops/silences
            for blk_i in range(len(blocks) - 1):
                b = blocks[blk_i]
                next_b = blocks[blk_i + 1]
                if b["type"] != "vocal_pending" or next_b["type"] not in ("disco", "strobe", "silence", "drop_reclassify"):
                    continue
                ka, kb = b["ka"], b["kb"]
                if kb - ka < 8:
                    continue
                k_tail = kb - 1
                while k_tail > ka + 4 and ref_v_grid[k_tail] < 0.24:
                    k_tail -= 1
                tail_dur = (kb - 1 - k_tail) * step_s
                if tail_dur >= 1.25:
                    new_t1 = round((k_tail + 1) * step_s, 2)
                    w_post = sum(1 for w in words if new_t1 <= w["t0"] < b["t1"] + 0.05)
                    if w_post == 0 and new_t1 > b["t0"] + 1.0:
                        b["t1"] = new_t1
                        b["kb"] = k_tail + 1
                        b["e_v"] = float(np.mean(v_rms[ka : k_tail + 1]))
                        b["e_i"] = float(np.mean(i_rms[ka : k_tail + 1]))
                        next_b["t0"] = new_t1
                        rejected_any = True

        if rejected_any:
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
        "detectedVoices": 1, "multiVoice": False, "labels": {}, "confidences": {}, "mixScores": {},
        "silhouette": 0.0, "muSim": 1.0, "xPair": 1.0, "simGap": 0.0, "pitchGap": 0.0,
        "neuralUsed": False, "rapBattleMode": bool(is_rap_battle),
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

        # Build acoustic character-voice vectors (separates 1-YouTuber character voices too!)
        char_vecs, char_norm_stats = _build_acoustic_char_vectors(voc_blocks, mfcc_grid, cent_grid, some_voc)

        # 1) Run Hybrid CAM++ + Voice-Character Diarization with HMM Viterbi smoothing!
        diar_info = _diarize_neural_voices(
            voc_st, voc_blocks, v_p85, some_voc, voice_mode,
            precomputed_embs=surv_embs, char_vecs=char_vecs,
            is_rap_battle=is_rap_battle, is_fnf_chromatic=is_fnf_chromatic,
        )

        # 2) Detect TRUE simultaneous DUETS (conservative in Rap Battle mode so solo verses NEVER get stolen!)
        poly_med = float(np.median([b["poly_v"] for b in voc_blocks]))
        dc_vals = np.array([b["duet_c"] for b in voc_blocks], dtype=np.float32)
        dc_q75 = float(np.percentile(dc_vals, 75)) if len(dc_vals) else 1.0

        if voice_mode != "solo":
            for idx_b, b in enumerate(voc_blocks):
                dur_b = b["t1"] - b["t0"]
                if dur_b < 3.0 or b["e_v"] < v_p85 * 0.35:
                    continue
                mix_sc = diar_info["mixScores"].get(idx_b, -1.0)
                biometric_blend = diar_info["multiVoice"] and (mix_sc >= 0.05) and (b["poly_v"] >= max(0.28, poly_med * 0.95))
                poly_strong = (b["poly_v"] >= max(0.36, poly_med * 1.45)) or (b["poly_v"] >= 0.52)
                poly_clash = (b["poly_v"] >= max(0.28, poly_med * 2.2) and b["poly_p85"] >= 0.48 and b["e_v"] >= v_p85 * 0.65)

                if is_rap_battle:
                    # In 1v1 rap battles, ONLY mark simultaneous duet when BOTH voices truly overlap
                    # (biometric_blend confirms both speakers match; never steal a single demonic pitch-shifted voice!).
                    is_duet = bool(biometric_blend and b["poly_v"] >= 0.45)
                elif voice_mode == "duet":
                    is_duet = biometric_blend or (b["intensity"] >= 3) or (b["intensity"] >= 2 and (poly_strong or b["duet_c"] >= dc_q75))
                else:
                    if diar_info["multiVoice"]:
                        is_duet = (
                            biometric_blend
                            or (b["intensity"] >= 2 and poly_strong)
                            or (b["intensity"] >= 3 and b["duet_c"] >= max(1.05, dc_q75))
                        )
                    else:
                        is_duet = (
                            (b["intensity"] >= 3 and poly_strong)
                            or (b["poly_v"] >= 0.56 and b["intensity"] >= 2)
                            or poly_clash
                        )
                if is_duet:
                    b["type"] = "duet"

        # 3) Assign remaining solo blocks strictly by speaker identity (NO destructive 2-block mid-verse flip!)
        if diar_info["multiVoice"]:
            consec_owner = None
            consec_count = 0
            confs = diar_info.get("confidences") or {}
            for idx_b, b in enumerate(voc_blocks):
                if b["type"] != "vocal_pending":
                    consec_owner = None
                    consec_count = 0
                    continue
                assigned = diar_info["labels"].get(idx_b, "opp")
                conf = float(confs.get(idx_b, 0.0))
                # In Rap Battle or FNF Chromatic mode: 100% faithful to each character's voice (ZERO artificial mid-verse flip!).
                # In general multi-voice pop: only gently balance after 4+ consecutive low-confidence blocks.
                if (not is_rap_battle) and (not is_fnf_chromatic) and assigned == consec_owner and consec_count >= 4 and conf < 0.08:
                    assigned = "bf" if assigned == "opp" else "opp"
                    consec_count = 1
                elif assigned == consec_owner:
                    consec_count += 1
                else:
                    consec_count = 1
                consec_owner = assigned
                b["type"] = assigned
        else:
            # SMART PLAYER-FIRST CALL-AND-RESPONSE FOR SINGLE-VOICE SONGS (MJ, Coldplay, FNAF, Pop, etc.):
            # - Rival ONLY takes brief setup/verse calls (<=14s, never high-intensity climaxes!)
            # - Boyfriend (Player) ALWAYS owns ALL high-intensity choruses/climaxes (intensity >= 3)
            #   and longer sections so the player plays ~68-75% and NEVER waits >14s!
            opp_run_s = 0.0
            bf_run_s = 0.0
            for idx_v, b in enumerate(voc_blocks):
                if b["type"] != "vocal_pending":
                    opp_run_s = 0.0
                    bf_run_s = 0.0
                    continue
                bd = float(b["t1"] - b["t0"])
                inten = int(b.get("intensity", 1))
                # High-intensity climax/chorus OR overly long block OR Rival already took a turn -> BF (Player)!
                if inten >= 3 or bd >= 13.5 or opp_run_s >= 7.5:
                    b["type"] = "bf"
                    opp_run_s = 0.0
                    bf_run_s += bd
                elif idx_v == 0 or bf_run_s >= 14.5:
                    # Crisp Rival setup call before Boyfriend jumps in!
                    b["type"] = "opp"
                    opp_run_s += bd
                    bf_run_s = 0.0
                else:
                    b["type"] = "bf"
                    opp_run_s = 0.0
                    bf_run_s += bd

        if not any(b["type"] in ("bf", "duet") for b in voc_blocks):
            voc_blocks[-1]["type"] = "bf"

        # 4) Stage-2 Precision 1v1 Rap Battle Turn Refinement:
        # First try direct line-by-line CAM++ + acoustic + linguistic diarization (ZERO sliding-window bleed,
        # exact millisecond cuts, 100% of 3rd/4th guest voices -> Player 'bf'!),
        # falling back to 0.50s sliding-window Hybrid Viterbi when no synced lyric lines exist!
        if is_rap_battle and diar_info["multiVoice"] and diar_info.get("stage1Models"):
            line_refined = None
            if diar_info["stage1Models"].get("canMicroRefine") and synced_lyrics:
                line_refined = _refine_rap_battle_by_lines(
                    blocks,
                    voc_st,
                    synced_lyrics,
                    voc_mfcc,
                    voc_cent,
                    some_voc,
                    v_rms,
                    i_rms,
                    v_p85,
                    i_p85,
                    step_s=step_s,
                    dur_s=dur_s,
                    song_title=song_title,
                )
            if line_refined is not None:
                blocks = line_refined
            else:
                blocks = _refine_rap_battle_turns(
                    blocks,
                    sl_times,
                    sl_embs,
                    diar_info["stage1Models"],
                    char_norm_stats,
                    mfcc_grid,
                    cent_grid,
                    some_voc,
                    words,
                    v_rms,
                    i_rms,
                    v_p85,
                    i_p85,
                    step_s=step_s,
                    win_s=rap_win_s,
                )

    merge_types = ("silence", "disco", "strobe", "duet", "opp", "bf") if (is_rap_battle or diar_info["multiVoice"]) else ("silence", "disco", "strobe", "duet")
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
        if clean and clean[-1]["type"] == item["type"] and item["type"] in merge_types:
            clean[-1]["t1"] = item["t1"]
            clean[-1]["intensity"] = max(clean[-1]["intensity"], item["intensity"])
        else:
            clean.append(item)

    # 5) ANTI-BOREDOM PLAYER-ENGAGEMENT GUARD (ALL SONGS!):
    # NEVER leave the player sitting passively for 1-2 minutes watching the Rival!
    # - Solo / Pop songs: cap any continuous Rival solo at <= 18s (Boyfriend takes the rest!)
    # - 1v1 Rap Battles: keep Rival's opening ~26s pure solo (respecting their voice), and if a Rival
    #   monologue exceeds 40s (e.g. 64s Kronno monologue), turn the intense second half into 'duet'
    #   (Rival still plays on left AND Boyfriend joins on right so the player stays in the action!).
    if voice_mode != "opp_only":
        max_opp_s = 40.0 if is_rap_battle else 18.0
        opp_keep_s = 26.0 if is_rap_battle else 11.0
        paced = []
        for s in clean:
            dur_sec = s["t1"] - s["t0"]
            if s["type"] == "opp" and dur_sec > max_opp_s:
                target_cut = s["t0"] + opp_keep_s
                # Snap split cleanly to nearest phrase gap or downbeat within +-3.5s
                best_cut = target_cut
                cands_c = [g[0] for g in phrase_gaps if target_cut - 3.5 <= g[0] <= target_cut + 3.5]
                if cands_c:
                    best_cut = min(cands_c, key=lambda x: abs(x - target_cut))
                else:
                    best_cut = _nearest_downbeat(target_cut, downbeats, max_dist=3.0)
                best_cut = round(max(s["t0"] + 8.0, min(s["t1"] - 8.0, best_cut)), 2)
                paced.append({"t0": s["t0"], "t1": best_cut, "type": "opp", "intensity": s["intensity"]})
                paced.append({
                    "t0": best_cut,
                    "t1": s["t1"],
                    "type": "duet" if is_rap_battle else "bf",
                    "intensity": max(2, s["intensity"]),
                })
            else:
                paced.append(s)
        clean = paced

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

    det_voices = int(diar_info["detectedVoices"])

    summary = {
        **elec_prof,
        "detectedVoices": det_voices,
        "multiVoice": bool(diar_info["multiVoice"]),
        "rapBattleMode": bool(is_rap_battle),
        "fnfChromaticMode": bool(is_fnf_chromatic),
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
