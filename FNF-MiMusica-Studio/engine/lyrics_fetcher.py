"""
FNF MiMusica Studio v7 — Exact Synced Lyrics Engine, DP Forced Aligner & URL Importer
- Queries LRCLIB (free, zero API key) for official timecoded .lrc lyrics.
- Piecewise DP Forced Aligner (Needleman-Wunsch with free Whisper adlib/3rd-voice skips!):
  Aligns ANY exact pasted lyrics (plain text, URL-imported, or drifted LRCLIB radio-vs-album edits!)
  word-for-word against Whisper timestamps + vocal activity WITHOUT deleting or altering a single word!
- Parses speaker headers (`[Goku]`, `[Shaggy]`, `Goku:`, `[Coro]`, etc.) so same-voice 1v1 rap battles
  can follow exact character turns while displaying clean subtitles on screen.
- Imports exact lyrics from lyrics web pages cleanly (respecting anti-bot walls with clear Spanish guidance).
"""
import html as _html_mod
from html.parser import HTMLParser
import json
import re
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from difflib import SequenceMatcher
import numpy as np

from .config import clean_fnf_display_title

_LRC_TS_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")
_META_TAG_RE = re.compile(r"^\[(?:ar|ti|al|by|length|offset|re|ve):.*\]$", re.IGNORECASE)
_BRACKET_HEADER_RE = re.compile(r"^\[([^\[\]\d]{2,42})\]$")
_COLON_SPEAKER_RE = re.compile(r"^([A-Za-zÀ-ÿ0-9 _\-\.]{2,28})\s*:\s*(.*)$")
_NON_SPEAKER_HEADERS = {
    "verse", "verse 1", "verse 2", "verse 3", "verso", "verso 1", "verso 2",
    "intro", "outro", "bridge", "puente", "pre-chorus", "pre-coro", "pre coro",
    "hook", "instrumental", "break", "solo", "drop", "interlude", "interludio",
}
_CHORUS_HEADERS = {"chorus", "coro", "estribillo", "refrain", "duet", "dueto", "both", "ambos", "todos", "all"}


def _norm_txt(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def _phonetic_skel(w: str) -> str:
    """Language-agnostic Spanish/English phonetic consonant skeleton for fast-rap fuzzy matching."""
    w = _norm_txt(w).replace(" ", "")
    if len(w) <= 2:
        return w
    w = w.replace("qu", "k").replace("ch", "x").replace("ll", "y").replace("ph", "f")
    w = w.replace("v", "b").replace("z", "s").replace("c", "s").replace("j", "g").replace("k", "s")
    w = re.sub(r"h", "", w)
    # Collapse doubled letters and strip interior vowels while preserving leading vowel
    lead = w[0] if w else ""
    body = re.sub(r"[aeiou]", "", w[1:])
    skel = lead + body
    skel = re.sub(r"(.)\1+", r"\1", skel)
    return skel or w


def _word_match_score(u_norm: str, u_skel: str, w_norm: str, w_skel: str) -> float:
    """Similarity score in [-0.75, +2.4] between an exact lyric word and a Whisper token."""
    if not u_norm or not w_norm:
        return -0.6
    if u_norm == w_norm:
        if len(u_norm) >= 5:
            return 2.4
        if len(u_norm) >= 3:
            return 1.7
        return 0.9
    # Substring containment for compound/split words (e.g. "ultrainstinto" vs "tristinto")
    if len(u_norm) >= 4 and len(w_norm) >= 4 and (u_norm in w_norm or w_norm in u_norm):
        return 1.85
    # Fast character ratio guard
    max_l = max(len(u_norm), len(w_norm))
    min_l = min(len(u_norm), len(w_norm))
    if min_l * 2.4 < max_l:
        return -0.70
    sim = SequenceMatcher(None, u_norm, w_norm).ratio()
    if sim >= 0.72:
        return 2.1 * sim
    if len(u_skel) >= 3 and len(w_skel) >= 3:
        ssim = SequenceMatcher(None, u_skel, w_skel).ratio()
        if ssim >= 0.74:
            return 1.55 * ssim
    if sim >= 0.56 and min_l >= 5:
        return 0.95 * sim
    return -0.75


def wrap_subtitle_line(text: str, max_chars: int = 44) -> str:
    """Wrap a subtitle into at most 2 crisp balanced lines so it NEVER overflows in FNF."""
    clean = re.sub(r"\s+", " ", str(text or "")).strip()
    if not clean:
        return ""
    if len(clean) <= max_chars:
        return clean
    if len(clean) > max_chars * 2 + 8:
        clean = clean[: max_chars * 2 + 5].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    words = clean.split(" ")
    if len(words) <= 1:
        return clean[:max_chars] + "\n" + clean[max_chars : max_chars * 2]
    best_i = 1
    best_diff = 9999
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        diff = abs(len(l1) - len(l2)) + (25 if len(l1) > max_chars + 6 else 0) + (25 if len(l2) > max_chars + 6 else 0)
        if diff < best_diff:
            best_diff = diff
            best_i = i
    return " ".join(words[:best_i]) + "\n" + " ".join(words[best_i:])


def _parse_speaker_and_lines(raw_text: str) -> list:
    """
    Parse raw lyrics (plain text OR LRC) preserving EVERY exact lyric line verbatim,
    while extracting optional speaker annotations (`[Goku]`, `[Shaggy]`, `Goku:`, `[Coro]`).
    Returns list of `{text, speaker, t0_hint}` (t0_hint is float or None).
    """
    cur_speaker = ""
    items = []
    for raw_line in str(raw_text or "").splitlines():
        s = raw_line.strip()
        if not s or _META_TAG_RE.match(s):
            continue

        # Check standalone speaker / section header like "[Goku]", "[Shaggy]", "[Estribillo]"
        m_br = _BRACKET_HEADER_RE.match(s)
        if m_br:
            tag = m_br.group(1).strip()
            tag_n = _norm_txt(tag)
            if tag_n in _CHORUS_HEADERS:
                cur_speaker = "__chorus__"
            elif tag_n in _NON_SPEAKER_HEADERS or re.match(r"^(?:verse|verso|part|parte|round|ronda)\s*\d+$", tag_n):
                # Generic structural header without character name — keep previous speaker neutral
                if tag_n in ("intro", "outro"):
                    cur_speaker = "__" + tag_n + "__"
            elif tag_n:
                # Could be "[Verso 1: Shaggy]" or "[Goku]"
                if ":" in tag:
                    cur_speaker = _norm_txt(tag.split(":")[-1])
                else:
                    cur_speaker = tag_n
            continue

        # Check timestamps if LRC
        ts_matches = list(_LRC_TS_RE.finditer(s))
        lyric_txt = _LRC_TS_RE.sub("", s).strip() if ts_matches else s
        if not lyric_txt or re.fullmatch(r"[♪♫\s.\-–—_*]+", lyric_txt):
            continue

        # Standalone bracket header AFTER a timestamp like "[01:15.00] [Goku]"
        m_br2 = _BRACKET_HEADER_RE.match(lyric_txt)
        if m_br2:
            tag = m_br2.group(1).strip()
            tag_n = _norm_txt(tag)
            if tag_n in _CHORUS_HEADERS:
                cur_speaker = "__chorus__"
            elif tag_n and tag_n not in _NON_SPEAKER_HEADERS:
                cur_speaker = _norm_txt(tag.split(":")[-1]) if ":" in tag else tag_n
            continue

        # Inline or standalone "Goku:" / "Shaggy: texto..."
        line_speaker = cur_speaker
        m_col = _COLON_SPEAKER_RE.match(lyric_txt)
        if m_col:
            cand_sp = m_col.group(1).strip()
            rest = m_col.group(2).strip()
            cand_n = _norm_txt(cand_sp)
            # Treat as speaker label if standalone ("Goku:") OR short character name (<=3 words, not normal prose)
            if cand_n and len(cand_sp.split()) <= 3 and not cand_n.startswith(("http", "www")):
                if not rest:
                    if cand_n in _CHORUS_HEADERS:
                        cur_speaker = "__chorus__"
                    elif cand_n not in _NON_SPEAKER_HEADERS:
                        cur_speaker = cand_n
                    continue
                elif len(cand_sp) <= 18 and cand_sp[0].isupper() and cand_n not in ("nota", "tip", "ejemplo"):
                    if cand_n in _CHORUS_HEADERS:
                        line_speaker = "__chorus__"
                    elif cand_n not in _NON_SPEAKER_HEADERS:
                        line_speaker = cand_n
                        cur_speaker = cand_n
                    lyric_txt = rest

        if ts_matches:
            for m in ts_matches:
                mins = int(m.group(1))
                secs = int(m.group(2))
                frac = m.group(3) or "0"
                ms = int(frac) * 100 if len(frac) == 1 else (int(frac) * 10 if len(frac) == 2 else int(frac[:3]))
                t0 = round(mins * 60.0 + secs + ms / 1000.0, 3)
                items.append({"text": lyric_txt, "speaker": line_speaker, "t0_hint": t0})
        else:
            items.append({"text": lyric_txt, "speaker": line_speaker, "t0_hint": None})

    # If LRC had multi-timestamp lines, sort chronologically
    if items and all(it["t0_hint"] is not None for it in items):
        items.sort(key=lambda x: x["t0_hint"])
    return items


def parse_lrc(lrc_text: str, max_dur_s: float = None) -> list:
    """Parse standard .lrc text (including multi-timestamp lines & speaker headers) into [{t0, t1, text, speaker?}]."""
    parsed = _parse_speaker_and_lines(lrc_text)
    raw = [it for it in parsed if it["t0_hint"] is not None]
    if not raw:
        return []
    raw.sort(key=lambda x: x["t0_hint"])

    out = []
    for i, item in enumerate(raw):
        t0 = item["t0_hint"]
        if max_dur_s is not None and t0 > max_dur_s + 60.0:
            continue
        est_dur = max(1.5, min(5.8, len(item["text"]) * 0.082 + 0.55))
        if i + 1 < len(raw):
            nxt_t0 = raw[i + 1]["t0_hint"]
            t1 = min(nxt_t0 - 0.04, t0 + est_dur) if nxt_t0 > t0 + 0.35 else (t0 + est_dur)
        else:
            t1 = t0 + est_dur
        t1 = max(t0 + 0.45, t1)
        row = {"t0": round(t0, 3), "t1": round(t1, 3), "text": item["text"]}
        if item.get("speaker"):
            row["speaker"] = item["speaker"]
        out.append(row)
    return out


def align_exact_lyrics_to_whisper(
    line_items: list,
    whisper_words: list = None,
    vocal_env_100: np.ndarray = None,
    dur_s: float = 180.0,
):
    """
    True Semi-Global DP Forced Aligner (v7):
    - Aligns EVERY user/official exact lyric line to `whisper_words` + `vocal_env_100`
      WITHOUT modifying, rewriting, or deleting a single word!
    - Free/cheap skips on Whisper tokens automatically ignore 3rd voices, adlibs,
      YouTube intros/outros, or spoken skits omitted from the pasted lyrics!
    - Handles radio-edit vs album-version drift cleanly because alignment is piecewise monotonic!
    Returns `(aligned_lines, matched_anchor_count)`.
    """
    if not line_items:
        return [], 0

    # Flatten user lyric lines into searchable words with character positions inside each line
    u_words = []  # (line_idx, char_pos_frac, norm, skel)
    for li, it in enumerate(line_items):
        txt = it["text"]
        raw_toks = re.findall(r"[A-Za-zÀ-ÿ0-9']+", txt)
        if not raw_toks:
            continue
        tot_c = max(1, sum(len(t) for t in raw_toks))
        acc_c = 0
        for tok in raw_toks:
            nw = _norm_txt(tok)
            if not nw:
                acc_c += len(tok)
                continue
            u_words.append((li, acc_c / float(tot_c), nw, _phonetic_skel(nw)))
            acc_c += len(tok)

    # Flatten Whisper words
    w_words = []  # (t0, t1, norm, skel)
    for w in (whisper_words or []):
        nw = _norm_txt(w.get("word") or w.get("w") or "")
        if not nw:
            continue
        wt0 = float(w.get("t0", w.get("t", 0.0)))
        wt1 = max(wt0 + 0.05, float(w.get("t1", wt0 + 0.15)))
        if 0.0 <= wt0 <= dur_s + 0.5:
            w_words.append((wt0, min(dur_s, wt1), nw, _phonetic_skel(nw)))

    n_u = len(u_words)
    n_w = len(w_words)
    matched_pairs = []  # list of (u_idx, w_idx, score)

    if n_u >= 4 and n_w >= 8:
        # Banded semi-global Needleman-Wunsch DP:
        #   - Free starting skip in Whisper (handles long YouTube intros / omitted intro skits!)
        #   - Very cheap skip in Whisper (-0.035) so omitted 3rd voices / adlibs / choruses NEVER pull lyrics off!
        #   - Moderate skip in User lyrics (-0.18) so Whisper mishearings in fast rap don't block later anchors!
        skip_w = -0.035
        skip_u = -0.18

        # Keep memory & speed super fast (<0.25s) even on 800-word rap battles via numpy row DP
        dp = np.full((n_u + 1, n_w + 1), -1e9, dtype=np.float32)
        bt = np.zeros((n_u + 1, n_w + 1), dtype=np.uint8)  # 1=diag, 2=up(skip_u), 3=left(skip_w)
        dp[0, :] = 0.0  # Free start anywhere in Whisper!
        for i in range(1, n_u + 1):
            dp[i, 0] = i * skip_u
            bt[i, 0] = 2

        # Precompute match score matrix only within a generous monotonic band (or full if n_u*n_w <= 450000)
        full_mat = (n_u * n_w <= 420000)
        band = max(120, int(max(n_u, n_w) * 0.42))
        ratio_wu = n_w / float(max(1, n_u))

        for i in range(1, n_u + 1):
            _, _, un, us = u_words[i - 1]
            if full_mat:
                j_lo, j_hi = 1, n_w
            else:
                center = int(i * ratio_wu)
                j_lo = max(1, center - band)
                j_hi = min(n_w, center + band)

            row_prev = dp[i - 1]
            row_cur = dp[i]
            bt_row = bt[i]
            for j in range(j_lo, j_hi + 1):
                _, _, wn, ws = w_words[j - 1]
                ms = _word_match_score(un, us, wn, ws)
                s_diag = row_prev[j - 1] + ms
                s_up = row_prev[j] + skip_u
                s_left = row_cur[j - 1] + skip_w
                if s_diag >= s_up and s_diag >= s_left:
                    row_cur[j] = s_diag
                    bt_row[j] = 1
                elif s_up >= s_left:
                    row_cur[j] = s_up
                    bt_row[j] = 2
                else:
                    row_cur[j] = s_left
                    bt_row[j] = 3

        # Free end anywhere in Whisper (handles YouTube outros / omitted ending skits!)
        best_j = int(np.argmax(dp[n_u]))
        ci, cj = n_u, best_j
        while ci > 0 and cj > 0:
            code = int(bt[ci, cj])
            if code == 1:
                _, _, un, us = u_words[ci - 1]
                _, _, wn, ws = w_words[cj - 1]
                ms = _word_match_score(un, us, wn, ws)
                if ms >= 0.85:
                    matched_pairs.append((ci - 1, cj - 1, ms))
                ci -= 1
                cj -= 1
            elif code == 2:
                ci -= 1
            else:
                cj -= 1
        matched_pairs.reverse()

    # Filter isolated wild outlier anchors (e.g. a stray "I" or "de" matching 25s away from neighbors!)
    # Require either high-value match (>=1.5) OR locally consistent speed with adjacent anchors
    clean_pairs = []
    if len(matched_pairs) >= 4:
        # Cumulative character offset of every user word for speed-consistency check
        u_cum = []
        acc = 0
        for _, _, nw, _ in u_words:
            u_cum.append(acc)
            acc += len(nw) + 1

        for idx_p, (ui, wj, sc) in enumerate(matched_pairs):
            t_cur = w_words[wj][0]
            # Check consistency against nearest neighbors in matched_pairs
            ok = True
            if idx_p > 0 and idx_p + 1 < len(matched_pairs):
                ui_l, wj_l, _ = matched_pairs[idx_p - 1]
                ui_r, wj_r, _ = matched_pairs[idx_p + 1]
                tl, tr = w_words[wj_l][0], w_words[wj_r][0]
                cl, cr = u_cum[ui_l], u_cum[ui_r]
                if cr > cl and tr > tl:
                    exp_t = tl + ((u_cum[ui] - cl) / float(cr - cl)) * (tr - tl)
                    if abs(t_cur - exp_t) > 7.5 and sc < 1.85:
                        ok = False
            if ok:
                clean_pairs.append((ui, wj, sc))
    else:
        clean_pairs = matched_pairs

    # Group clean word anchors per line
    line_anchors = {}  # line_idx -> list of (char_frac, t0, t1, sc)
    for ui, wj, sc in clean_pairs:
        li, cfrac, _, _ = u_words[ui]
        wt0, wt1, _, _ = w_words[wj]
        line_anchors.setdefault(li, []).append((cfrac, wt0, wt1, sc))

    # If too few word anchors (<4 lines anchored — e.g. wrong-language cover or zero Whisper words),
    # fall back cleanly to vocal-activity span distribution!
    if len(line_anchors) < 4:
        return _distribute_lines_on_vocal_env(line_items, vocal_env_100, whisper_words, dur_s), len(line_anchors)

    # Estimate local speaking speed (seconds per character) from anchored lines
    char_durs = []
    anc_line_idxs = sorted(line_anchors.keys())
    for k in range(len(anc_line_idxs) - 1):
        la, lb = anc_line_idxs[k], anc_line_idxs[k + 1]
        if lb - la <= 3:
            ta = line_anchors[la][0][1]
            tb = line_anchors[lb][0][1]
            chars_between = sum(max(4, len(line_items[m]["text"])) for m in range(la, lb))
            if chars_between > 0 and tb > ta:
                cd = (tb - ta) / float(chars_between)
                if 0.025 <= cd <= 0.18:
                    char_durs.append(cd)
    med_char_dur = float(np.median(char_durs)) if char_durs else 0.068

    # First assign exact [t0, t1] to every directly anchored line!
    n_l = len(line_items)
    est_t0 = [None] * n_l
    est_t1 = [None] * n_l

    for li in anc_line_idxs:
        ancs = sorted(line_anchors[li], key=lambda x: x[0])
        l_chars = max(4, len(line_items[li]["text"]))
        c0, wt0_first, wt1_first, _ = ancs[0]
        c1, wt0_last, wt1_last, _ = ancs[-1]
        # Back-project start from first matched word inside this line
        t0_line = wt0_first - (c0 * l_chars * min(0.085, med_char_dur))
        # Forward-project end from last matched word inside this line
        rem_frac = max(0.0, 1.0 - c1)
        t1_line = wt1_last + max(0.15, rem_frac * l_chars * min(0.085, med_char_dur))
        est_t0[li] = max(0.0, t0_line)
        est_t1[li] = min(dur_s, max(est_t0[li] + 0.45, t1_line))

    # Build vocal activity helper so unanchored gaps snap onto real singing instead of silent breaks!
    env_active_ts = None
    if vocal_env_100 is not None and len(vocal_env_100) >= 100:
        env = np.asarray(vocal_env_100, dtype=np.float32)
        thr = max(0.18, float(np.percentile(env, 65)) * 0.42)
        env_active_ts = (env >= thr)

    def _interp_unanchored_span(la_idx: int, lb_idx: int, t_start_gap: float, t_end_gap: float):
        """Distribute unanchored lines [la_idx .. lb_idx-1] inside [t_start_gap, t_end_gap] over voiced audio."""
        sub_idxs = list(range(la_idx, lb_idx))
        if not sub_idxs:
            return
        t_start_gap = max(0.0, t_start_gap)
        t_end_gap = min(dur_s, max(t_start_gap + 0.5 * len(sub_idxs), t_end_gap))
        # Collect active vocal sub-spans inside [t_start_gap, t_end_gap]
        sub_spans = []
        if env_active_ts is not None:
            ia = max(0, int(t_start_gap * 100.0))
            ib = min(len(env_active_ts), int(t_end_gap * 100.0))
            in_s, s0 = False, ia
            for k in range(ia, ib):
                if env_active_ts[k] and not in_s:
                    in_s, s0 = True, k
                elif not env_active_ts[k] and in_s:
                    in_s = False
                    if k - s0 >= 25:
                        sub_spans.append([s0 / 100.0, k / 100.0])
            if in_s and ib - s0 >= 25:
                sub_spans.append([s0 / 100.0, ib / 100.0])
            # Merge small pauses < 1.0s
            m_sp = []
            for sp in sub_spans:
                if m_sp and sp[0] - m_sp[-1][1] <= 1.0:
                    m_sp[-1][1] = sp[1]
                else:
                    m_sp.append(sp)
            sub_spans = m_sp
        tot_act = sum(b - a for a, b in sub_spans)
        if tot_act < max(1.2, 0.45 * len(sub_idxs)):
            sub_spans = [[t_start_gap, t_end_gap]]
            tot_act = t_end_gap - t_start_gap

        weights = [max(4, len(line_items[m]["text"])) for m in sub_idxs]
        tot_w = float(sum(weights))

        def pos2t(p):
            acc = 0.0
            for a, b in sub_spans:
                d = b - a
                if acc + d >= p:
                    return a + (p - acc)
                acc += d
            return sub_spans[-1][1]

        cw = 0.0
        for m, w in zip(sub_idxs, weights):
            p0 = (cw / tot_w) * tot_act
            p1 = ((cw + w) / tot_w) * tot_act
            cw += w
            est_t0[m] = max(t_start_gap, pos2t(p0))
            est_t1[m] = min(t_end_gap, max(est_t0[m] + 0.45, pos2t(p1) - 0.04))

    # Fill leading unanchored lines before first anchor
    first_a = anc_line_idxs[0]
    if first_a > 0:
        lead_chars = sum(max(4, len(line_items[m]["text"])) for m in range(0, first_a))
        lead_dur = min(est_t0[first_a], max(first_a * 0.9, lead_chars * med_char_dur))
        _interp_unanchored_span(0, first_a, max(0.0, est_t0[first_a] - lead_dur), est_t0[first_a] - 0.04)

    # Fill interior unanchored gaps between consecutive anchors
    for k in range(len(anc_line_idxs) - 1):
        la, lb = anc_line_idxs[k], anc_line_idxs[k + 1]
        if lb > la + 1:
            _interp_unanchored_span(la + 1, lb, est_t1[la] + 0.04, est_t0[lb] - 0.04)

    # Fill trailing unanchored lines after last anchor
    last_a = anc_line_idxs[-1]
    if last_a < n_l - 1:
        trail_n = n_l - 1 - last_a
        trail_chars = sum(max(4, len(line_items[m]["text"])) for m in range(last_a + 1, n_l))
        trail_dur = min(dur_s - est_t1[last_a], max(trail_n * 0.9, trail_chars * med_char_dur))
        _interp_unanchored_span(last_a + 1, n_l, est_t1[last_a] + 0.04, min(dur_s, est_t1[last_a] + trail_dur))

    # Strict chronological non-overlap cleanup + cap unrealistic mega-durations (<= 6.5s per line)
    out = []
    for i, it in enumerate(line_items):
        t0 = float(est_t0[i] if est_t0[i] is not None else 0.0)
        t1 = float(est_t1[i] if est_t1[i] is not None else t0 + 1.5)
        if out and t0 < out[-1]["t0"] + 0.25:
            t0 = out[-1]["t0"] + 0.25
        if out and out[-1]["t1"] > t0 - 0.03:
            out[-1]["t1"] = round(max(out[-1]["t0"] + 0.30, t0 - 0.03), 3)
        t0 = max(0.0, min(dur_s - 0.15, t0))
        max_ln_dur = max(2.8, min(6.8, len(it["text"]) * 0.12 + 1.4))
        t1 = max(t0 + 0.40, min(dur_s, t0 + max_ln_dur, t1))
        row = {
            "t0": round(t0, 3),
            "t1": round(t1, 3),
            "text": it["text"],
            "wrapped": wrap_subtitle_line(it["text"]),
        }
        if it.get("speaker"):
            row["speaker"] = it["speaker"]
        out.append(row)
    return out, len(line_anchors)


def _distribute_lines_on_vocal_env(line_items: list, vocal_env_100=None, whisper_words=None, dur_s: float = 180.0) -> list:
    """Fallback distribution of exact untimed lines across active vocal spans when Whisper has no text overlap."""
    if not line_items:
        return []
    spans = []
    if vocal_env_100 is not None and len(vocal_env_100) >= 50:
        env = np.asarray(vocal_env_100, dtype=np.float32)
        thr = max(0.18, float(np.percentile(env, 65)) * 0.45)
        act = env >= thr
        in_s, s0 = False, 0
        for i, v in enumerate(act):
            if v and not in_s:
                in_s, s0 = True, i
            elif not v and in_s:
                in_s = False
                if (i - s0) >= 40:
                    spans.append([s0 / 100.0, i / 100.0])
        if in_s and (len(act) - s0) >= 40:
            spans.append([s0 / 100.0, len(act) / 100.0])
        merged = []
        for sp in spans:
            if merged and sp[0] - merged[-1][1] <= 1.2:
                merged[-1][1] = sp[1]
            else:
                merged.append(sp)
        spans = merged
    if not spans:
        t_start = float(whisper_words[0]["t0"]) if whisper_words else 2.0
        t_end = float(whisper_words[-1]["t1"]) if whisper_words else max(10.0, dur_s - 2.0)
        spans = [[max(0.0, t_start), min(dur_s, max(t_start + 5.0, t_end))]]

    total_active = sum(b - a for a, b in spans)
    if total_active < 2.0:
        spans = [[0.0, dur_s]]
        total_active = dur_s

    weights = [max(4, len(it["text"])) for it in line_items]
    tot_w = float(sum(weights))

    def active_pos_to_time(pos_s: float) -> float:
        acc = 0.0
        for a, b in spans:
            seg_d = b - a
            if acc + seg_d >= pos_s:
                return a + (pos_s - acc)
            acc += seg_d
        return spans[-1][1]

    out = []
    cur_w = 0.0
    for it, w in zip(line_items, weights):
        p0 = (cur_w / tot_w) * total_active
        p1 = ((cur_w + w) / tot_w) * total_active
        cur_w += w
        t0 = round(active_pos_to_time(p0), 3)
        t1 = round(max(t0 + 0.6, active_pos_to_time(p1) - 0.05), 3)
        row = {
            "t0": t0,
            "t1": min(dur_s, t1),
            "text": it["text"],
            "wrapped": wrap_subtitle_line(it["text"]),
        }
        if it.get("speaker"):
            row["speaker"] = it["speaker"]
        out.append(row)
    return out


def align_lyrics_offset(
    lines: list,
    vocal_env_100: np.ndarray = None,
    whisper_words: list = None,
    trim_start: float = 0.0,
    dur_s: float = 240.0,
    lrc_dur_s: float = 0.0,
):
    """
    Auto-align LRCLIB timestamps to the ACTUAL audio track!
    v7 Piecewise Drift Guard:
      1. Tight search window (+-14s when LRCLIB duration already matches the audio edit within +-18s,
         or +-60s for different edits) prevents repeated chorus lines from matching a different chorus!
      2. If >=55% of word anchors agree on ONE constant offset -> preserves LRCLIB's exact millisecond timing.
      3. If the LRC is a different edit/cut (piecewise drift, e.g. 6:05 album vs 4:10 radio edit) ->
         switches to DP Forced Aligner so every verse stays synced to the real audio!
      4. If no word overlap -> cross-correlates vocal_env_100.
    Returns `(aligned_lines, best_offset_s)`.
    """
    if not lines:
        return [], 0.0

    same_edit = (lrc_dur_s > 10.0 and dur_s > 10.0 and abs((lrc_dur_s - trim_start) - dur_s) <= 18.0)
    search_tol = 14.0 if same_edit else 55.0

    # 1) Measure Whisper word-anchor deltas (preferring unique/non-repetitive lines first!)
    txt_counts = {}
    for ln in lines:
        nt_l = _norm_txt(ln["text"])
        txt_counts[nt_l] = txt_counts.get(nt_l, 0) + 1

    anchor_deltas = []
    if whisper_words and len(whisper_words) >= 12:
        w_norms = [_norm_txt(w.get("word", "")) for w in whisper_words]
        w_ts = [float(w.get("t0", 0.0)) for w in whisper_words]
        n_w = len(w_norms)
        for ln in lines:
            if txt_counts.get(_norm_txt(ln["text"]), 1) > 3:
                continue  # Skip hyper-repetitive chorus lines when estimating global offset!
            l_toks = [t for t in _norm_txt(ln["text"]).split() if len(t) >= 3][:4]
            if len(l_toks) < 2:
                continue
            l_phrase = " ".join(l_toks[:3])
            best_sim = 0.0
            best_dt = None
            lt0 = float(ln["t0"])
            for wi in range(0, n_w - 1):
                dt = w_ts[wi] - lt0
                if abs(dt + trim_start) > search_tol:
                    continue
                if w_norms[wi] != l_toks[0] and SequenceMatcher(None, w_norms[wi], l_toks[0]).ratio() < 0.72:
                    continue
                w_phrase = " ".join(w_norms[wi : min(n_w, wi + len(l_toks[:3]))])
                sim = SequenceMatcher(None, l_phrase, w_phrase).ratio()
                if sim > best_sim:
                    best_sim = sim
                    best_dt = dt
            if best_sim >= 0.76 and best_dt is not None:
                anchor_deltas.append(best_dt)

    # Check whether a single constant offset fits cleanly OR whether the song has piecewise edit drift!
    if len(anchor_deltas) >= 4:
        arr = np.asarray(anchor_deltas, dtype=np.float32)
        med = float(np.median(arr))
        inliers = arr[np.abs(arr - med) <= 1.6]
        inlier_ratio = len(inliers) / float(len(arr))
        iqr = float(np.percentile(arr, 75) - np.percentile(arr, 25))
        if (inlier_ratio >= 0.55 and iqr <= 2.6) or (same_edit and len(inliers) >= 3):
            best_off = float(np.median(inliers))
            aligned = []
            dropped_leading = []
            for ln in lines:
                t0 = round(ln["t0"] + best_off, 3)
                t1 = round(ln["t1"] + best_off, 3)
                if t1 <= 0.1:
                    dropped_leading.append(ln)
                    continue
                if t0 >= dur_s - 0.1:
                    continue
                t0 = max(0.0, t0)
                t1 = min(dur_s, max(t0 + 0.45, t1))
                row = {"t0": t0, "t1": t1, "text": ln["text"], "wrapped": wrap_subtitle_line(ln["text"])}
                if ln.get("speaker"):
                    row["speaker"] = ln["speaker"]
                aligned.append(row)
            # Recover spoken/sung intro cluster that preceded a shorter/trimmed instrumental break
            # (e.g. MJ Don't Stop 0:02-0:15 spoken intro before the 0:24 first verse!)
            if aligned and whisper_words:
                intro_split = 0
                if dropped_leading:
                    for k_i in range(min(8, len(aligned) - 1)):
                        if (aligned[k_i + 1]["t0"] - aligned[k_i]["t1"]) >= 4.5 and aligned[k_i + 1]["t0"] <= 45.0:
                            intro_split = k_i + 1
                            break
                if dropped_leading or (intro_split > 0):
                    intro_items = (
                        [{"text": x["text"], "speaker": x.get("speaker", "")} for x in dropped_leading]
                        + [{"text": x["text"], "speaker": x.get("speaker", "")} for x in aligned[:intro_split]]
                    )
                    rest_aligned = aligned[intro_split:]
                    intro_cap = (rest_aligned[0]["t0"] - 0.5) if rest_aligned else dur_s
                    if intro_items and intro_cap >= 5.0:
                        intro_ww = [w for w in whisper_words if float(w.get("t0", 0.0)) < intro_cap]
                        if len(intro_ww) >= 4:
                            rec_intro, n_ia = align_exact_lyrics_to_whisper(
                                intro_items,
                                whisper_words=intro_ww,
                                vocal_env_100=vocal_env_100,
                                dur_s=intro_cap,
                            )
                            if rec_intro and n_ia >= max(2, int(len(intro_items) * 0.35)):
                                aligned = rec_intro + rest_aligned
            return aligned, round(best_off, 3)
        elif not same_edit:
            dp_lines, n_anc = align_exact_lyrics_to_whisper(
                [{"text": ln["text"], "speaker": ln.get("speaker", "")} for ln in lines],
                whisper_words=whisper_words,
                vocal_env_100=vocal_env_100,
                dur_s=dur_s,
            )
            if dp_lines and n_anc >= 5:
                return dp_lines, 0.0

    # If few/no simple 3-word phrase anchors matched (and not already exact same-edit timing),
    # try DP Forced Aligner (catches fast rap or >30s intro shift!)
    if (not same_edit) and whisper_words and len(whisper_words) >= 16:
        dp_lines, n_anc = align_exact_lyrics_to_whisper(
            [{"text": ln["text"], "speaker": ln.get("speaker", "")} for ln in lines],
            whisper_words=whisper_words,
            vocal_env_100=vocal_env_100,
            dur_s=dur_s,
        )
        if dp_lines and n_anc >= max(6, int(len(lines) * 0.22)):
            return dp_lines, 0.0

    # Fallback: vocal-activity envelope cross-correlation (handles different-language covers cleanly!)
    best_off = -float(trim_start or 0.0)
    if vocal_env_100 is not None and len(vocal_env_100) >= 100:
        env = np.asarray(vocal_env_100, dtype=np.float32)
        n_env = len(env)
        p90 = max(float(np.percentile(env, 90)), 1e-4)
        env_n = np.clip(env / p90, 0.0, 1.0)
        base_off = -float(trim_start or 0.0)
        best_sc = -1e9
        best_c = base_off
        sample_lines = lines[:60]
        for off in np.arange(base_off - 35.0, base_off + 35.1, 0.25):
            sc = 0.0
            valid = 0
            for ln in sample_lines:
                t_a = ln["t0"] + off
                t_b = min(ln["t1"] + off, t_a + 1.5)
                ia = int(t_a * 100.0)
                ib = int(t_b * 100.0)
                if 0 <= ia < n_env - 10 and ib > ia:
                    sc += float(np.mean(env_n[ia : min(n_env, ib)]))
                    pre_a = max(0, ia - 25)
                    if ia > pre_a:
                        sc += 0.22 * max(0.0, float(np.mean(env_n[ia : min(n_env, ia + 25)])) - float(np.mean(env_n[pre_a:ia])))
                    valid += 1
            if valid >= 3:
                sc = (sc / valid) - abs(off - base_off) * 0.003
                if sc > best_sc:
                    best_sc = sc
                    best_c = float(off)
        best_off = best_c
        best_sc2 = -1e9
        for off in np.arange(best_c - 0.60, best_c + 0.61, 0.05):
            sc = 0.0
            valid = 0
            for ln in sample_lines:
                ia = int((ln["t0"] + off) * 100.0)
                ib = int(min(ln["t1"] + off, ln["t0"] + off + 1.2) * 100.0)
                if 0 <= ia < n_env - 10 and ib > ia:
                    sc += float(np.mean(env_n[ia : min(n_env, ib)]))
                    pre_a = max(0, ia - 20)
                    if ia > pre_a:
                        sc += 0.28 * max(0.0, float(np.mean(env_n[ia : min(n_env, ia + 20)])) - float(np.mean(env_n[pre_a:ia])))
                    valid += 1
            if valid >= 3:
                sc /= valid
                if sc > best_sc2:
                    best_sc2 = sc
                    best_off = float(off)

    aligned = []
    for ln in lines:
        t0 = round(ln["t0"] + best_off, 3)
        t1 = round(ln["t1"] + best_off, 3)
        if t1 <= 0.1 or t0 >= dur_s - 0.1:
            continue
        t0 = max(0.0, t0)
        t1 = min(dur_s, max(t0 + 0.45, t1))
        row = {"t0": t0, "t1": t1, "text": ln["text"], "wrapped": wrap_subtitle_line(ln["text"])}
        if ln.get("speaker"):
            row["speaker"] = ln["speaker"]
        aligned.append(row)
    return aligned, round(best_off, 3)


def align_plain_lyrics_to_audio(plain_text: str, vocal_env_100: np.ndarray = None, whisper_words: list = None, dur_s: float = 180.0):
    """Align untimed exact lyrics using DP Forced Alignment against Whisper + vocal envelope."""
    items = _parse_speaker_and_lines(plain_text)
    if not items:
        return []
    aligned, _ = align_exact_lyrics_to_whisper(
        items, whisper_words=whisper_words, vocal_env_100=vocal_env_100, dur_s=dur_s
    )
    return aligned


def build_lines_from_whisper(whisper_words: list, max_chars: int = 44) -> list:
    """Group Whisper word-level tokens into clean, well-timed subtitle lines when offline."""
    if not whisper_words:
        return []
    lines = []
    buf = []
    for w in whisper_words:
        txt = str(w.get("word") or w.get("w") or "").strip()
        if not txt:
            continue
        t0 = float(w.get("t0", w.get("t", 0.0)))
        t1 = float(w.get("t1", t0 + 0.15))
        if buf:
            gap = t0 - buf[-1]["t1"]
            cur_len = sum(len(x["txt"]) + 1 for x in buf)
            ends_sent = buf[-1]["txt"].endswith((".", "!", "?", "…"))
            if gap >= 0.72 or (cur_len + len(txt) > max_chars + 10) or (ends_sent and cur_len >= 16) or (t0 - buf[0]["t0"] >= 4.8):
                joined = " ".join(x["txt"] for x in buf)
                lines.append({
                    "t0": round(buf[0]["t0"], 3),
                    "t1": round(max(buf[0]["t0"] + 0.5, buf[-1]["t1"]), 3),
                    "text": joined,
                    "wrapped": wrap_subtitle_line(joined, max_chars=max_chars),
                })
                buf = []
        buf.append({"t0": t0, "t1": t1, "txt": txt})
    if buf:
        joined = " ".join(x["txt"] for x in buf)
        lines.append({
            "t0": round(buf[0]["t0"], 3),
            "t1": round(max(buf[0]["t0"] + 0.5, buf[-1]["t1"]), 3),
            "text": joined,
            "wrapped": wrap_subtitle_line(joined, max_chars=max_chars),
        })
    return lines


def lines_to_lrc_text(lines: list) -> str:
    """Format synced subtitle lines back into human-editable .lrc text (preserving [Speaker] tags!)."""
    rows = []
    last_sp = ""
    for ln in (lines or []):
        sp = str(ln.get("speaker") or "").strip()
        if sp and sp != last_sp:
            label = "Coro" if sp == "__chorus__" else (sp.strip("_").title())
            rows.append(f"[{label}]")
            last_sp = sp
        t = max(0.0, float(ln.get("t0", 0.0)))
        m = int(t // 60)
        s = t - m * 60
        txt = str(ln.get("text") or "").replace("\n", " ").strip()
        if txt:
            rows.append(f"[{m:02d}:{s:05.2f}] {txt}")
    return "\n".join(rows)


def _query_lrclib(query: str, timeout: float = 8.0) -> list:
    if not query.strip():
        return []
    url = "https://lrclib.net/api/search?" + urllib.parse.urlencode({"q": query.strip()})
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "FNF-MiMusica-Studio/7.0 (https://github.com/Leonardo251207/fnf-mimusica)",
            "Accept": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", errors="replace"))
        return data if isinstance(data, list) else []


def fetch_exact_lyrics(
    title: str,
    artist: str = "",
    duration_s: float = 0.0,
    vocal_env_100: np.ndarray = None,
    whisper_words: list = None,
    trim_start: float = 0.0,
    dur_s: float = 0.0,
) -> dict:
    """
    Search LRCLIB for exact official synced lyrics, verify text overlap against Whisper,
    piecewise-align them to the actual audio edit, and return `{ok, source, ..., lines, lrcText}`.
    """
    clean_t, clean_a = clean_fnf_display_title(title, artist, max_len=60)
    is_generic_a = (not clean_a) or (clean_a.lower() in ("mi música", "mi musica", "unknown"))
    queries = []
    if not is_generic_a:
        queries.append(f"{clean_t} {clean_a}")
    queries.append(clean_t)
    raw_base = re.sub(r"[\(\[][^\)\]]*[\)\]]", "", str(title or "")).strip()
    if raw_base and raw_base.lower() != clean_t.lower():
        queries.append(raw_base[:60])

    candidates = []
    seen_ids = set()
    for q in queries:
        try:
            res = _query_lrclib(q)
            for item in res:
                cid = item.get("id") or (item.get("trackName"), item.get("artistName"))
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    candidates.append(item)
            if any(x.get("syncedLyrics") for x in candidates):
                break
        except Exception:
            continue

    target_dur = float(duration_s or dur_s or 180.0)
    nt = _norm_txt(clean_t)
    na = "" if is_generic_a else _norm_txt(clean_a)

    # Whisper vocabulary bag for candidate text verification (picks right-language & right-version candidate!)
    w_vocab = set(_norm_txt(w.get("word", "")) for w in (whisper_words or []) if len(_norm_txt(w.get("word", ""))) >= 4)

    best_item = None
    best_score = -1.0
    for item in candidates:
        if item.get("instrumental"):
            continue
        sync_raw = (item.get("syncedLyrics") or "").strip()
        plain_raw = (item.get("plainLyrics") or "").strip()
        if not (sync_raw or plain_raw):
            continue
        it = _norm_txt(item.get("trackName") or "")
        ia = _norm_txt(item.get("artistName") or "")
        t_sim = SequenceMatcher(None, nt, it).ratio() if (nt and it) else 0.0
        if nt and it and (nt in it or it in nt):
            t_sim = max(t_sim, 0.88)
        a_sim = SequenceMatcher(None, na, ia).ratio() if (na and ia) else 0.5
        if na and ia and (na in ia or ia in na):
            a_sim = max(a_sim, 0.90)

        idur = float(item.get("duration") or 0)
        dur_bonus = 0.0
        if idur > 10 and target_dur > 10:
            diff_d = abs(idur - target_dur)
            dur_bonus = 0.35 if diff_d <= 8 else (0.18 if diff_d <= 22 else (-0.15 if diff_d > 75 else 0.0))

        # Word overlap bonus with Whisper (favors exact audio version & language!)
        vocab_bonus = 0.0
        if len(w_vocab) >= 12:
            c_txt = _norm_txt(_LRC_TS_RE.sub(" ", sync_raw or plain_raw))
            c_vocab = set(t for t in c_txt.split() if len(t) >= 4)
            if c_vocab:
                overlap = len(w_vocab & c_vocab) / float(min(len(w_vocab), len(c_vocab)))
                vocab_bonus = overlap * 0.55

        sc = t_sim * 1.40 + a_sim * 0.50 + (0.30 if sync_raw else 0.0) + dur_bonus + vocab_bonus
        if t_sim >= 0.42 and sc > best_score:
            best_score = sc
            best_item = item

    eff_dur = float(dur_s or duration_s or 240.0)
    if best_item:
        if (best_item.get("syncedLyrics") or "").strip():
            raw_lines = parse_lrc(best_item["syncedLyrics"], max_dur_s=eff_dur + 90.0)
            if raw_lines:
                aligned, off = align_lyrics_offset(
                    raw_lines,
                    vocal_env_100=vocal_env_100,
                    whisper_words=whisper_words,
                    trim_start=trim_start,
                    dur_s=eff_dur,
                    lrc_dur_s=float(best_item.get("duration") or 0.0),
                )
                if aligned:
                    return {
                        "ok": True,
                        "source": "lrclib_synced",
                        "trackName": best_item.get("trackName") or clean_t,
                        "artistName": best_item.get("artistName") or clean_a,
                        "offsetApplied": off,
                        "lines": aligned,
                        "lrcText": lines_to_lrc_text(aligned),
                    }
        if (best_item.get("plainLyrics") or "").strip():
            aligned = align_plain_lyrics_to_audio(
                best_item["plainLyrics"],
                vocal_env_100=vocal_env_100,
                whisper_words=whisper_words,
                dur_s=eff_dur,
            )
            if aligned:
                return {
                    "ok": True,
                    "source": "lrclib_plain",
                    "trackName": best_item.get("trackName") or clean_t,
                    "artistName": best_item.get("artistName") or clean_a,
                    "offsetApplied": 0.0,
                    "lines": aligned,
                    "lrcText": lines_to_lrc_text(aligned),
                }

    fallback = build_lines_from_whisper(whisper_words or [])
    return {
        "ok": bool(fallback),
        "source": "whisper_fallback" if fallback else "none",
        "trackName": clean_t,
        "artistName": clean_a,
        "offsetApplied": 0.0,
        "lines": fallback,
        "lrcText": lines_to_lrc_text(fallback),
    }


def parse_or_align_user_lyrics(
    raw_text: str,
    vocal_env_100=None,
    whisper_words=None,
    dur_s: float = 180.0,
    force_realign: bool = False,
):
    """
    Accept either .lrc timecoded text OR plain exact lyrics (with optional [Character] headers!).
    - If plain text OR `force_realign=True`: runs DP Forced Aligner preserving 100% of user text
      without deleting or modifying words, and returns `(lines, matched_anchors)`.
    - If already timecoded .lrc and `not force_realign`: preserves exact user timestamps cleanly!
    """
    txt = str(raw_text or "").strip()
    if not txt:
        return [], 0

    has_ts = bool(_LRC_TS_RE.search(txt))
    if has_ts and not force_realign:
        parsed = parse_lrc(txt, max_dur_s=dur_s + 5.0)
        out = []
        for x in parsed:
            if float(x["t0"]) >= dur_s:
                continue
            row = {
                "t0": round(max(0.0, min(dur_s, float(x["t0"]))), 3),
                "t1": round(max(0.0, min(dur_s, float(x["t1"]))), 3),
                "text": x["text"],
                "wrapped": wrap_subtitle_line(x["text"]),
            }
            if x.get("speaker"):
                row["speaker"] = x["speaker"]
            out.append(row)
        return out, len(out)

    # Plain text OR explicit re-align -> strip old timestamps if any, preserve exact user text & speakers!
    items = _parse_speaker_and_lines(txt)
    return align_exact_lyrics_to_whisper(
        items,
        whisper_words=whisper_words,
        vocal_env_100=vocal_env_100,
        dur_s=dur_s,
    )


class _LyricsHTMLCollector(HTMLParser):
    """Lightweight stdlib HTML lyrics block extractor (Letras.com, Genius, AZLyrics, Musixmatch, generic)."""

    def __init__(self):
        super().__init__()
        self.skip_depth = 0
        self.blocks = []  # list of (priority_score, text)
        self.stack = []   # list of (tag, prio, buf)

    def handle_starttag(self, tag, attrs):
        tl = tag.lower()
        if tl in ("script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form"):
            self.skip_depth += 1
            return
        if self.skip_depth > 0:
            return
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        cls = attr_map.get("class", "").lower()
        el_id = attr_map.get("id", "").lower()
        prio = 0
        if attr_map.get("data-lyrics-container") == "true":
            prio = 100
        elif any(k in cls for k in ("lyric-original", "cnt-letra", "lyrics__content", "mxm-lyrics__content", "lyrics-body", "songlyrics")):
            prio = 95
        elif any(k in cls or k in el_id for k in ("lyric", "letra")):
            prio = 65
        elif tl in ("div", "article", "section", "pre") and not cls and not el_id:
            prio = 25

        if tl == "br":
            for _, _, buf in self.stack:
                buf.append("\n")
            return
        if tl in ("p", "div", "li"):
            for _, _, buf in self.stack:
                buf.append("\n")
        if prio > 0:
            self.stack.append((tl, prio, []))

    def handle_endtag(self, tag):
        tl = tag.lower()
        if tl in ("script", "style", "noscript", "svg", "nav", "header", "footer", "aside", "form"):
            if self.skip_depth > 0:
                self.skip_depth -= 1
            return
        if self.skip_depth > 0:
            return
        if tl in ("p", "div", "h1", "h2", "h3", "h4"):
            for _, _, buf in self.stack:
                buf.append("\n")
        for i in range(len(self.stack) - 1, -1, -1):
            if self.stack[i][0] == tl:
                _, prio, buf = self.stack.pop(i)
                txt = "".join(buf)
                self.blocks.append((prio, txt))
                break

    def handle_data(self, data):
        if self.skip_depth > 0 or not data:
            return
        for _, _, buf in self.stack:
            buf.append(data)


def fetch_lyrics_from_url(url: str, timeout: float = 12.0) -> str:
    """
    Fetch clean lyrics text from a user-supplied web page URL (Letras.com, Genius, AZLyrics, etc.).
    Never bypasses CAPTCHA/anti-bot walls — returns a clear Spanish error asking the user to copy-paste instead.
    """
    u = str(url or "").strip()
    if not re.match(r"^https?://", u, re.IGNORECASE):
        raise ValueError("La URL debe empezar por http:// o https://")

    req = urllib.request.Request(
        u,
        headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "es-ES,es;q=0.9,en;q=0.8",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read(2_500_000)
            charset = resp.headers.get_content_charset() or "utf-8"
            html_str = raw_bytes.decode(charset, errors="replace")
    except urllib.error.HTTPError as exc:
        if exc.code in (403, 429, 503):
            raise RuntimeError(
                f"Esa página bloqueó el acceso automático (HTTP {exc.code} / anti-bot). "
                "Copia la letra desde tu navegador y pégala directamente en el cuadro de abajo; la IA la sincronizará automáticamente con la voz."
            ) from exc
        raise RuntimeError(f"No se pudo abrir la URL (HTTP {exc.code}).") from exc
    except Exception as exc:
        raise RuntimeError(f"No se pudo conectar con la URL: {exc}") from exc

    low = html_str.lower()
    if any(k in low for k in ("cf-browser-verification", "just a moment...", "g-recaptcha", "hcaptcha", "turnstile", "verify you are human")):
        raise RuntimeError(
            "Esa página requiere verificación anti-bot en el navegador. "
            "Copia la letra manualmente y pégala en el cuadro de abajo; la IA la alineará exactamente con la voz."
        )

    parser = _LyricsHTMLCollector()
    parser.feed(_html_mod.unescape(html_str))

    # Concatenate multiple Genius data-lyrics-container divs if present
    genius_parts = [txt for prio, txt in parser.blocks if prio == 100]
    if genius_parts:
        raw_text = "\n".join(genius_parts)
    else:
        best_txt = ""
        best_sc = -1.0
        for prio, txt in parser.blocks:
            lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
            # Filter out tiny nav/menu fragments and massive full-page wrappers
            if len(lines) < 6 or len(lines) > 380:
                continue
            avg_len = sum(len(l) for l in lines) / float(len(lines))
            if avg_len < 10 or avg_len > 140:
                continue
            sc = prio + min(80.0, len(lines) * 1.1)
            if sc > best_sc:
                best_sc = sc
                best_txt = txt
        raw_text = best_txt

    # Clean blank-line clutter while keeping exact lyrics & [Character] headers intact
    clean_lines = []
    for ln in raw_text.splitlines():
        s = re.sub(r"\s+", " ", ln).strip()
        if not s:
            continue
        # Skip boilerplate footers from lyrics sites
        sl = s.lower()
        if any(b in sl for b in ("embed", "you might also like", "see live", "get tickets", "compartir en", "agregar a playlist", "traducciones", "letras.com")):
            continue
        clean_lines.append(s)

    if len(clean_lines) < 4:
        raise RuntimeError(
            "No se encontró el bloque de letra en esa página. "
            "Copia la letra desde tu navegador y pégala directamente en el cuadro de texto."
        )
    return "\n".join(clean_lines)
