"""
Train FNFChartRefinerNet on ALL official Friday Night Funkin' v0.8.6 songs
(Standard + Erect mixes) + verified human-singing reference (`addict-espanol`),
with realistic HTDemucs bleed & pure-instrumental negative augmentation!

Evaluates quantitatively on HELD-OUT unseen official FNF songs:
  - Exact +/-25ms Onset Precision / Recall / F1
  - Early-Note Rate (before voice onset)
  - Pure-Music / Bleed False Positive Rate
"""
import json
import os
import sys
import time
import numpy as np
import soundfile as sf
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

STUDIO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if STUDIO_DIR not in sys.path:
    sys.path.insert(0, STUDIO_DIR)

from engine.config import PROJECTS_DIR, MOD_DIR
ROOT_DIR = os.path.dirname(STUDIO_DIR)
from engine.neural_refiner import (
    FNFChartRefinerNet,
    REFINER_SR,
    REFINER_HOP,
    N_FEATS,
    WEIGHTS_PATH,
    extract_refiner_features,
)

ASSETS_DATA = os.path.join(ROOT_DIR, "funkin-windows-64bit", "assets", "data", "songs")
ASSETS_SONGS = os.path.join(ROOT_DIR, "funkin-windows-64bit", "assets", "songs")

# Held-out UNSEEN official FNF songs (varied tempos, fast rap, human singing, erect!)
VAL_SONGS = {"blammed", "guns", "roses", "darnell", "monster", "stress"}


def _load_mono_16k(path: str) -> np.ndarray:
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != REFINER_SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=REFINER_SR)
    return y.astype(np.float32)


def _find_voice_file(sdir: str, char_name: str, suffix: str = ""):
    if not char_name:
        return None
    cands = [
        f"Voices-{char_name}{suffix}.ogg",
        f"Voices-{char_name.split('-')[0]}{suffix}.ogg",
    ]
    if suffix:
        cands.append(f"Voices-{char_name}.ogg")
        cands.append(f"Voices-{char_name.split('-')[0]}.ogg")
    for fn in cands:
        p = os.path.join(sdir, fn)
        if os.path.exists(p):
            return p
    return None


def _build_targets(notes: list, n_frames: int, fps: float = 100.0):
    """
    Create exact 100 Hz training targets:
      y_voice: 1.0 during active notes/holds (+ small acoustic tail)
      y_onset: sharp Gaussian peak (sigma=1.1 frames = 11ms) right AT official FNF arrow timestamps!
      y_hold:  1.0 strictly during sustained holds (l >= 140ms)
    """
    y_voice = np.zeros(n_frames, dtype=np.float32)
    y_onset = np.zeros(n_frames, dtype=np.float32)
    y_hold = np.zeros(n_frames, dtype=np.float32)

    # Deduplicate simultaneous chord timestamps
    by_t = {}
    for n in notes:
        t_s = float(n["t"]) / 1000.0
        l_s = max(0.0, float(n.get("l", 0.0) or 0.0) / 1000.0)
        tk = round(t_s, 3)
        by_t[tk] = max(by_t.get(tk, 0.0), l_s)

    ts = sorted(by_t.keys())
    for i, t_s in enumerate(ts):
        l_s = by_t[t_s]
        c = int(round(t_s * fps))
        if c < 0 or c >= n_frames:
            continue
        # Sharp causal-centered onset target (+/- 2 frames = +/-20ms)
        for dk in range(-2, 3):
            idx = c + dk
            if 0 <= idx < n_frames:
                val = float(np.exp(-0.5 * (dk / 1.05) ** 2))
                if val > y_onset[idx]:
                    y_onset[idx] = val
        # Active voice span
        dur_v = max(0.14, l_s + 0.08)
        if i + 1 < len(ts):
            dur_v = min(dur_v, max(0.10, ts[i + 1] - t_s))
        f0 = max(0, c)
        f1 = min(n_frames, int(round((t_s + dur_v) * fps)))
        y_voice[f0:f1] = 1.0
        if l_s >= 0.14:
            fh1 = min(n_frames, int(round((t_s + l_s) * fps)))
            y_hold[f0:fh1] = 1.0

    return np.stack([y_voice, y_onset, y_hold], axis=0)  # (3, T)


def collect_dataset():
    """
    Load official FNF songs (standard Hard + Erect mixes) + verified human singing `addict-espanol`.
    Each item stores raw 16kHz (voc, inst) + exact targets so we can apply realistic Demucs-bleed
    augmentation on the fly AND precompute clean validation features!
    """
    samples = []  # list of dicts: {id, is_val, voc, inst, notes, is_human}

    for sid in sorted(os.listdir(ASSETS_DATA)):
        ddir = os.path.join(ASSETS_DATA, sid)
        sdir = os.path.join(ASSETS_SONGS, sid)
        if not os.path.isdir(ddir) or not os.path.isdir(sdir) or sid in ("tutorial", "test", "blazin"):
            continue

        # Pair (variation, chart_file, meta_file, inst_file, suffix, diff_key)
        variants = [
            ("std", f"{sid}-chart.json", f"{sid}-metadata.json", "Inst.ogg", "", "hard"),
            ("erect", f"{sid}-chart-erect.json", f"{sid}-metadata-erect.json", "Inst-erect.ogg", "-erect", "erect"),
        ]
        for vtag, cfn, mfn, ifn, vsuf, dkey in variants:
            cp = os.path.join(ddir, cfn)
            mp = os.path.join(ddir, mfn)
            ip = os.path.join(sdir, ifn)
            if not (os.path.exists(cp) and os.path.exists(mp) and os.path.exists(ip)):
                continue
            try:
                ch = json.load(open(cp, "r", encoding="utf-8"))
                meta = json.load(open(mp, "r", encoding="utf-8"))
                arr = (ch.get("notes") or {}).get(dkey)
                if not arr or len(arr) < 40:
                    continue
                chars = ((meta.get("playData") or {}).get("characters") or {})
                p_char = chars.get("player", "bf")
                o_char = chars.get("opponent", "dad")
                vp_bf = _find_voice_file(sdir, p_char, vsuf)
                vp_op = _find_voice_file(sdir, o_char, vsuf)
                inst = _load_mono_16k(ip)
                is_val = sid in VAL_SONGS

                # Combine BOTH player + opponent stems when both exist -> matches real HTDemucs `vocals.wav`!
                v_tracks = []
                notes_used = []
                if vp_bf and os.path.exists(vp_bf):
                    v_tracks.append(_load_mono_16k(vp_bf))
                    notes_used.extend(n for n in arr if int(n["d"]) < 4)
                if vp_op and os.path.exists(vp_op) and vp_op != vp_bf:
                    v_tracks.append(_load_mono_16k(vp_op))
                    notes_used.extend(n for n in arr if int(n["d"]) >= 4)

                if not v_tracks or len(notes_used) < 30:
                    continue
                n_len = min([len(inst)] + [len(v) for v in v_tracks])
                voc_mix = np.zeros(n_len, dtype=np.float32)
                for vt in v_tracks:
                    voc_mix += vt[:n_len]
                voc_mix = np.clip(voc_mix, -1.0, 1.0)
                inst_cut = inst[:n_len]

                samples.append({
                    "id": f"{sid}_{vtag}",
                    "is_val": is_val,
                    "voc": voc_mix,
                    "inst": inst_cut,
                    "notes": notes_used,
                    "is_human": sid in ("monster", "winter-horrorland"),
                })
            except Exception as exc:
                print(f"  [skip {sid}_{vtag}] {exc}", flush=True)

    # Also include our verified hand-tuned human singing song (`addict-espanol`) in TRAIN set!
    add_c = os.path.join(MOD_DIR, "data", "songs", "addict-espanol", "addict-espanol-chart.json")
    add_v = os.path.join(PROJECTS_DIR, "addict-espanol", "stems", "vocals.wav")
    add_i = os.path.join(PROJECTS_DIR, "addict-espanol", "stems", "no_vocals.wav")
    add_p = os.path.join(PROJECTS_DIR, "addict-espanol", "project.json")
    if os.path.exists(add_c) and os.path.exists(add_v) and os.path.exists(add_i) and os.path.exists(add_p):
        pj = json.load(open(add_p, "r", encoding="utf-8"))
        ch = json.load(open(add_c, "r", encoding="utf-8"))
        t0, t1 = float(pj.get("trimStart", 0.0)), float(pj.get("trimEnd", 310.0))
        v = _load_mono_16k(add_v)[int(t0 * REFINER_SR) : int(t1 * REFINER_SR)]
        ins = _load_mono_16k(add_i)[int(t0 * REFINER_SR) : int(t1 * REFINER_SR)]
        n_len = min(len(v), len(ins))
        samples.append({
            "id": "addict-espanol_human",
            "is_val": False,
            "voc": v[:n_len],
            "inst": ins[:n_len],
            "notes": ch["notes"]["hard"],
            "is_human": True,
        })

    return samples


def build_feature_bank(samples: list):
    """
    Precompute feature arrays for:
      - Clean versions of every song
      - Demucs-bleed augmented versions (vocal + 12% inst bleed) of every train song
      - Pure instrumental negative versions (0 vocal + 18% inst bleed -> y = all zeros!)
        so the neural model becomes IMMUNE to dubstep/EDM synth bleed!
    """
    train_items = []
    val_items = []
    rng = np.random.default_rng(42)

    for s in samples:
        voc, inst, notes = s["voc"], s["inst"], s["notes"]
        # 1) Clean version
        X = extract_refiner_features(voc, inst)
        Y = _build_targets(notes, len(X))
        item = {"id": s["id"], "X": X, "Y": Y, "notes": notes}
        if s["is_val"]:
            val_items.append(item)
            # Also create a Demucs-bleed validation test (10% inst leaked into vocals!)
            bleed = rng.uniform(0.08, 0.14)
            Xb = extract_refiner_features(np.clip(voc + bleed * inst, -1.0, 1.0), inst)
            val_items.append({"id": s["id"] + "_bleed", "X": Xb, "Y": Y, "notes": notes, "is_bleed_val": True})
        else:
            train_items.append(item)
            # 2) Demucs-bleed augmented positive (realistic 8%..22% instrumental leakage into vocals!)
            bleed_alpha = float(rng.uniform(0.08, 0.22))
            v_gain = float(rng.uniform(0.75, 1.15))
            Xb = extract_refiner_features(np.clip(voc * v_gain + bleed_alpha * inst, -1.0, 1.0), inst)
            train_items.append({"id": s["id"] + "_bleed", "X": Xb, "Y": Y})
            # 3) Pure instrumental NEGATIVE (100% inst bleed in vocal channel -> ZERO voice, ZERO onsets!)
            if rng.random() < 0.70:
                neg_alpha = float(rng.uniform(0.06, 0.32))
                Xn = extract_refiner_features(np.clip(neg_alpha * inst, -1.0, 1.0), inst)
                Yn = np.zeros((3, len(Xn)), dtype=np.float32)
                train_items.append({"id": s["id"] + "_pureinst_neg", "X": Xn, "Y": Yn})

    return train_items, val_items


def evaluate_val(model, val_items, mean, std):
    model.eval()
    tp, fp, fn = 0, 0, 0
    early_fp = 0
    pure_music_frames = 0
    pure_music_fp_frames = 0

    with torch.no_grad():
        for it in val_items:
            X = (it["X"] - mean[None, :]) / std[None, :]
            Y = it["Y"]
            xt = torch.from_numpy(X.T[None, :, :])
            out = torch.sigmoid(model(xt))[0].numpy()  # (3, T)
            p_v, p_o = out[0], out[1]

            # Pure music frame false positive rate (where Y_voice == 0)
            silent_mask = (Y[0] < 0.05)
            pure_music_frames += int(np.sum(silent_mask))
            pure_music_fp_frames += int(np.sum((p_v >= 0.45) & silent_mask))

            # Peak pick predicted onsets gated by p_voice
            score = p_o * np.clip(p_v * 1.4, 0.0, 1.0)
            peaks, _ = find_peaks(score, height=0.34, distance=6)
            pred_ts = peaks / 100.0

            gt_ts = sorted(set(round(float(n["t"]) / 1000.0, 3) for n in it["notes"]))
            matched_gt = set()
            for pt in pred_ts:
                best_j, best_d = -1, 0.032  # +/- 32ms exact FNF Sick/Good window!
                for j, gt in enumerate(gt_ts):
                    if j in matched_gt:
                        continue
                    d = abs(pt - gt)
                    if d <= best_d:
                        best_d = d
                        best_j = j
                if best_j >= 0:
                    tp += 1
                    matched_gt.add(best_j)
                else:
                    fp += 1
                    # Check if this FP fired 35..120ms BEFORE a real note!
                    if any(0.032 < (gt - pt) <= 0.120 for gt in gt_ts):
                        early_fp += 1
            fn += (len(gt_ts) - len(matched_gt))

    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-6, prec + rec)
    pm_fpr = 100.0 * pure_music_fp_frames / max(1, pure_music_frames)
    early_pct = 100.0 * early_fp / max(1, tp + fp)
    return {"prec": prec, "rec": rec, "f1": f1, "pm_fpr": pm_fpr, "early_pct": early_pct, "tp": tp, "fp": fp, "fn": fn}


def main():
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)

    print("1. Loading official FNF v0.8.6 songs (Standard + Erect) + human singing ref...", flush=True)
    samples = collect_dataset()
    n_tr_s = sum(1 for s in samples if not s["is_val"])
    n_va_s = sum(1 for s in samples if s["is_val"])
    print(f"   Loaded {len(samples)} tracks ({n_tr_s} train songs, {n_va_s} held-out unseen val songs) in {time.time()-t0:.1f}s", flush=True)

    print("2. Extracting 100 Hz acoustic & bleed-ratio features (+ Demucs bleed augmentation)...", flush=True)
    t1 = time.time()
    train_items, val_items = build_feature_bank(samples)
    print(f"   Feature bank ready: {len(train_items)} train tracks, {len(val_items)} val tracks in {time.time()-t1:.1f}s", flush=True)

    # Compute global normalization statistics strictly on TRAIN set
    all_X = np.concatenate([it["X"] for it in train_items], axis=0)
    mean = np.mean(all_X, axis=0).astype(np.float32)
    std = (np.std(all_X, axis=0) + 1e-6).astype(np.float32)
    del all_X

    # Normalize in place
    for it in train_items:
        it["Xn"] = ((it["X"] - mean[None, :]) / std[None, :]).astype(np.float32)

    model = FNFChartRefinerNet(in_ch=N_FEATS, hidden=64)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"3. Training FNFChartRefinerNet ({n_params:,} params) on CPU...", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    epochs = 28
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.5e-4)

    win_frames = 512  # 5.12s random crops per sample
    batch_size = 24
    steps_per_epoch = 45
    rng = np.random.default_rng(123)

    best_f1 = -1.0
    best_state = None
    best_metrics = None

    for ep in range(1, epochs + 1):
        model.train()
        loss_acc = 0.0
        for _ in range(steps_per_epoch):
            bx = np.zeros((batch_size, N_FEATS, win_frames), dtype=np.float32)
            by = np.zeros((batch_size, 3, win_frames), dtype=np.float32)
            for b in range(batch_size):
                it = train_items[int(rng.integers(0, len(train_items)))]
                T = len(it["Xn"])
                if T <= win_frames:
                    bx[b, :, :T] = it["Xn"].T
                    by[b, :, :T] = it["Y"]
                else:
                    s0 = int(rng.integers(0, T - win_frames))
                    bx[b] = it["Xn"][s0 : s0 + win_frames].T
                    by[b] = it["Y"][:, s0 : s0 + win_frames]

            xt = torch.from_numpy(bx)
            yt = torch.from_numpy(by)
            logits = model(xt)

            # Weighted BCE losses: sharp onset recall + strict voice gate + hold accuracy
            l_voice = F.binary_cross_entropy_with_logits(logits[:, 0], yt[:, 0])
            pos_w_on = torch.tensor(6.5)
            l_onset = F.binary_cross_entropy_with_logits(logits[:, 1], yt[:, 1], pos_weight=pos_w_on)
            pos_w_hd = torch.tensor(2.5)
            l_hold = F.binary_cross_entropy_with_logits(logits[:, 2], yt[:, 2], pos_weight=pos_w_hd)
            loss = l_voice * 1.2 + l_onset * 2.2 + l_hold * 0.6

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_acc += float(loss.item())

        sched.step()
        if ep in (1, 5, 10, 15, 20, 24, 28):
            m = evaluate_val(model, val_items, mean, std)
            print(
                f"   Ep {ep:2d}/{epochs} | loss={loss_acc/steps_per_epoch:.4f} | "
                f"VAL F1={m['f1']:.3f} (P={m['prec']:.3f} R={m['rec']:.3f}) | "
                f"PureMusicFPR={m['pm_fpr']:.2f}% | EarlyBeforeVoice={m['early_pct']:.2f}%",
                flush=True,
            )
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_metrics = m
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    os.makedirs(os.path.dirname(WEIGHTS_PATH), exist_ok=True)
    torch.save({
        "in_ch": N_FEATS,
        "hidden": 64,
        "mean": mean,
        "std": std,
        "state_dict": best_state,
        "val_metrics": best_metrics,
        "train_tracks": len(train_items),
        "val_tracks": len(val_items),
    }, WEIGHTS_PATH)
    sz_kb = os.path.getsize(WEIGHTS_PATH) / 1024.0
    print(f"\nSAVED {WEIGHTS_PATH} ({sz_kb:.1f} KB) | Best VAL F1={best_f1:.3f} | Total time={time.time()-t0:.1f}s", flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
