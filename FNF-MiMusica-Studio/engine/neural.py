import logging
import os
import re
import tempfile
import threading
import unicodedata
import numpy as np
import soundfile as sf
import librosa

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
logging.getLogger("root").setLevel(logging.ERROR)

_MODEL_LOCK = threading.Lock()
_BP_MODEL = None
_BEAT_MODEL = None
_WHISPER_MODEL = None


def get_basic_pitch_model():
    global _BP_MODEL
    with _MODEL_LOCK:
        if _BP_MODEL is not None:
            return _BP_MODEL
        from basic_pitch import ICASSP_2022_MODEL_PATH
        from basic_pitch.inference import Model

        onnx_path = str(ICASSP_2022_MODEL_PATH)
        if not onnx_path.endswith(".onnx") and os.path.exists(onnx_path + ".onnx"):
            onnx_path += ".onnx"
        _BP_MODEL = Model(onnx_path)
        return _BP_MODEL


def _torch_device() -> str:
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def get_beat_this_model():
    global _BEAT_MODEL
    with _MODEL_LOCK:
        if _BEAT_MODEL is not None:
            return _BEAT_MODEL
        try:
            from huggingface_hub import hf_hub_download
            from beat_this.inference import Audio2Beats

            try:
                ckpt = hf_hub_download(
                    repo_id="oulianov/beat_this",
                    filename="final0.ckpt",
                    local_files_only=True,
                )
            except Exception:
                ckpt = hf_hub_download(
                    repo_id="oulianov/beat_this",
                    filename="final0.ckpt",
                )
            dev = _torch_device()
            try:
                _BEAT_MODEL = Audio2Beats(checkpoint_path=ckpt, device=dev, dbn=False)
            except Exception:
                _BEAT_MODEL = Audio2Beats(checkpoint_path=ckpt, device="cpu", dbn=False)
            return _BEAT_MODEL
        except Exception as exc:
            print(f"[Neural] BeatThis fallback a librosa: {exc}")
            return None


def get_whisper_model():
    global _WHISPER_MODEL
    with _MODEL_LOCK:
        if _WHISPER_MODEL is not None:
            return _WHISPER_MODEL
        try:
            from faster_whisper import WhisperModel

            dev = _torch_device()
            if dev == "cuda":
                try:
                    _WHISPER_MODEL = WhisperModel("base", device="cuda", compute_type="float16")
                    return _WHISPER_MODEL
                except Exception as exc_gpu:
                    print(f"[Neural] Whisper GPU fallback a CPU: {exc_gpu}")
            try:
                _WHISPER_MODEL = WhisperModel(
                    "base", device="cpu", compute_type="int8", local_files_only=True
                )
            except Exception:
                _WHISPER_MODEL = WhisperModel("base", device="cpu", compute_type="int8")
            return _WHISPER_MODEL
        except Exception as exc:
            print(f"[Neural] Faster-Whisper no disponible: {exc}")
            return None


def track_beats_neural(mix_mono: np.ndarray, sr: int = 44100):
    """
    Neural beat & downbeat tracker (CPJKU Beat This!).
    Returns exact beats[], downbeats[], and jitter-free BPM.
    """
    dur_s = len(mix_mono) / float(sr)
    a2b = get_beat_this_model()

    beats = np.array([], dtype=np.float32)
    downbeats = np.array([], dtype=np.float32)

    if a2b is not None:
        try:
            b, db = a2b(mix_mono.astype(np.float32), sr)
            beats = np.asarray(b, dtype=np.float32)
            downbeats = np.asarray(db, dtype=np.float32)
        except Exception as exc:
            print(f"[Neural] BeatThis error runtime, usando librosa: {exc}")

    if len(beats) < 4:
        # Clean librosa fallback
        m22 = librosa.resample(mix_mono, orig_sr=sr, target_sr=22050)
        oenv = librosa.onset.onset_strength(y=m22, sr=22050, hop_length=512)
        tempo, bframes = librosa.beat.beat_track(onset_envelope=oenv, sr=22050, hop_length=512)
        beats = librosa.frames_to_time(bframes, sr=22050, hop_length=512).astype(np.float32)
        downbeats = beats[::4]

    # Compute exact jitter-free BPM using 8-beat spans (cancels 20ms frame quantization!)
    if len(beats) >= 12:
        spans = (beats[8:] - beats[:-8]) / 8.0
        # Filter outliers (tempo breaks / silences)
        med = float(np.median(spans))
        inliers = spans[np.abs(spans - med) < med * 0.12]
        ibi = float(np.median(inliers)) if len(inliers) else med
    elif len(beats) >= 3:
        ibi = float(np.median(np.diff(beats)))
    else:
        ibi = 0.5

    bpm = 60.0 / max(0.2, ibi)

    # Keep FNF BPM in comfortable musical range [78, 195]
    if bpm < 78.0 and len(beats) >= 2:
        bpm *= 2.0
        # Insert midpoint beats so grid resolution matches doubled BPM
        mids = 0.5 * (beats[:-1] + beats[1:])
        beats = np.sort(np.concatenate([beats, mids]))
    elif bpm > 195.0:
        bpm /= 2.0
        beats = beats[::2]

    # Snap cleanly to integer if very close, else 0.5 BPM
    if abs(bpm - round(bpm)) <= 0.25:
        bpm = float(round(bpm))
    else:
        bpm = round(bpm * 2.0) / 2.0

    # Ensure downbeats always exist
    if len(downbeats) < 2 and len(beats) >= 4:
        downbeats = beats[::4]

    beats = beats[(beats >= 0.0) & (beats <= dur_s)]
    downbeats = downbeats[(downbeats >= 0.0) & (downbeats <= dur_s)]

    return {
        "bpm": float(bpm),
        "beats": [round(float(x), 4) for x in beats],
        "downbeats": [round(float(x), 4) for x in downbeats],
    }


def transcribe_basic_pitch(
    audio_st: np.ndarray,
    sr: int = 44100,
    onset_threshold: float = 0.45,
    frame_threshold: float = 0.30,
    minimum_note_length: float = 65.0,
    minimum_frequency: float = 85.0,
    maximum_frequency: float = 1400.0,
):
    """Run Spotify Basic Pitch ONNX neural audio-to-MIDI transcription on CPU."""
    from basic_pitch.inference import predict

    model = get_basic_pitch_model()
    mono = audio_st.mean(axis=1).astype(np.float32) if audio_st.ndim > 1 else audio_st.astype(np.float32)

    fd, tmp_wav = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        sf.write(tmp_wav, mono, sr)
        _, _, note_events = predict(
            tmp_wav,
            model,
            onset_threshold=onset_threshold,
            frame_threshold=frame_threshold,
            minimum_note_length=minimum_note_length,
            minimum_frequency=minimum_frequency,
            maximum_frequency=maximum_frequency,
        )
    finally:
        if os.path.exists(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass

    notes = []
    for start_s, end_s, pitch_midi, amp, _ in note_events:
        if end_s <= start_s + 0.03:
            continue
        notes.append({
            "t0": round(float(start_s), 4),
            "t1": round(float(end_s), 4),
            "midi": int(round(float(pitch_midi))),
            "amp": round(float(amp), 4),
        })
    notes.sort(key=lambda x: (x["t0"], -x["amp"]))
    return notes


def _detect_best_whisper_language(wm, audio_16k: np.ndarray) -> str:
    """
    Detect language from the LOUDEST clean voiced 30-second window (not the first 30s!)
    so songs with silent or instrumental intros (e.g. Adventure of a Lifetime, Afton Family)
    NEVER mis-detect Korean/Japanese/noise language!
    """
    sr16 = 16000
    win_n = 30 * sr16
    if len(audio_16k) <= win_n:
        sample = audio_16k
    else:
        # Score 10s hops by active vocal RMS (exclude extreme clipping or dead silence)
        hop_n = 10 * sr16
        best_e, best_s = -1.0, 0
        for s0 in range(0, max(1, len(audio_16k) - win_n + 1), hop_n):
            seg = audio_16k[s0 : s0 + win_n]
            # Measure RMS in 1s chunks and take 65th percentile (favors sustained singing over 1 loud SFX)
            n_sec = len(seg) // sr16
            if n_sec < 5:
                continue
            rms_sec = np.sqrt(np.mean(seg[: n_sec * sr16].reshape(n_sec, sr16) ** 2, axis=1))
            score = float(np.percentile(rms_sec, 65))
            if score > best_e:
                best_e, best_s = score, s0
        sample = audio_16k[best_s : best_s + win_n]

    try:
        lang, prob, _ = wm.detect_language(sample)
        # Guard against low-confidence CJK/rare language hallucinations on pop/rock singing
        if lang in ("ko", "ja", "zh", "th", "vi", "ar", "hi", "ru", "uk") and prob < 0.82:
            return "en"
        if prob < 0.35:
            return "en"
        return str(lang or "en")
    except Exception:
        return None


def transcribe_whisper_words(voc_st: np.ndarray, sr: int = 44100, language_hint: str = None):
    """Run Faster-Whisper (int8 CPU) directly on 16kHz float32 array with voiced-window language lock."""
    wm = get_whisper_model()
    if wm is None:
        return {"language": "unknown", "words": []}

    mono = voc_st.mean(axis=1).astype(np.float32) if voc_st.ndim > 1 else voc_st.astype(np.float32)
    # Normalize mildly so quiet ballads transcribe clearly
    pk = float(np.max(np.abs(mono)))
    if pk < 1e-4:
        return {"language": "none", "words": []}
    if pk < 0.35:
        mono = mono * (0.65 / pk)

    audio_16k = librosa.resample(mono, orig_sr=sr, target_sr=16000).astype(np.float32)
    det_lang = language_hint or _detect_best_whisper_language(wm, audio_16k)

    try:
        # vad_filter=False because Silero speech VAD rejects high falsetto singing (e.g. Michael Jackson / R&B)!
        # Demucs already isolated the vocal stem cleanly.
        kwargs = {
            "beam_size": 3,
            "word_timestamps": True,
            "vad_filter": False,
            "condition_on_previous_text": False,
        }
        if det_lang:
            kwargs["language"] = det_lang
        segments, info = wm.transcribe(audio_16k, **kwargs)
        words = []
        for seg in segments:
            if seg.no_speech_prob is not None and seg.no_speech_prob > 0.88:
                continue
            for w in seg.words or []:
                txt = (w.word or "").strip()
                if not txt:
                    continue
                clean = re.sub(r"[^\wáéíóúüñÁÉÍÓÚÜÑ']", "", txt)
                if not clean:
                    continue
                prob = float(w.probability) if w.probability is not None else 0.7
                if prob < 0.06:
                    continue
                t0 = float(w.start)
                t1 = max(t0 + 0.05, float(w.end))
                words.append({
                    "t0": round(t0, 4),
                    "t1": round(t1, 4),
                    "word": txt,
                    "prob": round(prob, 3),
                })
        return {"language": str(det_lang or info.language or "en"), "words": words}
    except Exception as exc:
        print(f"[Neural] Faster-Whisper error: {exc}")
        return {"language": "unknown", "words": []}


def split_word_to_syllables(word: str, lang: str = "en"):
    """
    Lightweight Spanish & English linguistic syllable splitter.
    Returns a list of syllable strings (length 1..6) for proportional timing inside a word.
    """
    raw = re.sub(r"[^a-zA-ZáéíóúüñÁÉÍÓÚÜÑ']", "", (word or "").strip())
    if not raw:
        return []
    low = raw.lower()

    if lang == "es":
        # Spanish: strong vowels (a,e,o,á,é,ó) & accented weak (í,ú) always form nuclei;
        # weak+strong or weak+weak form diphthongs unless accented.
        nuclei = []
        vowels = set("aeiouáéíóúü")
        strong = set("aeoáéóíú")
        i = 0
        while i < len(low):
            if low[i] in vowels:
                start = i
                i += 1
                while i < len(low) and low[i] in vowels:
                    prev_c, cur_c = low[i - 1], low[i]
                    # Two strong vowels -> hiatus (2 syllables)
                    if prev_c in strong and cur_c in strong:
                        break
                    i += 1
                nuclei.append((start, i))
            else:
                i += 1
        n_syl = max(1, min(6, len(nuclei)))
    else:
        # English / general
        ascii_w = unicodedata.normalize("NFKD", low).encode("ascii", "ignore").decode("ascii")
        ascii_w = ascii_w.replace("'", "")
        if len(ascii_w) <= 3:
            n_syl = 1
        else:
            groups = re.findall(r"[aeiouy]+", ascii_w)
            n_syl = len(groups)
            # Silent trailing 'e' (but keep '-le' after consonant like 'people', 'little')
            if ascii_w.endswith("e") and not ascii_w.endswith(("le", "ye", "ee", "oe")) and n_syl > 1:
                n_syl -= 1
            elif ascii_w.endswith("ed") and not ascii_w.endswith(("ted", "ded")) and n_syl > 1:
                n_syl -= 1
            # Common multi-vowel hiatuses (e.g. 'create', 'piano', 'radio', 'doing')
            for pat in ("ia", "io", "eo", "ua", "iu", "oing"):
                if pat in ascii_w:
                    n_syl += 1
            n_syl = max(1, min(6, n_syl))

    if n_syl <= 1:
        return [raw]

    # Slice display text evenly for timeline labels
    step = len(raw) / float(n_syl)
    out = []
    for k in range(n_syl):
        a = int(round(k * step))
        b = int(round((k + 1) * step))
        chunk = raw[a:b] or raw[min(a, len(raw) - 1)]
        out.append(chunk)
    return out
