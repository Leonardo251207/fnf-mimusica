import os
import re
import unicodedata

STUDIO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Prepend portable local FFmpeg (`FNF-MiMusica-Studio/bin`) if installed by Instalar_FNF_Studio.bat
_LOCAL_BIN_DIR = os.path.join(STUDIO_DIR, "bin")
if os.path.isdir(_LOCAL_BIN_DIR):
    _cur_path = os.environ.get("PATH", "")
    if _LOCAL_BIN_DIR.lower() not in _cur_path.lower():
        os.environ["PATH"] = _LOCAL_BIN_DIR + os.pathsep + _cur_path
WORKSPACE_DIR = os.path.dirname(STUDIO_DIR)
_ENV_MI_MUSICA = os.environ.get("FNF_MI_MUSICA_DIR", "").strip()
MI_MUSICA_DIR = _ENV_MI_MUSICA if _ENV_MI_MUSICA else os.path.join(WORKSPACE_DIR, "Mi Musica")
_PC_FUNKIN_DIR = os.path.join(WORKSPACE_DIR, "funkin-windows-64bit")
_ENV_MOD_DIR = os.environ.get("FNF_MOD_DIR", "").strip()
_ENV_PROJECTS_DIR = os.environ.get("FNF_PROJECTS_DIR", "").strip()
IS_CLOUD_MODE = bool(
    os.environ.get("FNF_CLOUD_MODE", "").strip() in ("1", "true", "yes")
    or os.path.exists("/content")
)
DRIVE_PERSISTENT = bool(
    os.environ.get("FNF_DRIVE_PERSISTENT", "").strip() in ("1", "true", "yes")
    or (_ENV_MOD_DIR and "/drive/" in _ENV_MOD_DIR.replace("\\", "/"))
)
HAS_LOCAL_FNF = os.path.isfile(os.path.join(_PC_FUNKIN_DIR, "Funkin.exe"))
if _ENV_MOD_DIR:
    MOD_DIR = _ENV_MOD_DIR
elif os.path.isdir(_PC_FUNKIN_DIR) or not IS_CLOUD_MODE:
    MOD_DIR = os.path.join(_PC_FUNKIN_DIR, "mods", "MiMusica")
else:
    MOD_DIR = os.path.join(STUDIO_DIR, "android_mod", "MiMusica")
PROJECTS_DIR = _ENV_PROJECTS_DIR if _ENV_PROJECTS_DIR else os.path.join(STUDIO_DIR, "projects")
WEB_DIR = os.path.join(STUDIO_DIR, "web")


def get_runtime_info() -> dict:
    """Return runtime environment info (PC vs Google Colab Cloud, GPU CUDA vs CPU)."""
    has_cuda = False
    gpu_name = ""
    try:
        import torch
        has_cuda = bool(torch.cuda.is_available())
        if has_cuda:
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    return {
        "isCloud": IS_CLOUD_MODE,
        "drivePersistent": DRIVE_PERSISTENT,
        "hasLocalFnf": HAS_LOCAL_FNF,
        "hasCuda": has_cuda,
        "device": f"GPU CUDA ({gpu_name})" if has_cuda else "CPU Local",
        "modDir": MOD_DIR,
    }

SR = 44100
ANA_SR = 22050
HOP = 128  # 5.805 ms precision

AUDIO_EXTS = {".mp3", ".wav", ".ogg", ".flac", ".m4a", ".aac", ".opus"}

STAGES = [
    {"id": "mainStageErect", "label": "Main Stage Erect (Disco)"},
    {"id": "mainStage", "label": "Main Stage (Clásico)"},
    {"id": "spookyMansionErect", "label": "Spooky Mansion Erect"},
    {"id": "phillyStreets", "label": "Philly Streets"},
    {"id": "limoRideErect", "label": "Limo Ride Erect"},
    {"id": "schoolErect", "label": "School Erect"},
]

CHARACTERS = {
    "players": [
        {"id": "bf", "label": "Boyfriend (Clásico)"},
        {"id": "pico-playable", "label": "Pico (Jugable)"},
        {"id": "bf-dark", "label": "Boyfriend (Dark / Erect)"},
        {"id": "pico-dark", "label": "Pico (Dark / Erect)"},
        {"id": "bf-christmas", "label": "Boyfriend (Navidad)"},
        {"id": "pico-christmas", "label": "Pico (Navidad)"},
        {"id": "bf-pixel", "label": "Boyfriend (Pixel)"},
        {"id": "pico-pixel", "label": "Pico (Pixel)"},
        {"id": "bf-car", "label": "Boyfriend (Limo)"},
        {"id": "bf-holding-gf", "label": "Boyfriend (Cargando a GF)"},
        {"id": "pico-holding-nene", "label": "Pico (Cargando a Nene)"},
    ],
    "opponents": [
        {"id": "dad", "label": "Daddy Dearest (Clásico)"},
        {"id": "pico", "label": "Pico (Rival)"},
        {"id": "darnell", "label": "Darnell (Weekend 1)"},
        {"id": "spooky", "label": "Skid & Pump (Spooky Kids)"},
        {"id": "spooky-dark", "label": "Skid & Pump (Dark)"},
        {"id": "mom-car", "label": "Mommy Mearest"},
        {"id": "parents-christmas", "label": "Parents (Navidad)"},
        {"id": "monster", "label": "Monster (Lemon Demon)"},
        {"id": "senpai", "label": "Senpai (Pixel)"},
        {"id": "senpai-angry", "label": "Senpai Enojado (Pixel)"},
        {"id": "spirit", "label": "Spirit (Pixel)"},
        {"id": "tankman", "label": "Tankman (Week 7)"},
        {"id": "tankman-bloody", "label": "Tankman (Bloody)"},
    ],
    "girlfriends": [
        {"id": "gf", "label": "Girlfriend (Clásica)"},
        {"id": "nene", "label": "Nene (Weekend 1)"},
        {"id": "gf-dark", "label": "Girlfriend (Dark)"},
        {"id": "nene-dark", "label": "Nene (Dark)"},
        {"id": "gf-christmas", "label": "Girlfriend (Navidad)"},
        {"id": "nene-christmas", "label": "Nene (Navidad)"},
        {"id": "gf-pixel", "label": "Girlfriend (Pixel)"},
        {"id": "nene-pixel", "label": "Nene (Pixel)"},
        {"id": "gf-car", "label": "Girlfriend (Limo)"},
        {"id": "gf-tankmen", "label": "Girlfriend (Tankman)"},
        {"id": "nene-tankmen", "label": "Nene (Tankman)"},
        {"id": "pico-speaker", "label": "Pico (En Bocinas)"},
        {"id": "otis-speaker", "label": "Otis (En Bocinas)"},
    ],
}

ALL_DIFFS = ("easy", "normal", "hard", "erect", "nightmare")

DEFAULT_SETTINGS = {
    "stage": "mainStageErect",
    "playerChar": "bf",
    "opponentChar": "dad",
    "gfChar": "gf",
    "chartSource": "auto",      # auto | vocals | melody | hybrid
    "voiceMode": "auto",        # auto | solo | duet | rap_battle
    "bfVocalRatio": "auto",     # auto | 100 | 80 | 65 | 50 | 35 | duet | int(0..100)
    "voiceMixMode": "original", # original | bf_full | duet_bf | fnf_classic
    "bfChromaticId": "rvc_bf_kits",
    "rivalChromaticId": "auto_rival",
    "rvcPitchShift": "auto",    # auto | -12..+12 semitones for RVC v2 cloning
    "perfMode": "full",         # lite | balanced | full
    "processingMode": "balanced",  # fast | balanced | quality
    "particlesEnabled": True,   # themed falling confetti/particles in intense moments
    "particlesTheme": "auto",   # auto | roses | notes | elements | fire | horror | neon | stars | off
    "sensitivity": "balanced",  # soft | balanced | detailed
    "difficultyStyle": "standard",  # backward-compatible; all 5 diffs always generated
    "syncOffsetMs": 0,          # -150..+150 ms global fine-tune offset
    "beatSnap": True,           # snap notes to Beat This! neural groove grid
    "hardChords": True,
    "duetMirror": True,
    "discoLights": True,
    "cameraDynamics": True,
    "showTimer": True,          # in-battle song timer & progress bar HUD
    "showSubtitles": True,      # exact synced lyrics HUD during battle
    "tvHeadEnabled": True,      # real-time YouTube video on Rival's TV-Head when video exists
    "tvOffsetX": 0,             # manual fine-tune X offset (px) for TV-Head
    "tvOffsetY": 0,             # manual fine-tune Y offset (px) for TV-Head
    "tvScaleMult": 1.0,         # manual scale multiplier (0.50..1.50) for TV-Head
    "scrollSpeed": {
        "easy": 1.9,
        "normal": 2.4,
        "hard": 3.15,
        "erect": 3.45,
        "nightmare": 3.75,
    },
    "aiDirectives": {
        "prompt": "",
        "duetFrequency": "auto",
        "leadSinger": "auto",
        "noteDensity": 1.0,
        "chordDensity": "normal",
        "holdStyle": "auto",
        "patternStyle": "official",  # official | stairs | trills | mirror | jacks
    },
}


_RAP_BATTLE_RE = re.compile(
    r"\b(?:vs\.?|versus|batalla\s+de\s+rap|combates?\s+mortales?|rap\s+battle|rap\s+play)\b",
    re.IGNORECASE,
)

_FNF_SONG_RE = re.compile(
    r"\b(?:"
    r"fnf|friday\s+night\s+funkin'?|funkin'?|psych\s+engine|v-?slice|pico\s+mix|"
    r"mario'?s?\s+madness|marios\s+madness|sonic\.?exe|indie\s+cross|d-?sides|b-?sides|neo\s+fnf|"
    r"vs\.?\s+(?:bf|boyfriend|whitty|tricky|hex|garcello|tabi|agoti|bob|kapi|sarvente|ruv|zardy|matt|shaggy|impostor|baldi|nonsense|kaine|qt|sonic|mario|luigi|mx|hypno|bendy|cuphead|sans|gorefield|dave|bambi|exe|majin|lord\s*x)|"
    r"silly\s+billy|twiddlefinger|all-?stars|unbeatable|powerdown|overdue|paranoia|no\s+party|demise|"
    r"ballistic|expurgation|zavodila|dadbattle|spookeez|philly\s+nice|blammed|satin\s+panties|thorns|ugh|guns|stress|2hot|blazin'?"
    r")\b",
    re.IGNORECASE,
)


def is_fnf_song_title(title: str, artist: str = "") -> bool:
    """Detect Friday Night Funkin' original/mod songs (chromatic vocal call-and-response)."""
    combined = f"{title or ''} {artist or ''}"
    return bool(_FNF_SONG_RE.search(combined))

_JUNK_PARENS_RE = re.compile(
    r"\s*[\(\[]\s*(?:"
    r"official\s+(?:music\s+)?video|official\s+audio|official\s+lyric(?:s)?(?:\s+video)?|"
    r"video\s+oficial|audio\s+oficial|letra(?:\s*[&y+]\s*sub\.?\s*espa[nñ]ol)?|"
    r"sub\.?\s*espa[nñ]ol|lyrics?|hd|hq|4k(?:\s+remaster(?:ed)?)?|remaster(?:ed)?|"
    r"upscaled|visualizer|mv|m/v|full\s+song|topic|audio\s+only|explicit|clean\s+ver\.?|"
    r"song\s+by\s+[^)\]]+|fnaf\s*\d*"
    r")[^\)\]]*[\)\]]",
    re.IGNORECASE,
)

_TRAILING_JUNK_RE = re.compile(
    r"\s*(?:\||║|—|–|\.(?=\s*batalla)|;)\s*(?:"
    r"batalla\s+de\s+rap.*|combates?\s+mortales?.*|keyblade.*|kronno\s+zomber.*|"
    r"jay-?f.*|letra.*|sub\.?\s*espa[nñ]ol.*|official.*|video\s+oficial.*|five\s+nights.*"
    r")$",
    re.IGNORECASE,
)


def is_rap_battle_title(title: str) -> bool:
    """Detect 1v1 rap battle titles like 'Slenderman vs Jeff the Killer' or 'Creepypastas vs Slashers'."""
    return bool(_RAP_BATTLE_RE.search(str(title or "")))


def clean_fnf_display_title(raw_title: str, raw_artist: str = "", max_len: int = 24):
    """
    Clean noisy YouTube/file names into crisp FNF Freeplay capsule titles (<= ~24 chars)
    so song titles NEVER overflow awkwardly in the FNF LED display, while preserving artist credit!
    Returns `(clean_short_title, clean_artist)`.
    """
    t = str(raw_title or "").strip()
    a = str(raw_artist or "").strip()
    is_default_artist = (not a) or (a.lower() in ("mi música", "mi musica", "unknown", "desconocido"))

    # Capture "(Song By X)" or "| Keyblade" or "║ JAY-F" or "Kronno Zomber" as artist if missing
    if is_default_artist:
        m_by = re.search(r"song\s+by\s+([A-Za-z0-9 _&.-]{2,32})", t, re.IGNORECASE)
        if m_by:
            a = m_by.group(1).strip(" )]-")
        else:
            for known in ("The Living Tombstone", "Kronno Zomber & Cyclo", "Kronno Zomber", "Keyblade", "JAY-F", "KryFuze", "Michael Jackson", "Coldplay", "The Weeknd", "Twenty One Pilots", "Stuck In the Sound", "Eminem", "MandoPony"):
                if known.lower() in t.lower():
                    a = known
                    break

    # Strip noisy brackets & trailing metadata tags
    t = _JUNK_PARENS_RE.sub("", t)
    t = re.sub(r"\s*[\|\u2551]\s*(?:combates?\s+mortales?.*|batalla\s+de\s+rap.*|keyblade.*|kronno.*|jay-?f.*)$", "", t, flags=re.IGNORECASE)
    t = _TRAILING_JUNK_RE.sub("", t)
    t = re.sub(r"\s*\b(?:fnaf\s*minecraft\s*music\s*video|minecraft\s*music\s*video|un\s+show\s+m[aá]s\s+lo\s+que\s+viene\s+cartoon\s+network|lo\s+que\s+viene\s+cartoon\s+network|cartoon\s+network|video\s+oficial|sub\.?\s*espa[nñ]ol)\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*\b(?:rap\s+kronno\s+zomber(?:\s*&\s*cyclo)?|kronno\s+zomber(?:\s*&\s*cyclo)?|batalla\s+de\s+rap(?:\s+keyblade)?)\b", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*-\s*the\s+living\s+tombstone\s*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^five\s+nights\s+at\s+freddy'?s\s*\d*\s*song\s*[-:;]\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*;\s*five\s+nights\s+at\s+freddy'?s\s*\d*.*$", "", t, flags=re.IGNORECASE)
    t = re.sub(r"\s*\|\s*$", "", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" -|;.,—–")

    # Split "Artist - Song Title" when artist matches prefix or default artist
    if " - " in t:
        left, right = [x.strip() for x in t.split(" - ", 1)]
        if left and right and len(right) >= 3:
            if is_default_artist or left.lower() == a.lower():
                if is_default_artist and len(left) <= 32:
                    a = left
                t = right

    # Strip leading artist name without dash (e.g. "twenty one pilots Stressed Out")
    if a and t.lower().startswith(a.lower() + " ") and len(t) > len(a) + 3:
        t = t[len(a):].strip(" -")

    # Clean trailing "RAP" on "SHAGGY ROGERS VS GOKU RAP" or "SLENDERMAN VS OFFENDERMAN RAP"
    t = re.sub(r"\s+rap$", "", t, flags=re.IGNORECASE).strip()

    # Smart title-casing ONLY if the whole title was ALL CAPS or all lowercase
    if t and (t.isupper() or t.islower()):
        words = t.split()
        small = {"vs", "vs.", "of", "the", "a", "an", "in", "on", "at", "de", "del", "la", "el", "y"}
        cased = []
        for idx, w in enumerate(words):
            wl = w.lower()
            if wl in ("vs", "vs."):
                cased.append("vs")
            elif idx > 0 and wl in small:
                cased.append(wl)
            else:
                cased.append(w[:1].upper() + w[1:].lower())
        t = " ".join(cased)

    # Compact common long phrases cleanly if still over max_len
    if len(t) > max_len:
        t_comp = re.sub(r"\bthe\s+killer\b", "", t, flags=re.IGNORECASE)
        t_comp = re.sub(r"\bvoorhees\b", "", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\brogers\b", "", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\bwerehog\b", "", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\bnightmare\s+foxy\b", "N. Foxy", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\bslenderman\b", "Slender", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"(?:'|\u2019)?\btil\s+you\s+get\s+enough\b", "Til Enough", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\bvs\.?\b", "vs", t_comp, flags=re.IGNORECASE)
        t_comp = re.sub(r"\s{2,}", " ", t_comp).strip(" -")
        if 4 <= len(t_comp) < len(t):
            t = t_comp

    # Never truncate a "A vs B" battle title into dangling "A vs"! Keep both sides cleanly.
    if len(t) > max_len and " vs " in t.lower():
        parts = re.split(r"\s+vs\s+", t, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            half = max(6, (max_len - 4) // 2)
            p1 = parts[0].strip()[:half].rstrip()
            p2 = parts[1].strip()[: max_len - 4 - len(p1)].rstrip()
            t = f"{p1} vs {p2}"

    # Hard graceful word-boundary trim so LED capsule NEVER clips mid-word or ends on a dangling connector!
    if len(t) > max_len:
        cut = t[:max_len].rstrip()
        if " " in cut and len(cut.rsplit(" ", 1)[0]) >= max_len // 2:
            cut = cut.rsplit(" ", 1)[0]
        t = re.sub(r"\s+(?:vs|de|el|la|the|of|you|a|y|&|'til|til)$", "", cut, flags=re.IGNORECASE).rstrip(" -:,;")

    t = t or str(raw_title or "Mi Canción").strip()[:max_len]
    a = a or "Mi Música"
    return t, a


def ensure_dirs():
    os.makedirs(PROJECTS_DIR, exist_ok=True)
    os.makedirs(MI_MUSICA_DIR, exist_ok=True)
    os.makedirs(MOD_DIR, exist_ok=True)


def slugify_song_id(name: str) -> str:
    base = os.path.splitext(str(name or "cancion"))[0]
    norm = unicodedata.normalize("NFKD", base).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "-", norm.lower()).strip("-")
    slug = re.sub(r"-{2,}", "-", slug)
    if not slug:
        slug = "mi-cancion"
    return slug[:42].strip("-") or "mi-cancion"


def to_haxe_class_name(song_id: str) -> str:
    parts = [p for p in re.split(r"[^a-zA-Z0-9]+", song_id) if p]
    camel = "".join(p[:1].upper() + p[1:] for p in parts)
    if not camel or not camel[0].isalpha():
        camel = "Custom" + camel
    return f"{camel}Song"
