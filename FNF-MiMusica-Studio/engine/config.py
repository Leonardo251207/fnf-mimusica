import os
import re
import unicodedata

STUDIO_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORKSPACE_DIR = os.path.dirname(STUDIO_DIR)
MI_MUSICA_DIR = os.path.join(WORKSPACE_DIR, "Mi Musica")
MOD_DIR = os.path.join(WORKSPACE_DIR, "funkin-windows-64bit", "mods", "MiMusica")
PROJECTS_DIR = os.path.join(STUDIO_DIR, "projects")
WEB_DIR = os.path.join(STUDIO_DIR, "web")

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

ALL_DIFFS = ("easy", "normal", "hard", "erect", "nightmare")

DEFAULT_SETTINGS = {
    "stage": "mainStageErect",
    "chartSource": "auto",      # auto | vocals | melody | hybrid
    "voiceMode": "auto",        # auto | solo | duet
    "sensitivity": "balanced",  # soft | balanced | detailed
    "difficultyStyle": "standard",  # backward-compatible; all 5 diffs always generated
    "syncOffsetMs": 0,          # -150..+150 ms global fine-tune offset
    "beatSnap": True,           # snap notes to Beat This! neural groove grid
    "hardChords": True,
    "duetMirror": True,
    "discoLights": True,
    "cameraDynamics": True,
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
        "patternStyle": "official",
    },
}


def ensure_dirs():
    os.makedirs(PROJECTS_DIR, exist_ok=True)
    os.makedirs(MI_MUSICA_DIR, exist_ok=True)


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
