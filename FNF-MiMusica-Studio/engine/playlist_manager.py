"""
FNF MiMusica Studio v7 — Spotify-Style Playlist Manager
Manages user-created playlists in Studio and syncs them directly to:
  funkin-windows-64bit/mods/MiMusica/data/playlists.json
so the native in-game module (`MiMusicaPlaylistModule.hxc`) can play continuous
song-to-song sessions directly inside Friday Night Funkin' v0.8.6!
"""
import json
import os
import re

from .config import STUDIO_DIR, MOD_DIR, ALL_DIFFS, slugify_song_id
from .mod_manager import list_mod_songs

_ENV_PLAYLISTS = os.environ.get("FNF_PLAYLISTS_PATH", "").strip()
STUDIO_PLAYLISTS_PATH = _ENV_PLAYLISTS if _ENV_PLAYLISTS else os.path.join(STUDIO_DIR, "playlists.json")
MOD_PLAYLISTS_PATH = os.path.join(MOD_DIR, "data", "playlists.json")
PLAYLIST_HXC_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mod_assets", "MiMusicaPlaylistModule.hxc")
PLAYLIST_HXC_DST = os.path.join(MOD_DIR, "scripts", "modules", "MiMusicaPlaylistModule.hxc")


def ensure_playlist_module():
    """Install/update native in-game Spotify-style Playlist module in mods/MiMusica/scripts/modules/."""
    if not os.path.isfile(PLAYLIST_HXC_SRC):
        return False
    try:
        os.makedirs(os.path.dirname(PLAYLIST_HXC_DST), exist_ok=True)
        src_bytes = open(PLAYLIST_HXC_SRC, "rb").read()
        if os.path.isfile(PLAYLIST_HXC_DST) and open(PLAYLIST_HXC_DST, "rb").read() == src_bytes:
            return True
        with open(PLAYLIST_HXC_DST, "wb") as f:
            f.write(src_bytes)
        return True
    except Exception:
        return False

DEFAULT_COLORS = [
    "#1db954",  # Spotify green
    "#3b82f6",  # Electric blue
    "#ff2e93",  # FNF Magenta
    "#a855f7",  # Neon purple
    "#06b6d4",  # Cyan
    "#f97316",  # Sunset orange
    "#ef4444",  # Crimson
    "#eab308",  # Gold
]


def _clean_hex(col: str, fallback: str = "#1db954") -> str:
    s = str(col or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", s):
        return s.lower()
    return fallback


def _read_raw_playlists() -> list:
    for path in (STUDIO_PLAYLISTS_PATH, MOD_PLAYLISTS_PATH):
        if os.path.isfile(path):
            try:
                data = json.load(open(path, "r", encoding="utf-8"))
                arr = data.get("playlists") if isinstance(data, dict) else data
                if isinstance(arr, list):
                    return arr
            except Exception:
                continue
    return []


def _normalize_playlist(pl: dict, valid_song_ids: set, fallback_idx: int = 0) -> dict:
    name = str(pl.get("name") or "Nueva Playlist").strip()[:48] or "Nueva Playlist"
    pid = slugify_song_id(pl.get("id") or name) or f"playlist-{fallback_idx + 1}"
    desc = str(pl.get("description") or "").strip()[:140]
    diff = str(pl.get("difficulty") or "hard").lower().strip()
    if diff not in ALL_DIFFS:
        diff = "hard"
    color = _clean_hex(pl.get("color"), DEFAULT_COLORS[fallback_idx % len(DEFAULT_COLORS)])
    shuffle = bool(pl.get("shuffle", False))
    loop = bool(pl.get("loop", False))

    raw_songs = pl.get("songs") or []
    songs = []
    for s in raw_songs:
        sid = str(s.get("id") if isinstance(s, dict) else s).strip()
        if sid and (not valid_song_ids or sid in valid_song_ids):
            songs.append(sid)

    return {
        "id": pid,
        "name": name,
        "description": desc,
        "color": color,
        "difficulty": diff,
        "shuffle": shuffle,
        "loop": loop,
        "songs": songs,
    }


def load_playlists() -> list:
    mod_songs = list_mod_songs()
    valid_ids = {s["id"] for s in mod_songs}
    by_id = {s["id"]: s for s in mod_songs}
    raw = _read_raw_playlists()
    out = []
    seen = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        norm = _normalize_playlist(item, valid_ids, fallback_idx=idx)
        base_id = norm["id"]
        n = 2
        while norm["id"] in seen:
            norm["id"] = f"{base_id}-{n}"
            n += 1
        seen.add(norm["id"])
        # Compute total duration for UI display
        tot_dur = sum(float((by_id.get(sid) or {}).get("duration") or 0.0) for sid in norm["songs"])
        norm["totalDuration"] = round(tot_dur, 1)
        out.append(norm)
    return out


def save_playlists(playlists: list) -> list:
    mod_songs = list_mod_songs()
    valid_ids = {s["id"] for s in mod_songs}
    by_id = {s["id"]: s for s in mod_songs}

    cleaned = []
    seen = set()
    for idx, item in enumerate(playlists or []):
        if not isinstance(item, dict):
            continue
        norm = _normalize_playlist(item, valid_ids, fallback_idx=idx)
        base_id = norm["id"]
        n = 2
        while norm["id"] in seen:
            norm["id"] = f"{base_id}-{n}"
            n += 1
        seen.add(norm["id"])
        cleaned.append(norm)

    # Studio file (clean list)
    payload_studio = {"version": 1, "playlists": cleaned}
    os.makedirs(os.path.dirname(STUDIO_PLAYLISTS_PATH), exist_ok=True)
    with open(STUDIO_PLAYLISTS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload_studio, f, indent=2, ensure_ascii=False)

    # Mod data file (enriched with display titles so in-game FNF UI renders fast without extra lookups!)
    mod_enriched = []
    for pl in cleaned:
        song_titles = {}
        for sid in pl["songs"]:
            info = by_id.get(sid)
            song_titles[sid] = (info.get("title") if info else sid) or sid
        mod_enriched.append({
            **pl,
            "songTitles": song_titles,
        })
    os.makedirs(os.path.dirname(MOD_PLAYLISTS_PATH), exist_ok=True)
    with open(MOD_PLAYLISTS_PATH, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "playlists": mod_enriched}, f, indent=2, ensure_ascii=False)

    ensure_playlist_module()
    return load_playlists()


def upsert_playlist(payload: dict) -> tuple:
    cur = load_playlists()
    mod_songs = list_mod_songs()
    valid_ids = {s["id"] for s in mod_songs}

    req_id = str(payload.get("id") or "").strip()
    norm = _normalize_playlist(payload, valid_ids, fallback_idx=len(cur))
    if req_id:
        norm["id"] = slugify_song_id(req_id) or norm["id"]

    replaced = False
    for i, existing in enumerate(cur):
        if existing["id"] == norm["id"]:
            cur[i] = norm
            replaced = True
            break
    if not replaced:
        base_id = norm["id"]
        existing_ids = {x["id"] for x in cur}
        n = 2
        while norm["id"] in existing_ids:
            norm["id"] = f"{base_id}-{n}"
            n += 1
        cur.append(norm)

    saved = save_playlists(cur)
    target = next((x for x in saved if x["id"] == norm["id"]), saved[-1] if saved else norm)
    return target, saved


def delete_playlist(playlist_id: str) -> list:
    cur = load_playlists()
    nxt = [p for p in cur if p["id"] != playlist_id]
    return save_playlists(nxt)


def reorder_playlists(order_ids: list) -> list:
    cur = load_playlists()
    by_id = {p["id"]: p for p in cur}
    ordered = []
    seen = set()
    for pid in (order_ids or []):
        if pid in by_id and pid not in seen:
            ordered.append(by_id[pid])
            seen.add(pid)
    for p in cur:
        if p["id"] not in seen:
            ordered.append(p)
    return save_playlists(ordered)
