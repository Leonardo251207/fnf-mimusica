# Changelog

All notable changes to **FNF MiMusica Studio** are documented here.

## [v11.0.0] — Real RVC v2 AI Voice Cloning, Psych Engine → FNF Mobile Converter & Android ZIP TV-Head Fix
### Added
- **Pure-PyTorch RVC v2 AI Voice Cloning Engine (`engine/rvc_engine.py` + `bf_voice_synth.py`):** Clones any song's vocal track in Spanish or English so Boyfriend sings the real lyrics using `ContentVec (lengyue233/content-vec-best) + TorchFCPE + RVC v2 NSF-HiFiGAN + FAISS` with zero `fairseq` dependency (runs on both PC CPU and Google Colab GPU).
  - **4 Built-In Public Boyfriend RVC v2 Models** (downloaded on demand into gitignored `models/rvc/` with HTTP Range resume): `Boyfriend IA RVC v2 (Kits.AI)`, `Weights.gg`, `Funkadelix`, and `Clásico FNF`.
  - **Custom RVC v2 Model Upload & Pitch Control:** Upload any `.zip` (`.pth` + `.index`) or standalone `.pth` RVC v2 model up to 350 MB, plus `Auto` or `-12..+12` semitone pitch selector (`#selRvcPitch`).
  - **Pure-Instrumental Fallback:** Automatically falls back to the multipitch SF2/UTAU chromatic voice engine when a track has no vocals.
- **Psych Engine → FNF Mobile (V-Slice) Sprite Converter (`engine/custom_sprites.py` + `POST /api/custom-sprites/convert-psych` + `GET /api/custom-sprites/download-mobile-zip`):** Converts Psych Engine characters (`.json` + Sparrow `.png` + `.xml` + optional icon) directly to FNF V-Slice `0.8.6–0.8.9+` / Mobile format (animations, relative offsets, `frameIndices`, `scale`, `flip_x`, `no_antialiasing`, `healthbar_colors`, `camera_position`, `sing_duration`) with live JSON auto-fill and standalone `Skin-<id>-FNF-Mobile.zip` download.
- **Updated v11.0 Documentation & Showcase Media (`README.md`, `docs/studio-v11-*.png`, `docs/studio-v11-demo.gif`, `docs/FNF-MiMusica-Studio-v11-Demo.mp4`, Colab notebook v11.0).**

### Fixed
- **TV-Head Missing on Android Unextracted `MiMusica.zip` (`engine/exporter.py`):** `ensureTVHead()` now detects when `FunkinVideoSprite.load()` fails inside an unextracted Android `.zip` archive and extracts `Assets.getBytes(vidPath)` to `mods/.mimusica_tv_cache/` automatically before playback. Added clear MP3/YouTube video guidance in **Portada & TV** and `LEEME_ANDROID.txt`.
- **RVC v2 `"auto"` String Pitch Handling (`engine/rvc_engine.py`):** Safely normalizes `"auto"`/`""` pitch arguments to automatic range detection.

## [v10.5.0] — Custom Sprite Creator & BF Mix Chromatic/UTAU Synthesis (BETA)
### Added
- **Custom Sprite Creator (`engine/custom_sprites.py`):** Downloadable Boyfriend / Rival / GF templates, 1-image auto-animated PNG mode, and Sparrow `.png + .xml` upload with instant PC, Android ZIP, and Psych ZIP packaging.
- **BF Mix (BETA) Chromatic & OpenUTAU WORLDLINE Engine (`engine/bf_voice_synth.py`):** Multi-character SoundFont/UTAU vocal replacement with live progress bar and experimental BETA labeling.

## [v10.0.0] — Auto-Charter v10 Viterbi 4K Human-Grade Engine
### Added
- **Viterbi 4K Dynamic Programming Choreographer, Octave-Folded Multi-BPM Beat Grid, Neural Hold Quantizer & HTDemucs 8-Bit Vocal Rescue** (`+0.1 ms` sync, `92 %` melodic fidelity, zero impossible `< 150 ms` jacks).

## [v8.6.0] — Interactive Director IA Co-Pilot, Auto+Manual TV-Head Calibrator, Floor-Grounded Skins, Mobile-Safe Subtitles, Aligned Albums & Clean Modern UI
### Added
- **Modern Interactive Director IA Co-Pilot (`engine/ai_assistant.py` + `POST /api/assistant/chat`):** Upgraded `Director IA` into a full interactive assistant (100% local & offline-safe on PC and Mobile Colab) with a clear capability showcase, live chat thread, quick-start chips, and collapsible 4K style drawer:
  - **Live Q&A & Error Troubleshooter:** Resolves questions and errors on Android, Psych Engine, YouTube anti-bot, silent voices, Modo Modder, TV-Head, custom skins, playlists, and low-end optimization.
  - **1-Click Song Diagnostics (`🩺 Diagnosticar`):** Audits the active song's BPM, BF vs Rival share, note density, lyrics, TV-Head, and performance mode.
  - **Time-Based Manual Note Placement & Editing from Chat:** Places exact arrows/holds (`"Pon flecha arriba de BF en 0:30 con hold de 0.8s"`), stamps BPM-aligned 4K patterns (`"Pon una escalera de BF de 0:40 a 0:44"`), erases ranges, creates duets, and adjusts `% Boyfriend` / `Modo Ligero` / confetti directly with full Undo (`Ctrl+Z`) and automatic playhead jump!
- **Live Visual TV-Head Calibrator (Auto + Manual):** New live preview canvas in **Portada & TV** (`GET /api/tv-bezel`, `GET /api/characters/<id>/geometry`) rendering the selected Rival's real sprite + retro CRT bezel with real-time `Posición X`, `Posición Y`, and `Tamaño TV` sliders plus 1-click `Auto` reset (`tvOffsetX`, `tvOffsetY`, `tvScaleMult`).
- **Clean, De-Cluttered Modern UI (PC & Mobile):** Organized settings into airy `.cfg-group` cards, removed redundant topbar chips and noisy essays, replaced long paragraphs with `?` hover info tips, eliminated truncated `<select>` labels, and hid cloud-only ZIP restore button from the local PC sidebar (still available in Colab & Android ZIP modal).

### Fixed
- **TV-Head Alignment on All Opponents & Custom Skins (`engine/char_previews.py` + `engine/exporter.py`):** Computed exact per-character idle head coordinates inside full `FlxAnimate` / Sparrow bounds (fixing right/high drift on `darnell`, `pico`, `tankman`, `monster`, etc.), corrected `tv_bezel` to its true `340:232` ratio, and added live automatic head detection for any custom skin mod.
- **Floating Characters Grounded Firmly on the Stage Floor (`ensureCharacterGrounding` in `exporter.py`):** Automatically adjusts `originalPosition.y` and `y` using each character's exact bottom foot gap (`darnell +142px`, `senpai +96px`, `tankman +55px`, `pico-christmas +30px`, `pico-pixel +30px`, `gf-pixel +12px`, plus auto-detection for custom skins) while keeping A-Bot speakers (`nene*`, `otis-speaker`) seated cleanly on A-Bot.
- **Mobile Subtitles Cut-Off Fix (V-Slice & Psych Engine):** Clamped V-Slice subtitle pills to `<= 68%` of `camHUD.width` (max `680px`), enforced `autoSize = false` + `wordWrap = true`, wrapped lyrics to `<= 36` chars/line (max 2 compact lines), auto-sized pill height & font (`18px`/`15px`), and updated Psych Engine Lua subtitles to `720px` centered with downscroll awareness.
- **Freeplay Album Cover & Title Badge Clipping (`engine/banner_gen.py`):** Fixed Pillow `textbbox` `bb[0]/bb[1]` glyph-centering math and reserved generous bottom clearance so album titles and artist ribbons (e.g., `ALHAN`) are always centered with zero clipped letters.

## [v8.5.1] — Real In-Game FNF Character Previews (37/37) & Custom Skin Auto-Discovery
### Added
- **100% Real In-Game Character Sprites for All 37 Skins (`engine/char_previews.py` + `web/char_previews/*.png`):** Replaced placeholder SVG avatars with authentic `160×160` transparent PNG idle portraits extracted directly from official Friday Night Funkin' **Sparrow** (`.png + .xml`), **Packer** (`.png + .txt`), and **Adobe Animate Texture Atlas** (`Animation.json + spritemap*.json/png`) character assets — including *Girlfriend Pixel*, *Nene Navidad*, *Tankman Bloody*, *Parents Christmas*, *Pico Holding Nene*, *Boyfriend Navidad*, and all Dark/Limo/Pixel variants (works on both PC and Mobile Colab!).
- **Automatic Custom Skin Support & Mod Auto-Discovery (`get_characters_with_custom_mods`):** Scans `mods/*/data/characters/*.json` (V-Slice) and `mods/*/characters/*.json` (Psych Engine) automatically so whenever a player drops a custom skin mod into `mods/`, it immediately appears in the character selectors AND renders its real character idle sprite on the fly.

## [v8.5.0] — Modder Multi-Stem Mode, Themed Falling Confetti, Visual Skins, Auto-Adapting TV-Head, Mobile Lite Mode & Critical Vocal Fixes
### Added
- **Modder Multi-Stem Mode (`Modo Modder — Pistas BF / Rival / Inst`):** Upload separated `Inst`, `Voices-BF`, and `Voices-Rival` stems directly in the Import Modal (`POST /api/modder/upload-stem` + `POST /api/jobs/process-modder`). Skips Demucs completely, charts Boyfriend (`d=0..3`) strictly from `Voices-BF` and Rival (`d=4..7`) strictly from `Voices-Rival` with zero cross-bleed, supports simultaneous counterpoint duets, and exports untouched character vocals ready to play at 100%.
- **Themed Falling Confetti / Particles in Intense Moments (`engine/particles.py` + `exporter.py`):** Lightweight 16-sprite pooled falling icons appear automatically during intense drops, choruses, and fast bursts (auto-detected from song title/artist/lyrics: chemical `elements`, classical `notes`, rap-battle `fire`, horror/FNAF `horror`, EDM `neon`, retro `stars`, and `roses` as generic default — or manually selectable / toggleable off).
- **Visual Character Skin Previews + Portrait Gallery (`engine/char_previews.py` + `GET /api/characters/<id>/preview`):** Live visual thumbnails for all 37 selectable skins (`Jugador`, `Rival`, `Bocinas/GF`) plus a collapsible visual portrait gallery (uses real local FNF icons on PC and zero-copyright bundled SVG portraits on Mobile Colab).
- **Per-Character Auto-Adapting TV-Head (`exporter.py`):** Calibrates TV-Head size, scale, glow, and vertical head anchor dynamically across all 13 opponents (`dad`, `pico`, `spooky`, `tankman`, `mom-car`, `senpai`, `parents-christmas`, etc.) so the video screen never clips on short or tall characters.
- **"Who Sings?" Vocal Share Control (`bfVocalRatio`):** Choose `Auto (IA)`, `100% Boyfriend`, `80% BF`, `65% BF`, `50/50`, `Dueto Completo`, or any exact `0–100%` custom slider.
- **Multi-Song Selective Export Checklists & Multi-File Batch Upload (PC & Mobile):** Select multiple MP3/WAV/OGG files at once to queue automatically, AND pick 1, several, or all songs via checkboxes inside BOTH the **Android ZIP** and **Psych ZIP** export modals.
- **Low-End Mobile Lite Mode & In-App Optimization Presets (`⚡ Ligero` / `⚖️ Balanceado` / `✨ Completo`):** One-click Low-End Android ZIP toggle (`mobile_lite_mode`) strips lights, confetti particles, camera shake, and TV-Head videos and forces lightweight `mainStage` for smooth 60 FPS without overheating; plus granular per-effect toggles inside `Avanzado`.
- **Low-End PC Fast CPU Processing Mode + Terraria-Style Multi-Stage Progress Bar:** Adds a `~10–15s` **Rápido CPU** mode (`processingMode="fast"`), optimizes balanced CPU HTDemucs with `--shifts 0 --segment 7` + live heartbeat so modest PCs never freeze halfway, and introduces a sticky Terraria-style 7-stage progress bar (`1. Subir → 2. Pistas → 3. Ritmo → 4. Letra → 5. Turnos → 6. Flechas → 7. FNF`) with live elapsed timer and real byte-level `XMLHttpRequest` upload `%` visible immediately on Mobile & PC.

### Fixed
- **CRITICAL — Silent Rival Turn & Missing Voices on Custom Skins (V-Slice & Psych Engine):** Resolved both root causes: (1) V-Slice metadata `playerVocals`/`opponentVocals` now always match exported `Voices-<char>.ogg` files with a same-skin collision guard (`pico` vs `pico` → `Voices-pico.ogg` + `Voices-pico-opp.ogg`) and automatic skin-switch stem creation; (2) Psych Engine vocal merging (`_ensure_merged_voices_ogg`) now performs lossless NumPy+soundfile merging across both player and opponent vocal stems instead of falling back to `Voices-bf.ogg` alone.
- **CRITICAL — Mobile MP3 Upload Feedback:** Replaced silent `fetch('/api/upload')` with live `XMLHttpRequest` upload progress pinned to the top of the mobile viewport from 0%.

## [v8.4.1] — Mobile Colab Fix (Zero NXDOMAIN) & Privacy-First Mode (Zero Google Security Alerts)
### Fixed
- **Mobile Colab `DNS_PROBE_FINISHED_NXDOMAIN` Fix (`FNF_MiMusica_Studio_Mobile_Colab.ipynb`):** Promotes Google's official built-in Colab HTTPS proxy (`google.colab.kernel.proxyPort`) to the primary big green button (**Enlace 1 · Google Directo** — 0% DNS failures on Telcel/mobile carriers and maximum ZIP speed), and gates the secondary Cloudflare Tunnel behind a real end-to-end global DNS (`8.8.8.8` + `1.1.1.1`) AND live `HTTP 200 /api/status` health check so broken `NXDOMAIN` links are never shown. Also keeps the Studio server alive even if the optional backup tunnel closes.
- **Privacy-First Default — Zero Google Drive Permission Popups / Security Alerts:** Sets `Respaldo_Opcional_Google_Drive = False` by default so mobile users never receive scary *"Google Drive for desktop ahora tiene acceso a tu Cuenta de Google"* security alert emails. Songs and playlists remain 100% private in the user's own `MiMusica.zip`, restorable in 2 seconds via **`Cargar MiMusica.zip anterior`**.

## [v8.4.0] — Editor Pro Visual & Ergonomic Overhaul (Grid, Visual 4K Patterns, Loop & Video Sync)
### Added
- **Crystal-Clear Beat-Phase-Aligned 8-Lane Grid (`chart_editor_pro.js`, `style.css`):** Automatically locks horizontal beat/measure grid lines to the song's true acoustic beat phase, moves the audio waveform into a dedicated slim `ONDA` side strip so the 8 playable lanes remain 100% spotless and high-contrast, auto-collapses empty `LETRA` voids on instrumental tracks, and renders glowing target cells, ghost arrows, and live floating coordinate badges before clicking.
- **Self-Explanatory Visual 4K Patterns Panel:** Replaces cryptic text buttons with 6 visual pattern cards featuring live 4-lane neon mini-diagrams (`Escalera →`, `Escalera ←`, `Zig-Zag`, `Cruce 2M`, `Trino`, `+ Dobles`), explicit `Compás / Selección / Sección` + `BF / Rival / Ambos` scope toggles, live hover descriptions + ghost previews directly on the grid, and smart auto-stamping on empty measures.
- **Integrated Top Transport, Full-Song Scrubber & Measure Loop (`L`):** Combines `▶ Play/Pausa`, `⏮ / ⏭` bar stepping, **`⟲ Bucle` (1-bar / 2-bar loop)** with emerald highlight overlays, a clickable full-song section & waveform scrubber, 1-click speed pills (`0.5x | 0.75x | 1.0x`), stem focus (`Mezcla | Voz | Inst`), and a collapsible `? Ayuda` quick-guide bar.
- **Synced TV-Head Video Preview in Editor Pro (`GET /api/projects/<sid>/video`):** Streams range-seekable MP4 video directly inside `Vista previa en vivo` (`🎬 Video + Flechas` / `Solo Video` / `Sin Video`) synced to playback speed and scrubbing.
- **Pro Keyboard & Inspector Ergonomics:** Adds `⌨️ Paso DFJK` tracker step-entry mode when paused, `Shift+Drag` box select, `Ctrl+D` duplicate, `Alt+↑/↓/←/→` nudge, `Ctrl+Wheel` zoom, ruler click-to-seek / double-click-to-play, and a visual `Rival / BF` + 4-arrow + Hold preset Inspector.

### Fixed
- **Exact Desktop & Mobile (`390×844`) Column Alignment:** Eliminated header-to-canvas mismatch and right-edge lane clipping on small phone screens (`0 px` horizontal overflow, all 8 lanes fully visible).

## [v8.3.2] — EDM, Vocal-Chop & Zero-Lag Beat Phase Precision (Motor IA v8.8)
### Added
- **Acoustic Beat Phase Auto-Calibration (`_compute_beat_phase_offset`):** Measures and removes the systematic `+14..+30 ms` Beat This! phase lag against sharp full-mix acoustic attacks on quantized electronic/dance/synth/hip-hop tracks (`IQR <= 22 ms`), locking arrows within `±15 ms` of the exact sound AND `99%+` onto the beat grid while keeping live classical rubato untouched.
- **Vocal-Chop & Repetitive-Sample Electronic Detector (`is_non_lyrical_vocal_chop`):** Automatically recognizes vocal-chop dance/EDM tracks (e.g., *Gigi D'Agostino – Bla Bla Bla*, *Martin Garrix – Animals*, Phonk vocal loops) where Whisper produces sparse or looped tokens, routing them cleanly to **Full-Mix Melody + Rhythm** mode instead of broken vocals with 90s unplayable `disco` gaps (0 false positives across 22 real vocal songs).
- **Full-Mix Lead Preservation & Upper-Lead Pitch Salience:** Keeps `vocals + inst` combined on genuine instrumental/EDM/vocal-chop tracks so HTDemucs never strips marimba drops, risers, or vocal-chop hooks, and prioritizes upper synth/marimba melodies over booming sub-bass kicks.

### Fixed
- **Zero +55 ms Median-Filter Group Delay on Percussive Pluck Drops (`charter.py`):** Removed horizontal-median `sf_harm` from the main attack curve `oenv_raw` (using zero-lag `sf_lead 240–4800 Hz` + CQT flux), lifting Martin Garrix *Animals* Drop 1 & Drop 2 accuracy from `62%` to **`100%`** (`98.9%` song-wide, `99.0%` on-grid).
- **Zero Phantom Off-Beat Kicks on Quiet Synth Pads (`analyzer.py`, `charter.py`):** Switched percussive envelopes to amplitude-gated `log1p(12 * S_perc)` + full-mix transient confirmation + aligned straight-subdivision check on steady tracks.

## [v8.3.1] — Pure-Music & Non-Vocal Charting Perfection (Motor IA v8.7)
### Added
- **Ultra-Fast 3-Band Mel-HPSS Drum & Rhythm Extraction (`analyzer.py`, `charter.py`):** Separates harmonic melodies from percussive hits (`Kick 35–155 Hz`, `Snare/Clap 180–2600 Hz`, `Hi-Hat 3500–8000 Hz`) in ~0.35s, filling drum-only/hip-hop/EDM breaks with tactile hand-mapped grooves (`Kick → ←/↓`, `Snare → ↑/→ + jumps`, `Hi-Hat → opposite-hand roll`) while staying 100% pure harmonic melody on drumless classical/acoustic tracks.
- **Pitch-Contour-Faithful 4K Melody Choreography (`_assign_single_lanes_melody_v87`):** Lookahead pre-anchoring, peak/valley landing, and cascading wrap-around staircases lift melodic arrow-direction accuracy from `~48–56%` to **`80–97%`** across classical strings, orchestral chromatic runs, 80s synth, EDM, and hip-hop instrumentals.
- **Outlier-Resistant Tempo Steadiness (`MAD + Inlier CV`):** Tight `<= 30ms` arcade beat-grid snapping on steady electronic/synth/hip-hop beats while preserving 0 ms rubato-safe acoustic timing on live orchestras.

### Fixed
- **Zero Rapid Jacks (`jacks < 150ms == 0`) Across All 5 Difficulties:** Final post-trill chord + single-note anti-jack pass eliminates unfair rapid same-lane hits across `Easy`, `Normal`, `Hard`, `Erect`, and `Nightmare`.
- **No Upside-Down Mirror Flips on Pure-Melody Duels:** Pure-melody Call-and-Response and climactic duets echo melodic contour cleanly instead of flipping ascending runs upside down.

## [v8.3.0] — Bulletproof PC Installer, Multi-Song Mobile ZIPs & Character Selector
### Added
- **Portable FFmpeg & Resilient Windows Installer (`Instalar_FNF_Studio.bat`):** Replaces slow `winget` installs with portable official FFmpeg in `bin/`, native TLS, cascading Python `uv`/`pip` fallback, and diagnostic error summaries.
- **Custom Character Selector (Player, Rival & GF/Speaker):** 11 playable characters, 13 opponents, and 13 GF/speaker choices in both the Import Modal and Song Settings (V-Slice & Psych Engine compatible).
- **Clear YouTube Sign-In / Anti-Bot Guidance:** Context-aware Spanish troubleshooting for PC browsers, Google Colab mobile, and TV-Head MP4 imports.

### Fixed
- **Stackable Multi-Song Android ZIPs:** Single-song Android exports now generate unique level/metadata IDs so multiple songs stack cleanly inside `mods/` without overwriting each other.

## [v8.2.0] — True Mobile-First Studio UI & Clean Public Repo
### Added
- **Sticky Mobile Bottom Dock (`<= 920px`):** Always-accessible thumb bar with **Guardar FNF**, **Android ZIP** (green), **Psych ZIP** (purple) and 4-tab navigation (`Canciones`, `Estudio IA`, `Editor Pro`, `Playlists`) plus quick **`+ Canción`** top pill — no more switching to "Desktop Site" mode on phones!
- **Pixel-Aligned 8-Column Mobile Chart Editor (`chart_editor_pro.js`):** Automatically scales the 8-lane canvas (`←↓↑→ | ←↓↑→`) to fit `360px+` phones with 0px misalignment and 0px horizontal clipping.

### Fixed
- **Mobile Vertical Scroll Lock (`style.css`):** Unlocked `html, body` vertical touch scrolling and replaced outdated mobile layout selectors so `Estudio IA`, `Portada & TV`, `Editor Pro`, `Playlists`, and all export modals scroll smoothly with zero right-edge cutoff (`0 px` horizontal overflow verified at `360×800`).
- **Clean Public Repository:** Removed personal laptop-sync batch scripts (`Subir_Cambios_GitHub.bat`, `Actualizar_Desde_GitHub.bat`) from `main`.

## [v8.1.0] — Charting Pro IA v8.5 & Pure Rhythm / Instrumental (No-Vocals) Mode
### Added
- **Hard Musical Grid Lock (`charter.py`):** Strict BPM grid quantization (with double-time support for `< 95 BPM`), elimination of `< 70ms` micro-gaps, anti-robotic 2-lane trill breaking, and 2-bar motif memory.
- **Pure Rhythm / Instrumental Auto-Charter (`diarizer.py` + `charter.py`):** Automatic detection of songs without vocals (`< 14%` vocal coverage), fusing MIDI `36..96` pitch melody with `inst_punch_100` drum/bass hits into playable Rival ↔ Boyfriend ↔ Duet battles across all 5 difficulties.

## [v8.0.0 / v8.0.1] — Psych Engine Exporter, FNF 0.8.9 Support & Android Download Fix
### Added
- **Psych Engine ZIP Exporter (`psych_exporter.py` + `Psych ZIP` modal):** 1-click export for Psych Engine `0.6.3 / 0.7.3 / 1.0` (PC & Android) with `pack.json`, `weeks/mimusica.json`, 5 native difficulties, `Inst.ogg` + `Voices.ogg`, and `mimusica_hud.lua` synced subtitles.
- **FNF Mobile `0.8.6–0.8.9+` Polymod selector + `fetch() -> Blob` ZIP download fix** preventing `0.00 kB` Android Chrome download errors on Colab tunnels, hardened `.bat` launchers, and 3-step 0-songs onboarding card.

## [v7.1.0] — Mobile & Android Support + 1-Click Free Google Colab GPU
### Added
- **1-Click Google Colab GPU Notebook (`colab/FNF_MiMusica_Studio_Mobile_Colab.ipynb`):** Run FNF MiMusica Studio completely from an Android/iOS phone browser with **zero PC and \$0 server cost** using Google Colab's free NVIDIA T4 GPU and instant `cloudflared` HTTPS tunnel (zero signup/token).
- **Android Mod Pack Exporter (`Android ZIP` + `/api/export-android-zip`):** Packages `mods/MiMusica/` into a ready-to-extract `MiMusica-Android.zip` (full pack or single song) with optional lightweight `360p` mobile TV-Head video transcoding and `LEEME_ANDROID.txt` install guide.
- **Native Touch & Mouse Controls inside FNF Modules:** Added tappable on-screen buttons in Freeplay (`PLAYLISTS`, `+COLA`), inside the Spotify Playlist modal (`> JUGAR`, `DIFF`, `SHF`, `LOOP`, `^/v`, `X CERRAR`, tappable rows), in-battle (`SIG >`, `X`), and in Pause (`EASY` → `NIGHTMARE` tactile pills).
- **Mobile-Responsive Studio Web UI:** Slide-out song drawer (`☰`), stacked mobile viewports, touch-to-note support inside `Editor Pro 8C`, and automatic CUDA GPU detection (`HTDemucs`, `Beat This!`, `Faster-Whisper`).

## [v7.0.2] — Hotfix: Mid-Battle `[F8]` Skip & `[F1–F5]` Difficulty Switch Crash
### Fixed
- **Mid-Battle `PlayState.hx#1172` Null Object Reference on `[F8]` / `[F1–F5]`:** Calling `LoadingState.loadPlayState(..., true)` from `Module.onUpdate()` nulled `FlxG.sound.music` mid-frame while `PlayState.update()` still executed `if (FlxG.sound.music.playing)`. Switched both `MiMusicaPlaylistModule.hxc` and `MiMusicaPauseModule.hxc` (`engine/banner_gen.py`) to cleanly mute/stop audio and pass `shouldStopMusic = false` (matching official V-Slice `PlayState.hx`), eliminating the crash completely.

## [v7.0.1] — Hotfix: Freeplay Playlist Menu (`[P]`) Freeze Fix
### Fixed
- **Freeplay Playlist Modal Freeze (`[P]`):** Replaced plain `flixel.FlxSubState` with `funkin.ui.MusicBeatSubState` in `MiMusicaPlaylistModule.hxc` so FNF V-Slice `v0.8.6` continues dispatching `UpdateScriptEvent` to modules every frame while the Playlist modal is open (previously `onUpdate` stopped firing and froze Freeplay input).
- **Freeplay Camera & Vibrant Accents:** Mounted the Playlist modal, `[P] PLAYLISTS / [Q] +COLA` badge, and toasts directly on `FreeplayState.funnyCam`, and switched tinted solid-color bars to white base graphics so custom playlist colors render vibrantly.

## [v7.0.0] — Pro Vertical Chart Editor, Spotify-Style Playlists & 4K Choreographer
### Added
- **Dedicated Pro Vertical 8-Column FNF Chart Editor (`Editor Pro`):** Full-screen workspace modeled after the official FNF V-Slice / Psych Engine Chart Editor with vertical Rival (`←↓↑→`) + Boyfriend (`←↓↑→`) checkerboard columns, vertical vocal/instrumental waveform overlay behind the lanes, synced lyrics gutter, `1/4`–`1/32` & Free snap grid, draggable Hold tails (`Q`/`E`), marquee box selection, `Ctrl+C/X/V`, `1–8` playhead quick-charting, metronome, difficulty copy, 1-click 4K pattern stamps, Precision ms Note Inspector, and side-by-side Live Mini-Highway preview.
- **Spotify-Style Playlists (Studio + Native In-Game FNF Module):** Create, color, reorder, and export named playlists (`playlists.json`) with difficulty, Shuffle, and Loop. Inside FNF Freeplay, press **`P`** to open the native Playlist overlay, **`Q`** to add/remove any song to your Quick Queue, and **`F8`/`F9`** mid-battle to skip or stop the session; songs automatically advance seamlessly from track to track.
- **Same-Voice 1v1 Rap Battle Diarizer & Anti-Boredom Guard:** Combines CAM++ biometrics with linguistic fighter-name cues and `[Character]` lyric headers so even 1v1 battles voiced by one actor separate cleanly; assigns 100 % of 3rd/4th guest voices and high-intensity solo sections to Boyfriend while capping long passive Rival waits.
- **Pro 4K Phrase Choreographer:** Generates learnable, replay-worthy staircases, rolling pendulum waves, DFJK split-hand crossovers, Erect-style rhythm anchors, 2-hand trills, controlled 2-hit mini-jacks, anti-jack jumpstreams, and Erect/Nightmare Hold + opposite-hand accent taps.
- **Exact Lyrics DP Forced Aligner & URL Importer:** Paste plain lyrics or a lyrics webpage URL (Letras.com, Genius, etc.) to align every line word-for-word to the real voice without altering or deleting user text; recovers leading spoken intros and fixes edit-length drift automatically.
- **Custom Album Covers, Dynamic Freeplay Themes, Live TV-Head Video & In-Battle HUD:** Auto-generates official Freeplay album art (eliminating *ALBUM PLACEHOLDER*), tints Freeplay to each song's palette, boosts full-mix Freeplay preview audio, adds in-battle timer/progress bar + centered non-overflowing subtitles, live Daddy Dearest CRT TV-Head video playback, and instant in-game difficulty switching (`1–5` in Pause / `F1–F5` in battle).

### Fixed
- Fixed Studio transport bar (`Mezcla | Solo Voz | Solo Inst | Clic | 1.0x`) vertical clipping on compact viewports.
- Fixed Windows `Inst.ogg` file-lock errors during chart-only saves and `PauseSubState` crash when opening Change Difficulty.

## [v5.0.0] — Public FNF Community Edition
### Added
- **All 5 Official FNF v0.8.6 V-Slice Difficulties:** Native automatic generation, preview, editing, and export of **`Easy`**, **`Normal`**, **`Hard`**, **`Erect`**, and **`Nightmare`** (`*-metadata.json`, `*-chart.json`, `*-metadata-erect.json`, `*-chart-erect.json`, and `*-erect.ogg` audio stems) for Freeplay & Story Mode.
- **1-Click YouTube / Media URL Import:** Paste any YouTube, YouTube Music, or SoundCloud link directly into the Studio sidebar to auto-detect clean title, artist, duration, and thumbnail, download high-quality audio via `yt-dlp` + `FFmpeg`, and auto-integrate all 5 difficulties into FNF.
- **Real-Time Tap-to-Chart Recording (`● Grabar DFJK` / Key `R`):** Tap `D F J K` (or arrow keys) live to the song to place beat-snapped notes on BF, Rival, or mirrored Duet; hold keys to record true sustained holds; optional **Replace** sweep & instant `Backspace`/`Del` playhead eraser.
- **Upgraded Fast 8-Lane Piano-Roll Editor:** Brush/Eraser/Range tool palette, right-click drag sweep erase, draggable golden Hold tail handles, full Undo/Redo (`Ctrl+Z`/`Ctrl+Y`), and 1-click pro boosters (`+Acordes`, `Dueto`, `Copiar Rival↔BF`, `Escaleras`, `Limpiar`).
- **AI Director (`🧠 Director` Tab):** Deep structured controls (duet frequency, lead singer, arrow density `0.65x–1.50x`, chord density, hold style, 4K pattern style) + bilingual Spanish/English natural-language orders with time ranges (e.g. `"Dueto de 1:10 a 1:45, sin notas en 0:50-1:05 con estrobo, más acordes"`).
- **FNF Arcade Web Studio Redesign:** Iconic 4-arrow neon palette, Freeplay-style 5-difficulty selector with live counts, section-colored scrubber bar, tabbed settings inspector, sidebar search, and keyboard shortcuts cheat-sheet (`?`).
- **Automated GitHub Release Workflow:** Packages both Standalone Studio and Complete Windows Pack automatically on version tags.

## [v4.0.0] — Neural Refiner & Official FNF Calibration
### Added
- **In-House Trained `FNFChartRefinerNet` (PyTorch 1D-Dilated ResTCN):** Trained on 42 official FNF v0.8.6 tracks (`F1 = 0.935` held-out validation).
- **Strict Causal Vocal Onset Lock:** Eliminated early notes firing before vocal attacks (matching official FNF's `+6 ms` feel).
- **Zero-Bleed EDM / Dubstep Drop Protection:** Combined neural vocal probability gating, CAM++ biometric drop-island rejection, leading riser trimmer, and relative vocal-chop drop detector so pure music/drop sections trigger Disco/Strobe lighting with **0 phantom notes**.
- **Fast-Rap Burst Detector:** Unlocks 1/16th rapid vocal bursts and adds dramatic V-Slice `ZoomCamera` + bop emphasis.
- **Official 4K Symmetry & Ergonomics:** Calibrated against 89,866 official FNF notes (~60–65% L/R hand alternation, <4% jacks, cascading stairs, chorus motif memory, Opponent→BF call-and-response).

## [v3.5.0] — Multi-Voice Biometrics & Electronic Mode
### Added
- **CAM++ 3D-Speaker ONNX** biometric voiceprint diarization (1 vs 2–4+ voices & true simultaneous duets).
- **OpenVPI SOME** singing MIDI transcription with vibrato-aware sustained vocal holds.
- **Electronic / Sparse-Vocal Mode** tracking lead synth melodies with **Spotify Basic Pitch ONNX**.
- Dynamic HScript (`.hxc`) stage lighting (Disco & double-time Strobe).

## [v1.0.0] — Initial Release
- Initial FNF v0.8.6 V-Slice mod bundle (`MiMusica`), HTDemucs stem splitting, and local web studio.
