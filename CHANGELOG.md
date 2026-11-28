# Changelog

All notable changes to **FNF MiMusica Studio** are documented here.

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
