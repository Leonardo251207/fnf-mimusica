<div align="center">

# 🎤 FNF MiMusica Studio v11.0
### Crea mods completos para **Friday Night Funkin' v0.8.6–v0.8.9+ (V-Slice)** y **Psych Engine (PC & Android)** desde cualquier **URL de YouTube o MP3** — ahora con **Clonación de Voz IA RVC v2 (Boyfriend canta la letra real)**, **Convertidor Directo `Psych Engine → FNF Mobile`**, **Creador de Sprites Personalizados**, **Auto-Charter IA v10 Viterbi 4K Nivel Humano**, **Editor Pro de 8 Carriles**, **Playlists tipo Spotify** y **TV-Head en vivo (PC y Android ZIP)**

[![Descargar Release v11.0.0](https://img.shields.io/badge/%E2%AC%87%EF%B8%8F%20Descargar%20v11.0.0-Windows%201--Clic-12fa05?style=for-the-badge&logoColor=black)](https://github.com/Leonardo251207/fnf-mimusica/releases/latest)
[![Open In Colab (Móvil / Sin PC)](https://img.shields.io/badge/%F0%9F%93%B1%20Usar%20en%20Celular%20(Sin%20PC)-Google%20Colab%20GPU%20Gratis-f9ab00?style=for-the-badge&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/Leonardo251207/fnf-mimusica/blob/main/colab/FNF_MiMusica_Studio_Mobile_Colab.ipynb)
[![FNF V-Slice](https://img.shields.io/badge/FNF%20Oficial-v0.8.6%20%E2%80%93%20v0.8.9%2B-ff2e93?style=for-the-badge)](https://github.com/FunkinCrew/Funkin)
[![Psych Engine](https://img.shields.io/badge/Psych%20Engine-0.6.3%20%2F%200.7.3%20%2F%201.0-7c3aed?style=for-the-badge)](#-exportar-para-psych-engine-pc-y-android)
[![License: MIT](https://img.shields.io/badge/Licencia-MIT%20Gratis-00d4ff?style=for-the-badge&logoColor=black)](LICENSE)

> 📱 **¿Vienes desde TikTok o Instagram en celular?** Si no te deja descargar el archivo, toca los **3 puntos (⋮)** arriba a la derecha y elige **"Abrir en Chrome"** (el navegador interno de TikTok bloquea descargas `.zip`).

**Pega cualquier enlace de YouTube o sube 1 o varios MP3/WAV → en minutos obtienes canciones listas para jugar en Friday Night Funkin' (PC y Android) con las 5 dificultades oficiales (`Easy` → `Nightmare`), clonación de voz Boyfriend IA RVC v2 (BETA), convertidor de skins de Psych Engine a FNF Mobile, batallas 1v1 fieles a cada voz, pistas instrumentales puras sin vocales, subtítulos exactos, portada de álbum con colores dinámicos, pantalla TV-Head en vivo, Editor Pro vertical de 8 carriles y Playlists continuas tipo Spotify.**

⭐ **¿Te gustó el proyecto? ¡Dale una Estrella (Star) arriba a la derecha para ayudar a que más fans de FNF lo descubran!** ⭐

<br />

![FNF MiMusica Studio v11.0 — Demo Animada Oficial](docs/studio-v11-demo.gif)

[![Ver / Descargar Demo HD v11.0 con Audio](https://img.shields.io/badge/%F0%9F%8E%AC%20Ver%20%2F%20Descargar%20Demo%20HD%20v11.0-720p%20MP4%20(Libre%20de%20Copyright)-ff2e93?style=flat-square)](https://github.com/Leonardo251207/fnf-mimusica/raw/main/docs/FNF-MiMusica-Studio-v11-Demo.mp4)

</div>

---

> [!IMPORTANT]
> ### ⚠️ Requisitos Importantes y Qué Debes Tener en Cuenta Antes de Descargar
>
> | Requisito / Detalle | Qué necesitas saber |
> | :--- | :--- |
> | **💻 Sistema Operativo** | **PC:** Windows 10 / 11 de 64-bit · **Celular (Sin PC):** Android usando el botón **Google Colab GPU Gratis** desde Chrome (100 % privado, sin permisos obligatorios de Drive). |
> | **🎮 Juego Base Requerido** | **Opción 1 (Recomendada):** **Friday Night Funkin' oficial `v0.8.6 – v0.8.9+`** (V-Slice en PC o Google Play Android) con TV-Head, Playlists, luces disco, skins custom y controles táctiles.<br/>**Opción 2:** **Psych Engine `0.6.3 / 0.7.3 / 1.0`** (PC o Psych Android) usando el botón morado **`Psych ZIP`**.<br/>*(El juego base NO viene incluido por derechos de autor; descárgalo gratis aparte).* |
> | **💾 Espacio en Disco** | El ZIP del Studio pesa solo **~2 MB**. La **primera vez** que ejecutas `Instalar_FNF_Studio.bat` / `Abrir_FNF_Studio.bat` se instalan Python 3.12, FFmpeg y los modelos IA locales (**~4 – 5 GB libres recomendados**; modelos RVC v2 opcionales se descargan bajo demanda solo si activas BF Mix). |
> | **🧠 Memoria RAM y GPU** | **8 GB de RAM mínimo** (16 GB recomendados). **No requiere GPU dedicada**: toda la IA (incluido RVC v2) corre en CPU local, o 8× más rápido con GPU gratuita en Google Colab. |
> | **🌐 Conexión a Internet** | Necesaria la **primera vez** (instalar dependencias/modelos IA) y al importar desde **YouTube** o descargar voces RVC v2. Con tus **MP3 / WAV locales funciona 100 % offline**. |
> | **🎵 0 Canciones ni Modelos con Copyright** | Este repositorio es **100 % limpio**: incluye **0 canciones comerciales**, **0 videos con copyright** y **0 binarios de voz**. Tú agregas únicamente tu propia música. |
> | **📺 TV-Head en Android y MP3 locales** | Si subiste un MP3 local (sin video), vincula un enlace de YouTube o sube un `.mp4` en **Portada & TV**. En Android v11.0 la TV ya funciona incluso dentro de **`MiMusica.zip` sin descomprimir**. |
> | **🔒 Cierra FNF o pulsa `F5`** | Si tenías FNF abierto al guardar en el Studio, vuelve al menú principal y pulsa **`F5`** para recargar tu mod al instante. |

---

## 📸 Galería Moderna — Interfaz Studio v11.0

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/studio-v11-rvc.png" alt="Clonación de Voz Boyfriend IA RVC v2 en Studio v11.0" />
      <p align="center"><strong>🔥 Clonación de Voz IA RVC v2 (BETA) · 4 Modelos Boyfriend + Sube tu .zip/.pth + Tono</strong></p>
    </td>
    <td width="50%" align="center">
      <img src="docs/studio-v11-psych-mobile.png" alt="Convertidor Psych Engine a FNF Mobile y Creador de Sprites Custom" />
      <p align="center"><strong>🔄 Convertidor Psych Engine → FNF Mobile + Creador de Sprites (Plantilla / PNG / Sparrow)</strong></p>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/studio-v11-editor-pro.png" alt="Editor Pro Vertical de 8 Carriles v11.0" />
      <p align="center"><strong>🎹 Editor Pro Vertical (8 Carriles) · Cuadrícula Exacta · Patrones 4K · Mini-Highway en Vivo</strong></p>
    </td>
    <td width="50%" align="center">
      <img src="docs/studio-v11-tv-media.png" alt="Portadas Dinámicas, Calibrador Auto/Manual y TV-Head Android ZIP" />
      <p align="center"><strong>📺 TV-Head Rival (PC & Android ZIP) · Calibración Auto + Manual · Portada Oficial Freeplay</strong></p>
    </td>
  </tr>
</table>

---

## ✨ Novedades Principales en v11.0.0

| Módulo | Qué hace por ti |
| :--- | :--- |
| 🔥 **Motor de Clonación de Voz IA RVC v2 (BETA)** | Haz que **Boyfriend cante la letra real** de cualquier canción en español o inglés con su timbre original usando **ContentVec + TorchFCPE + NSF-HiFiGAN + FAISS** en PyTorch puro (PC CPU y Colab GPU). Incluye **4 modelos públicos de Boyfriend RVC v2** descargables bajo demanda (`Kits.AI`, `Weights.gg`, `Funkadelix`, `Clásico FNF`), control de tono (`Auto` o `-12` a `+12` semitonos), soporte para subir cualquier modelo RVC propio (`.zip` / `.pth`) y respaldo automático cromático/UTAU para canciones 100 % instrumentales. |
| 🔄 **Convertidor `Psych Engine → FNF Mobile (V-Slice)`** | Convierte cualquier personaje de **Psych Engine** (`.json` + Sparrow `.png` + `.xml` + ícono opcional) al formato nativo de **FNF Mobile `0.8.6–0.8.9+`** traduciendo animaciones, offsets relativos, `frameIndices`, escala, `flip_x`, `no_antialiasing`, `healthbar_colors`, `camera_position` y `sing_duration`. Aplícalo en tus canciones o descarga un **`Skin-*-FNF-Mobile.zip`** independiente listo para `mods/`. |
| 🎨 **Creador de Sprites Personalizados + 37 Skins Reales** | Crea tus propios personajes para **Boyfriend, Rival o Bocina (GF)** con plantilla descargable, 1 imagen PNG animada automáticamente o Sparrow `.png + .xml`. Además incluye previsualizaciones reales in-game para las **37 skins oficiales** y auto-detección de skins custom en `mods/`. |
| 📺 **TV-Head Arreglada en Android `.zip` sin Descomprimir** | `ensureTVHead()` ahora detecta cuando `FunkinVideoSprite` no puede leer un `.mp4` dentro de `MiMusica.zip` en Android y lo extrae automáticamente a caché local (`mods/.mimusica_tv_cache/`), además de incluir calibrador visual **Auto + Manual** en **Portada & TV**. |
| 🧠 **Auto-Charter IA v10 Viterbi 4K Nivel Humano** | Cuantización musical estricta a la rejilla del BPM (`+0.1 ms` de sincronización), decodificador Viterbi 4K sin jacks imposibles (`< 150 ms`), memoria de coros repetidos, detección multi-BPM y rescate vocal 8-bit/chiptune + motor melódico puro para canciones **100 % instrumentales sin voz**. |
| 🎛️ **Modo Modder (Multi-Stem) + Director IA Interactivo** | Sube tus pistas separadas (`Inst`, `Voices-BF`, `Voices-Rival`) para chartear mods con 0 bleed, o usa el **Director IA** como copiloto interactivo para resolver dudas, diagnosticar tu canción y colocar flechas/patrones por minuto exacto desde el chat. |
| 🎹 **Editor Pro 8 Carriles + Playlists Spotify + Modo Ligero** | Editor vertical estilo FNF oficial con onda lateral y sellos 4K, Playlists continuas in-game (`[P]` / `[Q]` / `[F8]`), cambio de dificultad en vivo (`1–5` / `F1–F5`), confeti temático en drops y **Modo Ligero** para celulares/PCs de gama baja. |

---

## ⚡ Instalación Rápida en 3 Pasos (Windows 64-bit)

### 1. Descarga el Studio (~2 MB) y **DESCOMPRÍMELO**
- **Opción A (Sin Git — Recomendada):** Descarga **`FNF-MiMusica-Studio-v11.0.0-Windows.zip`** desde [**Releases → Última versión**](https://github.com/Leonardo251207/fnf-mimusica/releases/latest), haz clic derecho → **"Extraer todo..."** en una carpeta normal *(no abras el `.bat` desde dentro del ZIP sin extraer)*.
- **Opción B (Con Git):**
  ```bash
  git clone https://github.com/Leonardo251207/fnf-mimusica.git
  cd fnf-mimusica
  ```

### 2. Coloca tu copia oficial de Friday Night Funkin' `v0.8.6 – v0.8.9+`
Descarga **Friday Night Funkin' (Windows 64-bit)** desde [GitHub Releases](https://github.com/FunkinCrew/Funkin/releases) o [itch.io](https://ninja-muffin24.itch.io/funkin) y colócalo dentro de la carpeta **`funkin-windows-64bit/`** para que quede `funkin-windows-64bit/Funkin.exe`.

### 3. Instala, abre el Studio y juega
1. La primera vez ejecuta **`Instalar_FNF_Studio.bat`** *(instalador blindado: descarga FFmpeg portable, Python 3.12 y todas las dependencias IA incluyendo RVC v2 sin bloqueos de winget)*.
2. Abre **`Abrir_FNF_Studio.bat`** → se abrirá el Studio en tu navegador.
3. Pega cualquier **URL de YouTube**, sube 1 o varios **MP3 / WAV / OGG / FLAC**, activa **Boyfriend IA RVC v2 (BETA)** si quieres que Boyfriend cante la letra real, o convierte tus skins de **Psych Engine → Mobile**.
4. Haz doble clic en **`Jugar_FNF.bat`** (o pulsa **`F5`** en el menú principal) y disfruta en **Freeplay** (`[P]` Playlists · `← / →` **ERECT** y **NIGHTMARE**).

---

## 📱 Cómo Usarlo en Celular Android (¡Sin PC, Privado y Gratis!)

Crea tus canciones, clona voces con **Boyfriend RVC v2 en GPU T4 gratuita** y convierte sprites de **Psych Engine → FNF Mobile** directo desde **Chrome en tu celular**:

1. **Abre el cuaderno en Chrome (NO desde el navegador interno de TikTok):**
   [![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Leonardo251207/fnf-mimusica/blob/main/colab/FNF_MiMusica_Studio_Mobile_Colab.ipynb)
2. *(Opcional recomendado)* Menú superior → **Entorno de ejecución → Cambiar tipo de entorno → GPU T4** (8× más rápido).
3. Toca **▶ Play** en la celda principal y espera ~90 s la primera vez. Cuando aparezca el botón verde **`📱 ABRIR STUDIO`**, tócalo.
   - 🔒 **100 % Privado por defecto:** No pide permisos de Google Drive ni envía alertas de seguridad. Tus canciones y playlists viajan dentro de tu propio `MiMusica.zip` (usa **`📂 Cargar MiMusica.zip anterior`** otro día para seguir agregando canciones).
4. Toca **`Android ZIP`** (compatible con **`0.8.6 – 0.8.9+`** y opción **Modo Ligero** para gama baja) o **`Psych ZIP`**.
5. **Cómo instalar en Android 13 / 14 / 15 (sin root ni PC):**
   - Abre **FNF Mobile oficial** → **Options** → **"Open Data Folder"** → entra a `mods/` y pega **`MiMusica.zip`** directo *(¡ya funciona la TV-Head incluso sin descomprimir!)*.

---

## 💜 Exportar para Psych Engine (PC y Android)

1. Procesa tu canción normalmente en el Studio (en PC o en Google Colab móvil).
2. Haz clic en el botón morado **`Psych ZIP`** y descarga **`MiMusica-PsychEngine.zip`**.
3. Extrae **`MiMusica-Psych/`** dentro de `mods/` de **Psych Engine `0.6.3 / 0.7.3 / 1.0`**, activa el mod y juega las **5 dificultades (`Easy → Nightmare`)** con audio universal y subtítulos Lua (`mimusica_hud.lua`).

---

## 🔥 Las 5 Dificultades Oficiales (`Easy` → `Nightmare`)

Calibradas sobre **89,866 notas oficiales de Friday Night Funkin'** con el **Auto-Charter IA v10 Viterbi 4K**:

| Dificultad | Velocidad | Estilo de Chart | Variación V-Slice |
| :--- | :---: | :--- | :---: |
| 🟢 **EASY** | `1.90x` | Ideal para empezar: 0 % acordes, flujo cómodo y notas largas preservadas | Base |
| 🟡 **NORMAL** | `2.40x` | Ritmo clásico de 4 teclas con escaleras limpias en frases melódicas | Base |
| 🔴 **HARD** | `3.15x` | Voz completa fiel, escaleras/olas, crossovers, trinos y saltos dobles en coros | Base |
| 🩷 **ERECT** | `3.45x` | Nivel Pro 4K: **Jumpstreams**, anclas rítmicas y **Hold + Tap con mano contraria** | `erect` |
| 🟣 **NIGHTMARE** | `3.75x` | Nivel Extremo: máxima velocidad técnica, 0 jacks imposibles (`< 150 ms`) y acentos climáticos | `erect` |

---

## 🧠 Arquitectura IA v11.0 (100 % Local / Colab GPU, Sin APIs de Pago)

```mermaid
flowchart LR
    A["🎵 MP3 / WAV / Stems<br/>o 🔗 URL YouTube"] --> B["yt-dlp + FFmpeg"]
    B --> C["HTDemucs<br/>Separa Voz e Inst"]
    C --> D["Beat This!<br/>BPM Multi-Tempo"]
    C --> E["OpenVPI SOME<br/>Melodía Vocal y Holds"]
    C --> F["Faster-Whisper + DP<br/>Letras Exactas"]
    C --> G["CAM++ + Lingüístico<br/>1v1 Rap y Duetos"]
    C --> H["RVC v2 (ContentVec +<br/>TorchFCPE + NSF-HiFiGAN)"]
    D & E & F & G --> I["Auto-Charter v10<br/>Viterbi 4K Nivel Humano"]
    H & I --> J["🎹 Editor Pro 8C · 🧠 Director IA<br/>🎨 Sprites Psych→Mobile · ♫ Playlists"]
    J --> K["🎮 FNF v0.8.6–0.8.9+ (PC/Android)<br/>+ 💜 Psych Engine ZIP"]
```

---

## ⌨️ Atajos de Teclado (Studio, Editor Pro e In-Game)

| Contexto | Tecla | Acción |
| :--- | :---: | :--- |
| **Studio General** | `Espacio` / `1–5` / `M` | Reproducir/Pausar · Cambiar dificultad · Mezcla / Solo Voz / Solo Inst |
| **Studio General** | `R` + `D F J K` | **Grabación en Vivo** al ritmo (mantener = **Hold**) |
| **Studio General** | `Ctrl + S` / `Z` / `Y` | Guardar directo a FNF / Deshacer / Rehacer |
| **Editor Pro 8C** | `V` / `B` / `X` · `Q` / `E` | Pincel / Caja / Borrador · Acortar / Alargar cola Hold |
| **Editor Pro 8C** | `1–8` · `[` / `]` · `L` | Colocar flecha en cursor · Cuadrícula (`1/4`–`1/32`) · Bucle en compás |
| **FNF In-Game** | `P` / `Q` · `F8` / `F9` | Playlists en Freeplay · Cola Rápida · Siguiente / Detener playlist |
| **FNF In-Game** | `1–5` (Pausa) / `F1–F5` | Cambiar dificultad al vuelo (`Easy` → `Nightmare`) sin salir |

---

## 🙌 Créditos y Licencia

Proyecto open-source bajo licencia [**MIT**](LICENSE), hecho con cariño para la comunidad de **Friday Night Funkin'**.

Construido sobre proyectos open-source:
[Friday Night Funkin' (FunkinCrew)](https://github.com/FunkinCrew/Funkin) · [HTDemucs](https://github.com/facebookresearch/demucs) · [Beat This!](https://github.com/CPJKU/beat_this) · [OpenVPI SOME](https://github.com/openvpi/SOME) · [TorchFCPE](https://github.com/CNChTu/FCPE) · [ContentVec](https://huggingface.co/lengyue233/content-vec-best) · [FAISS](https://github.com/facebookresearch/faiss) · [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) · [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) · [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) · [yt-dlp](https://github.com/yt-dlp/yt-dlp)
