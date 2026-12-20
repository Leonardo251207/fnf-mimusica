<div align="center">

# 🎤 FNF MiMusica Studio v10.0
### Crea mods completos para **Friday Night Funkin' v0.8.6–v0.8.9+ (V-Slice)** y **Psych Engine (PC & Android)** desde cualquier **URL de YouTube o MP3** (¡incluso canciones **100 % instrumentales / puro ritmo sin voz**, **8-bit chiptune** o con **cambios de BPM**!) — con **Auto-Charter IA v10 Viterbi 4K Nivel Humano** (`+0.1 ms` de sincronización · `92 %` fidelidad melódica · `0` jacks imposibles), **Interfaz Móvil Nativa**, **Editor Pro de 8 Carriles**, **Playlists tipo Spotify** y **TV-Head en vivo**

[![Descargar Release v10.0.0](https://img.shields.io/badge/%E2%AC%87%EF%B8%8F%20Descargar%20v10.0.0-Windows%201--Clic-12fa05?style=for-the-badge&logoColor=black)](https://github.com/Leonardo251207/fnf-mimusica/releases/latest)
[![Open In Colab (Móvil / Sin PC)](https://img.shields.io/badge/%F0%9F%93%B1%20Usar%20en%20Celular%20(Sin%20PC)-Google%20Colab%20GPU%20Gratis-f9ab00?style=for-the-badge&logo=googlecolab&logoColor=black)](https://colab.research.google.com/github/Leonardo251207/fnf-mimusica/blob/main/colab/FNF_MiMusica_Studio_Mobile_Colab.ipynb)
[![FNF V-Slice](https://img.shields.io/badge/FNF%20Oficial-v0.8.6%20%E2%80%93%20v0.8.9%2B-ff2e93?style=for-the-badge)](https://github.com/FunkinCrew/Funkin)
[![Psych Engine](https://img.shields.io/badge/Psych%20Engine-0.6.3%20%2F%200.7.3%20%2F%201.0-7c3aed?style=for-the-badge)](#-exportar-para-psych-engine-pc-y-android)
[![License: MIT](https://img.shields.io/badge/Licencia-MIT%20Gratis-00d4ff?style=for-the-badge&logoColor=black)](LICENSE)

> 📱 **¿Vienes desde TikTok o Instagram en celular?** Si no te deja descargar el archivo, toca los **3 puntos (⋮)** arriba a la derecha y elige **"Abrir en Chrome"** (el navegador interno de TikTok bloquea descargas `.zip`).

**Pega cualquier enlace de YouTube o arrastra un MP3/WAV → en minutos obtienes una canción lista para jugar en Friday Night Funkin' con las 5 dificultades oficiales (`Easy`, `Normal`, `Hard`, `Erect`, `Nightmare`), batallas 1v1 fieles a cada voz, patrones 4K aprendibles, subtítulos exactos, portada de álbum con colores dinámicos, pantalla TV-Head con el video en vivo, un Editor Pro vertical de 8 carriles y Playlists continuas tipo Spotify dentro del propio juego.**

⭐ **¿Te gustó el proyecto? ¡Dale una Estrella (Star) arriba a la derecha para ayudar a que más fans de FNF lo descubran!** ⭐

<br />

![FNF MiMusica Studio v7 — Demo Animada y Mini-Tutorial](docs/studio-v7-demo.gif)

[![Ver / Descargar Mini-Tutorial HD con Audio](https://img.shields.io/badge/%F0%9F%8E%AC%20Descargar%20Mini--Tutorial%20HD%20con%20Audio-720p%20MP4%20(Libre%20de%20Copyright)-ff2e93?style=flat-square)](https://github.com/Leonardo251207/fnf-mimusica/raw/main/docs/FNF-MiMusica-Studio-v7-Demo.mp4)

</div>

---

> [!IMPORTANT]
> ### ⚠️ Requisitos Importantes y Qué Debes Tener en Cuenta Antes de Descargar
> Lee estos puntos clave antes de instalar para tener una experiencia fluida sin sorpresas:
>
> | Requisito / Detalle | Qué necesitas saber |
> | :--- | :--- |
> | **💻 Sistema Operativo** | **PC:** Windows 10 / 11 de 64-bit · **Celular (Sin PC):** Android usando el botón **Google Colab GPU Gratis** desde Chrome. |
> | **🎮 Juego Base Requerido** | **Opción 1 (Recomendada):** **Friday Night Funkin' oficial `v0.8.6 – v0.8.9+`** (V-Slice en PC o Google Play Android) con TV-Head, Playlists, luces disco y controles táctiles.<br/>**Opción 2 (Nuevo v8.0):** **Psych Engine `0.6.3 / 0.7.3 / 1.0`** (PC o Psych Android) usando el botón morado **`Psych ZIP`** del Studio.<br/>*(El juego base NO viene incluido por derechos de autor; descárgalo gratis aparte).* |
> | **💾 Espacio en Disco** | El ZIP del Studio pesa solo **~2 MB**, pero la **primera vez** que ejecutas `Abrir_FNF_Studio.bat` se descargan Python 3.12, FFmpeg y los 6 modelos de IA locales (**~3.5 – 4.5 GB libres recomendados**). |
> | **🧠 Memoria RAM y GPU** | **8 GB de RAM mínimo** (16 GB recomendados para procesar canciones largas rápido). **No requiere tarjeta gráfica (GPU)**: toda la IA corre 100 % en CPU. |
> | **🌐 Conexión a Internet** | Necesaria **solo la primera vez** (para instalar librerías/pesos IA) y cuando importes desde **YouTube** o busques letras online. Para tus **MP3 / WAV locales funciona 100 % offline**. |
> | **🎵 0 Canciones Incluidas (Copyright)** | Este repositorio es **100 % limpio y libre de copyright**: incluye **0 MP3 comerciales** y **0 videos**. Tú agregas únicamente la música que quieres jugar; recuerda respetar derechos de autor si subes gameplays a YouTube/TikTok. |
> | **📺 Descargas de YouTube (opcional)** | Si YouTube muestra un aviso anti-bot al descargar un video para TV-Head o audio, puedes subir tu propio MP3/MP4 local directamente en el Studio sin depender de YouTube. |
> | **🔒 Cierra FNF o pulsa `F5`** | Al guardar cambios en el Studio, si ya tenías abierto FNF, regresa al menú principal y pulsa **`F5`** para recargar tu mod al instante (evita guardar audio mientras esa misma canción está sonando en pausa para que Windows no bloquee el archivo `.ogg`). |

---

## ⚡ Instalación Rápida en 3 Pasos (Windows 64-bit)

### 1. Descarga el Studio (~2 MB) y **DESCOMPRÍMELO**
- **Opción A (Sin Git — Recomendada):** Descarga **`FNF-MiMusica-Studio-v8.1.0-Windows.zip`** desde [**Releases → Última versión**](https://github.com/Leonardo251207/fnf-mimusica/releases/latest), haz clic derecho → **"Extraer todo..."** en una carpeta normal *(no abras el `.bat` desde dentro del ZIP sin extraer!)*.
- **Opción B (Con Git):**
  ```bash
  git clone https://github.com/Leonardo251207/fnf-mimusica.git
  cd fnf-mimusica
  ```

### 2. Coloca tu copia oficial de Friday Night Funkin' `v0.8.6`
Descarga **Friday Night Funkin' `v0.8.6` (Windows 64-bit)** desde [GitHub Releases](https://github.com/FunkinCrew/Funkin/releases) o [itch.io](https://ninja-muffin24.itch.io/funkin) y colócalo dentro de la carpeta **`funkin-windows-64bit/`** para que quede `funkin-windows-64bit/Funkin.exe`.

### 3. Abre el Studio, agrega tu música y juega
1. Haz doble clic en **`Abrir_FNF_Studio.bat`** *(la primera vez autoinstala FFmpeg, Python 3.12, `yt-dlp` y los modelos IA locales en 1 clic)*.
2. Se abrirá el Studio en `http://127.0.0.1:8765`. Pega cualquier **URL de YouTube** en la barra izquierda o arrastra un **MP3 / WAV / OGG / FLAC / M4A**.
3. El Studio crea automáticamente `mods/MiMusica/` con todos sus módulos in-game, las **5 dificultades (`Easy` → `Nightmare`)**, portada oficial en Freeplay, subtítulos y video TV-Head (si lo activaste).
4. Haz doble clic en **`Jugar_FNF.bat`** (o pulsa **`F5`** en el menú principal si ya estaba abierto) y disfruta en **Freeplay** (pulsa **`P`** para abrir tus **Playlists** o `← / →` para **ERECT** y **NIGHTMARE**).

---

## 📱 Cómo Usarlo en Celular Android (¡Sin PC y Gratis!)

¿No tienes PC? Crea tus canciones desde **Chrome en tu teléfono** usando la **GPU T4 gratuita de Google Colab** (~25 segundos por canción) y juégalas en **Friday Night Funkin' Mobile oficial (`v0.8.6 – v0.8.9+`, gratis en Google Play)** o en **Psych Engine Android**:

1. **Abre el cuaderno en Chrome (NO desde el navegador interno de TikTok):**
   [![Abrir en Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Leonardo251207/fnf-mimusica/blob/main/colab/FNF_MiMusica_Studio_Mobile_Colab.ipynb)
2. *(Opcional recomendado)* En el menú superior elige **Entorno de ejecución → Cambiar tipo de entorno → GPU T4** para que la IA vaya 8× más rápido.
3. Toca **▶ Play** en la celda principal y espera ~90 segundos la primera vez. Cuando salga el botón verde **`📱 ABRIR FNF MIMUSICA STUDIO →`**, tócalo para abrir el Studio táctil.
4. Pega un enlace de YouTube o sube un MP3 desde tu celular, afina tu chart si quieres en el **Editor Pro** y toca **`Android ZIP`** (puedes elegir tu versión **`0.8.0` Universal**, **`0.8.6`** o **`0.8.9`**) o **`Psych ZIP`** si juegas en Psych Engine Android.
5. **Cómo instalar el ZIP en Android (incluye truco Android 13 / 14 / 15):**
   - Extrae la carpeta `MiMusica` en tu carpeta **Descargas** con **ZArchiver**.
   - **En Android 13 / 14 / 15** *(cuando Android bloquea `Android/data/`)*: abre **FNF Mobile oficial** → entra a **Options** → toca **"Open Data Folder"** → copia la carpeta `MiMusica/` desde Descargas dentro de `mods/` (sin root ni PC).
   - **En Android 10–12**: puedes copiarla directo a `Android/data/me.funkin.fnf/files/mods/MiMusica/`.
   - **Botones táctiles incluidos en FNF Mobile:** toca **`PLAYLISTS`** o **`+COLA`** abajo a la derecha en Freeplay, **`SIG >`** / **`X`** arriba a la izquierda en batalla, y toca cualquiera de las **5 dificultades (`Easy` → `Nightmare`)** en el menú de Pausa.

---

## 💜 Exportar para Psych Engine (PC y Android)

¿Prefieres jugar en **Psych Engine `0.6.3`, `0.7.3` o `1.0`** (PC o Android)?
1. Procesa tu canción normalmente en el Studio (en PC o en Google Colab móvil).
2. Haz clic en el botón morado **`Psych ZIP`** arriba a la derecha y descarga **`MiMusica-PsychEngine.zip`**.
3. Extrae la carpeta **`MiMusica-Psych/`** dentro de la carpeta **`mods/`** de tu Psych Engine, activa el mod en el menú **Mods** y juega en **Freeplay** con las **5 dificultades (`Easy → Nightmare`)**, audio universal (`Inst.ogg` + `Voices.ogg`) y subtítulos sincronizados en Lua (`mimusica_hud.lua`).

---

## 📸 Galería de la Nueva Interfaz Studio v7

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/studio-v7-main.png" alt="Estudio IA v7 — Vista Previa en Vivo y Director IA" />
      <p align="center"><strong>🕹️ Estudio IA v7 · 5 Dificultades (Easy → Nightmare) · Director IA y Patrones 4K</strong></p>
    </td>
    <td width="50%" align="center">
      <img src="docs/studio-v7-chart-editor.png" alt="Editor Pro Vertical 8 Carriles estilo FNF Oficial" />
      <p align="center"><strong>🎹 Nuevo Editor Pro Vertical (8 Carriles) · Onda de Voz · Inspector en ms · Mini-Highway</strong></p>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/studio-v7-playlists.png" alt="Playlists tipo Spotify en FNF MiMusica Studio v7" />
      <p align="center"><strong>♫ Nuevo Gestor de Playlists tipo Spotify · Sesiones Continuas In-Game [P] / [Q]</strong></p>
    </td>
    <td width="50%" align="center">
      <img src="docs/studio-v7-media.png" alt="Portada Personalizada, Paleta Dinámica y TV-Head Rival" />
      <p align="center"><strong>📺 Portada de Álbum Oficial + Colores Freeplay + TV-Head Rival con Video en Vivo</strong></p>
    </td>
  </tr>
</table>

---

## ✨ Novedades Principales en v7.0.0

| Módulo | Qué hace por ti |
| :--- | :--- |
| 🎹 **Editor Pro Vertical de 8 Carriles** | Apartado propio de pantalla completa estilo **FNF V-Slice / Psych Engine Chart Editor**: 4 columnas Rival (`←↓↑→`) + 4 Boyfriend (`←↓↑→`), **onda de voz vertical detrás de los carriles**, letra sincronizada al costado, cuadrícula `1/4` a `1/32` y `Libre`, colas Hold arrastrables (`Q`/`E`), selección por caja, `Ctrl+C/X/V`, `1–8` en el cursor, metrónomo, copiar desde otra dificultad, sellos de patrones 4K y **Mini-Highway en vivo**. |
| ♫ **Playlists tipo Spotify (In-Game)** | Arma sesiones continuas en Studio o al vuelo dentro de **Freeplay** (`[P]` abrir Playlists, `[Q]` añadir/quitar a Cola Rápida). Al terminar una canción, **arranca automáticamente la siguiente** con soporte para Shuffle, Loop, dificultad elegida y salto con `[F8]`. |
| 🥊 **Batallas Rap 1v1 (¡Incluso con la misma voz!)** | Diarización híbrida **CAM++ + análisis lingüístico + etiquetas `[Personaje]`** que mantiene a cada contrincante en su carril todo su verso, incluso cuando un mismo cantante interpreta a los dos personajes. Las 3.ª/4.ª voces invitadas y las partes largas/épicas siempre pasan al jugador (**0 esperas aburridas de 1–2 minutos**). |
| 🎯 **Motor Coreógrafo 4K Aprendible** | Patrones con personalidad que recompensan rejugar y dominar cada canción: **Escaleras y Olas péndulo**, **Crossovers DFJK**, **Anclas rítmicas estilo Erect**, **Trinos de 2 manos**, **Mini-jacks controlados**, **Jumpstreams sin jacks injustos** y **Hold + Tap con mano contraria** en Erect y Nightmare. |
| 📝 **Alineador Exacto de Letras + Importar URL** | Busca letras sincronizadas en LRCLIB, **pega el link de una página de letras** (Letras.com, Genius, etc.) o pega tu texto exacto: un algoritmo de alineación forzada (DP) sincroniza cada renglón con la voz **sin borrar ni modificar tus palabras**, saltando voces de terceros automáticamente. |
| 📺 **TV-Head Rival + Cronómetro + Portadas** | Proyecta el video de YouTube o un MP4 local en tiempo real dentro de una pantalla retro en la cabeza de Daddy Dearest, genera carátulas oficiales de Freeplay (adiós a *ALBUM PLACEHOLDER*), tiñe el menú con los colores de tu canción y añade cronómetro + barra de progreso + cambio de dificultad en vivo (`1–5` en Pausa / `F1–F5` en batalla). |

---

## ♫ Playlists tipo Spotify dentro de FNF

| Dónde | Tecla / Acción | Qué hace |
| :--- | :---: | :--- |
| **Studio → `Playlists`** | Crear / Editar / Guardar | Arma tus playlists con nombre, color, orden, dificultad inicial, Shuffle y Loop (se sincronizan al instante con `mods/MiMusica/data/playlists.json`). |
| **FNF Freeplay** | **`P`** | Abre el menú nativo de **Playlists** dentro del juego (tus listas de Studio, *Todas mis canciones* o *Cola Rápida*). |
| **FNF Freeplay** | **`Q`** | Agrega o quita la canción seleccionada a tu **Cola Rápida** en 1 tecla (como «Añadir a la cola» en Spotify). |
| **Durante la Batalla** | **`F8`** / **`F9`** | **`F8`** salta de inmediato a la siguiente canción de la playlist · **`F9`** detiene la sesión continua al terminar la canción actual. |
| **En Pausa o Batalla** | **`1–5`** / **`F1–F5`** | Cambia al instante entre `Easy`, `Normal`, `Hard`, `Erect` y `Nightmare` sin salir a Freeplay. |

---

## 🔥 Las 5 Dificultades Oficiales de FNF (`Easy` → `Nightmare`)

Calibradas sobre **89,866 notas oficiales de Friday Night Funkin'** + el nuevo Coreógrafo 4K por frases con memoria de coros repetidos y protección anti-jack (`< 150 ms`):

| Dificultad | Velocidad | Estilo de Chart | Variación V-Slice |
| :--- | :---: | :--- | :---: |
| 🟢 **EASY** | `1.90x` | Ideal para empezar: 0 % acordes, flujo cómodo y notas largas preservadas | Base |
| 🟡 **NORMAL** | `2.40x` | Ritmo clásico de 4 teclas con escaleras limpias en frases melódicas | Base |
| 🔴 **HARD** | `3.15x` | Voz completa fiel, escaleras/olas, crossovers, trinos, mini-jacks rítmicos y saltos dobles en coros | Base |
| 🩷 **ERECT** | `3.45x` | Nivel Pro 4K: **Jumpstreams**, anclas rítmicas y **Hold + Tap con mano contraria** en golpes de batería | `erect` |
| 🟣 **NIGHTMARE** | `3.75x` | Nivel Extremo: máxima velocidad técnica, jumpstreams limpios sin spam y acentos climáticos puntuales | `erect` |

---

## 🧠 Cómo funciona la IA (100 % Local, sin GPU ni APIs)

```mermaid
flowchart LR
    A["🎵 MP3 / WAV o 🔗 URL YouTube"] --> B["yt-dlp + FFmpeg"]
    B --> C["HTDemucs<br/>Separa Voz e Inst"]
    C --> D["Beat This!<br/>BPM y Compases"]
    C --> E["OpenVPI SOME<br/>Melodía Vocal y Holds"]
    C --> F["Faster-Whisper + DP<br/>Letras Exactas y Rap"]
    C --> G["CAM++ + Lingüístico<br/>1v1 Rap y Duetos"]
    C --> H["Basic Pitch ONNX<br/>Melodía Electrónica"]
    D & E & F & G & H --> I["FNFChartRefinerNet<br/>Coreógrafo 4K v7"]
    I --> J["🎹 Editor Pro 8C / 🧠 Director IA / ♫ Playlists"]
    J --> K["🎮 Mod FNF v0.8.6<br/>Easy → Nightmare + TV-Head + Portada + .hxc"]
```

---

## ⌨️ Atajos de Teclado del Studio y Editor Pro

| Contexto | Tecla | Acción |
| :--- | :---: | :--- |
| **General** | `Espacio` | Reproducir / Pausar vista previa |
| **General** | `1` – `5` *(Estudio IA)* | Cambiar al instante entre `Easy` → `Nightmare` |
| **General** | `M` | Alternar audio (`Mezcla` → `Solo Voz` → `Solo Inst`) |
| **General** | `R` + `D F J K` | **Grabación en Vivo** al ritmo (mantener = **Hold**) |
| **General** | `Ctrl + S` / `Ctrl + Z` / `Y` | Guardar directo a FNF / Deshacer / Rehacer |
| **Editor Pro 8C** | `V` / `B` / `X` | Cambiar herramienta: **Pincel** / **Selección por caja** / **Borrador** |
| **Editor Pro 8C** | `Q` / `E` | Acortar / Alargar cola **Hold** de las notas seleccionadas paso a paso |
| **Editor Pro 8C** | `1` – `8` | Colocar o quitar flecha justo en el cursor (`1–4` Rival, `5–8` Boyfriend) |
| **Editor Pro 8C** | `[` / `]` | Cambiar precisión de cuadrícula (`1/4` → `1/32` / `Libre`) |
| **Editor Pro 8C** | `Ctrl + C` / `X` / `V` / `A` | Copiar, cortar, pegar en el cursor o seleccionar toda la sección |
| **Editor Pro 8C** | `W` / `S` o `↑` / `↓` | Avanzar / retroceder beat a beat (`Shift` = paso a paso) |

---

## 📁 Estructura del Repositorio

- `FNF-MiMusica-Studio/` — Motor IA local (`engine/`), módulos in-game FNF (`engine/mod_assets/`), pesos pre-entrenados (`engine/weights/fnf_refiner.pt`), servidor local (`app.py`) e interfaz web v7 (`web/`).
- `Mi Musica/` — Carpeta vacía para tus MP3/WAV o descargas de YouTube *(ignorada por Git)*.
- `funkin-windows-64bit/` — Aquí colocas tu copia oficial de FNF `v0.8.6` *(ignorada por Git; el Studio crea `mods/MiMusica/` automáticamente)*.
- `Jugar_FNF.bat` · `Abrir_FNF_Studio.bat` · `Instalar_FNF_Studio.bat` — Lanzadores de 1 clic para Windows.

---

## 🙌 Créditos y Licencia

Proyecto open-source bajo licencia [**MIT**](LICENSE), hecho con cariño para la comunidad de **Friday Night Funkin'**.

Construido sobre proyectos open-source:
[Friday Night Funkin' (FunkinCrew)](https://github.com/FunkinCrew/Funkin) · [HTDemucs](https://github.com/facebookresearch/demucs) · [Beat This!](https://github.com/CPJKU/beat_this) · [OpenVPI SOME](https://github.com/openvpi/SOME) · [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) · [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) · [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) · [yt-dlp](https://github.com/yt-dlp/yt-dlp)
