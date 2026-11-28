<div align="center">

# 🎤 FNF MiMusica Studio v5
### Crea mods completos de **Friday Night Funkin' v0.8.6 (V-Slice)** desde cualquier **URL de YouTube o MP3** — 100% Gratis y Local con IA

[![Descargar Release v5.0.0](https://img.shields.io/badge/%E2%AC%87%EF%B8%8F%20Descargar%20v5.0.0-Windows%201--Clic-12fa05?style=for-the-badge&logoColor=black)](https://github.com/Leonardo251207/fnf-mimusica/releases/latest)
[![FNF V-Slice](https://img.shields.io/badge/Friday%20Night%20Funkin'-v0.8.6%20V--Slice-ff2e93?style=for-the-badge)](https://github.com/FunkinCrew/Funkin)
[![Dificultades](https://img.shields.io/badge/Dificultades-Easy%20%E2%86%92%20Nightmare%20(5)-f9cf51?style=for-the-badge&logoColor=black)](#-las-5-dificultades-oficiales-de-fnf-easy--nightmare)
[![Motor IA](https://img.shields.io/badge/IA%20Local-6%20Modelos%20%2B%20PyTorch%20TCN-00f0ff?style=for-the-badge&logoColor=black)](#-cómo-funciona-la-ia-100-local-sin-gpu-ni-apis)
[![License: MIT](https://img.shields.io/badge/Licencia-MIT%20Gratis-a855f7?style=for-the-badge)](LICENSE)

**Pega cualquier enlace de YouTube o arrastra un MP3/WAV → obtén en minutos una canción jugable en Friday Night Funkin' con las 5 dificultades oficiales (`Easy`, `Normal`, `Hard`, `Erect` y `Nightmare`), voces separadas para Boyfriend y Rival, notas largas reales, duetos automáticos, luces disco en drops, editor en tiempo real con `D F J K` y un Director IA al que le puedes dar órdenes.**

⭐ **¿Te gustó el proyecto? ¡Dale una Estrella (Star) arriba a la derecha para ayudar a que más fans de FNF lo descubran!** ⭐

<br />

![FNF MiMusica Studio v5 — Demo Animada en Vivo](docs/studio-v5-demo.gif)

[![Descargar Video HD con Audio](https://img.shields.io/badge/%F0%9F%8E%AC%20Descargar%20Video%20Demo%20HD%20con%20Audio-1080p%2060fps%20MP4%20(4.1%20MB)-ff2e93?style=flat-square)](https://github.com/Leonardo251207/fnf-mimusica/raw/main/docs/FNF-MiMusica-Studio-v5-Demo.mp4)

</div>

---

> [!IMPORTANT]
> ### 🎮 Versión Oficial de Friday Night Funkin' Compatible
> Este Studio está construido y probado específicamente sobre **Friday Night Funkin' `v0.8.6` (Motor oficial V-Slice / Polymod API `0.8.0`)**.
>
> | Componente | Versión exacta | Notas para fans |
> | :--- | :---: | :--- |
> | **Juego requerido** | **FNF `v0.8.6`** (rama `0.8.x` Win64) | Descarga tu copia oficial gratis desde [FunkinCrew GitHub](https://github.com/FunkinCrew/Funkin/releases) o [itch.io](https://ninja-muffin24.itch.io/funkin). |
> | **Motor / Mod API** | **V-Slice** · Polymod `0.8.0` | El Studio crea automáticamente el mod `mods/MiMusica/` la primera vez que importas una canción. |
> | **Formato de Charts / Metadata** | Chart `2.0.0` · Metadata `2.2.4` | Variaciones nativas `erect` (`Easy` → `Nightmare`) + HScript `.hxc`. |
> | **Repositorio limpio (0 canciones incluidas)** | ✅ 100 % libre de copyright | No incluye MP3 comerciales ni `Funkin.exe`: tú agregas únicamente la música que quieras jugar. |
> | **¿Y si sale FNF `v0.9+`?** | ⚠️ Usa `v0.8.6` / `0.8.x` | Verifica compatibilidad antes de actualizar el juego base si FunkinCrew cambia el esquema V-Slice en una versión futura. |

---

## ⚡ Instalación Rápida para Fans (Windows 64-bit)

### 1. Descarga el Studio (~2 MB)
- **Opción A (Sin Git — Recomendada):** Descarga **`FNF-MiMusica-Studio-v5.0.0-Windows.zip`** desde [**Releases → Última versión**](https://github.com/Leonardo251207/fnf-mimusica/releases/latest) y descomprímelo.
- **Opción B (Con Git):**
  ```bash
  git clone https://github.com/Leonardo251207/fnf-mimusica.git
  cd fnf-mimusica
  ```

### 2. Coloca tu copia oficial de Friday Night Funkin' `v0.8.6`
Descarga **Friday Night Funkin' `v0.8.6` (Windows 64-bit)** desde la página oficial ([GitHub Releases](https://github.com/FunkinCrew/Funkin/releases) o [itch.io](https://ninja-muffin24.itch.io/funkin)) y colócalo dentro de la carpeta **`funkin-windows-64bit/`** (de modo que quede `funkin-windows-64bit/Funkin.exe`).

### 3. Abre el Studio y agrega tu música favorita
1. Haz doble clic en **`Abrir_FNF_Studio.bat`**.
   - *La primera vez:* instala automáticamente `FFmpeg`, Python 3.12, `yt-dlp` y las librerías de IA en 1 clic (solo requiere internet esa vez).
   - *Las siguientes veces:* abre al instante en `http://127.0.0.1:8765` y funciona **100 % offline** para tus MP3/WAV locales.
2. Pega cualquier **URL de YouTube / SoundCloud** en **`🔗 Pegar URL de YouTube...`** (o arrastra un `.mp3`, `.wav`, `.ogg`, `.flac`, `.m4a`).
3. El Studio separa voces, crea automáticamente el mod `mods/MiMusica/` y genera **`Easy`, `Normal`, `Hard`, `Erect` y `Nightmare`**.
4. Haz doble clic en **`Jugar_FNF.bat`** (o pulsa **`F5`** en el menú principal si ya lo tenías abierto) y entra a **Freeplay** (mueve `← / →` para jugar **ERECT** y **NIGHTMARE**) o **Story Mode → MI MUSICA**.

---

## ✨ ¿Por qué FNF MiMusica Studio es único?

| Función | Qué hace por ti |
| :--- | :--- |
| 🔗 **Importar desde YouTube en 1 clic** | Pega cualquier link de **YouTube, YouTube Music o SoundCloud** en la barra lateral: detecta miniatura, título limpio y artista, descarga el audio automáticamente e integra las 5 dificultades al juego. |
| 🔥 **Las 5 dificultades oficiales** | Genera y exporta nativamente **`Easy`**, **`Normal`**, **`Hard`**, **`Erect`** y **`Nightmare`** en formato V-Slice oficial (incluyendo `*-metadata-erect.json`, `*-chart-erect.json` y pistas `*-erect.ogg`). |
| 🎯 **Sincronía exacta de voz (0 notas adelantadas)** | Bloqueo causal de ataque vocal + red neuronal propia **`FNFChartRefinerNet` (`F1 = 0.935`)** entrenada sobre canciones oficiales de FNF v0.8.6. |
| 🚫 **Cero notas falsas en drops / música pura** | Detecta secciones sin voz o drops electrónicos/dubstep y apaga las flechas para encender **luces Disco y Estrobo** (`.hxc`) sincronizadas al beat. |
| 👥 **Multi-Voz y Duetos reales** | Reconocimiento biométrico (**CAM++**) que detecta 1 vs 2–4 voces, alterna turnos Rival/BF y crea duetos en espejo cuando cantan al mismo tiempo. |
| 🎵 **Notas largas reales (Holds)** | Sigue la voz real (*"ohhhhh"*) con **OpenVPI SOME** + envolvente acústica para que las notas mantenidas terminen justo al cerrar la sílaba. |
| ⚡ **Ráfagas de Rap con Zoom** | Detecta versos rápidos/rap, desbloquea semicorcheas (1/16) y añade `ZoomCamera` + pulso dinámico en el escenario. |
| 🔴 **Editor en Tiempo Real (`D F J K`)** | Pulsa **`R`** y toca las flechas en vivo al ritmo de la canción (mantener = Hold), borra al instante con `Backspace` o arrastrando clic derecho, estira Holds con el ratón y aplica `+Acordes`, `Dueto` o `Escaleras` en 1 clic. |
| 🧠 **Director IA con órdenes directas** | Escribe órdenes como *"Dueto de 1:10 a 1:45, sin notas en 0:50-1:05 con estrobo, más acordes"* y mira el resultado en las 5 dificultades en `< 0.5 s`. |

---

## 📸 Galería del Studio

<table>
  <tr>
    <td colspan="2" align="center">
      <img src="docs/studio-v5-preview.png" alt="Interfaz Principal FNF MiMusica Studio v5" />
      <p align="center"><strong>🕹️ Interfaz Arcade FNF v5 · 5 Dificultades (Easy → Nightmare) · Verificador en Vivo</strong></p>
    </td>
  </tr>
  <tr>
    <td width="50%">
      <img src="docs/studio-v5-director-live.png" alt="Director IA y Editor en Tiempo Real DFJK" />
      <p align="center"><strong>🔴 Grabación en Vivo (D F J K) + 🧠 Director IA + 🎹 Editor 8 Carriles</strong></p>
    </td>
    <td width="50%">
      <img src="docs/studio-v5-youtube-import.png" alt="Importador de YouTube en 1 Clic" />
      <p align="center"><strong>🔗 Importar cualquier canción desde YouTube / URL en 1 clic</strong></p>
    </td>
  </tr>
</table>

---

## 🔥 Las 5 Dificultades Oficiales de FNF (`Easy` → `Nightmare`)

Calibradas matemáticamente sobre **89,866 notas oficiales de Friday Night Funkin'** (alternancia izquierda-derecha ~60–65 %, protección anti-jack <4 %, escaleras fluidas, memoria de coros repetidos y simetría Rival → Boyfriend):

| Dificultad | Velocidad | Estilo de Chart | Variación V-Slice |
| :--- | :---: | :--- | :---: |
| 🟢 **EASY** | `1.90x` | Ideal para empezar: 0 % acordes, flujo cómodo y notas largas preservadas | Base |
| 🟡 **NORMAL** | `2.40x` | Experiencia FNF clásica de 4 teclas siguiendo cada sílaba cantada | Base |
| 🔴 **HARD** | `3.15x` | Voz completa fiel, ráfagas rápidas 1/16 y acentos musicales en compases fuertes | Base |
| 🩷 **ERECT** | `3.45x` | Nivel Pro 4K: flujo rápido, saltos dobles musicales en cajas/bombos y escaleras | `erect` |
| 🟣 **NIGHTMARE** | `3.75x` | Nivel Extremo: máxima velocidad de streams y jumpstreams rítmicos, **100 % sincronizado y sin ruido** | `erect` |

---

## 🧠 Cómo funciona la IA (100% Local, sin GPU ni APIs)

Todo corre gratis en tu propia PC (funciona en CPU normal sin tarjeta gráfica dedicada):

```mermaid
flowchart LR
    A["🎵 MP3 / WAV o 🔗 URL YouTube"] --> B["yt-dlp + FFmpeg"]
    B --> C["HTDemucs<br/>Separa Voz e Inst"]
    C --> D["Beat This!<br/>BPM y Compases"]
    C --> E["OpenVPI SOME<br/>Melodía Vocal y Holds"]
    C --> F["Faster-Whisper<br/>Letra Karaoke y Rap"]
    C --> G["CAM++ 3D-Speaker<br/>Biometría Multi-Voz"]
    C --> H["Basic Pitch ONNX<br/>Melodía Electrónica"]
    D & E & F & G & H --> I["FNFChartRefinerNet<br/>PyTorch ResTCN · F1=0.935"]
    I --> J["🧠 Director IA<br/>Órdenes del Usuario"]
    J --> K["🎮 Mod FNF v0.8.6<br/>Easy → Nightmare + OGG + .hxc"]
```

---

## ⌨️ Atajos de Teclado del Studio

| Tecla | Acción |
| :--- | :--- |
| `Espacio` | Reproducir / Pausar vista en vivo |
| `R` | Activar / detener **Grabación en Vivo (`● REC`)** |
| `D` `F` `J` `K` | Grabar flechas en vivo al ritmo (mantener pulsado = **Hold**) |
| `Backspace` / `Del` | Borrar flechas justo en el cursor en tiempo real |
| `1` – `5` | Cambiar al instante entre `Easy`, `Normal`, `Hard`, `Erect` y `Nightmare` |
| `←` / `→` | Saltar ±2 s (`Shift + ←/→` para ±10 s) |
| `M` | Alternar audio (`Mezcla` → `Solo Voz` → `Solo Inst`) |
| `S` | Dividir sección actual en el cursor |
| `Ctrl + Z` / `Ctrl + Y` | Deshacer / Rehacer en el Editor de Notas |
| `Ctrl + S` | Guardar directo a `mods/MiMusica/` (pulsa `F5` en FNF para recargar) |
| `?` | Abrir / cerrar la ventana de atajos |

---

## ❓ Preguntas Frecuentes (FAQ)

- **¿Necesito una PC gamer o tarjeta gráfica (GPU)?**
  No. Funciona 100 % en CPU en cualquier PC o laptop con Windows 64-bit (8 GB RAM recomendados).
- **¿Por qué no vienen canciones ni `Funkin.exe` incluidos en el repo?**
  Para mantener el repositorio ultra ligero (~5 MB, se clona en segundos) y 100 % libre de derechos de autor: tú pones tu copia oficial de FNF `v0.8.6` y agregas tus canciones favoritas en 1 clic con YouTube o MP3.
- **¿Cómo recargo el mod sin cerrar Friday Night Funkin'?**
  Guarda tu canción en el Studio (`💾 Guardar en FNF`), vuelve al menú principal del juego y presiona **`F5`** — tu canción aparece al instante en **Freeplay** y **Story Mode**.
- **¿Puedo usarlo sin internet?**
  Sí. Solo necesitas internet la primera vez para descargar el entorno Python y los pesos de IA (o cuando pegues links de YouTube). Todos tus MP3/WAV locales se procesan **100 % offline**.

---

## 📁 Estructura del Repositorio

- `FNF-MiMusica-Studio/` — Motor IA local (`engine/`), pesos pre-entrenados (`engine/weights/fnf_refiner.pt`), servidor local (`app.py`) e interfaz web (`web/`).
- `Mi Musica/` — Carpeta vacía donde colocas tus propios MP3/WAV o donde se guardan tus descargas de YouTube *(ignorada por Git)*.
- `funkin-windows-64bit/` — Aquí colocas tu copia oficial de FNF `v0.8.6` *(ignorada por Git; el Studio crea `mods/MiMusica/` automáticamente)*.
- `Jugar_FNF.bat` · `Abrir_FNF_Studio.bat` · `Instalar_FNF_Studio.bat` — Lanzadores de 1 clic para Windows.

---

## 🙌 Créditos y Licencia

Proyecto open-source bajo licencia [**MIT**](LICENSE), hecho con cariño para la comunidad de **Friday Night Funkin'**.

Construido sobre investigación y proyectos open-source:
[Friday Night Funkin' (FunkinCrew)](https://github.com/FunkinCrew/Funkin) · [HTDemucs](https://github.com/facebookresearch/demucs) · [Beat This!](https://github.com/CPJKU/beat_this) · [OpenVPI SOME](https://github.com/openvpi/SOME) · [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper) · [Spotify Basic Pitch](https://github.com/spotify/basic-pitch) · [3D-Speaker CAM++](https://github.com/modelscope/3D-Speaker) · [yt-dlp](https://github.com/yt-dlp/yt-dlp)
