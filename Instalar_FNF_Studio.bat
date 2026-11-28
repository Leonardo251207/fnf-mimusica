@echo off
setlocal
title Instalador automatico - FNF MiMusica Studio
cd /d "%~dp0"

echo ============================================================
echo   Instalando FNF MiMusica Studio (solo la primera vez)
echo ============================================================
echo.

REM 1. Verificar / instalar FFmpeg
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [1/3] FFmpeg no detectado. Instalando con winget...
    winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements
    echo       (Si FFmpeg acaba de instalarse, cierra y vuelve a abrir este archivo si no lo detecta)
) else (
    echo [1/3] FFmpeg detectado correctamente.
)

REM 2. Verificar / instalar uv (gestor rapido de Python)
set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
where uv >nul 2>nul
if errorlevel 1 (
    echo [2/3] Instalando uv (gestor de Python 3.12)...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
) else (
    echo [2/3] uv detectado correctamente.
)

where uv >nul 2>nul
if errorlevel 1 (
    echo [ERROR] No se pudo instalar uv automaticamente.
    echo Instala Python 3.12 o uv desde https://docs.astral.sh/uv/ e intentalo de nuevo.
    pause
    exit /b 1
)

REM 3. Crear entorno virtual e instalar dependencias de IA y audio
echo [3/3] Creando entorno Python 3.12 e instalando dependencias (PyTorch CPU, HTDemucs, librosa)...
cd /d "%~dp0FNF-MiMusica-Studio"
uv venv .venv --python 3.12
if errorlevel 1 (
    echo [ERROR] No se pudo crear el entorno virtual.
    pause
    exit /b 1
)

uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de paquetes Python. Revisa tu conexion a internet.
    pause
    exit /b 1
)

echo       Instalando Spotify Basic Pitch (ONNX sin TensorFlow)...
uv pip install --python ".venv\Scripts\python.exe" --no-deps basic-pitch
if errorlevel 1 (
    echo [ERROR] Fallo la instalacion de basic-pitch.
    pause
    exit /b 1
)

echo.
echo ============================================================
echo   Instalacion completada! Ya puedes usar FNF MiMusica Studio
echo ============================================================
exit /b 0
