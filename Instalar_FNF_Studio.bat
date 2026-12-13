@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
title Instalador automatico - FNF MiMusica Studio v8.0
cd /d "%~dp0"

set "ROOT_DIR=%~dp0"
set "STUDIO_DIR=%ROOT_DIR%FNF-MiMusica-Studio"
set "LOG_FILE=%ROOT_DIR%studio_install.log"

echo ============================================================
echo   Instalando FNF MiMusica Studio v8.0 (solo la primera vez)
echo ============================================================
echo.

REM 0. Verificar que el usuario descomprimio el ZIP y no lo abrio desde %TEMP%
echo %ROOT_DIR% | findstr /I "\\Temp\\" >nul
if not errorlevel 1 (
    echo [ERROR] Parece que abriste este archivo DESDE DENTRO DEL .ZIP sin descomprimirlo!
    echo.
    echo   Solucion:
    echo   1. Haz clic derecho en el archivo .zip descargado.
    echo   2. Elige "Extraer todo..." en una carpeta normal (por ejemplo Documentos o Escritorio).
    echo   3. Abre la carpeta extraida y vuelve a ejecutar este archivo.
    echo.
    pause
    exit /b 1
)

if not exist "%STUDIO_DIR%\app.py" (
    echo [ERROR] No se encontro la carpeta "FNF-MiMusica-Studio" junto a este archivo .bat.
    echo.
    echo   Ruta actual: %ROOT_DIR%
    echo   Asegurate de haber descomprimido el paquete COMPLETO y no haber movido solo el .bat.
    echo.
    pause
    exit /b 1
)

echo [%DATE% %TIME%] Iniciando instalacion en %ROOT_DIR% > "%LOG_FILE%"

REM Agregar rutas habituales de WinGet, uv y Python al PATH de esta sesion
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%LOCALAPPDATA%\Microsoft\WinGet\Links;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"

REM 1. Verificar / instalar FFmpeg
where ffmpeg >nul 2>nul
if errorlevel 1 (
    echo [1/3] FFmpeg no detectado. Intentando instalar con winget...
    where winget >nul 2>nul
    if not errorlevel 1 (
        winget install --id Gyan.FFmpeg -e --accept-source-agreements --accept-package-agreements >> "%LOG_FILE%" 2>&1
        set "PATH=%LOCALAPPDATA%\Microsoft\WinGet\Links;%PATH%"
    ) else (
        echo       (winget no disponible; continuando - puedes instalar FFmpeg desde https://ffmpeg.org)
    )
) else (
    echo [1/3] FFmpeg detectado correctamente.
)

REM 2. Verificar / instalar uv (o usar Python local como respaldo automatico)
set "USE_UV=0"
where uv >nul 2>nul
if errorlevel 1 (
    echo [2/3] Instalando uv (gestor rapido de Python 3.12)...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; irm https://astral.sh/uv/install.ps1 | iex } catch { exit 1 }" >> "%LOG_FILE%" 2>&1
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"
)

where uv >nul 2>nul
if not errorlevel 1 (
    set "USE_UV=1"
    echo [2/3] uv detectado correctamente.
) else (
    echo [2/3] No se pudo instalar uv (firewall/antivirus). Probando con Python local...
    where winget >nul 2>nul
    if not errorlevel 1 (
        where python >nul 2>nul
        if errorlevel 1 (
            where py >nul 2>nul
            if errorlevel 1 (
                echo       Instalando Python 3.12 con winget...
                winget install --id Python.Python.3.12 -e --accept-source-agreements --accept-package-agreements >> "%LOG_FILE%" 2>&1
                set "PATH=%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%PATH%"
            )
        )
    )
)

REM 3. Crear entorno virtual e instalar dependencias
cd /d "%STUDIO_DIR%"
if "%USE_UV%"=="1" (
    echo [3/3] Creando entorno Python 3.12 con uv e instalando dependencias de IA...
    echo       (Esto puede tardar 3 a 8 minutos la primera vez, no cierres esta ventana)
    uv venv .venv --python 3.12 >> "%LOG_FILE%" 2>&1
    if errorlevel 1 goto :INSTALL_FAIL

    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
    if errorlevel 1 goto :INSTALL_FAIL

    echo       Instalando Spotify Basic Pitch (ONNX sin TensorFlow)...
    uv pip install --python ".venv\Scripts\python.exe" --no-deps basic-pitch
    if errorlevel 1 goto :INSTALL_FAIL
) else (
    set "PY_CMD="
    where py >nul 2>nul && set "PY_CMD=py -3"
    if not defined PY_CMD (
        where python >nul 2>nul && set "PY_CMD=python"
    )
    if not defined PY_CMD (
        echo.
        echo [ERROR] No se encontro ni uv ni Python 3 en esta PC.
        echo   Solucion rapida:
        echo   1. Instala Python 3.11 o 3.12 desde https://www.python.org/downloads/
        echo      (marca la casilla "Add python.exe to PATH" al instalar).
        echo   2. Vuelve a ejecutar Instalar_FNF_Studio.bat
        echo.
        echo   Log guardado en: %LOG_FILE%
        pause
        exit /b 1
    )

    echo [3/3] Creando entorno virtual con %PY_CMD% e instalando dependencias...
    echo       (Esto puede tardar 4 a 10 minutos la primera vez, no cierres esta ventana)
    %PY_CMD% -m venv .venv >> "%LOG_FILE%" 2>&1
    if errorlevel 1 goto :INSTALL_FAIL

    ".venv\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG_FILE%" 2>&1
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto :INSTALL_FAIL

    echo       Instalando Spotify Basic Pitch (ONNX sin TensorFlow)...
    ".venv\Scripts\python.exe" -m pip install --no-deps basic-pitch
    if errorlevel 1 goto :INSTALL_FAIL
)

echo.
echo ============================================================
echo   Instalacion completada! Ya puedes abrir Abrir_FNF_Studio.bat
echo ============================================================
echo.
if /I not "%~1"=="--no-pause" pause
exit /b 0

:INSTALL_FAIL
echo.
echo ============================================================
echo   [ERROR] La instalacion no pudo completarse.
echo ============================================================
echo   Revisa tu conexion a internet o el archivo de registro:
echo   %LOG_FILE%
echo.
echo   Consejos rapidos:
echo   - Si tu antivirus bloqueo la descarga, permite esta carpeta.
echo   - Si no tienes espacio en disco, libera al menos 3 GB.
echo   - Tambien puedes usar FNF MiMusica Studio SIN INSTALAR NADA
echo     desde Google Colab en el GitHub oficial.
echo.
pause
exit /b 1
