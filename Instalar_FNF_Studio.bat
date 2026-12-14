@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
title Instalador automatico - FNF MiMusica Studio v8.3
cd /d "%~dp0"

set "ROOT_DIR=%~dp0"
set "STUDIO_DIR=%ROOT_DIR%FNF-MiMusica-Studio"
set "BIN_DIR=%STUDIO_DIR%\bin"
set "LOG_FILE=%ROOT_DIR%studio_install.log"

REM Endurecer entorno contra errores comunes en Windows (antivirus TLS, OneDrive hardlinks, redes lentas)
set "UV_NATIVE_TLS=true"
set "UV_LINK_MODE=copy"
set "UV_HTTP_TIMEOUT=180"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_DEFAULT_TIMEOUT=120"

echo ============================================================
echo   Instalando FNF MiMusica Studio v8.3 - solo la primera vez
echo ============================================================
echo.

REM 0. Verificar que el usuario descomprimio el ZIP y no lo abrio desde %TEMP%
echo %ROOT_DIR% | findstr /I "\\Temp\\" >nul
if not errorlevel 1 goto :ERR_IN_ZIP

if not exist "%STUDIO_DIR%\app.py" goto :ERR_NO_STUDIO

echo [%DATE% %TIME%] Iniciando instalacion v8.3 en %ROOT_DIR% > "%LOG_FILE%"

REM Agregar rutas habituales de FFmpeg portable, WinGet, uv y Python al PATH de esta sesion
set "PATH=%BIN_DIR%;%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%LOCALAPPDATA%\Microsoft\WinGet\Links;%LOCALAPPDATA%\Programs\Python\Python312;%LOCALAPPDATA%\Programs\Python\Python312\Scripts;%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"

REM ============================================================
REM 1. VERIFICAR O DESCARGAR FFMPEG PORTABLE (SIN WINGET HANGS!)
REM ============================================================
if exist "%BIN_DIR%\ffmpeg.exe" goto :FFMPEG_OK
where ffmpeg >nul 2>nul
if not errorlevel 1 goto :FFMPEG_OK

echo [1/3] FFmpeg no detectado. Descargando FFmpeg portable directo (sin winget)...
echo       Esto tarda unos 15-40 segundos segun tu internet, espera un momento...
if not exist "%BIN_DIR%" mkdir "%BIN_DIR%" >nul 2>nul

powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$ErrorActionPreference='Stop'; [Net.ServicePointManager]::SecurityProtocol=[Net.SecurityProtocolType]::Tls12; " ^
  "$bin='%BIN_DIR%'; $tmp=Join-Path $env:TEMP ('fnf_ffmpeg_'+[guid]::NewGuid().ToString('N').Substring(0,6)); " ^
  "New-Item -ItemType Directory -Force -Path $tmp | Out-Null; $zip=Join-Path $tmp 'ffmpeg.zip'; " ^
  "$urls=@('https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip','https://github.com/BtbN/FFmpeg-Builds/releases/download/latest/ffmpeg-master-latest-win64-gpl.zip'); " ^
  "$ok=$false; foreach($u in $urls){ try { Write-Host ('      Descargando: '+$u); $ProgressPreference='SilentlyContinue'; Invoke-WebRequest -Uri $u -OutFile $zip -TimeoutSec 180 -UseBasicParsing; if((Get-Item $zip).Length -gt 10000000){ $ok=$true; break } } catch { Write-Host ('      Reintentando espejo alternativo...') } }; " ^
  "if(-not $ok){ exit 1 }; " ^
  "Write-Host '      Extrayendo ffmpeg.exe y ffprobe.exe...'; " ^
  "Add-Type -AssemblyName System.IO.Compression.FileSystem; $arc=[System.IO.Compression.ZipFile]::OpenRead($zip); " ^
  "try { foreach($e in $arc.Entries){ if($e.Name -eq 'ffmpeg.exe' -or $e.Name -eq 'ffprobe.exe'){ [System.IO.Compression.ZipFileExtensions]::ExtractToFile($e,(Join-Path $bin $e.Name),$true) } } } finally { $arc.Dispose() }; " ^
  "Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue; " ^
  "if(-not (Test-Path (Join-Path $bin 'ffmpeg.exe'))){ exit 1 }" >> "%LOG_FILE%" 2>&1

if exist "%BIN_DIR%\ffmpeg.exe" goto :FFMPEG_DL_OK
echo [1/3] Aviso: No se pudo descargar FFmpeg portable automaticamente.
echo       Si luego te falla al importar audio, revisa tu antivirus o descarga FFmpeg de ffmpeg.org.
goto :STEP2_UV

:FFMPEG_DL_OK
set "PATH=%BIN_DIR%;%PATH%"
echo [1/3] FFmpeg portable instalado correctamente en FNF-MiMusica-Studio\bin\.
goto :STEP2_UV

:FFMPEG_OK
echo [1/3] FFmpeg detectado correctamente.

REM ============================================================
REM 2. VERIFICAR O INSTALAR UV (CON RESPALDO A PYTHON LOCAL)
REM ============================================================
:STEP2_UV
set "USE_UV=0"
where uv >nul 2>nul
if not errorlevel 1 goto :UV_FOUND

echo [2/3] Instalando uv - gestor rapido de Python 3.12...
powershell -NoProfile -ExecutionPolicy Bypass -Command "try { [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12; $ProgressPreference='SilentlyContinue'; irm https://astral.sh/uv/install.ps1 | iex } catch { Write-Error $_; exit 1 }" >> "%LOG_FILE%" 2>&1
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%LOCALAPPDATA%\Programs\uv;%PATH%"

where uv >nul 2>nul
if not errorlevel 1 goto :UV_FOUND

echo [2/3] No se pudo instalar uv automaticamente. Buscando Python local...
goto :INSTALL_WITH_PYTHON

:UV_FOUND
set "USE_UV=1"
echo [2/3] uv detectado correctamente.

REM ============================================================
REM 3. CREAR ENTORNO VIRTUAL E INSTALAR DEPENDENCIAS DE IA
REM ============================================================
:STEP3_VENV
cd /d "%STUDIO_DIR%"
if "%USE_UV%"=="1" goto :INSTALL_WITH_UV
goto :INSTALL_WITH_PYTHON

:INSTALL_WITH_UV
echo [3/3] Creando entorno Python 3.12 con uv e instalando dependencias de IA...
echo       Esto puede tardar 3 a 8 minutos la primera vez, no cierres esta ventana.
echo       (Si algo falla, reintenta automaticamente con Python alternativo)

echo --- [uv venv 3.12] --- >> "%LOG_FILE%"
uv venv .venv --python 3.12 --clear --seed >> "%LOG_FILE%" 2>&1
if not errorlevel 1 goto :UV_VENV_READY

echo       Python 3.12 no disponible via uv; probando Python 3.11...
echo --- [uv venv 3.11] --- >> "%LOG_FILE%"
uv venv .venv --python 3.11 --clear --seed >> "%LOG_FILE%" 2>&1
if not errorlevel 1 goto :UV_VENV_READY

echo       Probando entorno uv con Python del sistema...
echo --- [uv venv default] --- >> "%LOG_FILE%"
uv venv .venv --clear --seed >> "%LOG_FILE%" 2>&1
if not errorlevel 1 goto :UV_VENV_READY

echo       uv no pudo crear el entorno virtual; cambiando a instalador Python local...
goto :INSTALL_WITH_PYTHON

:UV_VENV_READY
echo       Instalando librerias de IA (PyTorch CPU, Demucs, Whisper, Librosa)...
echo --- [uv pip install] --- >> "%LOG_FILE%"
uv pip install --native-tls --link-mode=copy --python ".venv\Scripts\python.exe" -r requirements.txt
if not errorlevel 1 goto :UV_BASIC_PITCH

echo       Reintentando instalacion con pip estandar...
echo --- [fallback pip install] --- >> "%LOG_FILE%"
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :INSTALL_FAIL

:UV_BASIC_PITCH
echo       Instalando Spotify Basic Pitch ONNX...
uv pip install --native-tls --link-mode=copy --python ".venv\Scripts\python.exe" --no-deps basic-pitch
if not errorlevel 1 goto :VERIFY_ENV
".venv\Scripts\python.exe" -m pip install --no-deps basic-pitch >> "%LOG_FILE%" 2>&1
if errorlevel 1 goto :INSTALL_FAIL
goto :VERIFY_ENV

:INSTALL_WITH_PYTHON
cd /d "%STUDIO_DIR%"
set "PY_CMD="
REM Verificar que py / python sean reales (evitar el falso acceso directo de Microsoft Store!)
py -3 --version >nul 2>nul
if not errorlevel 1 set "PY_CMD=py -3"
if defined PY_CMD goto :RUN_PY_VENV

python --version >nul 2>nul
if not errorlevel 1 (
    for /f "delims=" %%P in ('where python 2^>nul') do (
        echo %%P | findstr /I "WindowsApps" >nul
        if errorlevel 1 (
            set "PY_CMD=%%P"
            goto :RUN_PY_VENV
        )
    )
)

REM Si no hay Python real instalado, descargar Python 3.12 instalador oficial de python.org (o mostrar guia clara)
goto :ERR_NO_PYTHON

:RUN_PY_VENV
echo [3/3] Creando entorno virtual con %PY_CMD% e instalando dependencias...
echo       Esto puede tardar 4 a 10 minutos la primera vez, no cierres esta ventana.
echo --- [python venv] --- >> "%LOG_FILE%"
if /I "%PY_CMD%"=="py -3" (
    py -3 -m venv .venv --clear >> "%LOG_FILE%" 2>&1
) else (
    "%PY_CMD%" -m venv .venv --clear >> "%LOG_FILE%" 2>&1
)
if errorlevel 1 goto :INSTALL_FAIL

".venv\Scripts\python.exe" -m pip install --upgrade pip >> "%LOG_FILE%" 2>&1
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto :INSTALL_FAIL

echo       Instalando Spotify Basic Pitch ONNX...
".venv\Scripts\python.exe" -m pip install --no-deps basic-pitch
if errorlevel 1 goto :INSTALL_FAIL

:VERIFY_ENV
echo       Verificando modulos instalados...
".venv\Scripts\python.exe" -c "import torch, librosa, soundfile, scipy, numpy; print('      OK: Python + PyTorch + Librosa listos!')"
if errorlevel 1 goto :INSTALL_FAIL

:INSTALL_OK
echo.
echo ============================================================
echo   Instalacion completada! Ya puedes abrir Abrir_FNF_Studio.bat
echo ============================================================
echo.
if /I not "%~1"=="--no-pause" pause
exit /b 0

:ERR_IN_ZIP
echo [ERROR] Parece que abriste este archivo DESDE DENTRO DEL .ZIP sin descomprimirlo!
echo.
echo   Solucion:
echo   1. Haz clic derecho en el archivo .zip descargado.
echo   2. Elige "Extraer todo..." en una carpeta normal como Documentos o Escritorio.
echo   3. Abre la carpeta extraida y vuelve a ejecutar este archivo.
echo.
pause
exit /b 1

:ERR_NO_STUDIO
echo [ERROR] No se encontro la carpeta "FNF-MiMusica-Studio" junto a este archivo .bat.
echo.
echo   Ruta actual: %ROOT_DIR%
echo   Asegurate de haber descomprimido el paquete COMPLETO y no haber movido solo el .bat.
echo.
pause
exit /b 1

:ERR_NO_PYTHON
echo.
echo ============================================================
echo   [ERROR] No se pudo instalar uv ni encontrar Python 3 en esta PC.
echo ============================================================
echo   Solucion rapida (2 minutos):
echo   1. Descarga Python 3.12 desde: https://www.python.org/downloads/
echo   2. AL INSTALAR, marca la casilla "Add python.exe to PATH".
echo   3. Vuelve a ejecutar Instalar_FNF_Studio.bat
echo.
echo   O usa FNF MiMusica Studio SIN INSTALAR NADA en Google Colab
echo   desde el enlace en el GitHub oficial.
echo.
echo   --- Ultimas lineas del registro (%LOG_FILE%) ---
powershell -NoProfile -Command "if(Test-Path '%LOG_FILE%'){ Get-Content '%LOG_FILE%' -Tail 15 }" 2>nul
echo.
pause
exit /b 1

:INSTALL_FAIL
echo.
echo ============================================================
echo   [ERROR] La instalacion no pudo completarse.
echo ============================================================
echo   Detalle tecnico (ultimas lineas de studio_install.log):
echo ------------------------------------------------------------
powershell -NoProfile -Command "if(Test-Path '%LOG_FILE%'){ Get-Content '%LOG_FILE%' -Tail 18 }" 2>nul
echo ------------------------------------------------------------
echo.
echo   Consejos rapidos:
echo   - Si ves error de red/SSL o antivirus: permite esta carpeta en tu antivirus
echo     y vuelve a ejecutar Instalar_FNF_Studio.bat.
echo   - Si dice "No space left": libera al menos 3 GB en tu disco C:.
echo   - Tambien puedes usar FNF MiMusica Studio SIN INSTALAR NADA
echo     desde Google Colab en el GitHub oficial.
echo.
pause
exit /b 1
