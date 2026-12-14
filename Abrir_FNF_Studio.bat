@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
title FNF MiMusica Studio v8.3
cd /d "%~dp0"

set "ROOT_DIR=%~dp0"
set "STUDIO_DIR=%ROOT_DIR%FNF-MiMusica-Studio"
set "ERR_LOG=%ROOT_DIR%studio_error.log"

REM 1. Detectar si el usuario abrio el .bat desde dentro de un .ZIP sin descomprimir
echo %ROOT_DIR% | findstr /I "\\Temp\\" >nul
if not errorlevel 1 goto :ERR_IN_ZIP

if not exist "%STUDIO_DIR%\app.py" goto :ERR_NO_STUDIO

REM Asegurar que FFmpeg portable (bin/), WinGet o local este disponible en PATH
set "PATH=%STUDIO_DIR%\bin;%LOCALAPPDATA%\Microsoft\WinGet\Links;%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM 2. Primera vez: lanzar instalador automatico si falta .venv
if not exist "%STUDIO_DIR%\.venv\Scripts\python.exe" goto :FIRST_INSTALL
goto :START_STUDIO

:FIRST_INSTALL
echo Primera vez en esta PC: instalando FNF MiMusica Studio automaticamente...
echo.
call "%ROOT_DIR%Instalar_FNF_Studio.bat" --no-pause
if errorlevel 1 goto :ERR_INSTALL_FAIL
goto :START_STUDIO

:START_STUDIO
cd /d "%STUDIO_DIR%"
echo ============================================================
echo   Iniciando FNF MiMusica Studio v8.3...
echo   Se abrira en tu navegador: http://127.0.0.1:8765
echo   Manten esta ventana abierta mientras usas el Studio.
echo ============================================================
echo.
".venv\Scripts\python.exe" app.py --open
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" goto :ERR_STUDIO_EXIT
pause
exit /b 0

:ERR_STUDIO_EXIT
echo.
echo ============================================================
echo   [ERROR] El Studio se cerro inesperadamente - codigo %EXIT_CODE%.
echo ============================================================
echo   Si falta alguna libreria, ejecuta Instalar_FNF_Studio.bat
echo   de nuevo para reparar el entorno virtual.
echo [%DATE% %TIME%] app.py exit code %EXIT_CODE% >> "%ERR_LOG%"
echo.
pause
exit /b %EXIT_CODE%

:ERR_IN_ZIP
echo ============================================================
echo   [AVISO] Abre este archivo DESPUES de descomprimir el ZIP!
echo ============================================================
echo.
echo   1. Haz clic derecho en el .zip y elige "Extraer todo...".
echo   2. Entra a la carpeta extraida y abre Abrir_FNF_Studio.bat.
echo.
pause
exit /b 1

:ERR_NO_STUDIO
echo ============================================================
echo   [ERROR] Falta la carpeta "FNF-MiMusica-Studio".
echo ============================================================
echo   Ruta actual: %ROOT_DIR%
echo   Asegurate de mantener Abrir_FNF_Studio.bat junto a la
echo   carpeta FNF-MiMusica-Studio y no moverlo por separado.
echo.
pause
exit /b 1

:ERR_INSTALL_FAIL
echo.
echo [ERROR] La instalacion fallo. Revisa los mensajes anteriores.
pause
exit /b 1
