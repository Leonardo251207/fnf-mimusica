@echo off
title Descargar canciones nuevas desde GitHub
cd /d "%~dp0"

echo Descargando actualizaciones desde GitHub (origin main)...
git pull origin main
if errorlevel 1 (
    echo [ERROR] No se pudo actualizar desde GitHub.
) else (
    echo Listo! Ya tienes las ultimas canciones en esta PC.
)
pause
