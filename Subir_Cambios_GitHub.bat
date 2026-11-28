@echo off
title Sincronizar canciones a GitHub
cd /d "%~dp0"

echo Revisando canciones y cambios nuevos...
git add -A
git diff --cached --quiet
if errorlevel 1 (
    git commit -m "Sync canciones MiMusica"
) else (
    echo No habia cambios locales nuevos por guardar.
)

echo Subiendo a GitHub (origin main)...
git push origin main
if errorlevel 1 (
    echo [ERROR] No se pudo subir a GitHub. Verifica tu internet o sesion de Git.
) else (
    echo Listo! Tus canciones ya estan sincronizadas en GitHub.
)
pause
