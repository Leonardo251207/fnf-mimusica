@echo off
setlocal EnableExtensions
chcp 65001 >nul 2>nul
title Jugar Friday Night Funkin' (MiMusica Mod)
cd /d "%~dp0"

if not exist "%~dp0funkin-windows-64bit\Funkin.exe" (
    echo ============================================================
    echo   No se encontro Friday Night Funkin' en funkin-windows-64bit\
    echo ============================================================
    echo.
    echo   Recuerda que FNF MiMusica Studio NO incluye el juego base.
    echo   Pasos rapidos:
    echo   1. Descarga Friday Night Funkin' oficial v0.8.6+ (gratis)
    echo      desde https://funkin.me o itch.io.
    echo   2. Extrae el juego dentro de la carpeta:
    echo      %~dp0funkin-windows-64bit\
    echo      (debe quedar el archivo Funkin.exe ahi dentro).
    echo   3. Vuelve a abrir Jugar_FNF.bat!
    echo.
    pause
    exit /b 1
)

cd /d "%~dp0funkin-windows-64bit"
start "" "Funkin.exe"
exit /b 0
