@echo off
setlocal
title FNF MiMusica Studio
cd /d "%~dp0"

if not exist "FNF-MiMusica-Studio\.venv\Scripts\python.exe" (
    echo Primera vez en esta PC: instalando FNF MiMusica Studio automaticamente...
    call "%~dp0Instalar_FNF_Studio.bat"
    if errorlevel 1 (
        pause
        exit /b 1
    )
)

cd /d "%~dp0FNF-MiMusica-Studio"
echo Iniciando FNF MiMusica Studio...
".venv\Scripts\python.exe" app.py --open
pause
