@echo off
chcp 65001 >nul 2>&1

:: Verificar que el entorno virtual exista
if exist ".venv\Scripts\activate.bat" (
    call .venv\Scripts\activate.bat
)

echo.
echo   Bot de Trading - Iniciando...
echo   El navegador se abrira automaticamente.
echo   Presiona Ctrl+C para detener.
echo.

python app.py
pause
