@echo off
chcp 65001 >nul 2>&1
echo.
echo ══════════════════════════════════════════════════
echo   Bot de Trading — Setup automatico
echo ══════════════════════════════════════════════════
echo.

:: Verificar que Python este instalado
where python >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Python no esta instalado o no esta en el PATH.
    echo Descargalo de: https://www.python.org/downloads/
    echo IMPORTANTE: marcá "Add Python to PATH" al instalar.
    pause
    exit /b 1
)

:: Mostrar version de Python
echo [INFO] Python encontrado:
python --version
echo.

:: Crear entorno virtual si no existe
if not exist ".venv" (
    echo [INFO] Creando entorno virtual .venv ...
    python -m venv .venv
    if %errorlevel% neq 0 (
        echo [ERROR] No se pudo crear el entorno virtual.
        pause
        exit /b 1
    )
    echo [OK] Entorno virtual creado.
) else (
    echo [OK] Entorno virtual ya existe.
)

:: Activar entorno virtual
echo [INFO] Activando entorno virtual...
call .venv\Scripts\activate.bat

:: Instalar dependencias
echo [INFO] Instalando dependencias...
pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo [ERROR] Fallo la instalacion de dependencias.
    pause
    exit /b 1
)

echo.
echo ══════════════════════════════════════════════════
echo   [OK] Setup completado!
echo ══════════════════════════════════════════════════
echo.

:: Verificar si existe .env
if not exist ".env" (
    echo [AVISO] No se encontro archivo .env
    echo Copiando .env.example como .env ...
    copy .env.example .env >nul
    echo Edita el archivo .env con tus API keys de Binance.
    echo.
)

echo Para ejecutar el bot:
echo   1. Activa el entorno:  .venv\Scripts\activate
echo   2. Ejecuta:            python main.py
echo.
pause
