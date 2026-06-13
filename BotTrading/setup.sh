#!/usr/bin/env bash
# ══════════════════════════════════════════════════
#   Bot de Trading — Setup automático (Linux/Mac)
# ══════════════════════════════════════════════════

set -e

echo ""
echo "══════════════════════════════════════════════════"
echo "  Bot de Trading — Setup automático"
echo "══════════════════════════════════════════════════"
echo ""

# Verificar Python
if ! command -v python3 &> /dev/null; then
    echo "[ERROR] Python3 no está instalado."
    echo "  Ubuntu/Debian: sudo apt install python3 python3-venv python3-pip"
    echo "  macOS:         brew install python3"
    exit 1
fi

echo "[INFO] Python encontrado:"
python3 --version
echo ""

# Crear entorno virtual
if [ ! -d ".venv" ]; then
    echo "[INFO] Creando entorno virtual .venv ..."
    python3 -m venv .venv
    echo "[OK] Entorno virtual creado."
else
    echo "[OK] Entorno virtual ya existe."
fi

# Activar entorno virtual
echo "[INFO] Activando entorno virtual..."
source .venv/bin/activate

# Instalar dependencias
echo "[INFO] Instalando dependencias..."
pip install -r requirements.txt

echo ""
echo "══════════════════════════════════════════════════"
echo "  [OK] Setup completado!"
echo "══════════════════════════════════════════════════"
echo ""

# Verificar .env
if [ ! -f ".env" ]; then
    echo "[AVISO] No se encontró archivo .env"
    echo "Copiando .env.example como .env ..."
    cp .env.example .env
    echo "Editá el archivo .env con tus API keys de Binance."
    echo ""
fi

echo "Para ejecutar el bot:"
echo "  1. Activá el entorno:  source .venv/bin/activate"
echo "  2. Ejecutá:            python main.py"
echo ""
