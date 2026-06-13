# 🤖 Bot de Trading de Criptomonedas

Bot de trading automatizado para Binance con análisis técnico (RSI, EMA, MACD, Bollinger), gestión de riesgo integrada, y modos de operación automático y manual.

---

## 📋 Requisitos

- **Python 3.10 o superior** — [Descargar](https://www.python.org/downloads/)
  > ⚠ Al instalar en Windows, **marcá la casilla "Add Python to PATH"**

---

## 🚀 Instalación rápida

### Windows

1. Descargá o cloná el proyecto
2. Hacé **doble clic** en `setup.bat`
3. Listo — el script crea el entorno virtual e instala todo

### Linux / macOS

```bash
chmod +x setup.sh
./setup.sh
```

---

## ▶ Ejecutar el bot

### Windows
- Doble clic en **`run.bat`**

### Linux / macOS
```bash
source .venv/bin/activate
python main.py
```

### Desde terminal (cualquier OS)
```bash
# Activar entorno virtual
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

# Ejecutar
python main.py
```

---

## 🔑 Configurar API Keys

> ⚠ Binance dio de baja el testnet clásico de futuros. Ahora se usa
> **Demo Trading** — las keys del testnet viejo NO funcionan.

1. Entrá a [Binance Demo Trading](https://demo.binance.com) (necesitás tu cuenta normal de Binance)
2. Generá tus API Keys en [API Management del demo](https://demo.binance.com/en/my/settings/api-management)
3. Copiá `.env.example` como `.env`:
   ```bash
   cp .env.example .env
   ```
4. Editá `.env` con tus keys:
   ```
   BINANCE_API_KEY=tu_api_key_aqui
   BINANCE_API_SECRET=tu_api_secret_aqui
   ```

> 🔒 El archivo `.env` está en `.gitignore` — tus keys nunca se suben al repositorio.

---

## ⚙ Configuración

Editá `config.json` para personalizar:

| Parámetro | Descripción | Default |
|-----------|-------------|---------|
| `testnet` | Usar sandbox (sin dinero real) | `true` |
| `symbol` | Par de trading | `BTC/USDT` |
| `timeframe` | Temporalidad de velas | `15m` |
| `intervalo_analisis_segundos` | Frecuencia de análisis | `30` |
| `stop_loss_pct` | Stop loss automático | `2%` |
| `take_profit_pct` | Take profit | `4%` |
| `max_capital_por_operacion_pct` | Máximo por operación | `10%` |
| `limite_perdida_diaria_pct` | Límite pérdida diaria | `10%` |
| `velas_entrenamiento` | Velas de histórico para entrenar la IA | `3000` |
| `horizonte_prediccion` | Velas hacia adelante del triple-barrier | `16` |

### Protecciones automáticas

- **SL/TP reales en el exchange** (órdenes reduce-only): la posición queda
  protegida aunque el bot se cuelgue, se corte internet o se reinicie la PC.
- **Recuperación de posición**: si el bot se reinicia con una posición
  abierta, la detecta en el exchange y la sigue gestionando.
- **Velas cerradas**: las señales se calculan solo sobre velas cerradas
  (sin repaint de la vela en formación).
- **IA direccional**: dos modelos (LONG y SHORT) entrenados con
  triple-barrier labeling en el mismo timeframe con el que se opera.

---

## 🎮 Controles en consola

| Tecla | Acción |
|-------|--------|
| `P` | Pausar el bot |
| `R` | Reanudar |
| `Q` | Salir |
| `S` | Confirmar operación (modo manual) |
| `N` | Rechazar operación (modo manual) |

---

## 📁 Estructura del proyecto

```
BotTrading/
├── main.py          # Punto de entrada y menú
├── bot.py           # Motor principal y dashboard
├── strategy.py      # Indicadores técnicos y señales
├── risk.py          # Gestión de riesgo y log CSV
├── config.json      # Configuración
├── requirements.txt # Dependencias Python
├── setup.bat        # Setup automático (Windows)
├── setup.sh         # Setup automático (Linux/Mac)
├── run.bat          # Lanzador rápido (Windows)
├── .env.example     # Plantilla para API keys
└── .gitignore       # Protección de archivos sensibles
```

---

## ⚠ Disclaimer

Este bot es un proyecto educativo. El trading de criptomonedas conlleva riesgos significativos. Usá siempre el modo testnet para probar antes de operar con dinero real. No nos hacemos responsables por pérdidas financieras.
