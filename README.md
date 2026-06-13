# 🤖 BotTrading

> Bot de trading automatizado para Binance con análisis de mercado por IA (Claude de Anthropic).

---

## ¿Qué hace?

BotTrading es un bot que opera en **Binance** de forma autónoma. Analiza el mercado cada minuto y puede tomar decisiones de trading de dos formas:

- **Modo IA (Claude):** cada 5 minutos le envía los datos de mercado a Claude (Anthropic), espera su análisis y ejecuta la decisión recomendada.
- **Modo estrategia automática:** cuando la IA no está activa, sigue una estrategia algorítmica propia para operar.

Soporta operaciones de **long y short**, lo que permite operar en mercados tanto alcistas como bajistas.

---

## ✨ Funcionalidades

- 📊 **Análisis de mercado cada 1 minuto** — datos en tiempo real desde Binance
- 🧠 **Consulta a Claude AI cada 5 minutos** — le pasa los datos y espera una decisión fundamentada
- 📈 **Ejecución de longs y shorts** — opera en ambas direcciones del mercado
- 🔄 **Fallback automático** — si la IA no está activa, aplica estrategia algorítmica propia
- 🔐 **Claves seguras** — API keys gestionadas por variables de entorno (`.gitignore`)

---

## 🛠️ Tecnologías

| Componente | Tecnología |
|-----------|-----------|
| Backend | PHP |
| Exchange | Binance API |
| IA | Claude API (Anthropic) |
| Datos | JSON |
| Seguridad | Variables de entorno / .env |

---

## ⚙️ Configuración

```bash
# 1. Cloná el repositorio
git clone https://github.com/alejocavallo25-boop/bottrading.git

# 2. Copiá el archivo de ejemplo de configuración
cp config.example.php config.php

# 3. Completá tus credenciales en config.php:
#    - BINANCE_API_KEY
#    - BINANCE_API_SECRET
#    - CLAUDE_API_KEY

# 4. Ejecutá el bot
php bot.php
```

> ⚠️ **Nunca subas tu `config.php` ni tus claves al repositorio.** El `.gitignore` ya está configurado para excluirlas.

---

## 🧠 ¿Cómo funciona la integración con Claude?

Cada 5 minutos el bot recopila los datos del mercado (precio, volumen, tendencia, indicadores) y los envía a la API de Claude con un prompt estructurado. Claude analiza la situación y devuelve una decisión: **long**, **short** o **esperar**. El bot ejecuta la orden en Binance automáticamente.

Si Claude no está disponible o no está activado, el bot continúa operando con su estrategia algorítmica propia sin interrupciones.

---

## ⚠️ Disclaimer

Este proyecto es experimental y educativo. Operar en mercados financieros implica riesgo de pérdida de capital. Usalo bajo tu propia responsabilidad.

---

## 👤 Autor

**Alejo Cavallo Trossero** — Desarrollador web · Tucumán, Argentina  
📧 alejocavallo25@gmail.com  
🌐 [cafra.site](https://cafra.site)
