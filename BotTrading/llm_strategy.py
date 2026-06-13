"""
=================================================================
  LLM_STRATEGY.PY — Estrategia discrecional con Claude (Opción B)
=================================================================
En vez de un modelo numérico entrenado, esta estrategia le pasa a
Claude un RESUMEN NUMÉRICO del mercado (precio reciente + indicadores
+ contexto multi-timeframe) y le pide una decisión de trading con
niveles concretos: entrada, stop loss y take profit — o ESPERAR.

Replica el proceso manual del usuario (mandar el contexto y pedir
dónde entrar / SL / TP), pero:
  • Automatizado (no depende de mirar el gráfico a mano)
  • Medible (registra cada decisión, resultado y COSTO de API)
  • Con datos numéricos en vez de imagen → más barato y reproducible

NO es backtesteable barato (un LLM no se corre sobre años de historia
sin un costo enorme), así que se valida HACIA ADELANTE en paper.

Requiere:
  • pip install anthropic
  • Variable de entorno ANTHROPIC_API_KEY
=================================================================
"""

import os
from dataclasses import dataclass
from typing import Optional, Literal

import pandas as pd

# El SDK de Anthropic trae pydantic como dependencia.
try:
    from anthropic import Anthropic
    from pydantic import BaseModel, Field
    _ANTHROPIC_OK = True
except ImportError:
    _ANTHROPIC_OK = False

from ai_strategy import EstrategiaIA


# Precios por millón de tokens (input, output) — para estimar el costo.
PRECIOS_USD = {
    "claude-opus-4-8": (5.0, 25.0),
    "claude-opus-4-7": (5.0, 25.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-fable-5": (10.0, 50.0),
}


# Instrucción de selectividad según el nivel de agresividad elegido.
# Controla qué tan seguido Claude decide operar (vs. ESPERAR).
_SELECTIVIDAD = {
    "conservador": (
        "Sé MUY selectivo: solo operás setups excepcionales con clara "
        "confluencia de señales. La gran mayoría de las velas son ESPERAR; "
        "ante la mínima duda, ESPERAR. El ratio riesgo/beneficio debe ser al "
        "menos 1.5 (take profit 1.5x la distancia del stop)."
    ),
    "equilibrado": (
        "Sé selectivo pero no excesivo: operás cuando hay una dirección "
        "razonablemente definida y un setup decente, aunque no sea perfecto. "
        "No hace falta confluencia ideal, pero sí alguna ventaja real. El "
        "ratio riesgo/beneficio debe ser al menos 1.2."
    ),
    "agresivo": (
        "Buscá activamente oportunidades: operás ante cualquier dirección con "
        "algo de momentum o tendencia incipiente, aunque la ventaja sea "
        "moderada. Solo respondés ESPERAR si el mercado está totalmente plano "
        "o las señales se contradicen con fuerza. El ratio riesgo/beneficio "
        "debe ser al menos 1.0 (preferible más)."
    ),
}


def _build_system(nivel: str) -> str:
    """Arma el system prompt con la selectividad del nivel elegido."""
    selectividad = _SELECTIVIDAD.get(nivel, _SELECTIVIDAD["equilibrado"])
    return f"""\
Sos un analista técnico de criptomonedas. Tu trabajo es decidir UNA \
operación a partir de un resumen numérico del mercado (precio reciente + \
indicadores + contexto multi-timeframe).

Reglas que seguís SIEMPRE:
1. SELECTIVIDAD: {selectividad}
2. Cuando operás, definís tres niveles de PRECIO concretos: entrada, \
stop loss y take profit. Nunca arriesgues más de lo que podés ganar.
3. Preferís operar a favor de la tendencia mayor (1h/4h); contra la \
tendencia, solo con señales de reversión claras.
4. Tu confianza refleja la calidad real del setup: 50-60 es dudoso, \
70-80 es bueno, 85+ es excepcional. Sé honesto — un setup moderado puede \
operarse igual, pero con confianza acorde.

Pensá el razonamiento técnico, pero respondé SOLO con la estructura pedida."""


SYSTEM_GESTION = """\
Sos un trader gestionando una posición YA ABIERTA. Te paso el estado de la
posición (dirección, entrada, precio actual, P&L) y un resumen del mercado.
Decidí si MANTENER la posición (dejarla correr hacia su take profit / stop
loss) o CERRARLA ahora con una orden a mercado.

Criterio:
- CERRAR si la tesis del trade se invalidó: el momentum se dio vuelta en
  contra, apareció una señal fuerte en sentido opuesto, o la estructura del
  mercado cambió y ya no apoya la operación.
- MANTENER si el trade sigue a favor o todavía tiene recorrido hacia el
  objetivo. NO cierres por ruido de corto plazo ni por impaciencia: un trade
  necesita espacio para desarrollarse.

Pensá el razonamiento técnico, pero respondé SOLO con la estructura pedida."""


if _ANTHROPIC_OK:
    class DecisionTrade(BaseModel):
        """Decisión estructurada que devuelve el modelo."""
        accion: Literal["LONG", "SHORT", "ESPERAR"] = Field(
            description="Dirección de la operación, o ESPERAR si no hay setup claro."
        )
        confianza: int = Field(
            ge=0, le=100,
            description="Confianza 0-100 en el setup. Sé honesto: 50-60 dudoso, 85+ excepcional."
        )
        precio_entrada: Optional[float] = Field(
            default=None, description="Precio de entrada sugerido (None si ESPERAR)."
        )
        stop_loss: Optional[float] = Field(
            default=None, description="Precio del stop loss (None si ESPERAR)."
        )
        take_profit: Optional[float] = Field(
            default=None, description="Precio del take profit (None si ESPERAR)."
        )
        razon: str = Field(
            description="Justificación técnica breve (1-2 frases)."
        )

    class GestionPosicion(BaseModel):
        """Decisión sobre una posición YA abierta."""
        accion: Literal["MANTENER", "CERRAR"] = Field(
            description="MANTENER la posición abierta, o CERRARla ahora."
        )
        confianza: int = Field(
            ge=0, le=100, description="Confianza 0-100 en la decisión."
        )
        razon: str = Field(description="Justificación breve (1-2 frases).")
else:
    DecisionTrade = None  # type: ignore
    GestionPosicion = None  # type: ignore


@dataclass
class ResultadoLLM:
    """Decisión del LLM más metadatos de costo."""
    decision: "DecisionTrade"
    costo_usd: float
    tokens_in: int
    tokens_out: int
    cache_read: int


@dataclass
class ResultadoGestion:
    """Decisión de gestión de una posición abierta más el costo."""
    decision: "GestionPosicion"
    costo_usd: float


class EstrategiaLLM:
    """
    Estrategia que delega la decisión a Claude usando un resumen
    numérico del mercado. Pensada para correr en paper/demo y medir
    si el criterio del LLM tiene edge real (y a qué costo).
    """

    def __init__(self, config: dict):
        if not _ANTHROPIC_OK:
            raise ImportError(
                "Falta el SDK de Anthropic. Instalá con:  pip install anthropic"
            )

        self.config = config
        llm_cfg = config.get("llm", {})
        self.modelo: str = llm_cfg.get("modelo", "claude-opus-4-8")
        self.usar_thinking: bool = llm_cfg.get("usar_thinking", True)
        self.n_velas_contexto: int = llm_cfg.get("velas_contexto", 15)
        # Nivel de agresividad: conservador | equilibrado | agresivo
        # Controla qué tan seguido Claude opera vs. ESPERAR.
        self.agresividad: str = llm_cfg.get("agresividad", "equilibrado")
        self._system: str = _build_system(self.agresividad)

        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError(
                "Falta la variable de entorno ANTHROPIC_API_KEY. "
                "Agregala a tu .env (ANTHROPIC_API_KEY=sk-ant-...)."
            )
        self.client = Anthropic(api_key=api_key)

        # Reutilizamos el cálculo de indicadores ya probado del bot.
        self._calc = EstrategiaIA(config, modelo_path="modelo_ia.pkl")

    # ─────────────────────────────────────────────────────
    # Construcción del resumen de mercado (texto numérico)
    # ─────────────────────────────────────────────────────
    def _resumen_mercado(self, df: pd.DataFrame) -> str:
        """Arma un resumen numérico compacto de las últimas velas + indicadores."""
        data = self._calc._calcular_features(df)
        ult = data.iloc[-1]
        precio = float(df["close"].iloc[-1])

        sl_pct = self.config.get("estrategia", {}).get("stop_loss_pct", 2.5)
        tp_pct = self.config.get("estrategia", {}).get("take_profit_pct", 5.0)
        symbol = self.config.get("trading", {}).get("symbol", "BTC/USDT")
        tf = self.config.get("trading", {}).get("timeframe", "1h")

        def f(col, dec=2):
            try:
                return f"{float(ult.get(col, 0)):.{dec}f}"
            except Exception:
                return "n/a"

        # Últimas N velas OHLCV compactas
        n = self.n_velas_contexto
        recientes = df.tail(n)[["open", "high", "low", "close", "volume"]]
        filas = []
        for _, r in recientes.iterrows():
            filas.append(
                f"  O:{r['open']:.1f} H:{r['high']:.1f} L:{r['low']:.1f} "
                f"C:{r['close']:.1f} V:{r['volume']:.0f}"
            )
        velas_txt = "\n".join(filas)

        return f"""\
Activo: {symbol} | Timeframe: {tf}
Precio actual: {precio:.2f}

Últimas {n} velas (OHLCV):
{velas_txt}

Indicadores actuales:
  RSI(14): {f('rsi')}  | RSI 4x: {f('rsi_1h')}  | RSI 16x: {f('rsi_4h')}
  MACD histograma: {f('macd_hist', 3)}  (cambio: {f('macd_hist_cambio', 3)})
  ADX: {f('adx')}  (+DI: {f('adx_pos')}  -DI: {f('adx_neg')})  -> fuerza de tendencia
  Stochastic %K: {f('stoch_k')}  %D: {f('stoch_d')}
  Williams %R: {f('williams_r')}
  Posición en Bollinger: {f('bb_posicion', 3)} (0=banda inf, 1=banda sup)
  Ancho Bollinger: {f('bb_ancho')}%
  ATR/precio: {f('atr_ratio')}%  | Volatilidad: {f('volatilidad')}%
  Distancia EMA20-EMA50: {f('ema_distancia')}%
  Momentum(10): {f('momentum')}%
  Cambio precio: 1v {f('precio_cambio_1')}% | 5v {f('precio_cambio_5')}% | 20v {f('precio_cambio_20')}%
  Volumen vs media: {f('volumen_ratio_media')}x

Contexto multi-timeframe (tendencia, % EMA rápida vs lenta):
  Tendencia 4x (intermedia): {f('tendencia_1h', 2)}%
  Tendencia 16x (mayor): {f('tendencia_4h', 2)}%
  (positivo = alcista, negativo = bajista)

Gestión de riesgo de referencia: stop loss ~{sl_pct}%, take profit ~{tp_pct}% \
del precio de entrada (podés ajustar los niveles a soportes/resistencias \
manteniendo ratio TP:SL >= 1.5)."""

    # ─────────────────────────────────────────────────────
    # Llamada al modelo
    # ─────────────────────────────────────────────────────
    def analizar(self, df: pd.DataFrame) -> ResultadoLLM:
        """
        Pide a Claude una decisión de trading a partir del resumen de
        mercado. Devuelve la decisión estructurada + costo estimado.
        """
        resumen = self._resumen_mercado(df)
        prompt = (
            f"{resumen}\n\n"
            "¿Cuál es tu decisión de trading para ESTE momento? "
            "Recordá: si no hay un setup con ventaja clara, respondé ESPERAR."
        )

        kwargs = dict(
            model=self.modelo,
            max_tokens=2000,
            system=[{
                "type": "text",
                "text": self._system,
                "cache_control": {"type": "ephemeral"},  # cachea las instrucciones
            }],
            messages=[{"role": "user", "content": prompt}],
            output_format=DecisionTrade,
        )
        if self.usar_thinking:
            kwargs["thinking"] = {"type": "adaptive"}

        resp = self.client.messages.parse(**kwargs)

        u = resp.usage
        costo = self._costo(u)
        return ResultadoLLM(
            decision=resp.parsed_output,
            costo_usd=costo,
            tokens_in=u.input_tokens,
            tokens_out=u.output_tokens,
            cache_read=getattr(u, "cache_read_input_tokens", 0) or 0,
        )

    def gestionar(self, df: pd.DataFrame, tipo_posicion: str,
                  precio_entrada: float, precio_actual: float,
                  pnl_pct: float) -> "ResultadoGestion":
        """
        Le pide a Claude que gestione una posición YA abierta: decide si
        MANTENER (esperar al TP/SL) o CERRAR ahora porque la tesis cambió.
        """
        resumen = self._resumen_mercado(df)
        contexto = (
            f"POSICIÓN ABIERTA: {tipo_posicion}\n"
            f"  Precio de entrada: {precio_entrada:.2f}\n"
            f"  Precio actual:     {precio_actual:.2f}\n"
            f"  P&L actual:        {pnl_pct:+.2f}%\n\n"
        )
        prompt = (
            contexto + resumen +
            "\n\n¿MANTENER esta posición o CERRARLA ahora?"
        )

        kwargs = dict(
            model=self.modelo,
            max_tokens=1500,
            system=[{
                "type": "text",
                "text": SYSTEM_GESTION,
                "cache_control": {"type": "ephemeral"},
            }],
            messages=[{"role": "user", "content": prompt}],
            output_format=GestionPosicion,
        )
        if self.usar_thinking:
            kwargs["thinking"] = {"type": "adaptive"}

        resp = self.client.messages.parse(**kwargs)
        return ResultadoGestion(
            decision=resp.parsed_output,
            costo_usd=self._costo(resp.usage),
        )

    def _costo(self, usage) -> float:
        """Estima el costo en USD de una llamada según el modelo."""
        precio_in, precio_out = PRECIOS_USD.get(self.modelo, (5.0, 25.0))
        cache_read = getattr(usage, "cache_read_input_tokens", 0) or 0
        cache_write = getattr(usage, "cache_creation_input_tokens", 0) or 0
        costo = (
            usage.input_tokens / 1e6 * precio_in
            + usage.output_tokens / 1e6 * precio_out
            + cache_read / 1e6 * precio_in * 0.1      # lecturas de cache ~0.1x
            + cache_write / 1e6 * precio_in * 1.25    # escrituras de cache ~1.25x
        )
        return costo
