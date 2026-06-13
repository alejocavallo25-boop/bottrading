"""
=================================================================
  STRATEGY.PY — Indicadores técnicos y generación de señales
=================================================================
Contiene toda la lógica de análisis técnico:
  • Cálculo de RSI, EMA, MACD y Bandas de Bollinger
  • Evaluación de condiciones de entrada y salida
  • Generación de señales con justificación legible

Usa la librería 'ta' (Technical Analysis) que es compatible
con Python 3.14+ y no depende de numba.
=================================================================
"""

from dataclasses import dataclass, field
from typing import Optional
import pandas as pd
import ta


# ─────────────────────────────────────────────────────────────
# Estructura de datos para los valores actuales de indicadores
# ─────────────────────────────────────────────────────────────
@dataclass
class Indicadores:
    """Snapshot de todos los indicadores en el instante actual."""
    precio: float = 0.0

    rsi: float = 0.0

    ema_rapida: float = 0.0
    ema_lenta: float = 0.0

    macd_linea: float = 0.0
    macd_signal: float = 0.0
    macd_histograma: float = 0.0

    bb_upper: float = 0.0
    bb_middle: float = 0.0
    bb_lower: float = 0.0

    # Cruce de EMAs: True si la EMA rápida acaba de cruzar
    # por encima de la EMA lenta (golden cross)
    ema_cruce_alcista: bool = False
    # Cruce bajista (death cross): la rápida acaba de cruzar debajo
    ema_cruce_bajista: bool = False
    # Estado de tendencia: EMA rápida por encima de la lenta
    ema_alcista: bool = False
    # Momentum del MACD: el histograma creció respecto a la vela anterior
    macd_hist_subiendo: bool = False


# ─────────────────────────────────────────────────────────────
# Estructura de datos para una señal de trading
# ─────────────────────────────────────────────────────────────
@dataclass
class Senal:
    """Señal generada por la estrategia."""
    tipo: str  # "LONG", "SHORT", "CERRAR", "ESPERAR"
    indicadores: Indicadores
    razones: list[str] = field(default_factory=list)
    confianza: float = 0.0  # 0-100 (estimación cualitativa)


class Estrategia:
    """
    Implementa la estrategia de trading basada en múltiples
    indicadores técnicos con confirmación cruzada.
    """

    def __init__(self, config: dict):
        """
        Inicializa la estrategia con los parámetros de config.json.

        Args:
            config: diccionario completo de configuración
        """
        ind = config.get("indicadores", {})
        est = config.get("estrategia", {})

        # ── Parámetros de indicadores ──
        self.rsi_periodo: int = ind.get("rsi_periodo", 14)
        self.ema_rapida_periodo: int = ind.get("ema_rapida", 20)
        self.ema_lenta_periodo: int = ind.get("ema_lenta", 50)
        self.macd_fast: int = ind.get("macd_fast", 12)
        self.macd_slow: int = ind.get("macd_slow", 26)
        self.macd_signal_periodo: int = ind.get("macd_signal", 9)
        self.bb_periodo: int = ind.get("bollinger_periodo", 20)
        self.bb_std: float = ind.get("bollinger_std", 2.0)

        # ── Umbrales de la estrategia ──
        self.rsi_compra: float = est.get("rsi_compra", 35)
        self.rsi_venta: float = est.get("rsi_venta", 65)
        self.stop_loss_pct: float = est.get("stop_loss_pct", 2.0)
        self.take_profit_pct: float = est.get("take_profit_pct", 4.0)

    # ─────────────────────────────────────────────────────────
    # Cálculo de indicadores sobre un DataFrame OHLCV
    # ─────────────────────────────────────────────────────────
    def calcular_indicadores(self, df: pd.DataFrame) -> Indicadores:
        """
        Calcula todos los indicadores técnicos sobre datos OHLCV.

        Usa la librería 'ta' que implementa los indicadores
        directamente sobre Series de pandas.

        Args:
            df: DataFrame con columnas [timestamp, open, high, low, close, volume]
                Debe tener al menos ~60 filas para que todos los indicadores
                tengan suficientes datos históricos.

        Returns:
            Objeto Indicadores con los valores más recientes.
        """
        if len(df) < self.ema_lenta_periodo + 5:
            raise ValueError(
                f"Se necesitan al menos {self.ema_lenta_periodo + 5} velas, "
                f"pero se recibieron {len(df)}."
            )

        close = df["close"]

        # ── RSI (Relative Strength Index) ──
        # Mide la fuerza relativa del precio. Valores < 30 indican
        # sobreventa, > 70 sobrecompra.
        rsi_indicator = ta.momentum.RSIIndicator(
            close=close, window=self.rsi_periodo
        )
        rsi = rsi_indicator.rsi()

        # ── EMAs (Exponential Moving Averages) ──
        # La EMA rápida reacciona más al precio reciente.
        # Un cruce alcista (golden cross) es señal de compra.
        ema_rapida = ta.trend.EMAIndicator(
            close=close, window=self.ema_rapida_periodo
        ).ema_indicator()
        ema_lenta = ta.trend.EMAIndicator(
            close=close, window=self.ema_lenta_periodo
        ).ema_indicator()

        # ── MACD (Moving Average Convergence Divergence) ──
        # Muestra la relación entre dos EMAs del precio.
        # Histograma positivo = momentum alcista.
        macd_indicator = ta.trend.MACD(
            close=close,
            window_slow=self.macd_slow,
            window_fast=self.macd_fast,
            window_sign=self.macd_signal_periodo,
        )
        macd_linea = macd_indicator.macd()
        macd_signal_line = macd_indicator.macd_signal()
        macd_hist = macd_indicator.macd_diff()

        # ── Bandas de Bollinger ──
        # Miden la volatilidad. El precio cerca de la banda inferior
        # puede indicar sobreventa; cerca de la superior, sobrecompra.
        bb_indicator = ta.volatility.BollingerBands(
            close=close,
            window=self.bb_periodo,
            window_dev=self.bb_std,
        )
        bb_upper = bb_indicator.bollinger_hband()
        bb_middle = bb_indicator.bollinger_mavg()
        bb_lower = bb_indicator.bollinger_lband()

        # ── Detección de cruces y estado de las EMAs ──
        # Cruce alcista: la rápida pasa de estar debajo/igual a estar arriba.
        # Cruce bajista: el caso inverso (simétrico).
        cruce_alcista = False
        cruce_bajista = False
        ema_alcista = False
        if len(ema_rapida) >= 2 and len(ema_lenta) >= 2:
            er_actual = ema_rapida.iloc[-1]
            el_actual = ema_lenta.iloc[-1]
            er_anterior = ema_rapida.iloc[-2]
            el_anterior = ema_lenta.iloc[-2]
            if (
                pd.notna(er_actual)
                and pd.notna(el_actual)
                and pd.notna(er_anterior)
                and pd.notna(el_anterior)
            ):
                cruce_alcista = (er_anterior <= el_anterior) and (
                    er_actual > el_actual
                )
                cruce_bajista = (er_anterior >= el_anterior) and (
                    er_actual < el_actual
                )
                ema_alcista = er_actual > el_actual

        # ── Momentum del MACD (histograma creciendo) ──
        macd_subiendo = False
        if len(macd_hist) >= 2:
            h_actual = macd_hist.iloc[-1]
            h_anterior = macd_hist.iloc[-2]
            if pd.notna(h_actual) and pd.notna(h_anterior):
                macd_subiendo = h_actual > h_anterior

        # ── Construir el objeto de indicadores ──
        # Usamos pd.notna() para manejar valores NaN al inicio
        # de la serie cuando no hay suficiente historia
        ind = Indicadores(
            precio=float(close.iloc[-1]),
            rsi=float(rsi.iloc[-1]) if pd.notna(rsi.iloc[-1]) else 50.0,
            ema_rapida=float(ema_rapida.iloc[-1]) if pd.notna(ema_rapida.iloc[-1]) else 0.0,
            ema_lenta=float(ema_lenta.iloc[-1]) if pd.notna(ema_lenta.iloc[-1]) else 0.0,
            macd_linea=float(macd_linea.iloc[-1]) if pd.notna(macd_linea.iloc[-1]) else 0.0,
            macd_signal=float(macd_signal_line.iloc[-1]) if pd.notna(macd_signal_line.iloc[-1]) else 0.0,
            macd_histograma=float(macd_hist.iloc[-1]) if pd.notna(macd_hist.iloc[-1]) else 0.0,
            bb_upper=float(bb_upper.iloc[-1]) if pd.notna(bb_upper.iloc[-1]) else 0.0,
            bb_middle=float(bb_middle.iloc[-1]) if pd.notna(bb_middle.iloc[-1]) else 0.0,
            bb_lower=float(bb_lower.iloc[-1]) if pd.notna(bb_lower.iloc[-1]) else 0.0,
            ema_cruce_alcista=cruce_alcista,
            ema_cruce_bajista=cruce_bajista,
            ema_alcista=ema_alcista,
            macd_hist_subiendo=macd_subiendo,
        )
        return ind

    # ─────────────────────────────────────────────────────────
    # Generación de señal de trading
    # ─────────────────────────────────────────────────────────
    def generar_senal(
        self,
        df: pd.DataFrame,
        posicion_abierta: bool = False,
        precio_entrada: Optional[float] = None,
        tipo_posicion: Optional[str] = None,
    ) -> Senal:
        """
        Analiza el mercado y genera una señal de trading.

        Lógica de LONG:
          Obligatoria: RSI en sobreventa O precio en banda inferior de Bollinger
          Confirmación (al menos una): MACD girando al alza,
          o tendencia de EMAs alcista (estado o cruce reciente)

        Lógica de SHORT (espejo exacto del LONG):
          Obligatoria: RSI en sobrecompra O precio en banda superior de Bollinger
          Confirmación (al menos una): MACD girando a la baja,
          o tendencia de EMAs bajista

        Lógica de CERRAR:
          - Stop loss o take profit alcanzado
          - Adaptado a la dirección de la posición

        Args:
            df: DataFrame OHLCV con suficiente historia
            posicion_abierta: si hay una posición activa
            precio_entrada: precio al que se abrió la posición
            tipo_posicion: "LONG" o "SHORT" si hay posición abierta

        Returns:
            Objeto Senal con tipo, indicadores y justificación
        """
        ind = self.calcular_indicadores(df)
        razones: list[str] = []
        confianza = 0.0

        # ── Si hay posición abierta, evaluar cierre ──
        if posicion_abierta and precio_entrada is not None and tipo_posicion:
            if tipo_posicion == "LONG":
                cambio_pct = ((ind.precio - precio_entrada) / precio_entrada) * 100
            else:  # SHORT
                cambio_pct = ((precio_entrada - ind.precio) / precio_entrada) * 100

            # Stop loss (aplica en ambas direcciones)
            if cambio_pct <= -self.stop_loss_pct:
                razones.append(
                    f"⛔ Stop loss alcanzado: {cambio_pct:+.2f}% "
                    f"(límite: -{self.stop_loss_pct}%)"
                )
                return Senal(
                    tipo="CERRAR",
                    indicadores=ind,
                    razones=razones,
                    confianza=100.0,
                )

            # Take profit (aplica en ambas direcciones)
            if cambio_pct >= self.take_profit_pct:
                razones.append(
                    f"🎯 Take profit alcanzado: {cambio_pct:+.2f}% "
                    f"(objetivo: +{self.take_profit_pct}%)"
                )
                return Senal(
                    tipo="CERRAR",
                    indicadores=ind,
                    razones=razones,
                    confianza=100.0,
                )

            # RSI contra la posición
            if tipo_posicion == "LONG" and ind.rsi > self.rsi_venta:
                razones.append(
                    f"📈 RSI en zona de sobrecompra: {ind.rsi:.1f} "
                    f"(umbral: {self.rsi_venta})"
                )
                return Senal(
                    tipo="CERRAR",
                    indicadores=ind,
                    razones=razones,
                    confianza=75.0,
                )
            elif tipo_posicion == "SHORT" and ind.rsi < self.rsi_compra:
                razones.append(
                    f"📉 RSI en zona de sobreventa: {ind.rsi:.1f} "
                    f"(umbral: {self.rsi_compra})"
                )
                return Senal(
                    tipo="CERRAR",
                    indicadores=ind,
                    razones=razones,
                    confianza=75.0,
                )

            # Si ninguna condición de cierre, esperar
            razones.append(
                f"Posición {tipo_posicion} abierta en {precio_entrada:.2f}, "
                f"P&L actual: {cambio_pct:+.2f}%"
            )
            return Senal(
                tipo="ESPERAR",
                indicadores=ind,
                razones=razones,
                confianza=0.0,
            )

        # ══════════════════════════════════════════════════
        # Entradas (mean-reversion con confirmación de momentum)
        #
        # Condición OBLIGATORIA: precio en zona extrema
        #   LONG  → RSI en sobreventa o precio en/bajo la banda inferior
        #   SHORT → RSI en sobrecompra o precio en/sobre la banda superior
        # CONFIRMACIONES (se necesita al menos una):
        #   - El histograma del MACD gira a favor (momentum cambiando)
        #   - La tendencia de EMAs acompaña (estado o cruce reciente)
        # Confianza: 60 base + 20 por confirmación (máx 100).
        # ══════════════════════════════════════════════════

        # ── Evaluar LONG ──
        sobreventa_rsi = ind.rsi < self.rsi_compra
        sobreventa_bb = ind.bb_lower > 0 and ind.precio <= ind.bb_lower
        zona_long = sobreventa_rsi or sobreventa_bb

        conf_long: list[tuple[bool, str]] = [
            (
                ind.macd_hist_subiendo,
                f"✅ MACD girando al alza: histograma {ind.macd_histograma:.4f} creciendo",
            ),
            (
                ind.ema_alcista or ind.ema_cruce_alcista,
                f"✅ Tendencia EMA a favor: EMA{self.ema_rapida_periodo} "
                f"({ind.ema_rapida:.2f}) sobre EMA{self.ema_lenta_periodo} "
                f"({ind.ema_lenta:.2f})",
            ),
        ]

        if zona_long:
            razones_long: list[str] = []
            if sobreventa_rsi:
                razones_long.append(f"✅ RSI en sobreventa: {ind.rsi:.1f} < {self.rsi_compra}")
            if sobreventa_bb:
                razones_long.append(f"✅ Precio en banda inferior de Bollinger ({ind.bb_lower:.2f})")
            confirmaciones = 0
            for cumple, mensaje in conf_long:
                if cumple:
                    razones_long.append(mensaje)
                    confirmaciones += 1
                else:
                    razones_long.append(mensaje.replace("✅", "❌"))
            if confirmaciones >= 1:
                return Senal(
                    tipo="LONG",
                    indicadores=ind,
                    razones=razones_long,
                    confianza=min(60.0 + 20.0 * confirmaciones, 100.0),
                )

        # ── Evaluar SHORT (espejo exacto del LONG) ──
        sobrecompra_rsi = ind.rsi > self.rsi_venta
        sobrecompra_bb = ind.bb_upper > 0 and ind.precio >= ind.bb_upper
        zona_short = sobrecompra_rsi or sobrecompra_bb

        conf_short: list[tuple[bool, str]] = [
            (
                not ind.macd_hist_subiendo,
                f"✅ MACD girando a la baja: histograma {ind.macd_histograma:.4f} cayendo",
            ),
            (
                (not ind.ema_alcista) or ind.ema_cruce_bajista,
                f"✅ Tendencia EMA a favor: EMA{self.ema_rapida_periodo} "
                f"({ind.ema_rapida:.2f}) debajo de EMA{self.ema_lenta_periodo} "
                f"({ind.ema_lenta:.2f})",
            ),
        ]

        if zona_short:
            razones_short: list[str] = []
            if sobrecompra_rsi:
                razones_short.append(f"✅ RSI en sobrecompra: {ind.rsi:.1f} > {self.rsi_venta}")
            if sobrecompra_bb:
                razones_short.append(f"✅ Precio en banda superior de Bollinger ({ind.bb_upper:.2f})")
            confirmaciones = 0
            for cumple, mensaje in conf_short:
                if cumple:
                    razones_short.append(mensaje)
                    confirmaciones += 1
                else:
                    razones_short.append(mensaje.replace("✅", "❌"))
            if confirmaciones >= 1:
                return Senal(
                    tipo="SHORT",
                    indicadores=ind,
                    razones=razones_short,
                    confianza=min(60.0 + 20.0 * confirmaciones, 100.0),
                )

        # ── Sin señal: armar contexto informativo ──
        razones = [
            f"❌ Sin zona de entrada — RSI {ind.rsi:.1f} "
            f"(LONG < {self.rsi_compra}, SHORT > {self.rsi_venta})",
        ]
        confianza = 0.0

        if ind.precio <= ind.bb_lower and ind.bb_lower > 0:
            razones.append(
                f"📊 Precio cerca de Bollinger inferior "
                f"({ind.bb_lower:.2f}) — posible rebote"
            )
        elif ind.precio >= ind.bb_upper and ind.bb_upper > 0:
            razones.append(
                f"📊 Precio cerca de Bollinger superior "
                f"({ind.bb_upper:.2f}) — posible resistencia"
            )

        return Senal(
            tipo="ESPERAR",
            indicadores=ind,
            razones=razones,
            confianza=confianza,
        )
