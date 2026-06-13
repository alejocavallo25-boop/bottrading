"""
=================================================================
  AI_STRATEGY.PY — Estrategia de trading con Machine Learning
=================================================================
Usa un ensemble de GradientBoosting + RandomForest para predecir
la dirección del precio basándose en ~40 features derivados de
indicadores técnicos, patrones de mercado y contexto temporal.

Mejoras de precisión v3:
  • Umbrales altos (62%) — solo opera con señales fuertes
  • ~50 features (ADX, Stochastic, OBV, Williams %R, CMF, etc.)
  • Triple-barrier labeling SEPARADO para LONG y SHORT
    (un modelo entrenado en longs no sirve para predecir shorts)
  • Walk-forward validation con TimeSeriesSplit y scaler ajustado
    SOLO con datos del fold de entrenamiento (sin fuga de datos)
  • Ensemble RF + GBM con consenso — ambos deben coincidir
  • Filtro ADX — no opera en mercados laterales
  • Calibración de probabilidades con splits temporales
  • Cooldown anti-overtrading (registrado al EJECUTAR, no al predecir)

Flujo:
  1. Descarga datos históricos OHLCV (mismo timeframe que el trading)
  2. Calcula ~50 features (indicadores + patrones + temporales)
  3. Entrena ensembles LONG y SHORT con walk-forward validation
  4. Genera predicciones calibradas en tiempo real
  5. Filtra por calidad de mercado y cooldown
=================================================================
"""

import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import Optional
from datetime import datetime

import ta
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import precision_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit


@dataclass
class PrediccionIA:
    """Resultado de la predicción del modelo de IA."""
    accion: str             # "LONG", "SHORT", "CERRAR", "ESPERAR"
    confianza: float        # 0-100%
    probabilidad_sube: float   # 0-1
    probabilidad_baja: float   # 0-1
    razones: list[str]      # Explicación de la decisión
    features_top: list[str]  # Features más importantes


class EstrategiaIA:
    """
    Estrategia de trading basada en Machine Learning con
    precisión mejorada mediante ensemble, filtros de calidad
    y validación temporal estricta.

    Usa un ensemble de GradientBoosting + RandomForest.
    Solo opera cuando ambos modelos coinciden (consenso)
    y la confianza supera el umbral configurado.
    """

    # Features que usará el modelo (~40 features)
    FEATURE_NAMES = [
        # ── RSI y derivados ──
        "rsi", "rsi_cambio", "rsi_pendiente",
        # ── MACD y derivados ──
        "macd_hist", "macd_hist_cambio", "macd_cruce",
        "macd_hist_aceleracion",
        # ── EMAs ──
        "ema_ratio", "ema_distancia",
        # ── Bollinger Bands ──
        "bb_posicion", "bb_ancho", "bb_ancho_cambio",
        # ── Cambios de precio multi-período ──
        "precio_cambio_1", "precio_cambio_3", "precio_cambio_5",
        "precio_cambio_10", "precio_cambio_20",
        # ── Volumen ──
        "volumen_cambio_1", "volumen_cambio_3",
        "volumen_ratio_media", "obv_cambio",
        # ── Volatilidad ──
        "volatilidad", "atr_ratio",
        # ── Patrones de vela ──
        "rango_vela", "cuerpo_vela",
        "sombra_superior", "sombra_inferior",
        # ── Soporte/resistencia ──
        "maximos_recientes", "minimos_recientes",
        # ── Momentum ──
        "momentum",
        # ── ADX (fuerza de tendencia) ──
        "adx", "adx_pos", "adx_neg",
        # ── Stochastic ──
        "stoch_k", "stoch_d", "stoch_cruce",
        # ── Williams %R ──
        "williams_r",
        # ── Chaikin Money Flow ──
        "cmf",
        # ── Temporales ──
        "hora_sin", "hora_cos",
        "dia_semana_sin", "dia_semana_cos",
        # ── Price action avanzado ──
        "velas_alcistas_consecutivas", "velas_bajistas_consecutivas",
        "higher_highs", "lower_lows",
        # ── Multi-Timeframe REAL (velas resampleadas a 4x y 16x) ──
        "rsi_1h", "rsi_4h",
        "tendencia_1h", "tendencia_4h",
        "momentum_4h", "volatilidad_4h",
    ]

    def __init__(self, config: dict, modelo_path: str = "modelo_ia.pkl"):
        self.config = config
        self.modelo_path = modelo_path
        self.scaler_path = modelo_path.replace(".pkl", "_scaler.pkl")

        # ── Parámetros desde config (con defaults robustos) ──
        ia_config = config.get("ia", {})
        self.UMBRAL_COMPRA: float = ia_config.get("umbral_confianza", 0.62)
        self.UMBRAL_VENTA: float = ia_config.get("umbral_confianza", 0.62)
        self.COOLDOWN_MINUTOS: int = ia_config.get("cooldown_minutos", 30)
        self.ADX_MINIMO: float = ia_config.get("adx_minimo", 20.0)
        self.HORIZONTE: int = ia_config.get("horizonte_prediccion", 16)

        # ── Modelos: un ensemble (GBM+RF) por dirección ──
        self.modelo_long: dict = {}    # {"gbm": ..., "rf": ...}
        self.modelo_short: dict = {}   # {"gbm": ..., "rf": ...}
        self.scaler: Optional[StandardScaler] = None
        self.entrenado: bool = False
        self.metricas: dict = {}

        # ── Cooldown ──
        self.ultimo_trade_ts: Optional[datetime] = None

        # ── Trailing Stop ──
        self.trailing_stop_pct: float = ia_config.get("trailing_stop_pct", 1.5)
        # Ganancia mínima a partir de la cual el trailing se activa
        self.trailing_activacion_pct: float = ia_config.get("trailing_activacion_pct", 1.0)
        self.precio_maximo_posicion: float = 0.0  # Precio más alto desde la entrada

        # ── Intentar cargar modelo existente ──
        self._cargar_modelo()

    # ─────────────────────────────────────────────────────
    # Cálculo de features (~40 features)
    # ─────────────────────────────────────────────────────
    def _calcular_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula todas las features para el modelo a partir
        de datos OHLCV. Genera ~40 features de alta calidad.

        Args:
            df: DataFrame con columnas [timestamp, open, high, low, close, volume]

        Returns:
            DataFrame con las features calculadas
        """
        data = df.copy()

        # ══════════════════════════════════════════════
        # Indicadores técnicos base
        # ══════════════════════════════════════════════

        # ── RSI ──
        data["rsi"] = ta.momentum.RSIIndicator(
            data["close"], window=14
        ).rsi()

        # ── MACD ──
        macd = ta.trend.MACD(data["close"])
        data["macd_linea"] = macd.macd()
        data["macd_signal"] = macd.macd_signal()
        data["macd_hist"] = macd.macd_diff()

        # ── EMAs ──
        data["ema_20"] = ta.trend.EMAIndicator(
            data["close"], window=20
        ).ema_indicator()
        data["ema_50"] = ta.trend.EMAIndicator(
            data["close"], window=50
        ).ema_indicator()

        # ── Bollinger Bands ──
        bb = ta.volatility.BollingerBands(data["close"], window=20, window_dev=2)
        data["bb_upper"] = bb.bollinger_hband()
        data["bb_lower"] = bb.bollinger_lband()
        data["bb_middle"] = bb.bollinger_mavg()

        # ── ATR (Average True Range) ──
        data["atr"] = ta.volatility.AverageTrueRange(
            data["high"], data["low"], data["close"], window=14
        ).average_true_range()

        # ── ADX (Average Directional Index) — NUEVO ──
        adx_indicator = ta.trend.ADXIndicator(
            data["high"], data["low"], data["close"], window=14
        )
        data["adx"] = adx_indicator.adx()
        data["adx_pos"] = adx_indicator.adx_pos()
        data["adx_neg"] = adx_indicator.adx_neg()

        # ── Stochastic Oscillator — NUEVO ──
        stoch = ta.momentum.StochasticOscillator(
            data["high"], data["low"], data["close"], window=14, smooth_window=3
        )
        data["stoch_k"] = stoch.stoch()
        data["stoch_d"] = stoch.stoch_signal()

        # ── Williams %R — NUEVO ──
        data["williams_r"] = ta.momentum.WilliamsRIndicator(
            data["high"], data["low"], data["close"], lbp=14
        ).williams_r()

        # ── On-Balance Volume (OBV) — NUEVO ──
        data["obv"] = ta.volume.OnBalanceVolumeIndicator(
            data["close"], data["volume"]
        ).on_balance_volume()

        # ── Chaikin Money Flow — NUEVO ──
        data["cmf"] = ta.volume.ChaikinMoneyFlowIndicator(
            data["high"], data["low"], data["close"], data["volume"], window=20
        ).chaikin_money_flow()

        # ══════════════════════════════════════════════
        # Features derivadas
        # ══════════════════════════════════════════════

        # ── RSI y derivados ──
        data["rsi_cambio"] = data["rsi"].diff()
        data["rsi_pendiente"] = data["rsi"].diff(3) / 3  # Pendiente suavizada

        # ── MACD y derivados ──
        data["macd_hist_cambio"] = data["macd_hist"].diff()
        data["macd_cruce"] = (
            (data["macd_linea"] > data["macd_signal"]).astype(int) -
            (data["macd_linea"].shift(1) > data["macd_signal"].shift(1)).astype(int)
        )
        data["macd_hist_aceleracion"] = data["macd_hist_cambio"].diff()

        # ── EMAs ──
        data["ema_ratio"] = data["ema_20"] / data["ema_50"]
        data["ema_distancia"] = (data["ema_20"] - data["ema_50"]) / data["close"] * 100

        # ── Bollinger Bands ──
        bb_range = data["bb_upper"] - data["bb_lower"]
        data["bb_posicion"] = np.where(
            bb_range > 0,
            (data["close"] - data["bb_lower"]) / bb_range,
            0.5,
        )
        data["bb_ancho"] = np.where(
            data["bb_middle"] > 0,
            bb_range / data["bb_middle"] * 100,
            0,
        )
        data["bb_ancho_cambio"] = data["bb_ancho"] - data["bb_ancho"].shift(1)

        # ── Cambios de precio multi-período ──
        for periodo in [1, 3, 5, 10, 20]:
            data[f"precio_cambio_{periodo}"] = data["close"].pct_change(periodo) * 100

        # ── Volumen ──
        data["volumen_cambio_1"] = data["volume"].pct_change(1)
        data["volumen_cambio_3"] = data["volume"].pct_change(3)
        vol_media = data["volume"].rolling(20).mean()
        data["volumen_ratio_media"] = np.where(
            vol_media > 0, data["volume"] / vol_media, 1.0
        )
        # OBV cambio porcentual
        obv_shifted = data["obv"].shift(5)
        data["obv_cambio"] = np.where(
            obv_shifted.abs() > 0,
            (data["obv"] - obv_shifted) / obv_shifted.abs() * 100,
            0,
        )

        # ── Volatilidad ──
        data["volatilidad"] = data["close"].pct_change().rolling(10).std() * 100
        data["atr_ratio"] = np.where(
            data["close"] > 0, data["atr"] / data["close"] * 100, 0
        )

        # ── Patrones de vela ──
        rango = data["high"] - data["low"]
        data["rango_vela"] = np.where(
            data["close"] > 0, rango / data["close"] * 100, 0
        )
        data["cuerpo_vela"] = np.where(
            data["close"] > 0,
            abs(data["close"] - data["open"]) / data["close"] * 100,
            0,
        )
        data["sombra_superior"] = np.where(
            rango > 0,
            (data["high"] - np.maximum(data["close"], data["open"])) / rango,
            0,
        )
        data["sombra_inferior"] = np.where(
            rango > 0,
            (np.minimum(data["close"], data["open"]) - data["low"]) / rango,
            0,
        )

        # ── Soporte/Resistencia ──
        data["maximos_recientes"] = (
            data["high"].rolling(10).max() - data["close"]
        ) / data["close"] * 100
        data["minimos_recientes"] = (
            data["close"] - data["low"].rolling(10).min()
        ) / data["close"] * 100

        # ── Momentum ──
        data["momentum"] = data["close"].pct_change(10) * 100

        # ── Stochastic cruce — NUEVO ──
        data["stoch_cruce"] = (
            (data["stoch_k"] > data["stoch_d"]).astype(int) -
            (data["stoch_k"].shift(1) > data["stoch_d"].shift(1)).astype(int)
        )

        # ── Features temporales (patrones intraday) — NUEVO ──
        if "timestamp" in data.columns:
            hora = data["timestamp"].dt.hour + data["timestamp"].dt.minute / 60.0
            dia = data["timestamp"].dt.dayofweek
            # Encoding cíclico para que 23:59 esté cerca de 00:00
            data["hora_sin"] = np.sin(2 * np.pi * hora / 24)
            data["hora_cos"] = np.cos(2 * np.pi * hora / 24)
            data["dia_semana_sin"] = np.sin(2 * np.pi * dia / 7)
            data["dia_semana_cos"] = np.cos(2 * np.pi * dia / 7)
        else:
            data["hora_sin"] = 0
            data["hora_cos"] = 0
            data["dia_semana_sin"] = 0
            data["dia_semana_cos"] = 0

        # ── Price action avanzado — NUEVO ──
        # Velas alcistas/bajistas consecutivas
        es_alcista = (data["close"] > data["open"]).astype(int)
        es_bajista = (data["close"] < data["open"]).astype(int)

        # Contar velas consecutivas del mismo tipo
        alcistas_consec = []
        bajistas_consec = []
        cont_alc = 0
        cont_baj = 0
        for i in range(len(data)):
            if es_alcista.iloc[i]:
                cont_alc += 1
                cont_baj = 0
            elif es_bajista.iloc[i]:
                cont_baj += 1
                cont_alc = 0
            else:
                cont_alc = 0
                cont_baj = 0
            alcistas_consec.append(cont_alc)
            bajistas_consec.append(cont_baj)
        data["velas_alcistas_consecutivas"] = alcistas_consec
        data["velas_bajistas_consecutivas"] = bajistas_consec

        # Higher highs / Lower lows (últimas 5 velas)
        data["higher_highs"] = (
            (data["high"] > data["high"].shift(1)).astype(int) +
            (data["high"].shift(1) > data["high"].shift(2)).astype(int) +
            (data["high"].shift(2) > data["high"].shift(3)).astype(int)
        )
        data["lower_lows"] = (
            (data["low"] < data["low"].shift(1)).astype(int) +
            (data["low"].shift(1) < data["low"].shift(2)).astype(int) +
            (data["low"].shift(2) < data["low"].shift(3)).astype(int)
        )

        # ══════════════════════════════════════════════
        # Multi-Timeframe REAL (resampleo a TFs superiores)
        # ══════════════════════════════════════════════
        # Antes esto se "simulaba" con ventanas largas sobre las MISMAS
        # velas base, lo que solo le daba al modelo el mismo dato
        # reescalado. Ahora agregamos velas reales de TFs superiores
        # (OHLC correcto) y las mergeamos sin fuga de datos.
        data = self._agregar_features_htf(data)

        return data

    # ─────────────────────────────────────────────────────
    # Multi-Timeframe real (resampleo + merge sin lookahead)
    # ─────────────────────────────────────────────────────
    # Columnas que aporta este bloque, mapeadas al TF superior que las
    # genera. Los sufijos (_1h/_4h) son etiquetas históricas: en realidad
    # corresponden a 4x y 16x el timeframe base (p. ej. base 1h → 4h y 16h).
    _HTF_MULTIPLOS = {"1h": 4, "4h": 16}

    def _agregar_features_htf(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        Calcula features de timeframes superiores con velas REALES
        (agregando OHLCV del timeframe base) y las alinea de vuelta a
        cada vela base SIN fuga de datos.

        Clave anti-lookahead: cada barra superior solo se vuelve visible
        cuando CIERRA. Se mergea con `merge_asof(direction="backward")`
        usando el instante de cierre de la barra, así una vela base nunca
        ve la barra superior que todavía la contiene (en formación).
        """
        cols_htf = [
            "rsi_1h", "rsi_4h",
            "tendencia_1h", "tendencia_4h",
            "momentum_4h", "volatilidad_4h",
        ]

        # Sin timestamps o con muy poca historia → ceros (mismo fallback
        # que el resto del pipeline; el warm-up los descarta al entrenar).
        if "timestamp" not in data.columns or len(data) < 30:
            for c in cols_htf:
                data[c] = 0.0
            return data

        # Normalizar a resolución [ns]: en vivo los timestamps llegan con
        # unit="ms" (resolución [ms]) y al sumar un Timedelta [ns] más abajo
        # las claves del merge_asof quedan en resoluciones distintas, lo que
        # rompe con "incompatible merge keys" en pandas 2.x/3.x.
        ts = pd.to_datetime(data["timestamp"]).astype("datetime64[ns]")

        # Inferir el timeframe base (en minutos) desde los propios datos,
        # para que funcione con cualquier timeframe configurado.
        difs = ts.diff().dropna().dt.total_seconds()
        base_min = int(difs.median() // 60) if len(difs) else 0
        if base_min <= 0:
            for c in cols_htf:
                data[c] = 0.0
            return data

        base = (
            data[["open", "high", "low", "close", "volume"]]
            .copy()
            .set_index(ts)
            .sort_index()
        )

        # Resultado alineado al índice original
        resultado = pd.DataFrame(index=data.index)

        for sufijo, mult in self._HTF_MULTIPLOS.items():
            freq = f"{base_min * mult}min"
            barras = base.resample(freq, label="left", closed="left").agg({
                "open": "first", "high": "max", "low": "min",
                "close": "last", "volume": "sum",
            }).dropna()

            # Necesitamos al menos ~14 barras para que el RSI tenga sentido
            if len(barras) < 16:
                for c in cols_htf:
                    if c.endswith(sufijo):
                        resultado[c] = 0.0
                continue

            cierre = barras["close"]
            ema_rapida = ta.trend.EMAIndicator(cierre, window=20).ema_indicator()
            ema_lenta = ta.trend.EMAIndicator(cierre, window=50).ema_indicator()

            htf = pd.DataFrame(index=barras.index)
            htf[f"rsi_{sufijo}"] = ta.momentum.RSIIndicator(cierre, window=14).rsi()
            htf[f"tendencia_{sufijo}"] = np.where(
                ema_lenta > 0, (ema_rapida - ema_lenta) / ema_lenta * 100, 0.0
            )
            # momentum/volatilidad solo se usan del TF más alto (16x)
            if f"momentum_{sufijo}" in cols_htf:
                htf[f"momentum_{sufijo}"] = cierre.pct_change(10) * 100
            if f"volatilidad_{sufijo}" in cols_htf:
                htf[f"volatilidad_{sufijo}"] = (
                    cierre.pct_change().rolling(10).std() * 100
                )

            # La barra etiquetada en su inicio solo se conoce al cerrar:
            # cierre = inicio + duración del TF superior.
            htf["close_time"] = (
                htf.index + pd.Timedelta(minutes=base_min * mult)
            ).astype("datetime64[ns]")
            htf = htf.reset_index(drop=True).sort_values("close_time")

            # merge_asof backward: cada vela base toma la última barra
            # superior YA cerrada en o antes de su timestamp (sin lookahead).
            # Ambas claves en [ns] para evitar "incompatible merge keys".
            izq = pd.DataFrame(
                {"timestamp": ts.values.astype("datetime64[ns]")}, index=data.index
            )
            izq = izq.sort_values("timestamp")
            mezcla = pd.merge_asof(
                izq, htf,
                left_on="timestamp", right_on="close_time",
                direction="backward",
            )
            mezcla.index = izq.index
            mezcla = mezcla.sort_index()

            for c in htf.columns:
                if c in cols_htf:
                    resultado[c] = mezcla[c].values

        # Volcar al DataFrame (las primeras velas, sin barra superior
        # cerrada aún, quedan en 0 — el warm-up del entrenamiento las saca).
        for c in cols_htf:
            data[c] = resultado[c].values if c in resultado.columns else 0.0
        data[cols_htf] = data[cols_htf].fillna(0.0)

        return data

    def _preparar_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Extrae solo las columnas de features y limpia NaN."""
        features = data[self.FEATURE_NAMES].copy()
        features = features.replace([np.inf, -np.inf], np.nan)
        features = features.fillna(0)
        return features

    # ─────────────────────────────────────────────────────
    # Triple Barrier Labeling (por dirección)
    # ─────────────────────────────────────────────────────
    def _calcular_labels(
        self, df: pd.DataFrame, horizonte: int = 16, direccion: str = "long"
    ) -> pd.Series:
        """
        Triple Barrier Labeling — entrena al modelo en lo que
        realmente importa: ¿este trade toca TP antes que SL?

        Para cada vela, simula una entrada en la dirección dada y
        mira las siguientes `horizonte` velas:
          - Si toca el take profit ANTES que el stop loss → 1 (BUENA)
          - Si toca el stop loss ANTES que el take profit → 0 (MALA)
          - Si ninguna barrera se toca (barrera temporal) → se etiqueta
            según el precio al FINAL del horizonte: a favor → 1,
            en contra o neutro → 0

        La barrera temporal es clave: con TP de 4% en velas de 15m
        casi ningún trade toca una barrera en pocas horas; si esas
        muestras se descartaran, quedarían poquísimos ejemplos de la
        clase "buena" y la validación cruzada no podría medir nada
        (precisión 0%).

        Las barreras dependen de la dirección:
          LONG  → TP arriba (+tp%), SL abajo (-sl%)
          SHORT → TP abajo (-tp%), SL arriba (+sl%)

        Args:
            df: DataFrame con columnas 'close', 'high', 'low'
            horizonte: velas hacia adelante para buscar las barreras
            direccion: "long" o "short"

        Returns:
            Series con labels 1/0/NaN
        """
        stop_loss_pct = self.config.get("estrategia", {}).get("stop_loss_pct", 2.0)
        take_profit_pct = self.config.get("estrategia", {}).get("take_profit_pct", 4.0)
        # Comisión de ida y vuelta: en la barrera temporal, un trade solo
        # es "bueno" si el movimiento supera lo que se pagó de comisiones
        fee_pct = self.config.get("riesgo", {}).get("comision_taker_pct", 0.05)
        umbral_neutral = 2 * fee_pct / 100  # ej: 0.001 = 0.1%

        labels = pd.Series(np.nan, index=df.index)
        close = df["close"].values
        high = df["high"].values
        low = df["low"].values
        n = len(df)

        es_long = direccion == "long"

        for i in range(n - horizonte):
            precio_entrada = close[i]
            if es_long:
                tp_precio = precio_entrada * (1 + take_profit_pct / 100)
                sl_precio = precio_entrada * (1 - stop_loss_pct / 100)
            else:
                tp_precio = precio_entrada * (1 - take_profit_pct / 100)
                sl_precio = precio_entrada * (1 + stop_loss_pct / 100)

            # Buscar cuál barrera se toca primero
            fin_horizonte = min(i + horizonte + 1, n)
            toco_barrera = False
            for j in range(i + 1, fin_horizonte):
                if es_long:
                    toco_sl = low[j] <= sl_precio
                    toco_tp = high[j] >= tp_precio
                else:
                    toco_sl = high[j] >= sl_precio
                    toco_tp = low[j] <= tp_precio

                if toco_tp and toco_sl:
                    # Ambos tocados en la misma vela → asumimos SL primero
                    # (conservador, mejor asumir pérdida)
                    labels.iloc[i] = 0
                    toco_barrera = True
                    break
                elif toco_tp:
                    labels.iloc[i] = 1  # BUENA trade
                    toco_barrera = True
                    break
                elif toco_sl:
                    labels.iloc[i] = 0  # MALA trade
                    toco_barrera = True
                    break

            # ── Barrera temporal: etiquetar por el cierre del horizonte ──
            # Solo es "buena" si el movimiento cubre las comisiones
            if not toco_barrera:
                precio_final = close[fin_horizonte - 1]
                if es_long:
                    labels.iloc[i] = 1 if precio_final > precio_entrada * (1 + umbral_neutral) else 0
                else:
                    labels.iloc[i] = 1 if precio_final < precio_entrada * (1 - umbral_neutral) else 0

        return labels

    # ─────────────────────────────────────────────────────
    # Entrenamiento con ensembles LONG/SHORT y walk-forward
    # ─────────────────────────────────────────────────────
    def _crear_gbm(self):
        """
        Gradient boosting por histogramas: ~10x más rápido que el
        GradientBoosting clásico, lo que permite entrenar con mucha
        más historia y re-entrenar seguido sin frenar el bot.

        early_stopping=False es importante: la validación interna de
        sklearn mezcla filas al azar y en series temporales eso
        filtraría futuro hacia el pasado.
        """
        return HistGradientBoostingClassifier(
            max_iter=200,
            learning_rate=0.05,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=1.0,
            early_stopping=False,
            random_state=42,
        )

    def _crear_rf(self) -> RandomForestClassifier:
        """RandomForest complementario al GBM."""
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=5,
            min_samples_leaf=15,
            max_features="sqrt",
            random_state=42,
            n_jobs=-1,
        )

    def _validacion_walk_forward(self, features: pd.DataFrame, y: np.ndarray) -> dict:
        """
        Walk-forward validation con TimeSeriesSplit.

        El scaler se ajusta SOLO con el fold de entrenamiento de cada
        split — ajustarlo con todo el dataset filtra estadísticas del
        futuro hacia el pasado e infla las métricas.

        Returns:
            dict con accuracy de GBM, RF, ensemble y precisión clase 1
        """
        # 3 folds: buen equilibrio entre métrica confiable y velocidad
        # (el entrenamiento corre cada pocas horas en vivo)
        n_splits = min(3, max(2, len(features) // 60))
        tscv = TimeSeriesSplit(n_splits=n_splits)

        scores_gbm: list[float] = []
        scores_rf: list[float] = []
        scores_ensemble: list[float] = []
        precisiones: list[float] = []

        for train_idx, val_idx in tscv.split(features):
            y_train, y_val = y[train_idx], y[val_idx]

            # Solo evaluar folds con ambas clases en train y validación
            if len(np.unique(y_train)) < 2 or len(np.unique(y_val)) < 2:
                continue

            scaler_fold = StandardScaler()
            X_train = scaler_fold.fit_transform(features.iloc[train_idx])
            X_val = scaler_fold.transform(features.iloc[val_idx])

            gbm = self._crear_gbm()
            gbm.fit(X_train, y_train)
            scores_gbm.append(float(gbm.score(X_val, y_val)))

            rf = self._crear_rf()
            rf.fit(X_train, y_train)
            scores_rf.append(float(rf.score(X_val, y_val)))

            # Ensemble (promedio de probabilidades)
            prob_ensemble = (gbm.predict_proba(X_val) + rf.predict_proba(X_val)) / 2
            pred_ensemble = (prob_ensemble[:, 1] > 0.5).astype(int)
            scores_ensemble.append(float(np.mean(pred_ensemble == y_val)))
            # Precisión de la clase 1: de los trades que el modelo marcó
            # como buenos, ¿cuántos lo fueron? Es la métrica que importa
            # con clases desbalanceadas (accuracy engaña).
            precisiones.append(
                float(precision_score(y_val, pred_ensemble, zero_division=0))
            )

        return {
            "accuracy_cv_gbm": float(np.mean(scores_gbm)) if scores_gbm else 0.0,
            "accuracy_cv_rf": float(np.mean(scores_rf)) if scores_rf else 0.0,
            "accuracy_cv_ensemble": float(np.mean(scores_ensemble)) if scores_ensemble else 0.0,
            "precision_cv": float(np.mean(precisiones)) if precisiones else 0.0,
        }

    def _entrenar_ensemble(self, X: np.ndarray, y: np.ndarray) -> dict:
        """
        Entrena el par GBM+RF final con todos los datos y los calibra
        con splits temporales (nunca mezcla futuro con pasado).
        """
        gbm = self._crear_gbm()
        gbm.fit(X, y)
        rf = self._crear_rf()
        rf.fit(X, y)

        if len(X) >= 150:
            cv_temporal = TimeSeriesSplit(n_splits=3)
            try:
                calibrado = CalibratedClassifierCV(
                    self._crear_gbm(), cv=cv_temporal, method="sigmoid"
                )
                calibrado.fit(X, y)
                gbm = calibrado
            except Exception:
                pass  # Si falla la calibración, usar modelo sin calibrar

            try:
                calibrado = CalibratedClassifierCV(
                    self._crear_rf(), cv=cv_temporal, method="sigmoid"
                )
                calibrado.fit(X, y)
                rf = calibrado
            except Exception:
                pass

        return {"gbm": gbm, "rf": rf}

    def entrenar(self, df_historico: pd.DataFrame) -> dict:
        """
        Entrena dos ensembles (GBM + RF): uno con labels de trades
        LONG y otro con labels de trades SHORT, usando walk-forward
        validation sin fuga de datos.

        IMPORTANTE: los datos deben ser del MISMO timeframe que se
        usa para operar — un modelo entrenado en velas de 5m no sirve
        para predecir sobre velas de 15m.

        Args:
            df_historico: DataFrame OHLCV (idealmente 2000+ filas)

        Returns:
            Diccionario con métricas del entrenamiento
        """
        if len(df_historico) < 300:
            return {"error": "Se necesitan al menos 300 velas para entrenar"}

        # Features se calculan UNA sola vez para ambas direcciones
        data = self._calcular_features(df_historico)
        features_all = self._preparar_features(data)

        # Descartar el warm-up inicial: las ventanas más largas
        # (rolling de hasta 480 velas) todavía no tienen historia
        # y quedaron rellenadas con 0 — son features basura.
        warmup = min(500, len(features_all) // 3)

        labels_por_dir = {
            "long": self._calcular_labels(data, horizonte=self.HORIZONTE, direccion="long"),
            "short": self._calcular_labels(data, horizonte=self.HORIZONTE, direccion="short"),
        }

        # ── Validar y armar datasets por dirección ──
        datasets: dict = {}
        for nombre, labels in labels_por_dir.items():
            mascara = labels.notna()
            mascara.iloc[:warmup] = False
            feats = features_all[mascara]
            y = labels[mascara].values.astype(int)

            if len(feats) < 50:
                return {
                    "error": f"Solo {len(feats)} muestras válidas para {nombre.upper()} "
                    f"(se necesitan 50+). Descargá más historia."
                }
            if len(np.unique(y)) < 2:
                return {
                    "error": f"Labels {nombre.upper()} con una sola clase — "
                    f"probá con más historia u otro horizonte."
                }
            datasets[nombre] = (feats, y)

        # ── Walk-forward validation (métricas honestas) ──
        cv_long = self._validacion_walk_forward(*datasets["long"])
        cv_short = self._validacion_walk_forward(*datasets["short"])

        # ── Scaler final: compartido, ajustado post warm-up ──
        self.scaler = StandardScaler()
        self.scaler.fit(features_all.iloc[warmup:])

        # ── Entrenar ensembles finales con todos los datos ──
        feats_long, y_long = datasets["long"]
        feats_short, y_short = datasets["short"]
        self.modelo_long = self._entrenar_ensemble(
            self.scaler.transform(feats_long), y_long
        )
        self.modelo_short = self._entrenar_ensemble(
            self.scaler.transform(feats_short), y_short
        )

        # ── Feature importance (del GBM base del modelo LONG) ──
        gbm_base = self.modelo_long["gbm"]
        if hasattr(gbm_base, "estimator"):
            gbm_base = gbm_base.estimator
        if hasattr(gbm_base, "feature_importances_"):
            importances = gbm_base.feature_importances_
        else:
            importances = np.ones(len(self.FEATURE_NAMES)) / len(self.FEATURE_NAMES)

        top_indices = np.argsort(importances)[-5:][::-1]
        top_features = [
            (self.FEATURE_NAMES[i], float(importances[i]))
            for i in top_indices
        ]

        # Distribución de clases (modelo LONG)
        unique, counts = np.unique(y_long, return_counts=True)
        distribucion = dict(zip([int(u) for u in unique], [int(c) for c in counts]))

        # Muestras descartadas (sin tocar barrera dentro del horizonte)
        descartados = int(labels_por_dir["long"].isna().sum())

        self.metricas = {
            "accuracy_cv_gbm": cv_long["accuracy_cv_gbm"],
            "accuracy_cv_rf": cv_long["accuracy_cv_rf"],
            "accuracy_cv_ensemble": cv_long["accuracy_cv_ensemble"],
            "accuracy_cv_short": cv_short["accuracy_cv_ensemble"],
            # Precisión clase 1: la métrica que importa con clases
            # desbalanceadas (de las señales emitidas, cuántas acertaron)
            "precision_cv_long": cv_long["precision_cv"],
            "precision_cv_short": cv_short["precision_cv"],
            # Para compatibilidad con la UI existente
            "accuracy_train": float(np.mean([m["accuracy_cv_ensemble"] for m in (cv_long, cv_short)])),
            "accuracy_cv": cv_long["accuracy_cv_ensemble"],
            "muestras": int(len(y_long)),
            "muestras_short": int(len(y_short)),
            "muestras_descartadas": descartados,
            "top_features": top_features,
            "distribucion": distribucion,
            "n_features": len(self.FEATURE_NAMES),
            "horizonte": self.HORIZONTE,
            "umbral_operacion": self.UMBRAL_COMPRA,
            "adx_minimo": self.ADX_MINIMO,
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

        self.entrenado = True
        self._guardar_modelo()

        return self.metricas

    # ─────────────────────────────────────────────────────
    # Predicción con ensemble y filtros
    # ─────────────────────────────────────────────────────
    def predecir(self, df: pd.DataFrame,
                 posicion_abierta: bool = False,
                 precio_entrada: Optional[float] = None,
                 tipo_posicion: Optional[str] = None) -> PrediccionIA:
        """
        Genera una predicción usando el ensemble con filtros
        de calidad de mercado y cooldown.

        Args:
            df: DataFrame OHLCV reciente (al menos 60 filas)
            posicion_abierta: si hay posición abierta
            precio_entrada: precio de entrada de la posición
            tipo_posicion: "LONG" o "SHORT" si hay posición abierta

        Returns:
            PrediccionIA con la acción sugerida
        """
        if not self.entrenado or not self.modelo_long or not self.modelo_short or self.scaler is None:
            return PrediccionIA(
                accion="ESPERAR",
                confianza=0,
                probabilidad_sube=0.5,
                probabilidad_baja=0.5,
                razones=["Modelo no entrenado — ejecutá el entrenamiento primero"],
                features_top=[],
            )

        # Calcular features para los datos actuales
        data = self._calcular_features(df)
        features = self._preparar_features(data)

        # Tomar la última fila (el momento actual)
        ultima = features.iloc[[-1]]
        X = self.scaler.transform(ultima)

        # ══════════════════════════════════════════════
        # Predicción de los ensembles LONG y SHORT
        # Cada modelo responde: "¿un trade en MI dirección
        # tocaría el TP antes que el SL?"
        # ══════════════════════════════════════════════

        def _prob_buena(modelo) -> float:
            """P(clase 1) = probabilidad de que el trade sea bueno."""
            probs = modelo.predict_proba(X)[0]
            por_clase = {int(c): float(p) for c, p in zip(modelo.classes_, probs)}
            return por_clase.get(1, 0.0)

        p_long_gbm = _prob_buena(self.modelo_long["gbm"])
        p_long_rf = _prob_buena(self.modelo_long["rf"])
        p_short_gbm = _prob_buena(self.modelo_short["gbm"])
        p_short_rf = _prob_buena(self.modelo_short["rf"])

        prob_sube = (p_long_gbm + p_long_rf) / 2
        prob_baja = (p_short_gbm + p_short_rf) / 2

        # ── Consenso por dirección: GBM y RF deben coincidir ──
        consenso_long = p_long_gbm > 0.5 and p_long_rf > 0.5
        consenso_short = p_short_gbm > 0.5 and p_short_rf > 0.5

        # Confianza = qué tan seguro está de su mejor predicción
        confianza = max(prob_sube, prob_baja) * 100

        # ══════════════════════════════════════════════
        # Filtros de calidad
        # ══════════════════════════════════════════════
        razones = []
        filtro_bloqueado = False

        # Feature importance para explicación
        gbm_base = self.modelo_long["gbm"]
        if hasattr(gbm_base, "estimator"):
            gbm_base = gbm_base.estimator
        if hasattr(gbm_base, "feature_importances_"):
            importances = gbm_base.feature_importances_
            top_idx = np.argsort(importances)[-3:][::-1]
            features_top = [self.FEATURE_NAMES[i] for i in top_idx]
        else:
            features_top = []

        # Valores actuales
        valores_actuales = ultima.iloc[0]
        adx_actual = float(valores_actuales.get("adx", 0))
        rsi = float(valores_actuales.get("rsi", 50))
        macd_h = float(valores_actuales.get("macd_hist", 0))
        bb_pos = float(valores_actuales.get("bb_posicion", 0.5))
        momentum = float(valores_actuales.get("momentum", 0))
        stoch_k = float(valores_actuales.get("stoch_k", 50))
        williams = float(valores_actuales.get("williams_r", -50))

        # ── Filtro 1: ADX mínimo (mercado lateral) ──
        if adx_actual < self.ADX_MINIMO:
            filtro_bloqueado = True
            razones.append(
                f"⚠️ Mercado lateral — ADX={adx_actual:.1f} < {self.ADX_MINIMO} mínimo"
            )

        # ── Filtro 2: Cooldown anti-overtrading ──
        if self.ultimo_trade_ts and not posicion_abierta:
            minutos_desde_ultimo = (datetime.now() - self.ultimo_trade_ts).total_seconds() / 60
            if minutos_desde_ultimo < self.COOLDOWN_MINUTOS:
                filtro_bloqueado = True
                restante = int(self.COOLDOWN_MINUTOS - minutos_desde_ultimo)
                razones.append(
                    f"⏳ Cooldown activo — {restante} min restantes"
                )

        # ══════════════════════════════════════════════
        # Determinar acción (consenso + umbral por dirección)
        # ══════════════════════════════════════════════
        quiere_long = prob_sube >= self.UMBRAL_COMPRA and consenso_long
        quiere_short = prob_baja >= self.UMBRAL_VENTA and consenso_short

        # ── Filtro 3: Multi-Timeframe — no operar contra la tendencia mayor ──
        tendencia_1h = float(valores_actuales.get("tendencia_1h", 0))
        tendencia_4h = float(valores_actuales.get("tendencia_4h", 0))

        if quiere_long and (tendencia_4h < -0.5 or tendencia_1h < -0.2):
            quiere_long = False
            razones.append(
                f"⚠️ LONG bloqueado contra tendencia — 1h: {tendencia_1h:+.2f}%, 4h: {tendencia_4h:+.2f}%"
            )
        if quiere_short and (tendencia_4h > 0.5 or tendencia_1h > 0.2):
            quiere_short = False
            razones.append(
                f"⚠️ SHORT bloqueado contra tendencia — 1h: {tendencia_1h:+.2f}%, 4h: {tendencia_4h:+.2f}%"
            )

        if filtro_bloqueado:
            accion = "ESPERAR"
            razones.insert(0, f"🧠 Probabilidades: long {prob_sube:.0%} / short {prob_baja:.0%}")
        elif quiere_long and quiere_short:
            # Ambos modelos entusiasmados a la vez = mercado confuso
            accion = "ESPERAR"
            razones.append(
                f"⚠️ Señales en conflicto — long {prob_sube:.0%} y short {prob_baja:.0%} "
                f"superan el umbral a la vez"
            )
        elif quiere_long:
            accion = "LONG"
            razones.append(
                f"🧠 IA predice trade LONG favorable ({prob_sube:.0%}) — "
                f"GBM: {p_long_gbm:.0%}, RF: {p_long_rf:.0%}"
            )
        elif quiere_short:
            accion = "SHORT"
            razones.append(
                f"🧠 IA predice trade SHORT favorable ({prob_baja:.0%}) — "
                f"GBM: {p_short_gbm:.0%}, RF: {p_short_rf:.0%}"
            )
        else:
            accion = "ESPERAR"
            razones.append(
                f"🧠 Sin señal sobre el umbral ({self.UMBRAL_COMPRA:.0%}) — "
                f"long {prob_sube:.0%} / short {prob_baja:.0%}"
            )

        # ── Contexto sobre indicadores clave ──
        razones.append(f"📊 ADX: {adx_actual:.1f} | Stoch: {stoch_k:.1f} | W%R: {williams:.1f}")

        if rsi < 30:
            razones.append(f"RSI en sobreventa ({rsi:.1f})")
        elif rsi > 70:
            razones.append(f"RSI en sobrecompra ({rsi:.1f})")

        if macd_h > 0:
            razones.append(f"MACD histograma positivo ({macd_h:.2f})")
        else:
            razones.append(f"MACD histograma negativo ({macd_h:.2f})")

        if bb_pos < 0.2:
            razones.append("Precio cerca de banda inferior de Bollinger")
        elif bb_pos > 0.8:
            razones.append("Precio cerca de banda superior de Bollinger")

        razones.append(f"Momentum: {momentum:+.2f}%")

        # ── Trailing Stop Loss (reemplaza SL/TP fijos) ──
        if posicion_abierta and precio_entrada and tipo_posicion:
            precio_actual = float(df["close"].iloc[-1])
            stop_loss = self.config.get("estrategia", {}).get("stop_loss_pct", 2.0)
            take_profit = self.config.get("estrategia", {}).get("take_profit_pct", 4.0)

            # Calcular cambio según dirección de la posición
            if tipo_posicion == "LONG":
                cambio = ((precio_actual - precio_entrada) / precio_entrada) * 100
                # Actualizar precio máximo para trailing stop
                if precio_actual > self.precio_maximo_posicion:
                    self.precio_maximo_posicion = precio_actual
                # Retroceso desde el máximo
                retroceso_desde_max = 0.0
                if self.precio_maximo_posicion > 0:
                    retroceso_desde_max = (
                        (self.precio_maximo_posicion - precio_actual)
                        / self.precio_maximo_posicion * 100
                    )
            else:  # SHORT
                cambio = ((precio_entrada - precio_actual) / precio_entrada) * 100
                # Para short, el "máximo" es el precio más bajo
                if self.precio_maximo_posicion == 0 or precio_actual < self.precio_maximo_posicion:
                    self.precio_maximo_posicion = precio_actual
                # Retroceso: precio subió desde el mínimo
                retroceso_desde_max = 0.0
                if self.precio_maximo_posicion > 0:
                    retroceso_desde_max = (
                        (precio_actual - self.precio_maximo_posicion)
                        / self.precio_maximo_posicion * 100
                    )

            # ── Stop Loss fijo (protección de capital) ──
            if cambio <= -stop_loss:
                accion = "CERRAR"
                confianza = 95.0
                razones.insert(0, f"⚠️ STOP LOSS alcanzado ({cambio:.2f}%)")
            # ── Trailing Stop (lock de ganancias) ──
            elif cambio >= self.trailing_activacion_pct and retroceso_desde_max >= self.trailing_stop_pct:
                accion = "CERRAR"
                confianza = 90.0
                razones.insert(0,
                    f"📈 TRAILING STOP — Ganancia: {cambio:.2f}%, "
                    f"retroceso desde máx: {retroceso_desde_max:.2f}%"
                )
            # ── Take Profit fijo como techo ──
            elif cambio >= take_profit:
                accion = "CERRAR"
                confianza = 90.0
                razones.insert(0, f"✅ TAKE PROFIT alcanzado ({cambio:.2f}%)")
            else:
                # Mostrar info del trailing
                if tipo_posicion == "LONG":
                    ganancia_max = ((self.precio_maximo_posicion - precio_entrada) / precio_entrada * 100) if self.precio_maximo_posicion > 0 else 0
                else:
                    ganancia_max = ((precio_entrada - self.precio_maximo_posicion) / precio_entrada * 100) if self.precio_maximo_posicion > 0 else 0
                razones.append(
                    f"📈 Trailing: ganancia actual {cambio:+.2f}%, "
                    f"máx {ganancia_max:.2f}%, retroceso {retroceso_desde_max:.2f}%"
                )

        # No abrir posición si ya hay una abierta
        if accion in ("LONG", "SHORT") and posicion_abierta:
            accion = "ESPERAR"
            razones.insert(0, f"Ya hay posición {tipo_posicion} abierta — manteniendo")

        # NOTA: el cooldown y el trailing NO se registran acá.
        # Predecir no tiene efectos colaterales: el bot debe llamar a
        # notificar_apertura()/notificar_cierre() cuando la orden se
        # EJECUTA de verdad (si el usuario rechaza la señal en modo
        # manual, no corresponde entrar en cooldown).

        return PrediccionIA(
            accion=accion,
            confianza=confianza,
            probabilidad_sube=prob_sube,
            probabilidad_baja=prob_baja,
            razones=razones,
            features_top=features_top,
        )

    # ─────────────────────────────────────────────────────
    # Notificaciones de ejecución (cooldown + trailing stop)
    # ─────────────────────────────────────────────────────
    def notificar_apertura(self, precio: float) -> None:
        """
        El bot llama a este método cuando una orden de apertura
        se EJECUTÓ. Activa el cooldown y resetea el trailing stop.
        """
        self.ultimo_trade_ts = datetime.now()
        self.precio_maximo_posicion = float(precio)

    def notificar_cierre(self) -> None:
        """
        El bot llama a este método cuando una posición se CERRÓ.
        Activa el cooldown y limpia el estado del trailing stop.
        """
        self.ultimo_trade_ts = datetime.now()
        self.precio_maximo_posicion = 0.0

    # ─────────────────────────────────────────────────────
    # Persistencia del modelo
    # ─────────────────────────────────────────────────────
    def _guardar_modelo(self) -> None:
        """Guarda los ensembles LONG/SHORT y el scaler a disco."""
        if self.modelo_long and self.modelo_short and self.scaler is not None:
            joblib.dump(
                {
                    "version": 3,
                    "long": self.modelo_long,
                    "short": self.modelo_short,
                    "metricas": self.metricas,
                },
                self.modelo_path,
            )
            joblib.dump(self.scaler, self.scaler_path)

    def _cargar_modelo(self) -> None:
        """Carga modelos y scaler desde disco si existen."""
        if os.path.exists(self.modelo_path) and os.path.exists(self.scaler_path):
            try:
                modelos = joblib.load(self.modelo_path)
                self.scaler = joblib.load(self.scaler_path)

                # Solo aceptamos el formato v3 (ensembles long+short).
                # Modelos viejos (un solo ensemble entrenado solo en
                # longs) quedan descartados — hay que re-entrenar.
                if isinstance(modelos, dict) and modelos.get("version") == 3:
                    self.modelo_long = modelos.get("long", {})
                    self.modelo_short = modelos.get("short", {})
                    self.metricas = modelos.get("metricas", {})
                    self.entrenado = bool(self.modelo_long and self.modelo_short)
                else:
                    self.entrenado = False
            except Exception:
                self.entrenado = False
