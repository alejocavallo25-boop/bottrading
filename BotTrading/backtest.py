"""
=================================================================
  BACKTEST.PY — Simulador histórico de la estrategia del bot
=================================================================
Descarga velas históricas REALES de Binance (API pública, no usa
tus keys), simula la estrategia clásica y la IA con las mismas
reglas del bot en vivo, y compara los resultados contra buy & hold.

Incluye en la simulación:
  • Comisiones taker de entrada y salida
  • SL/TP evaluados intra-vela con high/low (si la vela toca ambos,
    se asume SL primero — criterio conservador, igual que el bot)
  • Trailing stop con activación (solo modo IA, igual que en vivo)
  • Cooldown anti-overtrading de la IA
  • Filtros ADX, consenso y tendencia multi-timeframe de la IA
  • Sizing compuesto: % del equity actual por operación

La IA se simula en walk-forward: se re-entrena periódicamente con
la historia previa (--retrain, default cada ~30 días) y predice solo
el tramo siguiente — nunca ve el futuro.

NO incluye (sesgos a favor del resultado — tenerlo presente):
  • Slippage de ejecución (las órdenes llenan al precio exacto)
  • Límite de pérdida diaria

Uso:
    python backtest.py                # 6 meses, config.json actual
    python backtest.py --meses 3
    python backtest.py --sin-ia       # solo estrategia clásica
=================================================================
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import ccxt
import ta

from ai_strategy import EstrategiaIA

CACHE_DIR = "datos_historicos"
CAPITAL_INICIAL = 10_000.0


# ─────────────────────────────────────────────────────────────
# Descarga de datos históricos (con caché en disco)
# ─────────────────────────────────────────────────────────────
def descargar_historico(symbol: str, timeframe: str, meses: int) -> pd.DataFrame:
    """Descarga velas paginando hacia atrás. Cachea en CSV."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    nombre = f"{symbol.replace('/', '')}_{timeframe}_{meses}m.csv"
    ruta_cache = os.path.join(CACHE_DIR, nombre)

    # Usar caché si tiene menos de un día
    if os.path.exists(ruta_cache):
        edad_horas = (time.time() - os.path.getmtime(ruta_cache)) / 3600
        if edad_horas < 24:
            df = pd.read_csv(ruta_cache)
            df["timestamp"] = pd.to_datetime(df["timestamp"])
            print(f"  Usando caché: {ruta_cache} ({len(df)} velas)")
            return df

    ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
    ms_por_vela = ex.parse_timeframe(timeframe) * 1000
    ahora = ex.milliseconds()
    since = ahora - meses * 30 * 24 * 3600 * 1000
    total_estimado = (ahora - since) // ms_por_vela

    print(f"  Descargando ~{total_estimado} velas de {timeframe} de {symbol}...")
    todas: list = []
    while since < ahora:
        lote = ex.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
        if not lote:
            break
        todas.extend(lote)
        since = lote[-1][0] + ms_por_vela
        print(f"\r  {len(todas)} velas descargadas...", end="", flush=True)
        if len(lote) < 2:
            break
    print()

    df = pd.DataFrame(todas, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset="timestamp").reset_index(drop=True)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    df = df.iloc[:-1].reset_index(drop=True)  # descartar vela en formación
    df.to_csv(ruta_cache, index=False)
    return df


# ─────────────────────────────────────────────────────────────
# Indicadores y señales de la estrategia clásica (vectorizado)
# Réplica exacta de las reglas de strategy.py, calculada de una
# pasada sobre todo el histórico para que el backtest sea rápido.
# ─────────────────────────────────────────────────────────────
def calcular_indicadores(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    ind = config.get("indicadores", {})
    d = df.copy()
    close = d["close"]

    d["rsi"] = ta.momentum.RSIIndicator(close, window=ind.get("rsi_periodo", 14)).rsi()
    d["ema_r"] = ta.trend.EMAIndicator(close, window=ind.get("ema_rapida", 20)).ema_indicator()
    d["ema_l"] = ta.trend.EMAIndicator(close, window=ind.get("ema_lenta", 50)).ema_indicator()
    macd = ta.trend.MACD(
        close,
        window_slow=ind.get("macd_slow", 26),
        window_fast=ind.get("macd_fast", 12),
        window_sign=ind.get("macd_signal", 9),
    )
    d["macd_hist"] = macd.macd_diff()
    bb = ta.volatility.BollingerBands(
        close, window=ind.get("bollinger_periodo", 20),
        window_dev=ind.get("bollinger_std", 2.0),
    )
    d["bb_up"] = bb.bollinger_hband()
    d["bb_low"] = bb.bollinger_lband()

    # Derivados que usa strategy.py
    d["macd_subiendo"] = d["macd_hist"] > d["macd_hist"].shift(1)
    d["ema_alcista"] = d["ema_r"] > d["ema_l"]
    d["cruce_alcista"] = (~d["ema_alcista"].shift(1).fillna(False)) & d["ema_alcista"]
    d["cruce_bajista"] = (d["ema_alcista"].shift(1).fillna(False)) & (~d["ema_alcista"])
    return d


def senal_clasica(fila, config: dict) -> str:
    """Señal de entrada en una vela — espejo de strategy.generar_senal."""
    est = config.get("estrategia", {})
    rsi_compra = est.get("rsi_compra", 35)
    rsi_venta = est.get("rsi_venta", 65)

    zona_long = fila.rsi < rsi_compra or (fila.bb_low > 0 and fila.close <= fila.bb_low)
    if zona_long:
        conf = int(bool(fila.macd_subiendo)) + int(bool(fila.ema_alcista or fila.cruce_alcista))
        if conf >= 1:
            return "LONG"

    zona_short = fila.rsi > rsi_venta or (fila.bb_up > 0 and fila.close >= fila.bb_up)
    if zona_short:
        conf = int(not fila.macd_subiendo) + int(bool((not fila.ema_alcista) or fila.cruce_bajista))
        if conf >= 1:
            return "SHORT"

    return "ESPERAR"


# ─────────────────────────────────────────────────────────────
# Motor de simulación de trades
# ─────────────────────────────────────────────────────────────
def simular(df: pd.DataFrame, senales: list, config: dict,
            usar_trailing: bool, cierre_rsi: bool) -> dict:
    """
    Recorre las velas ejecutando señales y gestionando la posición
    con las mismas reglas del bot.

    Args:
        df: velas con indicadores
        senales: lista del mismo largo con "LONG"/"SHORT"/"ESPERAR"
        usar_trailing: True para el modo IA
        cierre_rsi: True para la clásica (cierra si el RSI se da vuelta)
    """
    est = config.get("estrategia", {})
    sl_pct = est.get("stop_loss_pct", 0.6) / 100
    tp_pct = est.get("take_profit_pct", 1.2) / 100
    rsi_compra = est.get("rsi_compra", 35)
    rsi_venta = est.get("rsi_venta", 65)
    fee = config.get("riesgo", {}).get("comision_taker_pct", 0.05) / 100
    pct_capital = config.get("riesgo", {}).get("max_capital_por_operacion_pct", 10) / 100
    ia_cfg = config.get("ia", {})
    trail_pct = ia_cfg.get("trailing_stop_pct", 0.5) / 100
    trail_act = ia_cfg.get("trailing_activacion_pct", 0.4) / 100

    equity = CAPITAL_INICIAL
    curva = [equity]
    trades: list[dict] = []

    pos = None  # dict con tipo, entrada, qty, extremo
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    rsi = df["rsi"].values
    fechas = df["timestamp"].values

    def cerrar(precio_salida: float, motivo: str, i: int):
        nonlocal equity, pos
        if pos["tipo"] == "LONG":
            bruto = (precio_salida - pos["entrada"]) * pos["qty"]
        else:
            bruto = (pos["entrada"] - precio_salida) * pos["qty"]
        comision = (pos["entrada"] + precio_salida) * pos["qty"] * fee
        neto = bruto - comision
        equity += neto
        trades.append({
            "fecha": fechas[i], "tipo": pos["tipo"], "motivo": motivo,
            "pnl": neto, "pnl_pct": neto / (pos["entrada"] * pos["qty"]) * 100,
        })
        pos = None

    for i in range(len(df)):
        # ── Gestión de la posición abierta ──
        if pos is not None:
            if pos["tipo"] == "LONG":
                sl_precio = pos["entrada"] * (1 - sl_pct)
                tp_precio = pos["entrada"] * (1 + tp_pct)
                # SL primero (conservador)
                if low[i] <= sl_precio:
                    cerrar(sl_precio, "SL", i)
                elif usar_trailing and pos["extremo"] > 0:
                    ganancia_max = pos["extremo"] / pos["entrada"] - 1
                    trail_precio = pos["extremo"] * (1 - trail_pct)
                    if ganancia_max >= trail_act and low[i] <= trail_precio:
                        cerrar(trail_precio, "TRAILING", i)
                    elif high[i] >= tp_precio:
                        cerrar(tp_precio, "TP", i)
                elif high[i] >= tp_precio:
                    cerrar(tp_precio, "TP", i)
                elif cierre_rsi and rsi[i] > rsi_venta:
                    cerrar(close[i], "RSI", i)
            else:  # SHORT
                sl_precio = pos["entrada"] * (1 + sl_pct)
                tp_precio = pos["entrada"] * (1 - tp_pct)
                if high[i] >= sl_precio:
                    cerrar(sl_precio, "SL", i)
                elif usar_trailing and pos["extremo"] > 0:
                    ganancia_max = 1 - pos["extremo"] / pos["entrada"]
                    trail_precio = pos["extremo"] * (1 + trail_pct)
                    if ganancia_max >= trail_act and high[i] >= trail_precio:
                        cerrar(trail_precio, "TRAILING", i)
                    elif low[i] <= tp_precio:
                        cerrar(tp_precio, "TP", i)
                elif low[i] <= tp_precio:
                    cerrar(tp_precio, "TP", i)
                elif cierre_rsi and rsi[i] < rsi_compra:
                    cerrar(close[i], "RSI", i)

            # Actualizar extremo para el trailing
            if pos is not None:
                if pos["tipo"] == "LONG":
                    pos["extremo"] = max(pos["extremo"], high[i])
                else:
                    pos["extremo"] = min(pos["extremo"], low[i])

        # ── Entrada nueva ──
        if pos is None and senales[i] in ("LONG", "SHORT"):
            monto = equity * pct_capital
            if monto > 0 and equity > 0:
                pos = {
                    "tipo": senales[i],
                    "entrada": close[i],
                    "qty": monto / close[i],
                    "extremo": close[i],
                }

        curva.append(equity)

    # Cerrar posición pendiente al final
    if pos is not None:
        cerrar(close[-1], "FIN", len(df) - 1)
        curva.append(equity)

    return {"equity_final": equity, "curva": curva, "trades": trades}


# ─────────────────────────────────────────────────────────────
# Señales de la IA (réplica de las reglas de ai_strategy.predecir)
# ─────────────────────────────────────────────────────────────
def senales_ia(df: pd.DataFrame, config: dict, idx_test_inicio: int,
               retrain_cada: int) -> list:
    """
    Walk-forward con re-entrenamiento periódico: cada `retrain_cada`
    velas se entrena un modelo fresco con la historia previa y se
    predice solo el tramo siguiente — igual que el bot en vivo, que
    se re-entrena cada pocas horas. Nunca se predice con un modelo
    que haya visto el futuro.
    """
    ia_cfg = config.get("ia", {})
    velas_entrenamiento = ia_cfg.get("velas_entrenamiento", 10000)
    umbral = ia_cfg.get("umbral_confianza", 0.55)
    adx_min = ia_cfg.get("adx_minimo", 20.0)
    # Parsear el timeframe a minutos correctamente: "1h" son 60 minutos,
    # no 1. El bug anterior (rstrip("mh") sobre "1h" → "1") hacía que el
    # cooldown en velas fuera 60x más largo de lo real, y la IA casi no
    # operaba en el backtest (≠ comportamiento en vivo).
    tf_str = config.get("trading", {}).get("timeframe", "5m").strip().lower()
    if tf_str.endswith("h"):
        tf_min = int(tf_str[:-1] or 1) * 60
    elif tf_str.endswith("d"):
        tf_min = int(tf_str[:-1] or 1) * 60 * 24
    elif tf_str.endswith("m"):
        tf_min = int(tf_str[:-1] or 1)
    else:
        tf_min = 5
    cooldown_velas = max(1, ia_cfg.get("cooldown_minutos", 10) // tf_min)

    ia = EstrategiaIA(config, modelo_path=os.path.join(CACHE_DIR, "modelo_backtest.pkl"))

    # Features de todo el histórico, una sola vez (son causales:
    # cada fila usa solo datos hacia atrás)
    data = ia._calcular_features(df)
    feats = ia._preparar_features(data)
    adx = data["adx"].fillna(0).values
    t1h = data["tendencia_1h"].fillna(0).values
    t4h = data["tendencia_4h"].fillna(0).values

    senales = ["ESPERAR"] * len(df)
    ultima_senal_idx = -10**9
    n_retrains = 0

    inicio = idx_test_inicio
    while inicio < len(df):
        fin = min(inicio + retrain_cada, len(df))

        # ── Entrenar con la historia previa al tramo ──
        df_train = df.iloc[max(0, inicio - velas_entrenamiento):inicio].reset_index(drop=True)
        ia.entrenado = False
        met = ia.entrenar(df_train)
        if "error" in met:
            print(f"  ⚠ Tramo {n_retrains + 1}: {met['error']} — se omite")
            inicio = fin
            continue
        n_retrains += 1
        print(f"  Re-entrenamiento {n_retrains}: {len(df_train)} velas — "
              f"prec. long {met['precision_cv_long']:.2f} / "
              f"short {met['precision_cv_short']:.2f}")

        # ── Predicción en batch del tramo ──
        X = ia.scaler.transform(feats.iloc[inicio:fin])

        def prob_clase1(modelo) -> np.ndarray:
            idx = list(modelo.classes_).index(1)
            return modelo.predict_proba(X)[:, idx]

        p_lg = prob_clase1(ia.modelo_long["gbm"])
        p_lr = prob_clase1(ia.modelo_long["rf"])
        p_sg = prob_clase1(ia.modelo_short["gbm"])
        p_sr = prob_clase1(ia.modelo_short["rf"])

        prob_long = (p_lg + p_lr) / 2
        prob_short = (p_sg + p_sr) / 2
        consenso_long = (p_lg > 0.5) & (p_lr > 0.5)
        consenso_short = (p_sg > 0.5) & (p_sr > 0.5)

        for k in range(fin - inicio):
            i = inicio + k
            if adx[i] < adx_min:
                continue
            if i - ultima_senal_idx < cooldown_velas:
                continue
            quiere_long = prob_long[k] >= umbral and consenso_long[k]
            quiere_short = prob_short[k] >= umbral and consenso_short[k]
            if quiere_long and (t4h[i] < -0.5 or t1h[i] < -0.2):
                quiere_long = False
            if quiere_short and (t4h[i] > 0.5 or t1h[i] > 0.2):
                quiere_short = False
            if quiere_long and quiere_short:
                continue
            if quiere_long:
                senales[i] = "LONG"
                ultima_senal_idx = i
            elif quiere_short:
                senales[i] = "SHORT"
                ultima_senal_idx = i

        inicio = fin

    return senales


# ─────────────────────────────────────────────────────────────
# Métricas y reporte
# ─────────────────────────────────────────────────────────────
def metricas(resultado: dict) -> dict:
    trades = resultado["trades"]
    curva = np.array(resultado["curva"])
    if not trades:
        return {"trades": 0}

    pnls = [t["pnl"] for t in trades]
    ganadores = [p for p in pnls if p > 0]
    perdedores = [p for p in pnls if p <= 0]

    # Drawdown máximo
    maximos = np.maximum.accumulate(curva)
    dd = (curva - maximos) / maximos
    max_dd = float(dd.min()) * 100

    # Racha perdedora más larga
    racha = peor_racha = 0
    for p in pnls:
        racha = racha + 1 if p <= 0 else 0
        peor_racha = max(peor_racha, racha)

    bruto_ganado = sum(ganadores) or 0.0
    bruto_perdido = abs(sum(perdedores)) or 0.0

    return {
        "trades": len(trades),
        "win_rate": len(ganadores) / len(trades) * 100,
        "pnl_total": resultado["equity_final"] - CAPITAL_INICIAL,
        "retorno_pct": (resultado["equity_final"] / CAPITAL_INICIAL - 1) * 100,
        "ganancia_media": np.mean(ganadores) if ganadores else 0.0,
        "perdida_media": np.mean(perdedores) if perdedores else 0.0,
        "profit_factor": bruto_ganado / bruto_perdido if bruto_perdido > 0 else float("inf"),
        "max_drawdown": max_dd,
        "peor_racha": peor_racha,
    }


def imprimir_reporte(nombre: str, m: dict) -> None:
    print(f"\n  ── {nombre} " + "─" * (50 - len(nombre)))
    if m.get("trades", 0) == 0:
        print("     Sin operaciones en el período.")
        return
    print(f"     Operaciones:      {m['trades']}")
    print(f"     Win rate:         {m['win_rate']:.1f}%")
    print(f"     Retorno:          {m['retorno_pct']:+.2f}%  (${m['pnl_total']:+,.2f})")
    print(f"     Ganancia media:   ${m['ganancia_media']:+,.2f}")
    print(f"     Pérdida media:    ${m['perdida_media']:+,.2f}")
    pf = m["profit_factor"]
    print(f"     Profit factor:    {pf:.2f}" + ("  ⚠ <1 = pierde plata" if pf < 1 else ""))
    print(f"     Max drawdown:     {m['max_drawdown']:.1f}%")
    print(f"     Peor racha:       {m['peor_racha']} pérdidas seguidas")


# ─────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest de la estrategia del bot")
    parser.add_argument("--meses", type=int, default=6, help="meses de historia (default 6)")
    parser.add_argument("--sin-ia", action="store_true", help="omitir la simulación de la IA")
    # Overrides para probar variantes SIN tocar config.json
    parser.add_argument("--symbol", type=str, default=None, help="ej: ETH/USDT")
    parser.add_argument("--timeframe", type=str, default=None, help="ej: 5m, 15m, 1h")
    parser.add_argument("--sl", type=float, default=None, help="stop loss %% (ej: 2.0)")
    parser.add_argument("--tp", type=float, default=None, help="take profit %% (ej: 4.0)")
    parser.add_argument("--umbral", type=float, default=None, help="umbral IA (ej: 0.55)")
    parser.add_argument("--retrain", type=int, default=8640,
                        help="re-entrenar la IA cada N velas (default 8640 ≈ 30 días en 5m)")
    args = parser.parse_args()

    with open("config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    # Aplicar overrides
    if args.symbol:
        config["trading"]["symbol"] = args.symbol
    if args.timeframe:
        config["trading"]["timeframe"] = args.timeframe
    if args.sl is not None:
        config["estrategia"]["stop_loss_pct"] = args.sl
    if args.tp is not None:
        config["estrategia"]["take_profit_pct"] = args.tp
    if args.umbral is not None:
        config["ia"]["umbral_confianza"] = args.umbral

    symbol = config["trading"]["symbol"]
    timeframe = config["trading"]["timeframe"]

    print(f"\n{'═' * 58}")
    print(f"  BACKTEST — {symbol} | {timeframe} | últimos {args.meses} meses")
    print(f"  SL {config['estrategia']['stop_loss_pct']}% / TP {config['estrategia']['take_profit_pct']}% "
          f"| fee {config['riesgo'].get('comision_taker_pct', 0.05)}%/lado "
          f"| {config['riesgo']['max_capital_por_operacion_pct']}% del equity por trade")
    print(f"{'═' * 58}\n")

    df = descargar_historico(symbol, timeframe, args.meses)
    if len(df) < 2000:
        print("  ❌ Muy pocas velas para un backtest serio.")
        sys.exit(1)

    df = calcular_indicadores(df, config)

    # El test arranca después del warm-up de indicadores y de dejar
    # espacio para el set de entrenamiento de la IA
    velas_train = config.get("ia", {}).get("velas_entrenamiento", 5000)
    idx_test = min(velas_train + 600, len(df) // 2)
    df_test = df.iloc[idx_test:]
    dias = (df_test["timestamp"].iloc[-1] - df_test["timestamp"].iloc[0]).days
    print(f"  Período de test: {df_test['timestamp'].iloc[0]} → "
          f"{df_test['timestamp'].iloc[-1]} ({dias} días, {len(df_test)} velas)")

    # ── Benchmark: buy & hold ──
    bh_pct = (df["close"].iloc[-1] / df["close"].iloc[idx_test] - 1) * 100

    # ── Estrategia clásica ──
    print("\n  Simulando estrategia clásica...")
    senales_c = ["ESPERAR"] * len(df)
    for i in range(idx_test, len(df)):
        senales_c[i] = senal_clasica(df.iloc[i], config)
    res_clasica = simular(df, senales_c, config, usar_trailing=False, cierre_rsi=True)

    # ── IA ──
    res_ia = None
    if not args.sin_ia:
        print("  Simulando estrategia IA (walk-forward con re-entrenamiento)...")
        senales_i = senales_ia(df, config, idx_test, retrain_cada=args.retrain)
        res_ia = simular(df, senales_i, config, usar_trailing=True, cierre_rsi=False)

    # ── Reporte ──
    print(f"\n{'═' * 58}")
    print(f"  RESULTADOS (capital inicial: ${CAPITAL_INICIAL:,.0f})")
    print(f"{'═' * 58}")
    print(f"\n  ── Buy & Hold {'─' * 37}")
    print(f"     Retorno:          {bh_pct:+.2f}%  (comprar y no tocar)")

    imprimir_reporte("Estrategia clásica", metricas(res_clasica))
    if res_ia is not None:
        imprimir_reporte("Estrategia IA", metricas(res_ia))

    print(f"\n{'═' * 58}")
    print("  Nota: sin slippage ni límite de pérdida diaria.")
    print(f"{'═' * 58}\n")


if __name__ == "__main__":
    # Forzar UTF-8 en la consola de Windows
    if sys.platform == "win32":
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    main()
