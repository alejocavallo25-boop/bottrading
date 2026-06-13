"""
=================================================================
  TENDENCIA_DIARIA.PY — Test de trend following en velas diarias
=================================================================
Mide la estrategia con más respaldo histórico para retail:
estar comprado solo cuando el precio está en tendencia alcista
(por encima de su media móvil de largo plazo) y afuera del
mercado el resto del tiempo.

Reglas medidas (BTC/USDT diario, todo el histórico disponible):
  1. Buy & Hold (referencia)
  2. SMA200: long si cierre > SMA200, en efectivo si no
  3. SMA200 long/short: long arriba, short abajo
  4. Cruce dorado: long si SMA50 > SMA200, efectivo si no

Incluye comisión de 0.1%% por cambio de posición (taker x2).
No es asesoramiento financiero: es una medición histórica.
=================================================================
"""

import sys
import numpy as np
import pandas as pd
import ccxt

FEE = 0.001  # 0.1% por cambio de posición (entrada+salida)


def descargar_diario(symbol: str = "BTC/USDT") -> pd.DataFrame:
    ex = ccxt.binance({"enableRateLimit": True})
    desde = ex.parse8601("2018-01-01T00:00:00Z")
    todas: list = []
    while True:
        lote = ex.fetch_ohlcv(symbol, "1d", since=desde, limit=1000)
        if not lote:
            break
        todas.extend(lote)
        desde = lote[-1][0] + 24 * 3600 * 1000
        if len(lote) < 1000:
            break
    df = pd.DataFrame(todas, columns=["ts", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset="ts").reset_index(drop=True)
    df["fecha"] = pd.to_datetime(df["ts"], unit="ms")
    return df.iloc[:-1]  # descartar la vela de hoy (incompleta)


def simular(close: np.ndarray, posicion: np.ndarray) -> dict:
    """
    posicion[i] ∈ {1 long, 0 efectivo, -1 short}, decidida con el
    cierre de la vela i y aplicada al retorno de la vela i+1
    (sin mirar el futuro).
    """
    retornos = np.diff(close) / close[:-1]
    pos = posicion[:-1]
    ganancia = pos * retornos
    # Comisión cada vez que cambia la posición
    cambios = np.abs(np.diff(np.concatenate([[0], pos])))
    costo = cambios * FEE
    equity = np.cumprod(1 + ganancia - costo)

    maximos = np.maximum.accumulate(equity)
    dd = ((equity - maximos) / maximos).min() * 100
    anios = len(close) / 365
    cagr = (equity[-1] ** (1 / anios) - 1) * 100 if equity[-1] > 0 else -100

    return {
        "retorno_total": (equity[-1] - 1) * 100,
        "cagr": cagr,
        "max_dd": dd,
        "cambios": int(cambios.sum()),
    }


def main() -> None:
    print("\n  Descargando histórico diario de BTC/USDT...")
    df = descargar_diario()
    close = df["close"].values
    anios = len(df) / 365
    print(f"  {len(df)} días ({anios:.1f} años): "
          f"{df['fecha'].iloc[0].date()} → {df['fecha'].iloc[-1].date()}\n")

    sma200 = df["close"].rolling(200).mean().values
    sma50 = df["close"].rolling(50).mean().values

    # Saltar el warm-up de las medias
    ini = 200
    close_t = close[ini:]
    sma200_t = sma200[ini:]
    sma50_t = sma50[ini:]

    estrategias = {
        "Buy & Hold": np.ones(len(close_t)),
        "SMA200 (long o efectivo)": (close_t > sma200_t).astype(float),
        "SMA200 long/short": np.where(close_t > sma200_t, 1.0, -1.0),
        "Cruce dorado 50/200": (sma50_t > sma200_t).astype(float),
    }

    print(f"  {'Estrategia':<28}{'Total':>10}{'Anual':>9}{'MaxDD':>9}{'Cambios':>9}")
    print("  " + "─" * 65)
    for nombre, pos in estrategias.items():
        m = simular(close_t, pos)
        print(f"  {nombre:<28}{m['retorno_total']:>+9.0f}%{m['cagr']:>+8.1f}%"
              f"{m['max_dd']:>8.1f}%{m['cambios']:>9}")
    print()


if __name__ == "__main__":
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
