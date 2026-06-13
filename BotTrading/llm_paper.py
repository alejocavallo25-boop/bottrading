"""
=================================================================
  LLM_PAPER.PY — Paper trading en vivo de la estrategia con Claude
=================================================================
Corre HACIA ADELANTE (forward), sin plata real:
  • En cada vela cerrada nueva, si está sin posición, le pide a Claude
    una decisión (entrada/SL/TP) sobre el resumen numérico del mercado.
  • Si abre, espera a que el precio toque el SL o el TP (triple-barrier,
    igual que el bot) — NO vuelve a llamar al LLM mientras hay posición
    abierta, así ahorra costo (replica tu proceso: entrar, fijar niveles,
    esperar).
  • Registra CADA trade (entrada, salida, resultado, % y costo de API)
    en un CSV, e imprime estadísticas acumuladas: win rate, P&L y costo
    total de API.

Así obtenés la prueba honesta que faltaba: ¿el criterio del LLM sostiene
su acierto hacia adelante, con datos reales, y cuánto cuesta?

Uso:
    python llm_paper.py
    python llm_paper.py --intervalo 60     # cada cuántos segundos revisa
Dejalo corriendo en paralelo con el bot y comparás los resultados.
Ctrl+C para frenar (imprime el resumen final).
=================================================================
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

import ccxt
import pandas as pd
from dotenv import load_dotenv

from llm_strategy import EstrategiaLLM

load_dotenv()  # carga ANTHROPIC_API_KEY (y demás) desde el .env

REGISTRO_CSV = "operaciones_llm.csv"


def cargar_config() -> dict:
    with open("config.json", "r", encoding="utf-8") as f:
        return json.load(f)


def fetch_velas(ex, symbol, timeframe, limite=250) -> pd.DataFrame:
    """Descarga velas CERRADAS (descarta la última en formación)."""
    ohlcv = ex.fetch_ohlcv(symbol, timeframe, limit=limite + 1)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    if len(df) > 1:
        df = df.iloc[:-1].reset_index(drop=True)
    return df


def registrar(fila: dict) -> None:
    """Agrega una fila al CSV de operaciones (crea encabezado si no existe)."""
    existe = os.path.exists(REGISTRO_CSV)
    df = pd.DataFrame([fila])
    df.to_csv(REGISTRO_CSV, mode="a", header=not existe, index=False, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Paper trading en vivo con Claude")
    parser.add_argument("--intervalo", type=int, default=60,
                        help="segundos entre chequeos (default 60)")
    args = parser.parse_args()

    config = cargar_config()
    symbol = config["trading"]["symbol"]
    timeframe = config["trading"]["timeframe"]
    tipo_mercado = config.get("exchange", {}).get("tipo_mercado", "future")

    try:
        estrategia = EstrategiaLLM(config)
    except (ImportError, RuntimeError) as e:
        print(f"❌ {e}")
        sys.exit(1)

    # Datos de mercado: API pública de Binance (no usa tus keys).
    ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": tipo_mercado}})

    print("=" * 62)
    print(f"  PAPER TRADING con Claude ({estrategia.modelo})")
    print(f"  {symbol} | {timeframe} | revisa cada {args.intervalo}s")
    print(f"  Registro: {REGISTRO_CSV}")
    print("=" * 62)

    # Estado
    posicion = None          # dict con entrada/sl/tp/tipo/ts si hay posición abierta
    ultima_vela_ts = None
    n_trades = 0
    n_ganados = 0
    pnl_acum = 0.0           # en % compuesto simple (suma de % por trade)
    costo_acum = 0.0

    def stats() -> str:
        wr = (n_ganados / n_trades * 100) if n_trades else 0.0
        return (f"trades {n_trades} | win {wr:.0f}% | P&L {pnl_acum:+.2f}% | "
                f"costo API ${costo_acum:.2f}")

    try:
        while True:
            try:
                df = fetch_velas(ex, symbol, timeframe)
            except Exception as e:
                print(f"  ⚠ error obteniendo datos: {e}")
                time.sleep(args.intervalo)
                continue

            vela = df.iloc[-1]
            vela_ts = vela["timestamp"]
            hay_vela_nueva = vela_ts != ultima_vela_ts

            # ── 1. Si hay posición abierta, ver si la vela tocó SL o TP ──
            if posicion is not None and hay_vela_nueva:
                high = float(vela["high"])
                low = float(vela["low"])
                cerro = None
                if posicion["tipo"] == "LONG":
                    if low <= posicion["sl"]:
                        cerro, salida = "SL", posicion["sl"]
                    elif high >= posicion["tp"]:
                        cerro, salida = "TP", posicion["tp"]
                else:  # SHORT
                    if high >= posicion["sl"]:
                        cerro, salida = "SL", posicion["sl"]
                    elif low <= posicion["tp"]:
                        cerro, salida = "TP", posicion["tp"]

                if cerro:
                    ent = posicion["entrada"]
                    if posicion["tipo"] == "LONG":
                        pnl_pct = (salida - ent) / ent * 100
                    else:
                        pnl_pct = (ent - salida) / ent * 100
                    n_trades += 1
                    if pnl_pct > 0:
                        n_ganados += 1
                    pnl_acum += pnl_pct
                    registrar({
                        "ts_cierre": datetime.now().isoformat(timespec="seconds"),
                        "tipo": posicion["tipo"],
                        "entrada": ent, "salida": salida,
                        "sl": posicion["sl"], "tp": posicion["tp"],
                        "resultado": cerro, "pnl_pct": round(pnl_pct, 3),
                        "confianza": posicion["confianza"],
                        "costo_usd": round(posicion["costo"], 4),
                        "razon": posicion["razon"],
                    })
                    emoji = "✅" if pnl_pct > 0 else "❌"
                    print(f"  {emoji} CIERRE {posicion['tipo']} por {cerro}: "
                          f"{pnl_pct:+.2f}%  | {stats()}")
                    posicion = None

            # ── 2. Si está sin posición y hay vela nueva, pedir decisión ──
            if posicion is None and hay_vela_nueva:
                try:
                    res = estrategia.analizar(df)
                except Exception as e:
                    print(f"  ⚠ error consultando al LLM: {e}")
                    ultima_vela_ts = vela_ts
                    time.sleep(args.intervalo)
                    continue

                costo_acum += res.costo_usd
                d = res.decision
                hora = vela_ts.strftime("%m-%d %H:%M")
                if d.accion in ("LONG", "SHORT") and d.precio_entrada and d.stop_loss and d.take_profit:
                    posicion = {
                        "tipo": d.accion,
                        "entrada": float(d.precio_entrada),
                        "sl": float(d.stop_loss),
                        "tp": float(d.take_profit),
                        "confianza": d.confianza,
                        "costo": res.costo_usd,
                        "razon": d.razon,
                    }
                    print(f"  📈 [{hora}] ABRE {d.accion} @ {d.precio_entrada:.1f} "
                          f"SL {d.stop_loss:.1f} TP {d.take_profit:.1f} "
                          f"(conf {d.confianza}%, ${res.costo_usd:.3f}) — {d.razon}")
                else:
                    print(f"  ⏸ [{hora}] ESPERAR (conf {d.confianza}%, "
                          f"${res.costo_usd:.3f}) — {d.razon}")

            if hay_vela_nueva:
                ultima_vela_ts = vela_ts

            time.sleep(args.intervalo)

    except KeyboardInterrupt:
        print("\n" + "=" * 62)
        print(f"  RESUMEN FINAL: {stats()}")
        print(f"  Detalle en: {REGISTRO_CSV}")
        print("=" * 62)


if __name__ == "__main__":
    if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
