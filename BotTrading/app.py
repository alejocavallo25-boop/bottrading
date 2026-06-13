"""
=================================================================
  APP.PY — Servidor web del bot de trading
=================================================================
Expone el bot como una aplicación web con:
  • Dashboard visual en el navegador
  • API REST para control del bot
  • WebSocket para actualizaciones en tiempo real
  • Apertura automática del navegador al iniciar
=================================================================
"""

import json
import os
import sys
import time
import threading
import webbrowser
from datetime import datetime
from typing import Optional

import ccxt
import pandas as pd
from dotenv import load_dotenv
from flask import Flask, render_template, jsonify, request as flask_request
from flask_socketio import SocketIO

from strategy import Estrategia
from risk import GestorRiesgo
from ai_strategy import EstrategiaIA

# ── Cargar variables de entorno ──
load_dotenv()

# ── Crear la aplicación Flask ──
app = Flask(__name__, template_folder="templates", static_folder="static")
# Clave aleatoria por sesión: el dashboard es local, no necesita
# sesiones persistentes, y así no queda una clave fija en el código
app.config["SECRET_KEY"] = os.urandom(24).hex()
socketio = SocketIO(app, cors_allowed_origins="*")


class BotTradingWeb:
    """
    Versión web del bot de trading.
    Mantiene la misma lógica de strategy.py y risk.py,
    pero expone los datos via API en lugar de consola.
    """

    def __init__(self, config_path: str = "config.json"):
        # ── Cargar configuración ──
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = json.load(f)

        # ── Estado del bot ──
        self.activo: bool = False
        self.pausado: bool = False
        self.modo: str = "manual"
        self.conectado: bool = False

        # ── Estado de posición ──
        self.posicion_abierta: bool = False
        self.tipo_posicion: Optional[str] = None
        self.precio_entrada: Optional[float] = None
        self.cantidad_posicion: float = 0.0

        # ── Datos actuales ──
        self.ultima_senal: Optional[dict] = None
        self.precio_actual: float = 0.0
        self.balance: Optional[dict] = None
        self.historial_precios: list[dict] = []
        self.log_mensajes: list[dict] = []

        # ── Componentes ──
        self.exchange: Optional[ccxt.Exchange] = None
        self.estrategia = Estrategia(self.config)
        self.estrategia_ia = EstrategiaIA(self.config)
        self.gestor_riesgo = GestorRiesgo(self.config)

        # ── Modo IA ──
        self.usar_ia: bool = False
        self.ia_metricas: dict = {}

        # ── Modo LLM (Claude) ──
        # Motor alternativo: en vez del modelo ML, le pide a Claude una
        # decisión sobre un resumen numérico del mercado. Se inicializa
        # lazy (al activarlo) para no exigir la API key al arrancar.
        self.usar_llm: bool = False
        self.estrategia_llm = None
        self._llm_ultima_vela = None      # timestamp de la última vela consultada
        self._llm_decision = None         # última decisión devuelta por Claude
        self._llm_costo_acum: float = 0.0  # costo de API acumulado (USD)

        # ── Config de trading ──
        trading = self.config.get("trading", {})
        self.symbol: str = trading.get("symbol", "BTC/USDT")
        self.timeframe: str = trading.get("timeframe", "15m")
        self.intervalo_seg: int = trading.get("intervalo_analisis_segundos", 30)

        # ── Thread del bot ──
        self._hilo_bot: Optional[threading.Thread] = None
        self._lock = threading.Lock()

    # ─────────────────────────────────────────────────────
    # Log de mensajes (se muestran en la UI)
    # ─────────────────────────────────────────────────────
    def _log(self, mensaje: str, tipo: str = "info") -> None:
        """Agrega un mensaje al log visible en el dashboard."""
        entrada = {
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "mensaje": mensaje,
            "tipo": tipo,  # info, success, warning, error, trade
        }
        self.log_mensajes.append(entrada)
        # Mantener máximo 50 mensajes
        if len(self.log_mensajes) > 50:
            self.log_mensajes = self.log_mensajes[-50:]
        # Emitir por WebSocket
        socketio.emit("log", entrada)

    # ─────────────────────────────────────────────────────
    # Conexión al exchange
    # ─────────────────────────────────────────────────────
    def conectar_exchange(self) -> bool:
        """Conecta a Binance (testnet o producción)."""
        exchange_config = self.config.get("exchange", {})
        api_key = os.getenv(exchange_config.get("api_key_env", "BINANCE_API_KEY"))
        api_secret = os.getenv(exchange_config.get("api_secret_env", "BINANCE_API_SECRET"))
        usar_testnet = exchange_config.get("testnet", True)
        tipo_mercado = exchange_config.get("tipo_mercado", "future")
        apalancamiento = exchange_config.get("apalancamiento", 1)

        if not api_key or not api_secret:
            self._log("API keys no configuradas. Editá el archivo .env", "error")
            return False

        try:
            self.exchange = ccxt.binance({
                "apiKey": api_key,
                "secret": api_secret,
                "enableRateLimit": True,
                "options": {
                    "defaultType": tipo_mercado,
                    "adjustForTimeDifference": True,
                    "recvWindow": 60000,
                },
            })

            if usar_testnet:
                # Binance dio de baja el testnet clásico de futuros; el
                # reemplazo oficial es el "demo trading". Las API keys
                # se generan en https://demo.binance.com (las del
                # testnet viejo NO sirven acá).
                self.exchange.enable_demo_trading(True)

            self.exchange.load_markets()

            if self.symbol not in self.exchange.markets:
                self._log(f"El par {self.symbol} no está disponible", "error")
                return False

            if tipo_mercado == "future":
                try:
                    self.exchange.set_leverage(apalancamiento, self.symbol)
                    self._log(f"Apalancamiento configurado: {apalancamiento}x", "info")
                except Exception as e:
                    self._log(f"No se pudo configurar apalancamiento: {e}", "warning")

            self.conectado = True
            modo = "DEMO TRADING" if usar_testnet else "PRODUCCIÓN"
            mercado_txt = "FUTUROS" if tipo_mercado == "future" else "SPOT"
            self._log(f"Conectado a Binance {mercado_txt} ({modo})", "success")
            self._actualizar_balance()

            # Recuperar posición abierta de una sesión anterior
            if tipo_mercado == "future":
                self._recuperar_posicion()

            return True

        except ccxt.AuthenticationError:
            self._log("Error de autenticación. Verificá tus API keys.", "error")
            return False
        except Exception as e:
            self._log(f"Error de conexión: {e}", "error")
            return False

    # ─────────────────────────────────────────────────────
    # Datos de mercado
    # ─────────────────────────────────────────────────────
    def _actualizar_balance(self) -> None:
        """Actualiza el balance de la cuenta."""
        if not self.exchange:
            return
        try:
            balance = self.exchange.fetch_balance()
            moneda_quote = self.symbol.split("/")[1]
            moneda_base = self.symbol.split("/")[0]
            self.balance = {
                "quote_total": balance.get(moneda_quote, {}).get("total", 0.0) or 0.0,
                "quote_libre": balance.get(moneda_quote, {}).get("free", 0.0) or 0.0,
                "base_total": balance.get(moneda_base, {}).get("total", 0.0) or 0.0,
                "base_libre": balance.get(moneda_base, {}).get("free", 0.0) or 0.0,
                "moneda_quote": moneda_quote,
                "moneda_base": moneda_base,
            }
        except Exception as e:
            self._log(f"Error obteniendo balance: {e}", "error")

    def obtener_datos_ohlcv(self, limite: int = 100) -> Optional[pd.DataFrame]:
        """
        Descarga velas OHLCV CERRADAS del par configurado.

        La última vela del exchange está en formación y hace que las
        señales "aparezcan y desaparezcan" (repaint), así que se descarta.
        """
        if not self.exchange:
            return None
        try:
            ohlcv = self.exchange.fetch_ohlcv(self.symbol, self.timeframe, limit=limite + 1)
            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            if len(df) > 1:
                df = df.iloc[:-1].reset_index(drop=True)
            return df
        except Exception as e:
            self._log(f"Error obteniendo datos: {e}", "error")
            return None

    def obtener_datos_historicos(self, n_velas: int = 3000) -> Optional[pd.DataFrame]:
        """
        Descarga un histórico largo paginando hacia atrás con `since`
        (el exchange limita cada request a ~1000-1500 velas).

        Usa SIEMPRE el timeframe de trading: entrenar la IA con velas
        de otro timeframe produce un modelo que opera sobre datos que
        no se parecen a los que vio al entrenar.
        """
        if not self.exchange:
            return None
        try:
            ms_por_vela = self.exchange.parse_timeframe(self.timeframe) * 1000
            ahora = self.exchange.milliseconds()
            since = ahora - n_velas * ms_por_vela

            todas: list = []
            while since < ahora and len(todas) < n_velas:
                lote = self.exchange.fetch_ohlcv(
                    self.symbol, self.timeframe, since=since, limit=1000
                )
                if not lote:
                    break
                todas.extend(lote)
                # Continuar desde la vela siguiente a la última recibida
                since = lote[-1][0] + ms_por_vela
                if len(lote) < 2:
                    break

            if not todas:
                return None

            df = pd.DataFrame(todas, columns=["timestamp", "open", "high", "low", "close", "volume"])
            # Eliminar duplicados de los bordes de página y la vela en formación
            df = df.drop_duplicates(subset="timestamp").reset_index(drop=True)
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            if len(df) > 1:
                df = df.iloc[:-1].reset_index(drop=True)
            return df
        except Exception as e:
            self._log(f"Error descargando histórico: {e}", "error")
            return None

    # ─────────────────────────────────────────────────────
    # Protección en el exchange y sincronización de posición
    # ─────────────────────────────────────────────────────
    def _recuperar_posicion(self) -> None:
        """
        Reconstruye el estado interno desde las posiciones abiertas en
        el exchange. Sin esto, un reinicio del bot deja la posición
        huérfana (el exchange la mantiene, el bot la olvida).
        """
        if not self.exchange:
            return
        try:
            posiciones = self.exchange.fetch_positions([self.symbol])
            for pos in posiciones:
                contratos = float(pos.get("contracts") or 0)
                if contratos > 0:
                    lado = (pos.get("side") or "").lower()
                    with self._lock:
                        self.posicion_abierta = True
                        self.tipo_posicion = "LONG" if lado == "long" else "SHORT"
                        self.precio_entrada = float(pos.get("entryPrice") or 0) or None
                        self.cantidad_posicion = contratos
                    self._log(
                        f"⚠ Posición {self.tipo_posicion} recuperada del exchange: "
                        f"{contratos:.6f} @ ${self.precio_entrada or 0:,.2f}",
                        "warning",
                    )
                    return
        except Exception as e:
            self._log(f"No se pudieron consultar posiciones: {e}", "warning")

    def _colocar_ordenes_proteccion(self, tipo: str, cantidad: float, precio_entrada: float) -> None:
        """
        Coloca SL y TP REALES en el exchange (reduce-only). La posición
        queda protegida aunque el bot se cuelgue o se corte internet.
        """
        if not self.exchange:
            return
        est = self.config.get("estrategia", {})
        sl_pct = est.get("stop_loss_pct", 2.0)
        tp_pct = est.get("take_profit_pct", 4.0)

        if tipo == "LONG":
            lado_cierre = "sell"
            sl_precio = precio_entrada * (1 - sl_pct / 100)
            tp_precio = precio_entrada * (1 + tp_pct / 100)
        else:  # SHORT
            lado_cierre = "buy"
            sl_precio = precio_entrada * (1 + sl_pct / 100)
            tp_precio = precio_entrada * (1 - tp_pct / 100)

        try:
            self.exchange.create_order(
                self.symbol, "STOP_MARKET", lado_cierre, cantidad, None,
                {"stopPrice": self.exchange.price_to_precision(self.symbol, sl_precio),
                 "reduceOnly": True},
            )
            self.exchange.create_order(
                self.symbol, "TAKE_PROFIT_MARKET", lado_cierre, cantidad, None,
                {"stopPrice": self.exchange.price_to_precision(self.symbol, tp_precio),
                 "reduceOnly": True},
            )
            self._log(
                f"🛡 Protección en exchange — SL: ${sl_precio:,.2f} | TP: ${tp_precio:,.2f}",
                "info",
            )
        except Exception as e:
            self._log(
                f"No se pudieron colocar SL/TP en el exchange ({e}) — "
                f"el bot seguirá vigilando por software",
                "warning",
            )

    def _cancelar_ordenes_proteccion(self) -> None:
        """Cancela las órdenes SL/TP pendientes antes de un cierre manual."""
        if not self.exchange:
            return
        try:
            self.exchange.cancel_all_orders(self.symbol)
        except Exception:
            pass  # Sin órdenes pendientes no es un error

    def _sincronizar_posicion(self) -> None:
        """
        Detecta si el SL/TP del exchange cerró la posición entre ciclos
        y actualiza el estado interno, el log y el cooldown de la IA.
        """
        if not self.exchange or not self.posicion_abierta:
            return
        try:
            posiciones = self.exchange.fetch_positions([self.symbol])
            sigue_abierta = any(
                float(p.get("contracts") or 0) > 0 for p in posiciones
            )
            if not sigue_abierta:
                ticker = self.exchange.fetch_ticker(self.symbol)
                precio_aprox = float(ticker.get("last") or 0)
                pnl = None
                if self.precio_entrada and precio_aprox:
                    if self.tipo_posicion == "LONG":
                        pnl = (precio_aprox - self.precio_entrada) * self.cantidad_posicion
                    else:
                        pnl = (self.precio_entrada - precio_aprox) * self.cantidad_posicion
                    fee_pct = self.config.get("riesgo", {}).get("comision_taker_pct", 0.05)
                    pnl -= (self.precio_entrada + precio_aprox) * self.cantidad_posicion * (fee_pct / 100)

                self.gestor_riesgo.registrar_operacion(
                    f"CERRAR_{self.tipo_posicion}", self.symbol, precio_aprox,
                    self.cantidad_posicion, "SL/TP ejecutado por el exchange", pnl=pnl,
                )
                pnl_txt = f"${pnl:+.2f}" if pnl is not None else "N/D"
                self._log(
                    f"⚡ El exchange cerró la posición {self.tipo_posicion} (SL/TP) — "
                    f"P&L aprox: {pnl_txt}",
                    "trade",
                )
                self._cancelar_ordenes_proteccion()
                self.estrategia_ia.notificar_cierre()
                with self._lock:
                    self.posicion_abierta = False
                    self.tipo_posicion = None
                    self.precio_entrada = None
                    self.cantidad_posicion = 0.0
                self._actualizar_balance()
        except Exception:
            pass  # Error de red transitorio: reintentará el próximo ciclo

    # ─────────────────────────────────────────────────────
    # Ejecución de órdenes
    # ─────────────────────────────────────────────────────
    def ejecutar_long(self, motivo: str, confianza: Optional[float] = None) -> bool:
        """Ejecuta una orden de compra (LONG)."""
        if not self.exchange or not self.balance:
            return False

        capital = self.balance["quote_libre"]
        ticker = self.exchange.fetch_ticker(self.symbol)
        precio = ticker["last"]
        cantidad = self.gestor_riesgo.calcular_tamano_posicion(capital, precio, confianza)

        valida, mensaje = self.gestor_riesgo.validar_orden("LONG", cantidad, precio, capital)
        if not valida:
            self._log(mensaje, "error")
            return False

        try:
            orden = self.exchange.create_market_buy_order(self.symbol, cantidad)
            # "average"/"filled" pueden venir en None recién creada la orden
            precio_ej = orden.get("average") or precio
            cantidad_ej = orden.get("filled") or cantidad

            with self._lock:
                self.posicion_abierta = True
                self.tipo_posicion = "LONG"
                self.precio_entrada = precio_ej
                self.cantidad_posicion = cantidad_ej

            self.gestor_riesgo.registrar_operacion(
                "LONG", self.symbol, precio_ej, cantidad_ej, motivo
            )
            # Cooldown y trailing arrancan recién cuando la orden se ejecuta
            self.estrategia_ia.notificar_apertura(precio_ej)
            self._colocar_ordenes_proteccion("LONG", cantidad_ej, precio_ej)
            self._actualizar_balance()
            self._log(
                f"LONG ejecutado: {cantidad_ej:.6f} {self.balance['moneda_base']} @ ${precio_ej:,.2f}",
                "trade",
            )
            socketio.emit("trade", {"tipo": "LONG", "precio": precio_ej, "cantidad": cantidad_ej})
            return True

        except ccxt.InsufficientFunds:
            self._log("Fondos insuficientes para abrir LONG", "error")
            return False
        except Exception as e:
            self._log(f"Error ejecutando LONG: {e}", "error")
            return False

    def ejecutar_short(self, motivo: str, confianza: Optional[float] = None) -> bool:
        """Ejecuta una orden de venta en corto (SHORT)."""
        if not self.exchange or not self.balance:
            return False

        capital = self.balance["quote_libre"]
        ticker = self.exchange.fetch_ticker(self.symbol)
        precio = ticker["last"]
        cantidad = self.gestor_riesgo.calcular_tamano_posicion(capital, precio, confianza)

        valida, mensaje = self.gestor_riesgo.validar_orden("SHORT", cantidad, precio, capital)
        if not valida:
            self._log(mensaje, "error")
            return False

        try:
            orden = self.exchange.create_market_sell_order(self.symbol, cantidad)
            precio_ej = orden.get("average") or precio
            cantidad_ej = orden.get("filled") or cantidad

            with self._lock:
                self.posicion_abierta = True
                self.tipo_posicion = "SHORT"
                self.precio_entrada = precio_ej
                self.cantidad_posicion = cantidad_ej

            self.gestor_riesgo.registrar_operacion(
                "SHORT", self.symbol, precio_ej, cantidad_ej, motivo
            )
            self.estrategia_ia.notificar_apertura(precio_ej)
            self._colocar_ordenes_proteccion("SHORT", cantidad_ej, precio_ej)
            self._actualizar_balance()
            self._log(
                f"SHORT ejecutado: {cantidad_ej:.6f} {self.balance['moneda_base']} @ ${precio_ej:,.2f}",
                "trade",
            )
            socketio.emit("trade", {"tipo": "SHORT", "precio": precio_ej, "cantidad": cantidad_ej})
            return True

        except ccxt.InsufficientFunds:
            self._log("Fondos insuficientes para abrir SHORT", "error")
            return False
        except Exception as e:
            self._log(f"Error ejecutando SHORT: {e}", "error")
            return False

    def cerrar_posicion(self, motivo: str) -> bool:
        """Cierra la posición abierta."""
        if not self.exchange:
            return False

        # Si el bot cree que no hay posición, puede estar desincronizado del
        # exchange (típico tras reiniciar). Re-consultamos al exchange: si
        # allá hay una posición real, la recuperamos y la cerramos igual.
        if not self.posicion_abierta:
            self._recuperar_posicion()
            if not self.posicion_abierta:
                self._log(
                    "No hay posición abierta para cerrar (ni registrada en el bot "
                    "ni encontrada en el exchange).", "warning"
                )
                return False
            self._log("Posición encontrada en el exchange — cerrando...", "info")

        try:
            # Cancelar SL/TP pendientes para no dejar órdenes huérfanas
            self._cancelar_ordenes_proteccion()

            if self.tipo_posicion == "LONG":
                orden = self.exchange.create_market_sell_order(self.symbol, self.cantidad_posicion)
            else:
                orden = self.exchange.create_market_buy_order(self.symbol, self.cantidad_posicion)

            ticker_precio = 0.0
            try:
                ticker_precio = float(self.exchange.fetch_ticker(self.symbol).get("last") or 0)
            except Exception:
                pass
            precio_ej = orden.get("average") or ticker_precio
            cantidad_ej = orden.get("filled") or self.cantidad_posicion

            pnl = None
            if self.precio_entrada:
                if self.tipo_posicion == "LONG":
                    pnl = (precio_ej - self.precio_entrada) * cantidad_ej
                else:
                    pnl = (self.precio_entrada - precio_ej) * cantidad_ej
                # Descontar comisiones taker (entrada + salida) — en
                # scalping son una parte grande del resultado real
                fee_pct = self.config.get("riesgo", {}).get("comision_taker_pct", 0.05)
                pnl -= (self.precio_entrada + precio_ej) * cantidad_ej * (fee_pct / 100)

            tipo_cierre = f"CERRAR_{self.tipo_posicion}"
            self.gestor_riesgo.registrar_operacion(
                tipo_cierre, self.symbol, precio_ej, cantidad_ej, motivo, pnl=pnl
            )

            with self._lock:
                pos_cerrada = self.tipo_posicion
                self.posicion_abierta = False
                self.tipo_posicion = None
                self.precio_entrada = None
                self.cantidad_posicion = 0.0

            self.estrategia_ia.notificar_cierre()
            self._actualizar_balance()
            pnl_txt = f"${pnl:+.2f}" if pnl is not None else ""
            self._log(f"{pos_cerrada} cerrado: {cantidad_ej:.6f} @ ${precio_ej:,.2f} {pnl_txt}", "trade")
            socketio.emit("trade", {"tipo": "CERRAR", "precio": precio_ej, "cantidad": cantidad_ej, "pnl": pnl})
            return True

        except Exception as e:
            self._log(f"Error cerrando posición: {e}", "error")
            return False

    # ─────────────────────────────────────────────────────
    # Ciclo de análisis
    # ─────────────────────────────────────────────────────
    def ciclo_analisis(self) -> Optional[dict]:
        """Ejecuta un ciclo de análisis y devuelve el estado."""
        if not self.conectado:
            return None

        # ¿El SL/TP del exchange cerró la posición entre ciclos?
        self._sincronizar_posicion()

        self._actualizar_balance()
        if self.balance:
            self.gestor_riesgo.verificar_nuevo_dia(self.balance["quote_total"])

        if self.gestor_riesgo.verificar_limite_perdida():
            self._log("LÍMITE DE PÉRDIDA DIARIA ALCANZADO — Bot detenido", "error")
            self.activo = False
            return None

        # Descargar más datos para IA: las features multi-timeframe
        # resamplean a TFs superiores (hasta 16x), y la EMA de 50 sobre
        # ese TF necesita mucha historia para "calentar" igual que en el
        # entrenamiento. 1500 (máx por request en futuros) evita que la
        # última vela quede a medio calentar y desalinee vivo vs train.
        limite_datos = 1500 if (self.usar_ia or self.usar_llm) else 100
        df = self.obtener_datos_ohlcv(limite=limite_datos)
        if df is None or df.empty:
            self._log("No se pudieron obtener datos de mercado", "error")
            return None

        # Siempre calculamos indicadores clásicos para mostrar
        senal = self.estrategia.generar_senal(
            df, self.posicion_abierta, self.precio_entrada, self.tipo_posicion
        )
        ind = senal.indicadores

        # Precio EN VIVO del ticker para mostrar y calcular P&L.
        # Los indicadores y señales siguen usando velas cerradas
        # (ind.precio es el cierre de la última vela cerrada y solo
        # cambia cada 15 min — por eso no sirve para el dashboard).
        try:
            ticker = self.exchange.fetch_ticker(self.symbol)
            self.precio_actual = float(ticker.get("last") or ind.precio)
        except Exception:
            self.precio_actual = ind.precio

        # ── Si IA está activa, usar predicción ML ──
        tipo_senal = senal.tipo
        confianza_senal = senal.confianza
        razones_senal = senal.razones
        fuente = "indicadores"

        if self.usar_llm and self.estrategia_llm is not None:
            # ── Motor Claude (LLM) ──
            # Consultamos a Claude UNA vez por vela cerrada (no en cada
            # ciclo de 60s). Si NO hay posición → pedimos decisión de
            # entrada. Si HAY posición y la gestión está activada → le
            # pedimos gestionar (MANTENER o CERRAR antes del SL/TP), por
            # si la estrategia cambia sobre la marcha.
            vela_ts = df["timestamp"].iloc[-1]
            es_vela_nueva = vela_ts != self._llm_ultima_vela
            gestionar_abiertas = self.config.get("llm", {}).get("gestionar_abiertas", True)
            fuente = "llm"
            accion_fresca = None

            if es_vela_nueva and self.posicion_abierta and gestionar_abiertas:
                # ── Gestión de la posición abierta ──
                try:
                    pnl = 0.0
                    if self.precio_entrada and self.tipo_posicion:
                        if self.tipo_posicion == "LONG":
                            pnl = (self.precio_actual - self.precio_entrada) / self.precio_entrada * 100
                        else:
                            pnl = (self.precio_entrada - self.precio_actual) / self.precio_entrada * 100
                    res = self.estrategia_llm.gestionar(
                        df, self.tipo_posicion, self.precio_entrada,
                        self.precio_actual, pnl,
                    )
                    self._llm_ultima_vela = vela_ts
                    self._llm_costo_acum += res.costo_usd
                    g = res.decision
                    self._log(
                        f"🤖 Claude gestiona {self.tipo_posicion}: {g.accion} "
                        f"({g.confianza}%) — {g.razon[:80]} [${res.costo_usd:.3f}]",
                        "info",
                    )
                    if g.accion == "CERRAR":
                        accion_fresca = "CERRAR"
                        confianza_senal = float(g.confianza)
                        razones_senal = [f"🤖 Claude cierra: {g.razon}"]
                except Exception as e:
                    self._log(f"Error gestionando con Claude: {e}", "error")

            elif es_vela_nueva and not self.posicion_abierta:
                # ── Decisión de entrada ──
                try:
                    res = self.estrategia_llm.analizar(df)
                    self._llm_ultima_vela = vela_ts
                    self._llm_decision = res.decision
                    self._llm_costo_acum += res.costo_usd
                    d = res.decision
                    self._log(
                        f"🤖 Claude: {d.accion} ({d.confianza}%) "
                        f"— {d.razon[:90]} [${res.costo_usd:.3f}]",
                        "info",
                    )
                    if d.accion in ("LONG", "SHORT"):
                        accion_fresca = d.accion
                        confianza_senal = float(d.confianza)
                        razones_senal = [f"🤖 Claude: {d.razon}"]
                except Exception as e:
                    self._log(f"Error consultando a Claude: {e}", "error")

            if accion_fresca is not None:
                tipo_senal = accion_fresca   # acción fresca de esta vela
            else:
                tipo_senal = "ESPERAR"
                confianza_senal = 0.0
                if self.posicion_abierta:
                    razones_senal = [f"🤖 Claude mantiene la posición {self.tipo_posicion}"]
                elif self._llm_decision is not None:
                    razones_senal = [
                        f"🤖 Última decisión de Claude: {self._llm_decision.accion} "
                        f"— {self._llm_decision.razon}"
                    ]
                else:
                    razones_senal = ["🤖 Esperando cierre de vela para consultar a Claude"]
        elif self.usar_ia and self.estrategia_ia.entrenado:
            pred = self.estrategia_ia.predecir(
                df, self.posicion_abierta, self.precio_entrada, self.tipo_posicion
            )
            tipo_senal = pred.accion
            confianza_senal = pred.confianza
            razones_senal = pred.razones
            fuente = "ia"

        # Guardar historial de precios para el gráfico (precio en vivo)
        self.historial_precios.append({
            "timestamp": datetime.now().strftime("%H:%M:%S"),
            "precio": self.precio_actual,
            "bb_upper": ind.bb_upper,
            "bb_lower": ind.bb_lower,
            "ema_rapida": ind.ema_rapida,
            "ema_lenta": ind.ema_lenta,
        })
        if len(self.historial_precios) > 60:
            self.historial_precios = self.historial_precios[-60:]

        # Convertir señal a diccionario para la UI
        # El P&L se calcula con el precio en vivo, no con la vela cerrada
        pnl_posicion = 0.0
        if self.posicion_abierta and self.precio_entrada and self.tipo_posicion:
            if self.tipo_posicion == "LONG":
                pnl_posicion = ((self.precio_actual - self.precio_entrada) / self.precio_entrada) * 100
            else:
                pnl_posicion = ((self.precio_entrada - self.precio_actual) / self.precio_entrada) * 100

        self.ultima_senal = {
            "tipo": tipo_senal,
            "confianza": float(confianza_senal),
            "razones": razones_senal,
            "fuente": fuente,
            "indicadores": {
                "precio": float(ind.precio),
                "rsi": float(ind.rsi),
                "ema_rapida": float(ind.ema_rapida),
                "ema_lenta": float(ind.ema_lenta),
                "macd_linea": float(ind.macd_linea),
                "macd_signal": float(ind.macd_signal),
                "macd_histograma": float(ind.macd_histograma),
                "bb_upper": float(ind.bb_upper),
                "bb_middle": float(ind.bb_middle),
                "bb_lower": float(ind.bb_lower),
                "ema_cruce_alcista": bool(ind.ema_cruce_alcista),
            },
            "posicion": {
                "abierta": bool(self.posicion_abierta),
                "tipo": self.tipo_posicion,
                "precio_entrada": float(self.precio_entrada) if self.precio_entrada else None,
                "cantidad": float(self.cantidad_posicion),
                "pnl_pct": float(pnl_posicion),
            },
        }

        # En modo automático, ejecutar directamente
        if self.modo == "automatico" and not self.pausado:
            motivo = " | ".join(razones_senal[:2])
            if tipo_senal == "LONG" and not self.posicion_abierta:
                prefijo = "🧠 IA" if fuente == "ia" else "📊 Auto"
                self._log(f"{prefijo} — abriendo LONG...", "warning")
                self.ejecutar_long(motivo, confianza=confianza_senal)
            elif tipo_senal == "SHORT" and not self.posicion_abierta:
                prefijo = "🧠 IA" if fuente == "ia" else "📊 Auto"
                self._log(f"{prefijo} — abriendo SHORT...", "warning")
                self.ejecutar_short(motivo, confianza=confianza_senal)
            elif tipo_senal == "CERRAR" and self.posicion_abierta:
                prefijo = "🧠 IA" if fuente == "ia" else "📊 Auto"
                self._log(f"{prefijo} — cerrando posición...", "warning")
                self.cerrar_posicion(motivo)
            elif tipo_senal in ("LONG", "SHORT") and self.posicion_abierta:
                icono = "🧠" if fuente == "ia" else "📊"
                self._log(
                    f"{icono} Señal {tipo_senal} pero ya hay posición abierta — manteniendo",
                    "info",
                )
            else:
                icono = "🧠" if fuente == "ia" else "📊"
                self._log(
                    f"{icono} Análisis: {tipo_senal} ({confianza_senal:.0f}%) — sin acción",
                    "info",
                )

        # Emitir actualización por WebSocket
        socketio.emit("update", self.get_estado())
        return self.ultima_senal

    # ─────────────────────────────────────────────────────
    # Estado completo del bot (para la API)
    # ─────────────────────────────────────────────────────
    def get_estado(self) -> dict:
        """Devuelve el estado completo del bot como diccionario."""
        resumen = self.gestor_riesgo.resumen_dia()

        # Calcular próximo análisis
        proximo = ""
        if self.activo and not self.pausado and hasattr(self, '_proximo_analisis'):
            proximo = self._proximo_analisis

        return {
            "conectado": self.conectado,
            "activo": self.activo,
            "pausado": self.pausado,
            "modo": self.modo,
            "symbol": self.symbol,
            "timeframe": self.timeframe,
            "intervalo": self.intervalo_seg,
            "precio_actual": self.precio_actual,
            "balance": self.balance,
            "senal": self.ultima_senal,
            "resumen_dia": resumen,
            "historial_precios": self.historial_precios[-30:],
            "log": self.log_mensajes[-20:],
            "testnet": self.config.get("exchange", {}).get("testnet", True),
            "proximo_analisis": proximo,
            "usar_ia": self.usar_ia,
            "ia_entrenada": self.estrategia_ia.entrenado,
            "ia_metricas": self.ia_metricas,
            "usar_llm": self.usar_llm,
            "llm_disponible": self.estrategia_llm is not None,
            "llm_costo": round(self._llm_costo_acum, 4),
            "monto_fijo": self.gestor_riesgo.monto_fijo,
            "max_capital_pct": self.gestor_riesgo.max_capital_pct,
        }

    # ─────────────────────────────────────────────────────
    # Bucle del bot (corre en un thread separado)
    # ─────────────────────────────────────────────────────
    def _bucle_bot(self) -> None:
        """Bucle principal que corre en background."""
        self._log(f"Bot iniciado en modo {self.modo.upper()}", "success")
        self._log(f"Intervalo de análisis: cada {self.intervalo_seg}s", "info")

        if self.balance:
            self.gestor_riesgo.establecer_capital_inicial(self.balance["quote_total"])

        # ── Auto-retraining config ──
        retrain_cada_horas = self.config.get("ia", {}).get("auto_retrain_horas", 4)
        retrain_cada_ciclos = int((retrain_cada_horas * 3600) / max(self.intervalo_seg, 1))
        ciclo_count = 0
        self._log(f"Auto-retrain IA: cada {retrain_cada_horas}h ({retrain_cada_ciclos} ciclos)", "info")

        while self.activo:
            if not self.pausado:
                self.ciclo_analisis()
                ciclo_count += 1

                # ── Auto-retraining periódico ──
                if (self.usar_ia and ciclo_count >= retrain_cada_ciclos
                        and ciclo_count > 0):
                    ciclo_count = 0
                    self._log("🔄 Auto-retraining IA con datos frescos...", "info")
                    try:
                        velas = self.config.get("ia", {}).get("velas_entrenamiento", 3000)
                        df = self.obtener_datos_historicos(n_velas=velas)
                        if df is not None and not df.empty:
                            metricas = self.estrategia_ia.entrenar(df)
                            if metricas:
                                acc = metricas.get("accuracy_cv", 0) * 100
                                self.ia_metricas = metricas
                                self._log(
                                    f"✅ IA re-entrenada — precisión: {acc:.1f}%",
                                    "success",
                                )
                    except Exception as e:
                        self._log(f"Error en auto-retrain: {e}", "error")

            # Esperar el intervalo con countdown
            for i in range(self.intervalo_seg):
                if not self.activo:
                    break
                restante = self.intervalo_seg - i
                self._proximo_analisis = f"{restante}s"
                time.sleep(1)

        self._proximo_analisis = ""
        self._log("Bot detenido", "warning")
        socketio.emit("update", self.get_estado())

    def iniciar(self, modo: str = "manual") -> None:
        """Inicia el bot en un thread separado."""
        # Si el hilo anterior todavía está corriendo, esperarlo
        if self._hilo_bot and self._hilo_bot.is_alive():
            self.activo = False
            self._hilo_bot.join(timeout=5)

        self.modo = modo.lower()
        self.activo = True
        self.pausado = False

        self._hilo_bot = threading.Thread(target=self._bucle_bot, daemon=True)
        self._hilo_bot.start()

    def detener(self) -> None:
        """Detiene el bot y espera a que el hilo termine."""
        self.activo = False
        self._log("Deteniendo bot...", "warning")
        # Esperar a que el hilo termine (máximo 5 segundos)
        if self._hilo_bot and self._hilo_bot.is_alive():
            self._hilo_bot.join(timeout=5)
        self._hilo_bot = None


# ═══════════════════════════════════════════════════════
# Instancia global del bot
# ═══════════════════════════════════════════════════════
bot = BotTradingWeb()


# ═══════════════════════════════════════════════════════
# RUTAS WEB
# ═══════════════════════════════════════════════════════

@app.route("/")
def index():
    """Página principal — Dashboard."""
    return render_template("index.html")


# ── API REST ──

@app.route("/api/estado")
def api_estado():
    """Devuelve el estado completo del bot."""
    return jsonify(bot.get_estado())


@app.route("/api/conectar", methods=["POST"])
def api_conectar():
    """Conecta al exchange."""
    ok = bot.conectar_exchange()
    return jsonify({"ok": ok, "estado": bot.get_estado()})


@app.route("/api/iniciar", methods=["POST"])
def api_iniciar():
    """Inicia el bot."""
    data = flask_request.get_json() or {}
    modo = data.get("modo", "manual")
    if not bot.conectado:
        bot.conectar_exchange()
    bot.iniciar(modo)
    return jsonify({"ok": True, "estado": bot.get_estado()})


@app.route("/api/detener", methods=["POST"])
def api_detener():
    """Detiene el bot."""
    bot.detener()
    return jsonify({"ok": True, "estado": bot.get_estado()})


@app.route("/api/pausar", methods=["POST"])
def api_pausar():
    """Pausa o reanuda el bot."""
    bot.pausado = not bot.pausado
    estado = "PAUSADO" if bot.pausado else "REANUDADO"
    bot._log(f"Bot {estado}", "warning" if bot.pausado else "success")
    socketio.emit("update", bot.get_estado())
    return jsonify({"ok": True, "pausado": bot.pausado, "estado": bot.get_estado()})


@app.route("/api/analizar", methods=["POST"])
def api_analizar():
    """Ejecuta un ciclo de análisis manual."""
    if not bot.conectado:
        return jsonify({"ok": False, "error": "No conectado"})
    senal = bot.ciclo_analisis()
    return jsonify({"ok": senal is not None, "estado": bot.get_estado()})


@app.route("/api/ejecutar", methods=["POST"])
def api_ejecutar():
    """Ejecuta una orden manual (LONG, SHORT o CERRAR)."""
    data = flask_request.get_json() or {}
    accion = data.get("accion", "").upper()
    motivo = "Orden manual desde dashboard"

    if accion == "LONG":
        ok = bot.ejecutar_long(motivo)
    elif accion == "SHORT":
        ok = bot.ejecutar_short(motivo)
    elif accion == "CERRAR":
        ok = bot.cerrar_posicion(motivo)
    else:
        return jsonify({"ok": False, "error": "Acción inválida"})

    if not ok:
        return jsonify({
            "ok": False,
            "error": f"No se pudo ejecutar {accion}. Revisá el log de actividad para el detalle.",
            "estado": bot.get_estado(),
        })
    return jsonify({"ok": True, "estado": bot.get_estado()})


@app.route("/api/config")
def api_config():
    """Devuelve la configuración actual."""
    return jsonify(bot.config)


@app.route("/api/config/monto", methods=["POST"])
def api_config_monto():
    """Actualiza el monto por operación (fijo o porcentaje)."""
    data = flask_request.get_json() or {}
    monto_fijo = data.get("monto_fijo")
    max_pct = data.get("max_capital_pct")

    if monto_fijo is not None:
        monto_fijo = float(monto_fijo)
        bot.gestor_riesgo.monto_fijo = monto_fijo
        bot.config.setdefault("riesgo", {})["monto_fijo_por_operacion"] = monto_fijo
        if monto_fijo > 0:
            bot._log(f"💰 Monto por operación: ${monto_fijo:.2f} USDT", "success")
        else:
            bot._log(f"💰 Modo porcentaje: {bot.gestor_riesgo.max_capital_pct}% del capital", "success")

    if max_pct is not None:
        max_pct = float(max_pct)
        bot.gestor_riesgo.max_capital_pct = max_pct
        bot.config.setdefault("riesgo", {})["max_capital_por_operacion_pct"] = max_pct
        bot._log(f"💰 Máximo por operación: {max_pct}%", "success")

    # Persistir en config.json
    try:
        with open("config.json", "w", encoding="utf-8") as f:
            json.dump(bot.config, f, indent=4, ensure_ascii=False)
    except Exception:
        pass

    socketio.emit("update", bot.get_estado())
    return jsonify({"ok": True, "estado": bot.get_estado()})


# ── API de Inteligencia Artificial ──

@app.route("/api/ia/entrenar", methods=["POST"])
def api_ia_entrenar():
    """Entrena el modelo de IA con datos históricos."""
    if not bot.conectado:
        return jsonify({"ok": False, "error": "No conectado al exchange"})

    bot._log("🧠 Entrenando modelo de IA...", "warning")

    try:
        # Entrenar con el MISMO timeframe que se usa para operar:
        # un modelo entrenado en 5m no sirve para predecir sobre 15m.
        # La historia larga se obtiene paginando hacia atrás.
        velas = bot.config.get("ia", {}).get("velas_entrenamiento", 3000)
        bot._log(f"Descargando ~{velas} velas de {bot.timeframe}...", "info")
        df = bot.obtener_datos_historicos(n_velas=velas)
        if df is None or len(df) < 300:
            bot._log("Datos insuficientes para entrenar", "error")
            return jsonify({"ok": False, "error": "Se necesitan al menos 300 velas"})
        bot._log(f"Descargadas {len(df)} velas de {bot.timeframe}", "info")

        metricas = bot.estrategia_ia.entrenar(df)

        if "error" in metricas:
            bot._log(f"Error entrenando IA: {metricas['error']}", "error")
            return jsonify({"ok": False, "error": metricas["error"]})

        bot.ia_metricas = metricas
        accuracy = metricas.get("accuracy_cv", 0) * 100
        prec_long = metricas.get("precision_cv_long", 0) * 100
        prec_short = metricas.get("precision_cv_short", 0) * 100
        muestras = metricas.get("muestras", 0)
        bot._log(
            f"🧠 IA entrenada — Accuracy CV: {accuracy:.1f}% | "
            f"Precisión señales LONG: {prec_long:.1f}% / SHORT: {prec_short:.1f}% "
            f"({muestras} muestras)",
            "success",
        )

        # Activar IA automáticamente al entrenar
        bot.usar_ia = True
        bot._log("🧠 Modo IA activado", "success")

        socketio.emit("update", bot.get_estado())
        return jsonify({"ok": True, "metricas": metricas, "estado": bot.get_estado()})

    except Exception as e:
        bot._log(f"Error entrenando IA: {e}", "error")
        return jsonify({"ok": False, "error": str(e)})


@app.route("/api/ia/toggle", methods=["POST"])
def api_ia_toggle():
    """Activa o desactiva el modo IA."""
    if not bot.estrategia_ia.entrenado:
        return jsonify({"ok": False, "error": "La IA no está entrenada. Entrená primero."})

    bot.usar_ia = not bot.usar_ia
    if bot.usar_ia:
        bot.usar_llm = False  # los motores IA y Claude son mutuamente exclusivos
    estado_str = "activado" if bot.usar_ia else "desactivado"
    bot._log(f"🧠 Modo IA {estado_str}", "success" if bot.usar_ia else "warning")
    socketio.emit("update", bot.get_estado())
    return jsonify({"ok": True, "usar_ia": bot.usar_ia, "estado": bot.get_estado()})


@app.route("/api/llm/toggle", methods=["POST"])
def api_llm_toggle():
    """Activa o desactiva el motor Claude (LLM). Lo inicializa lazy."""
    if bot.estrategia_llm is None:
        try:
            from llm_strategy import EstrategiaLLM
            bot.estrategia_llm = EstrategiaLLM(bot.config)
        except Exception as e:
            bot._log(f"No se pudo iniciar Claude: {e}", "error")
            return jsonify({"ok": False, "error": f"No se pudo iniciar Claude: {e}"})

    bot.usar_llm = not bot.usar_llm
    if bot.usar_llm:
        bot.usar_ia = False           # mutuamente exclusivos
        bot._llm_ultima_vela = None   # fuerza consulta en la próxima vela cerrada
    estado_str = "activado" if bot.usar_llm else "desactivado"
    bot._log(f"🤖 Modo Claude {estado_str}", "success" if bot.usar_llm else "warning")
    socketio.emit("update", bot.get_estado())
    return jsonify({"ok": True, "usar_llm": bot.usar_llm, "estado": bot.get_estado()})


@app.route("/api/ia/estado")
def api_ia_estado():
    """Devuelve el estado del modelo de IA."""
    return jsonify({
        "entrenada": bot.estrategia_ia.entrenado,
        "activa": bot.usar_ia,
        "metricas": bot.ia_metricas,
    })


# ═══════════════════════════════════════════════════════
# INICIO
# ═══════════════════════════════════════════════════════

def abrir_navegador():
    """Abre el navegador después de un breve delay."""
    time.sleep(1.5)
    webbrowser.open("http://127.0.0.1:5000")


if __name__ == "__main__":
    # Forzar UTF-8 en la consola de Windows
    if sys.platform == "win32":
        os.system("chcp 65001 >nul 2>&1")
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        if hasattr(sys.stderr, "reconfigure"):
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    print("\n  🤖 Bot de Trading — Iniciando servidor web...")
    print("  📊 Dashboard: http://127.0.0.1:5000")
    print("  Presioná Ctrl+C para detener\n")

    # Abrir el navegador automáticamente
    threading.Thread(target=abrir_navegador, daemon=True).start()

    socketio.run(app, host="127.0.0.1", port=5000, debug=False, allow_unsafe_werkzeug=True)
