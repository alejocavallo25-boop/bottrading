"""
=================================================================
  BOT.PY — Motor principal del bot de trading
=================================================================
Orquesta todos los componentes:
  • Conexión al exchange (Binance via ccxt)
  • Obtención de datos OHLCV
  • Ejecución del ciclo de análisis
  • Modos automático y manual
  • Dashboard en consola en tiempo real
=================================================================
"""

import json
import os
import sys
import time
import threading
from datetime import datetime
from typing import Optional

import ccxt
import pandas as pd
from colorama import Fore, init as colorama_init
from dotenv import load_dotenv

from strategy import Estrategia, Senal
from risk import GestorRiesgo


# Inicializar colorama para colores en la consola de Windows
colorama_init(autoreset=True)


class BotTrading:
    """
    Bot de trading de criptomonedas con modos automático y manual.

    Flujo principal:
      1. Se conecta a Binance (testnet o producción)
      2. Descarga datos OHLCV del par configurado
      3. La estrategia genera señales basadas en indicadores
      4. Según el modo:
         - Automático: ejecuta las órdenes directamente
         - Manual: muestra la señal y espera confirmación
      5. El gestor de riesgo valida cada operación
      6. Se registra todo en CSV
    """

    def __init__(self, config_path: str = "config.json"):
        """
        Inicializa el bot cargando configuración, conectándose
        al exchange y preparando todos los componentes.
        """
        # ── Cargar variables de entorno (.env) ──
        load_dotenv()

        # ── Cargar configuración ──
        self.config_path = config_path
        self.config = self._cargar_config()

        # ── Estado del bot ──
        self.activo: bool = False
        self.pausado: bool = False
        self.modo: str = "manual"  # "automatico" o "manual"

        # ── Estado de posición ──
        self.posicion_abierta: bool = False
        self.tipo_posicion: Optional[str] = None  # "LONG", "SHORT", o None
        self.precio_entrada: Optional[float] = None
        self.cantidad_posicion: float = 0.0

        # ── Última señal generada ──
        self.ultima_senal: Optional[Senal] = None

        # ── Componentes ──
        self.exchange: Optional[ccxt.Exchange] = None
        self.estrategia = Estrategia(self.config)
        self.gestor_riesgo = GestorRiesgo(self.config)

        # ── Configuración de trading ──
        trading = self.config.get("trading", {})
        self.symbol: str = trading.get("symbol", "BTC/USDT")
        self.timeframe: str = trading.get("timeframe", "15m")
        self.intervalo_seg: int = trading.get("intervalo_analisis_segundos", 30)

        # ── Lock para acceso thread-safe al estado ──
        self._lock = threading.Lock()

    # ─────────────────────────────────────────────────────────
    # Carga de configuración
    # ─────────────────────────────────────────────────────────
    def _cargar_config(self) -> dict:
        """Carga y devuelve el archivo config.json."""
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            print(f"{Fore.RED}❌ No se encontró {self.config_path}")
            print(f"{Fore.YELLOW}   Creá el archivo a partir de config.json.example")
            sys.exit(1)
        except json.JSONDecodeError as e:
            print(f"{Fore.RED}❌ Error de sintaxis en {self.config_path}: {e}")
            sys.exit(1)

    # ─────────────────────────────────────────────────────────
    # Conexión al exchange
    # ─────────────────────────────────────────────────────────
    def conectar_exchange(self) -> bool:
        """
        Establece conexión con Binance Futures usando las credenciales
        de las variables de entorno.

        Returns:
            True si la conexión fue exitosa
        """
        exchange_config = self.config.get("exchange", {})
        api_key_env = exchange_config.get("api_key_env", "BINANCE_API_KEY")
        api_secret_env = exchange_config.get("api_secret_env", "BINANCE_API_SECRET")
        usar_testnet = exchange_config.get("testnet", True)
        tipo_mercado = exchange_config.get("tipo_mercado", "future")
        apalancamiento = exchange_config.get("apalancamiento", 1)

        api_key = os.getenv(api_key_env)
        api_secret = os.getenv(api_secret_env)

        if not api_key or not api_secret:
            print(f"\n{Fore.RED}{'=' * 55}")
            print(f"{Fore.RED}  ❌ API KEYS NO CONFIGURADAS")
            print(f"{Fore.RED}{'=' * 55}")
            print(f"{Fore.YELLOW}  Configurá las siguientes variables de entorno:")
            print(f"{Fore.WHITE}    • {api_key_env}")
            print(f"{Fore.WHITE}    • {api_secret_env}")
            print(f"\n{Fore.CYAN}  Podés hacerlo de dos formas:")
            print(f"{Fore.WHITE}    1. Creá un archivo .env (ver .env.example)")
            print(f"{Fore.WHITE}    2. Exportá las variables en tu shell")
            print(f"{Fore.RED}{'=' * 55}\n")
            return False

        try:
            # ── Crear instancia del exchange ──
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

            # ── Configurar modo demo si corresponde ──
            # Binance dio de baja el testnet clásico de futuros; el
            # reemplazo oficial es el "demo trading". Las API keys se
            # generan en https://demo.binance.com (las del testnet
            # viejo NO sirven acá).
            if usar_testnet:
                self.exchange.enable_demo_trading(True)
                modo_texto = f"{Fore.YELLOW}DEMO TRADING (sin dinero real)"
            else:
                modo_texto = f"{Fore.RED}PRODUCCIÓN (dinero real)"

            # ── Verificar conexión cargando los mercados ──
            self.exchange.load_markets()

            # ── Verificar que el par existe ──
            if self.symbol not in self.exchange.markets:
                print(
                    f"{Fore.RED}❌ El par {self.symbol} no está "
                    f"disponible en {'testnet' if usar_testnet else 'producción'}"
                )
                return False

            # ── Configurar apalancamiento para futuros ──
            if tipo_mercado == "future":
                try:
                    self.exchange.set_leverage(apalancamiento, self.symbol)
                    print(f"{Fore.CYAN}  ⚙️ Apalancamiento: {apalancamiento}x")
                except Exception as e:
                    print(f"{Fore.YELLOW}  ⚠ No se pudo configurar apalancamiento: {e}")

            mercado_txt = "FUTUROS" if tipo_mercado == "future" else "SPOT"
            print(f"\n{Fore.GREEN}  ✅ Conectado a Binance {mercado_txt} — {modo_texto}")

            # ── Recuperar posición abierta de una sesión anterior ──
            if tipo_mercado == "future":
                self._recuperar_posicion()

            return True

        except ccxt.AuthenticationError:
            print(f"{Fore.RED}❌ Error de autenticación. Verificá tus API keys.")
            return False
        except ccxt.NetworkError as e:
            print(f"{Fore.RED}❌ Error de red: {e}")
            return False
        except Exception as e:
            print(f"{Fore.RED}❌ Error inesperado conectando al exchange: {e}")
            return False

    # ─────────────────────────────────────────────────────────
    # Obtención de datos de mercado
    # ─────────────────────────────────────────────────────────
    def obtener_datos_ohlcv(self, limite: int = 100) -> Optional[pd.DataFrame]:
        """
        Descarga las últimas N velas OHLCV CERRADAS del par configurado.

        La última vela que devuelve el exchange está en formación: sus
        indicadores cambian segundo a segundo y generan señales que
        "aparecen y desaparecen" (repaint). Por eso se descarta y solo
        se analizan velas cerradas.

        Args:
            limite: número de velas cerradas a devolver (default: 100)

        Returns:
            DataFrame con columnas [timestamp, open, high, low, close, volume]
            o None si hay error.
        """
        if not self.exchange:
            print(f"{Fore.RED}❌ Exchange no conectado")
            return None

        try:
            ohlcv = self.exchange.fetch_ohlcv(
                self.symbol, self.timeframe, limit=limite + 1
            )

            df = pd.DataFrame(
                ohlcv,
                columns=["timestamp", "open", "high", "low", "close", "volume"],
            )
            df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")

            # Descartar la vela en formación (la última)
            if len(df) > 1:
                df = df.iloc[:-1].reset_index(drop=True)

            return df

        except ccxt.NetworkError as e:
            print(f"{Fore.RED}❌ Error de red obteniendo datos: {e}")
            return None
        except Exception as e:
            print(f"{Fore.RED}❌ Error obteniendo datos OHLCV: {e}")
            return None

    # ─────────────────────────────────────────────────────────
    # Obtener balance de la cuenta
    # ─────────────────────────────────────────────────────────
    def obtener_balance(self) -> Optional[dict]:
        """
        Consulta el balance de la cuenta en el exchange.

        Returns:
            Diccionario con balance total y disponible en USDT,
            o None si hay error.
        """
        if not self.exchange:
            return None

        try:
            balance = self.exchange.fetch_balance()

            # Extraer la moneda base (USDT generalmente)
            moneda_quote = self.symbol.split("/")[1]  # "USDT"
            moneda_base = self.symbol.split("/")[0]    # "BTC"

            return {
                "quote_total": balance.get(moneda_quote, {}).get("total", 0.0) or 0.0,
                "quote_libre": balance.get(moneda_quote, {}).get("free", 0.0) or 0.0,
                "base_total": balance.get(moneda_base, {}).get("total", 0.0) or 0.0,
                "base_libre": balance.get(moneda_base, {}).get("free", 0.0) or 0.0,
                "moneda_quote": moneda_quote,
                "moneda_base": moneda_base,
            }

        except Exception as e:
            print(f"{Fore.RED}❌ Error obteniendo balance: {e}")
            return None

    # ─────────────────────────────────────────────────────────
    # Protección en el exchange y sincronización de posición
    # ─────────────────────────────────────────────────────────
    def _recuperar_posicion(self) -> None:
        """
        Consulta las posiciones abiertas en el exchange y reconstruye
        el estado interno. Sin esto, si el bot se reinicia con una
        posición abierta, la "olvida" y la posición queda huérfana.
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
                    print(
                        f"{Fore.YELLOW}  ⚠ Posición {self.tipo_posicion} recuperada "
                        f"del exchange: {contratos:.8f} @ "
                        f"${self.precio_entrada or 0:,.2f}"
                    )
                    return
        except Exception as e:
            print(f"{Fore.YELLOW}  ⚠ No se pudieron consultar posiciones: {e}")

    def _colocar_ordenes_proteccion(self, tipo: str, cantidad: float, precio_entrada: float) -> None:
        """
        Coloca stop loss y take profit REALES en el exchange
        (reduce-only). Así la posición queda protegida aunque el bot
        se cuelgue, se corte internet o se reinicie la PC.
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
            print(
                f"{Fore.CYAN}  🛡 Protección en exchange: "
                f"SL @ ${sl_precio:,.2f} | TP @ ${tp_precio:,.2f}"
            )
        except Exception as e:
            print(
                f"{Fore.YELLOW}  ⚠ No se pudieron colocar SL/TP en el exchange: {e}\n"
                f"{Fore.YELLOW}    El bot seguirá vigilando por software."
            )

    def _cancelar_ordenes_proteccion(self) -> None:
        """Cancela las órdenes SL/TP pendientes antes de cerrar a mano."""
        if not self.exchange:
            return
        try:
            self.exchange.cancel_all_orders(self.symbol)
        except Exception:
            pass  # Si no hay órdenes pendientes, no es un error

    def _sincronizar_posicion(self) -> None:
        """
        Detecta si el SL/TP del exchange cerró la posición mientras
        el bot no miraba, y actualiza el estado interno + el log.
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
                    tipo=f"CERRAR_{self.tipo_posicion}",
                    symbol=self.symbol,
                    precio=precio_aprox,
                    cantidad=self.cantidad_posicion,
                    motivo="SL/TP ejecutado por el exchange",
                    pnl=pnl,
                )
                pnl_txt = f"${pnl:+.2f}" if pnl is not None else "N/D"
                print(
                    f"\n{Fore.MAGENTA}  ⚡ El exchange cerró la posición "
                    f"{self.tipo_posicion} (SL/TP). P&L aprox: {pnl_txt}"
                )
                self._cancelar_ordenes_proteccion()
                with self._lock:
                    self.posicion_abierta = False
                    self.tipo_posicion = None
                    self.precio_entrada = None
                    self.cantidad_posicion = 0.0
        except Exception:
            pass  # Error de red transitorio: reintentará el próximo ciclo

    # ─────────────────────────────────────────────────────────
    # Ejecución de órdenes
    # ─────────────────────────────────────────────────────────
    def ejecutar_long(self, motivo: str) -> bool:
        """
        Abre una posición LONG (compra) en el mercado de futuros.

        Args:
            motivo: razón de la operación (para el log)

        Returns:
            True si la orden se ejecutó correctamente
        """
        if not self.exchange:
            print(f"{Fore.RED}❌ Exchange no conectado")
            return False

        balance = self.obtener_balance()
        if not balance:
            return False

        capital_disponible = balance["quote_libre"]
        ticker = self.exchange.fetch_ticker(self.symbol)
        precio = ticker["last"]
        cantidad = self.gestor_riesgo.calcular_tamano_posicion(
            capital_disponible, precio
        )

        valida, mensaje = self.gestor_riesgo.validar_orden(
            "LONG", cantidad, precio, capital_disponible
        )
        if not valida:
            print(f"\n{Fore.RED}  {mensaje}")
            return False

        try:
            print(f"\n{Fore.YELLOW}  ⏳ Abriendo LONG...")
            orden = self.exchange.create_market_buy_order(self.symbol, cantidad)

            # Binance suele devolver "average"/"filled" en None justo
            # después de crear la orden — "or" cubre ese caso
            precio_ejecutado = orden.get("average") or precio
            cantidad_ejecutada = orden.get("filled") or cantidad

            with self._lock:
                self.posicion_abierta = True
                self.tipo_posicion = "LONG"
                self.precio_entrada = precio_ejecutado
                self.cantidad_posicion = cantidad_ejecutada

            self.gestor_riesgo.registrar_operacion(
                tipo="LONG",
                symbol=self.symbol,
                precio=precio_ejecutado,
                cantidad=cantidad_ejecutada,
                motivo=motivo,
            )

            print(
                f"{Fore.GREEN}  ✅ LONG abierto: "
                f"{cantidad_ejecutada:.8f} {balance['moneda_base']} "
                f"@ ${precio_ejecutado:.2f}"
            )

            # Proteger la posición con SL/TP reales en el exchange
            self._colocar_ordenes_proteccion("LONG", cantidad_ejecutada, precio_ejecutado)
            return True

        except ccxt.InsufficientFunds:
            print(f"{Fore.RED}  ❌ Fondos insuficientes")
            return False
        except Exception as e:
            print(f"{Fore.RED}  ❌ Error ejecutando LONG: {e}")
            return False

    def ejecutar_short(self, motivo: str) -> bool:
        """
        Abre una posición SHORT (venta en corto) en el mercado de futuros.

        Args:
            motivo: razón de la operación (para el log)

        Returns:
            True si la orden se ejecutó correctamente
        """
        if not self.exchange:
            print(f"{Fore.RED}❌ Exchange no conectado")
            return False

        balance = self.obtener_balance()
        if not balance:
            return False

        capital_disponible = balance["quote_libre"]
        ticker = self.exchange.fetch_ticker(self.symbol)
        precio = ticker["last"]
        cantidad = self.gestor_riesgo.calcular_tamano_posicion(
            capital_disponible, precio
        )

        valida, mensaje = self.gestor_riesgo.validar_orden(
            "SHORT", cantidad, precio, capital_disponible
        )
        if not valida:
            print(f"\n{Fore.RED}  {mensaje}")
            return False

        try:
            print(f"\n{Fore.YELLOW}  ⏳ Abriendo SHORT...")
            orden = self.exchange.create_market_sell_order(self.symbol, cantidad)

            precio_ejecutado = orden.get("average") or precio
            cantidad_ejecutada = orden.get("filled") or cantidad

            with self._lock:
                self.posicion_abierta = True
                self.tipo_posicion = "SHORT"
                self.precio_entrada = precio_ejecutado
                self.cantidad_posicion = cantidad_ejecutada

            self.gestor_riesgo.registrar_operacion(
                tipo="SHORT",
                symbol=self.symbol,
                precio=precio_ejecutado,
                cantidad=cantidad_ejecutada,
                motivo=motivo,
            )

            print(
                f"{Fore.RED}  ✅ SHORT abierto: "
                f"{cantidad_ejecutada:.8f} {balance['moneda_base']} "
                f"@ ${precio_ejecutado:.2f}"
            )

            # Proteger la posición con SL/TP reales en el exchange
            self._colocar_ordenes_proteccion("SHORT", cantidad_ejecutada, precio_ejecutado)
            return True

        except ccxt.InsufficientFunds:
            print(f"{Fore.RED}  ❌ Fondos insuficientes")
            return False
        except Exception as e:
            print(f"{Fore.RED}  ❌ Error ejecutando SHORT: {e}")
            return False

    def cerrar_posicion(self, motivo: str) -> bool:
        """
        Cierra la posición abierta (LONG o SHORT).

        Args:
            motivo: razón del cierre (para el log)

        Returns:
            True si la orden se ejecutó correctamente
        """
        if not self.exchange:
            print(f"{Fore.RED}❌ Exchange no conectado")
            return False

        if not self.posicion_abierta or self.cantidad_posicion <= 0:
            print(f"{Fore.YELLOW}  ⚠ No hay posición abierta para cerrar")
            return False

        try:
            print(f"\n{Fore.YELLOW}  ⏳ Cerrando posición {self.tipo_posicion}...")

            # Cancelar el SL/TP pendiente para que no quede una orden
            # reduce-only huérfana después del cierre manual
            self._cancelar_ordenes_proteccion()

            # Para cerrar: LONG → sell, SHORT → buy
            if self.tipo_posicion == "LONG":
                orden = self.exchange.create_market_sell_order(
                    self.symbol, self.cantidad_posicion
                )
            else:  # SHORT
                orden = self.exchange.create_market_buy_order(
                    self.symbol, self.cantidad_posicion
                )

            ticker_precio = 0.0
            try:
                ticker_precio = float(self.exchange.fetch_ticker(self.symbol).get("last") or 0)
            except Exception:
                pass
            precio_ejecutado = orden.get("average") or ticker_precio
            cantidad_ejecutada = orden.get("filled") or self.cantidad_posicion

            # Calcular P&L según dirección
            pnl = None
            if self.precio_entrada:
                if self.tipo_posicion == "LONG":
                    pnl = (precio_ejecutado - self.precio_entrada) * cantidad_ejecutada
                else:  # SHORT
                    pnl = (self.precio_entrada - precio_ejecutado) * cantidad_ejecutada
                # Descontar comisiones taker (entrada + salida)
                fee_pct = self.config.get("riesgo", {}).get("comision_taker_pct", 0.05)
                pnl -= (self.precio_entrada + precio_ejecutado) * cantidad_ejecutada * (fee_pct / 100)

            tipo_cierre = f"CERRAR_{self.tipo_posicion}"
            self.gestor_riesgo.registrar_operacion(
                tipo=tipo_cierre,
                symbol=self.symbol,
                precio=precio_ejecutado,
                cantidad=cantidad_ejecutada,
                motivo=motivo,
                pnl=pnl,
            )

            pnl_texto = f"${pnl:+.2f}" if pnl is not None else "N/A"
            color = Fore.GREEN if (pnl is not None and pnl >= 0) else Fore.RED
            moneda_base = self.symbol.split("/")[0]
            pos_tipo = self.tipo_posicion

            print(
                f"{color}  ✅ {pos_tipo} cerrado: "
                f"{cantidad_ejecutada:.8f} {moneda_base} "
                f"@ ${precio_ejecutado:.2f} | P&L: {pnl_texto}"
            )

            # Resetear estado de posición
            with self._lock:
                self.posicion_abierta = False
                self.tipo_posicion = None
                self.precio_entrada = None
                self.cantidad_posicion = 0.0

            return True

        except Exception as e:
            print(f"{Fore.RED}  ❌ Error cerrando posición: {e}")
            return False

    # ─────────────────────────────────────────────────────────
    # Dashboard en consola
    # ─────────────────────────────────────────────────────────
    def mostrar_dashboard(self, senal: Senal) -> None:
        """
        Muestra el dashboard completo en la consola con:
          • Precio actual y par de trading
          • Valores de todos los indicadores técnicos
          • Señal generada y razones
          • P&L del día
          • Estado del bot
        """
        ind = senal.indicadores
        resumen = self.gestor_riesgo.resumen_dia()
        ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        # ── Limpiar pantalla ──
        os.system("cls" if os.name == "nt" else "clear")

        # ── Encabezado ──
        print(f"\n{Fore.CYAN}{'═' * 60}")
        print(f"{Fore.CYAN}  🤖 BOT DE TRADING — {self.symbol}")
        print(f"{Fore.CYAN}{'═' * 60}")
        print(f"{Fore.WHITE}  {ahora}  |  Timeframe: {self.timeframe}  |  ", end="")

        # Estado del bot
        if self.gestor_riesgo.detenido_por_perdida:
            print(f"{Fore.RED}DETENIDO (pérdida diaria)")
        elif self.pausado:
            print(f"{Fore.YELLOW}⏸  PAUSADO")
        else:
            print(f"{Fore.GREEN}● ACTIVO ({self.modo.upper()})")

        # ── Precio (en vivo si está disponible) ──
        precio_mostrar = getattr(self, "precio_vivo", 0.0) or ind.precio
        print(f"\n{Fore.WHITE}  {'─' * 56}")
        print(f"{Fore.WHITE}  📊 PRECIO ACTUAL: {Fore.GREEN}${precio_mostrar:,.2f}")
        if self.posicion_abierta and self.precio_entrada and self.tipo_posicion:
            if self.tipo_posicion == "LONG":
                cambio = ((precio_mostrar - self.precio_entrada) / self.precio_entrada) * 100
            else:  # SHORT
                cambio = ((self.precio_entrada - precio_mostrar) / self.precio_entrada) * 100
            color_pnl = Fore.GREEN if cambio >= 0 else Fore.RED
            print(
                f"{Fore.WHITE}  📍 {self.tipo_posicion} @ ${self.precio_entrada:,.2f}  |  "
                f"P&L: {color_pnl}{cambio:+.2f}%"
            )

        # ── Indicadores ──
        print(f"\n{Fore.WHITE}  {'─' * 56}")
        print(f"{Fore.MAGENTA}  📈 INDICADORES TÉCNICOS")
        print(f"{Fore.WHITE}  {'─' * 56}")

        # RSI con color según zona
        rsi_color = Fore.GREEN if ind.rsi < 35 else (Fore.RED if ind.rsi > 65 else Fore.WHITE)
        rsi_zona = "(sobreventa)" if ind.rsi < 30 else ("(sobrecompra)" if ind.rsi > 70 else "")
        print(f"  RSI(14):        {rsi_color}{ind.rsi:>8.2f}  {rsi_zona}")

        # EMAs
        ema_estado = "↗ alcista" if ind.ema_rapida > ind.ema_lenta else "↘ bajista"
        ema_color = Fore.GREEN if ind.ema_rapida > ind.ema_lenta else Fore.RED
        print(
            f"  EMA 20:         {Fore.WHITE}{ind.ema_rapida:>8.2f}  "
            f"{ema_color}[{ema_estado}]"
        )
        print(f"  EMA 50:         {Fore.WHITE}{ind.ema_lenta:>8.2f}")
        if ind.ema_cruce_alcista:
            print(f"  {Fore.GREEN}  ⚡ ¡CRUCE ALCISTA DETECTADO!")

        # MACD
        macd_color = Fore.GREEN if ind.macd_histograma > 0 else Fore.RED
        print(
            f"  MACD:           {macd_color}{ind.macd_linea:>8.4f}  "
            f"(señal: {ind.macd_signal:.4f})"
        )
        print(f"  MACD Hist:      {macd_color}{ind.macd_histograma:>8.4f}")

        # Bollinger
        print(f"  BB Superior:    {Fore.WHITE}{ind.bb_upper:>8.2f}")
        print(f"  BB Media:       {Fore.WHITE}{ind.bb_middle:>8.2f}")
        print(f"  BB Inferior:    {Fore.WHITE}{ind.bb_lower:>8.2f}")

        # ── Señal ──
        print(f"\n{Fore.WHITE}  {'─' * 56}")
        senales_color = {
            "LONG": (Fore.GREEN, "🟢"),
            "SHORT": (Fore.RED, "🔴"),
            "CERRAR": (Fore.MAGENTA, "⭕"),
            "ESPERAR": (Fore.YELLOW, "🟡"),
        }
        color_senal, emoji = senales_color.get(senal.tipo, (Fore.WHITE, "⚪"))
        print(f"{color_senal}  {emoji} SEÑAL: {senal.tipo}  (confianza: {senal.confianza:.0f}%)")
        print(f"{Fore.WHITE}  {'─' * 56}")
        for razon in senal.razones:
            print(f"  {Fore.WHITE}{razon}")

        # ── P&L del día ──
        print(f"\n{Fore.WHITE}  {'─' * 56}")
        print(f"{Fore.CYAN}  💰 RESUMEN DEL DÍA")
        print(f"{Fore.WHITE}  {'─' * 56}")
        pnl_color = Fore.GREEN if resumen["pnl_usdt"] >= 0 else Fore.RED
        print(
            f"  P&L:            {pnl_color}"
            f"${resumen['pnl_usdt']:+.2f} ({resumen['pnl_pct']:+.2f}%)"
        )
        print(f"  Operaciones:    {Fore.WHITE}{resumen['operaciones_total']}")
        print(
            f"  Capital inicio: {Fore.WHITE}"
            f"${resumen['capital_inicial']:.2f}"
        )

        # ── Controles ──
        print(f"\n{Fore.WHITE}  {'─' * 56}")
        print(
            f"{Fore.CYAN}  Controles: "
            f"{Fore.WHITE}[P] Pausar  [R] Reanudar  [Q] Salir"
        )
        print(f"{Fore.CYAN}{'═' * 60}\n")

    # ─────────────────────────────────────────────────────────
    # Ciclo de análisis (una iteración)
    # ─────────────────────────────────────────────────────────
    def ciclo_analisis(self) -> Optional[Senal]:
        """
        Ejecuta un ciclo completo de análisis:
          1. Descarga datos OHLCV actualizados
          2. Calcula indicadores y genera señal
          3. Muestra el dashboard
          4. Ejecuta la acción según el modo

        Returns:
            La señal generada, o None si hubo error
        """
        # ¿El SL/TP del exchange cerró la posición mientras esperábamos?
        self._sincronizar_posicion()

        # Verificar nuevo día (reiniciar contadores)
        balance = self.obtener_balance()
        if balance:
            self.gestor_riesgo.verificar_nuevo_dia(balance["quote_total"])

        # Verificar límite de pérdida diaria
        if self.gestor_riesgo.verificar_limite_perdida():
            print(f"\n{Fore.RED}{'═' * 55}")
            print(f"{Fore.RED}  🚨 LÍMITE DE PÉRDIDA DIARIA ALCANZADO")
            print(f"{Fore.RED}  Bot detenido automáticamente por seguridad")
            print(f"{Fore.RED}{'═' * 55}\n")
            self.activo = False
            return None

        # Descargar datos
        df = self.obtener_datos_ohlcv()
        if df is None or df.empty:
            print(f"{Fore.RED}  ❌ No se pudieron obtener datos de mercado")
            return None

        # Generar señal
        senal = self.estrategia.generar_senal(
            df,
            posicion_abierta=self.posicion_abierta,
            precio_entrada=self.precio_entrada,
            tipo_posicion=self.tipo_posicion,
        )
        self.ultima_senal = senal

        # Precio en vivo para el dashboard (las señales usan velas cerradas)
        try:
            ticker = self.exchange.fetch_ticker(self.symbol)
            self.precio_vivo = float(ticker.get("last") or senal.indicadores.precio)
        except Exception:
            self.precio_vivo = senal.indicadores.precio

        # Mostrar dashboard
        self.mostrar_dashboard(senal)

        # ── Procesar señal según el modo ──
        if not self.pausado:
            if self.modo == "automatico":
                self._procesar_automatico(senal)
            else:
                self._procesar_manual(senal)

        return senal

    def _procesar_automatico(self, senal: Senal) -> None:
        """
        Modo automático: ejecuta las órdenes sin intervención.

        Actua según señales LONG, SHORT, o CERRAR.
        """
        motivo = " | ".join(senal.razones[:2])

        if senal.tipo == "LONG" and not self.posicion_abierta:
            print(f"\n{Fore.GREEN}  🤖 Modo automático — abriendo LONG...")
            self.ejecutar_long(motivo)

        elif senal.tipo == "SHORT" and not self.posicion_abierta:
            print(f"\n{Fore.RED}  🤖 Modo automático — abriendo SHORT...")
            self.ejecutar_short(motivo)

        elif senal.tipo == "CERRAR" and self.posicion_abierta:
            print(f"\n{Fore.MAGENTA}  🤖 Modo automático — cerrando posición...")
            self.cerrar_posicion(motivo)

    def _procesar_manual(self, senal: Senal) -> None:
        """
        Modo manual: muestra la señal y pide confirmación al usuario.
        """
        if senal.tipo == "ESPERAR":
            return

        color_map = {"LONG": Fore.GREEN, "SHORT": Fore.RED, "CERRAR": Fore.MAGENTA}
        color = color_map.get(senal.tipo, Fore.WHITE)

        # Verificar coherencia
        if senal.tipo in ("LONG", "SHORT") and self.posicion_abierta:
            return
        if senal.tipo == "CERRAR" and not self.posicion_abierta:
            return

        print(f"\n{color}  ¿Ejecutar {senal.tipo}? (S/N): ", end="")

        try:
            respuesta = input().strip().upper()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{Fore.YELLOW}  Operación cancelada.")
            return

        motivo = " | ".join(senal.razones[:2])

        if respuesta == "S":
            if senal.tipo == "LONG":
                self.ejecutar_long(motivo)
            elif senal.tipo == "SHORT":
                self.ejecutar_short(motivo)
            elif senal.tipo == "CERRAR":
                self.cerrar_posicion(motivo)
        else:
            print(f"{Fore.YELLOW}  Operación descartada por el usuario.")

    # ─────────────────────────────────────────────────────────
    # Hilo para escuchar comandos del teclado
    # ─────────────────────────────────────────────────────────
    def _escuchar_comandos(self) -> None:
        """
        Hilo separado que escucha comandos del usuario:
          P → Pausar el bot
          R → Reanudar el bot
          Q → Salir del programa
        """
        while self.activo:
            try:
                comando = input().strip().upper()
            except (EOFError, KeyboardInterrupt):
                self.activo = False
                break

            with self._lock:
                if comando == "P":
                    self.pausado = True
                    print(f"\n{Fore.YELLOW}  ⏸  Bot PAUSADO")
                elif comando == "R":
                    self.pausado = False
                    print(f"\n{Fore.GREEN}  ▶  Bot REANUDADO")
                elif comando == "Q":
                    print(f"\n{Fore.CYAN}  👋 Cerrando bot...")
                    self.activo = False
                    break

    # ─────────────────────────────────────────────────────────
    # Bucle principal
    # ─────────────────────────────────────────────────────────
    def iniciar(self, modo: str = "manual") -> None:
        """
        Inicia el bucle principal del bot.

        Args:
            modo: "automatico" o "manual"
        """
        self.modo = modo.lower()
        self.activo = True
        self.pausado = False

        # Obtener balance inicial y establecer capital del día
        balance = self.obtener_balance()
        if balance:
            self.gestor_riesgo.establecer_capital_inicial(
                balance["quote_total"]
            )
            print(
                f"\n{Fore.GREEN}  💰 Capital disponible: "
                f"${balance['quote_libre']:.2f} {balance['moneda_quote']}"
            )
        else:
            print(f"{Fore.YELLOW}  ⚠ No se pudo obtener el balance inicial")

        print(
            f"\n{Fore.CYAN}  🚀 Bot iniciado en modo "
            f"{Fore.WHITE}{self.modo.upper()}"
        )
        print(
            f"{Fore.CYAN}  📊 Par: {self.symbol}  |  "
            f"Timeframe: {self.timeframe}  |  "
            f"Intervalo: {self.intervalo_seg}s"
        )
        print(f"{Fore.CYAN}  {'─' * 50}")

        # ── Iniciar hilo de comandos (solo en modo automático) ──
        hilo_comandos: Optional[threading.Thread] = None
        if self.modo == "automatico":
            hilo_comandos = threading.Thread(
                target=self._escuchar_comandos, daemon=True
            )
            hilo_comandos.start()

        # ── Bucle principal ──
        try:
            while self.activo:
                if not self.pausado:
                    self.ciclo_analisis()

                # Esperar el intervalo configurado
                # En modo manual, esperamos menos para que el usuario
                # no tenga que esperar mucho entre análisis
                if self.modo == "automatico":
                    for _ in range(self.intervalo_seg):
                        if not self.activo:
                            break
                        time.sleep(1)
                else:
                    # En modo manual, preguntar si quiere analizar de nuevo
                    print(
                        f"\n{Fore.CYAN}  Presioná ENTER para analizar de nuevo "
                        f"o escribí Q para salir: ",
                        end="",
                    )
                    try:
                        cmd = input().strip().upper()
                        if cmd == "Q":
                            self.activo = False
                        elif cmd == "P":
                            self.pausado = True
                            print(f"{Fore.YELLOW}  ⏸  Bot PAUSADO. Presioná R para reanudar.")
                            while self.pausado:
                                r = input().strip().upper()
                                if r == "R":
                                    self.pausado = False
                                    print(f"{Fore.GREEN}  ▶  Bot REANUDADO")
                                elif r == "Q":
                                    self.activo = False
                                    self.pausado = False
                    except (EOFError, KeyboardInterrupt):
                        self.activo = False

        except KeyboardInterrupt:
            print(f"\n\n{Fore.CYAN}  👋 Bot detenido por el usuario (Ctrl+C)")
        finally:
            self.activo = False
            print(f"\n{Fore.CYAN}  📋 Resumen final del día:")
            resumen = self.gestor_riesgo.resumen_dia()
            pnl_color = Fore.GREEN if resumen["pnl_usdt"] >= 0 else Fore.RED
            print(
                f"     P&L: {pnl_color}${resumen['pnl_usdt']:+.2f} "
                f"({resumen['pnl_pct']:+.2f}%)"
            )
            print(f"     Operaciones: {resumen['operaciones_total']}")
            print(f"\n{Fore.GREEN}  ✅ Bot finalizado correctamente.\n")
