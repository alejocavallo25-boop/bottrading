"""
=================================================================
  MAIN.PY — Punto de entrada del bot de trading
=================================================================
Presenta un menú interactivo al usuario para:
  • Elegir el modo de operación (automático / manual)
  • Verificar la conexión al exchange
  • Mostrar la configuración actual
  • Iniciar el bot
=================================================================
"""

import sys
import os
import json

# ── Forzar UTF-8 en la consola de Windows ──
# Sin esto, los emojis y caracteres especiales pueden causar
# UnicodeEncodeError en consolas con codificación cp1252.
if sys.platform == "win32":
    os.system("chcp 65001 >nul 2>&1")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from colorama import Fore, Style, init as colorama_init

from bot import BotTrading

# Inicializar colorama para colores en consola
colorama_init(autoreset=True)


def mostrar_banner() -> None:
    """Muestra el banner de bienvenida del bot."""
    banner = f"""
{Fore.CYAN}╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   {Fore.GREEN}██████╗  ██████╗ ████████╗{Fore.CYAN}                              ║
║   {Fore.GREEN}██╔══██╗██╔═══██╗╚══██╔══╝{Fore.CYAN}                              ║
║   {Fore.GREEN}██████╔╝██║   ██║   ██║   {Fore.YELLOW} ████████╗██████╗  {Fore.CYAN}         ║
║   {Fore.GREEN}██╔══██╗██║   ██║   ██║   {Fore.YELLOW} ╚══██╔══╝██╔══██╗ {Fore.CYAN}         ║
║   {Fore.GREEN}██████╔╝╚██████╔╝   ██║   {Fore.YELLOW}    ██║   ██║  ██║ {Fore.CYAN}         ║
║   {Fore.GREEN}╚═════╝  ╚═════╝    ╚═╝   {Fore.YELLOW}    ╚═╝   ╚═╝  ╚═╝ {Fore.CYAN}         ║
║                                                          ║
║   {Fore.WHITE}Bot de Trading de Criptomonedas v1.0{Fore.CYAN}                  ║
║   {Fore.WHITE}Exchange: Binance  |  Indicadores: RSI+EMA+MACD+BB{Fore.CYAN}    ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""
    print(banner)


def mostrar_config(bot: BotTrading) -> None:
    """Muestra la configuración actual del bot."""
    config = bot.config
    exchange = config.get("exchange", {})
    trading = config.get("trading", {})
    ind = config.get("indicadores", {})
    est = config.get("estrategia", {})
    riesgo = config.get("riesgo", {})

    testnet_texto = (
        f"{Fore.GREEN}Sí (sandbox)" if exchange.get("testnet")
        else f"{Fore.RED}No (dinero real)"
    )

    print(f"\n{Fore.CYAN}  ┌──────────────────────────────────────────────┐")
    print(f"{Fore.CYAN}  │  📋 CONFIGURACIÓN ACTUAL                     │")
    print(f"{Fore.CYAN}  ├──────────────────────────────────────────────┤")
    print(f"{Fore.WHITE}  │  Exchange:       Binance                     │")
    print(f"{Fore.WHITE}  │  Testnet:        {testnet_texto}{Fore.WHITE}                │")
    print(f"{Fore.WHITE}  │  Par:            {trading.get('symbol', 'BTC/USDT'):<29}│")
    print(f"{Fore.WHITE}  │  Timeframe:      {trading.get('timeframe', '15m'):<29}│")
    print(f"{Fore.WHITE}  │  Intervalo:      {trading.get('intervalo_analisis_segundos', 30)}s{' ' * 24}│")
    print(f"{Fore.CYAN}  ├──────────────────────────────────────────────┤")
    print(f"{Fore.MAGENTA}  │  📊 Indicadores                              │")
    print(f"{Fore.WHITE}  │  RSI período:    {ind.get('rsi_periodo', 14):<29}│")
    print(f"{Fore.WHITE}  │  EMA rápida:     {ind.get('ema_rapida', 20):<29}│")
    print(f"{Fore.WHITE}  │  EMA lenta:      {ind.get('ema_lenta', 50):<29}│")
    print(f"{Fore.WHITE}  │  MACD:           {ind.get('macd_fast', 12)}/{ind.get('macd_slow', 26)}/{ind.get('macd_signal', 9)}{' ' * 22}│")
    print(f"{Fore.WHITE}  │  Bollinger:      {ind.get('bollinger_periodo', 20)} (std: {ind.get('bollinger_std', 2)}){' ' * 16}│")
    print(f"{Fore.CYAN}  ├──────────────────────────────────────────────┤")
    print(f"{Fore.YELLOW}  │  ⚠ Riesgo                                    │")
    print(f"{Fore.WHITE}  │  Máx por op:     {riesgo.get('max_capital_por_operacion_pct', 5)}%{' ' * 25}│")
    print(f"{Fore.WHITE}  │  Stop loss:      {est.get('stop_loss_pct', 2)}%{' ' * 25}│")
    print(f"{Fore.WHITE}  │  Take profit:    {est.get('take_profit_pct', 4)}%{' ' * 25}│")
    print(f"{Fore.WHITE}  │  Pérdida diaria: {riesgo.get('limite_perdida_diaria_pct', 10)}%{' ' * 24}│")
    print(f"{Fore.WHITE}  │  RSI compra <    {est.get('rsi_compra', 35):<29}│")
    print(f"{Fore.WHITE}  │  RSI venta >     {est.get('rsi_venta', 65):<29}│")
    print(f"{Fore.CYAN}  └──────────────────────────────────────────────┘")


def mostrar_menu() -> str:
    """
    Muestra el menú principal y devuelve la opción seleccionada.

    Returns:
        La opción como string ("1", "2", "3", "4")
    """
    print(f"\n{Fore.CYAN}  ┌──────────────────────────────────────────────┐")
    print(f"{Fore.CYAN}  │  {Fore.WHITE}🎮 MENÚ PRINCIPAL{Fore.CYAN}                             │")
    print(f"{Fore.CYAN}  ├──────────────────────────────────────────────┤")
    print(f"{Fore.CYAN}  │                                              │")
    print(f"{Fore.CYAN}  │  {Fore.GREEN}[1]{Fore.WHITE} 🤖 Modo AUTOMÁTICO{Fore.CYAN}                      │")
    print(f"{Fore.CYAN}  │      {Fore.WHITE}El bot analiza y opera solo{Fore.CYAN}              │")
    print(f"{Fore.CYAN}  │                                              │")
    print(f"{Fore.CYAN}  │  {Fore.GREEN}[2]{Fore.WHITE} 👤 Modo MANUAL{Fore.CYAN}                          │")
    print(f"{Fore.CYAN}  │      {Fore.WHITE}Señales con confirmación del usuario{Fore.CYAN}     │")
    print(f"{Fore.CYAN}  │                                              │")
    print(f"{Fore.CYAN}  │  {Fore.GREEN}[3]{Fore.WHITE} 📋 Ver configuración actual{Fore.CYAN}             │")
    print(f"{Fore.CYAN}  │                                              │")
    print(f"{Fore.CYAN}  │  {Fore.GREEN}[4]{Fore.WHITE} 🚪 Salir{Fore.CYAN}                                │")
    print(f"{Fore.CYAN}  │                                              │")
    print(f"{Fore.CYAN}  └──────────────────────────────────────────────┘")
    print(f"\n{Fore.WHITE}  Elegí una opción: ", end="")

    try:
        return input().strip()
    except (EOFError, KeyboardInterrupt):
        return "4"


def main() -> None:
    """Punto de entrada principal del programa."""
    mostrar_banner()

    # ── Crear instancia del bot ──
    bot = BotTrading()

    # ── Conectar al exchange ──
    print(f"\n{Fore.CYAN}  ⏳ Conectando al exchange...")
    if not bot.conectar_exchange():
        print(f"\n{Fore.RED}  ❌ No se pudo conectar. Verificá tu configuración.")
        print(f"{Fore.RED}  Saliendo...\n")
        sys.exit(1)

    # ── Bucle del menú principal ──
    while True:
        opcion = mostrar_menu()

        if opcion == "1":
            # Modo automático
            print(f"\n{Fore.YELLOW}{'═' * 55}")
            print(f"{Fore.YELLOW}  ⚠  MODO AUTOMÁTICO")
            print(f"{Fore.YELLOW}  El bot ejecutará órdenes SIN confirmación.")
            testnet = bot.config.get("exchange", {}).get("testnet", True)
            if not testnet:
                print(f"{Fore.RED}  ⚠  ¡ESTÁS EN MODO PRODUCCIÓN CON DINERO REAL!")
            print(f"{Fore.YELLOW}{'═' * 55}")
            print(f"\n{Fore.WHITE}  ¿Continuar? (S/N): ", end="")

            try:
                confirma = input().strip().upper()
            except (EOFError, KeyboardInterrupt):
                continue

            if confirma == "S":
                bot.iniciar(modo="automatico")

        elif opcion == "2":
            # Modo manual
            bot.iniciar(modo="manual")

        elif opcion == "3":
            # Ver configuración
            mostrar_config(bot)

        elif opcion == "4":
            # Salir
            print(f"\n{Fore.CYAN}  👋 ¡Hasta la próxima! Operá con responsabilidad.\n")
            sys.exit(0)

        else:
            print(f"{Fore.RED}  ❌ Opción no válida. Intentá de nuevo.")


if __name__ == "__main__":
    main()
