"""
=================================================================
  RISK.PY — Gestión de riesgo y registro de operaciones
=================================================================
Controla:
  • Tamaño de posición (máximo % del capital por operación)
  • Límite de pérdida diaria (detiene el bot automáticamente)
  • Registro de todas las operaciones en CSV
=================================================================
"""

import csv
import os
from dataclasses import dataclass
from datetime import datetime, date
from typing import Optional


@dataclass
class Operacion:
    """Registro de una operación ejecutada."""
    timestamp: str
    tipo: str           # "LONG", "SHORT", "CERRAR_LONG", "CERRAR_SHORT"
    symbol: str
    precio: float
    cantidad: float
    valor_total: float
    motivo: str
    pnl: Optional[float] = None  # Solo para cierres


class GestorRiesgo:
    """
    Gestiona el riesgo de las operaciones del bot.

    Responsabilidades:
      - Calcular el tamaño de posición respetando el límite de capital
      - Rastrear las pérdidas y ganancias del día
      - Detener el bot si se supera el límite de pérdida diaria
      - Registrar cada operación en un archivo CSV para auditoría
    """

    def __init__(self, config: dict, archivo_csv: str = "operaciones.csv"):
        """
        Args:
            config: diccionario completo de configuración
            archivo_csv: ruta del archivo donde se loggean las operaciones
        """
        riesgo = config.get("riesgo", {})
        self.max_capital_pct: float = riesgo.get("max_capital_por_operacion_pct", 5.0)
        self.limite_perdida_pct: float = riesgo.get("limite_perdida_diaria_pct", 10.0)
        self.monto_fijo: float = riesgo.get("monto_fijo_por_operacion", 0.0)

        self.archivo_csv = archivo_csv

        # ── Estado interno ──
        self.capital_inicial_dia: float = 0.0
        self.pnl_dia: float = 0.0
        self.fecha_actual: date = date.today()
        self.operaciones_hoy: list[Operacion] = []
        self.detenido_por_perdida: bool = False

        # ── Crear el CSV con encabezados si no existe ──
        self._inicializar_csv()

    # ─────────────────────────────────────────────────────────
    # Inicialización del archivo CSV de operaciones
    # ─────────────────────────────────────────────────────────
    def _inicializar_csv(self) -> None:
        """Crea el archivo CSV con encabezados si no existe."""
        if not os.path.exists(self.archivo_csv):
            with open(self.archivo_csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "timestamp", "tipo", "symbol", "precio",
                    "cantidad", "valor_total", "motivo", "pnl",
                ])

    # ─────────────────────────────────────────────────────────
    # Reinicio diario
    # ─────────────────────────────────────────────────────────
    def verificar_nuevo_dia(self, capital_actual: float) -> None:
        """
        Si cambió el día, reinicia los contadores de P&L diario.
        Debe llamarse al inicio de cada ciclo de análisis.
        """
        hoy = date.today()
        if hoy != self.fecha_actual:
            self.fecha_actual = hoy
            self.capital_inicial_dia = capital_actual
            self.pnl_dia = 0.0
            self.operaciones_hoy = []
            self.detenido_por_perdida = False

    def establecer_capital_inicial(self, capital: float) -> None:
        """Establece el capital inicial del día (se llama al arrancar)."""
        self.capital_inicial_dia = capital

    # ─────────────────────────────────────────────────────────
    # Cálculo de tamaño de posición
    # ─────────────────────────────────────────────────────────
    def calcular_tamano_posicion(
        self, capital_disponible: float, precio_actual: float,
        confianza: Optional[float] = None
    ) -> float:
        """
        Calcula la cantidad máxima a comprar respetando los límites
        de riesgo por operación, con position sizing dinámico.

        Lógica:
          - Si hay un monto fijo configurado (monto_fijo_por_operacion > 0),
            usa ese monto exacto en USDT.
          - Si no, usa el porcentaje del capital disponible.
          - En ambos casos, nunca supera el capital disponible.
          - Position sizing dinámico: si se pasa una confianza, el monto
            base se reduce cuando la confianza es baja. Nunca se amplifica
            por encima del límite configurado, así la orden siempre pasa
            la validación de validar_orden().

        Args:
            capital_disponible: USDT disponible en la cuenta
            precio_actual: precio actual del activo
            confianza: nivel de confianza del modelo (0-100) o None
                       para usar el tamaño base completo

        Returns:
            Cantidad del activo a comprar (ej: 0.0025 BTC)
        """
        if self.monto_fijo > 0:
            # Modo monto fijo: usar exactamente esa cantidad de USDT
            capital_usar = min(self.monto_fijo, capital_disponible)
        else:
            # Modo porcentaje: usar % del capital disponible
            capital_usar = capital_disponible * (self.max_capital_pct / 100.0)

        # ── Position sizing dinámico según confianza ──
        # El multiplicador solo REDUCE el tamaño (nunca supera el límite):
        #   ≥80%: tamaño completo | 70-80%: 0.85x | 62-70%: 0.7x | <62%: 0.5x
        if confianza is not None:
            if confianza >= 80:
                multiplicador = 1.0
            elif confianza >= 70:
                multiplicador = 0.85
            elif confianza >= 62:
                multiplicador = 0.7
            else:
                multiplicador = 0.5
            capital_usar *= multiplicador

        # Nunca superar el capital disponible
        capital_usar = min(capital_usar, capital_disponible)

        # Convertir a cantidad del activo
        cantidad = capital_usar / precio_actual

        return cantidad

    # ─────────────────────────────────────────────────────────
    # Verificación de límite de pérdida diaria
    # ─────────────────────────────────────────────────────────
    def verificar_limite_perdida(self) -> bool:
        """
        Verifica si se ha superado el límite de pérdida diaria.

        Returns:
            True si el bot DEBE detenerse (pérdida excesiva)
        """
        if self.capital_inicial_dia <= 0:
            return False

        perdida_pct = abs(self.pnl_dia) / self.capital_inicial_dia * 100

        if self.pnl_dia < 0 and perdida_pct >= self.limite_perdida_pct:
            self.detenido_por_perdida = True
            return True

        return False

    # ─────────────────────────────────────────────────────────
    # Validación pre-orden
    # ─────────────────────────────────────────────────────────
    def validar_orden(
        self, tipo: str, cantidad: float, precio: float, capital_disponible: float
    ) -> tuple[bool, str]:
        """
        Valida una orden antes de ejecutarla.

        Args:
            tipo: "LONG", "SHORT", "CERRAR_LONG", "CERRAR_SHORT"
            cantidad: cantidad del activo
            precio: precio actual
            capital_disponible: USDT disponible

        Returns:
            Tupla (es_valida, mensaje_error_o_ok)
        """
        # Verificar que el bot no esté detenido por pérdidas
        if self.detenido_por_perdida:
            return False, (
                "❌ Bot detenido: se superó el límite de pérdida diaria "
                f"({self.limite_perdida_pct}%)"
            )

        if tipo in ("LONG", "SHORT"):
            valor_orden = cantidad * precio

            # Determinar el límite según el modo configurado
            if self.monto_fijo > 0:
                capital_max = min(self.monto_fijo, capital_disponible)
            else:
                capital_max = capital_disponible * (self.max_capital_pct / 100.0)

            if valor_orden > capital_max * 1.01:  # 1% de tolerancia
                return False, (
                    f"❌ Orden excede el límite por operación: "
                    f"${valor_orden:.2f} > ${capital_max:.2f}"
                )

            # Verificar fondos suficientes
            if valor_orden > capital_disponible:
                return False, (
                    f"❌ Capital insuficiente: se necesitan "
                    f"${valor_orden:.2f}, disponible: ${capital_disponible:.2f}"
                )

        if cantidad <= 0:
            return False, "❌ La cantidad debe ser mayor a 0"

        return True, "✅ Orden validada correctamente"

    # ─────────────────────────────────────────────────────────
    # Registro de operaciones
    # ─────────────────────────────────────────────────────────
    def registrar_operacion(
        self,
        tipo: str,
        symbol: str,
        precio: float,
        cantidad: float,
        motivo: str,
        pnl: Optional[float] = None,
    ) -> Operacion:
        """
        Registra una operación en memoria y en el archivo CSV.

        Args:
            tipo: "LONG", "SHORT", "CERRAR_LONG" o "CERRAR_SHORT"
            symbol: par de trading (ej: "BTC/USDT")
            precio: precio de ejecución
            cantidad: cantidad del activo
            motivo: razón de la operación
            pnl: ganancia/pérdida (solo para cierres)

        Returns:
            La operación registrada
        """
        ahora = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        valor_total = precio * cantidad

        op = Operacion(
            timestamp=ahora,
            tipo=tipo,
            symbol=symbol,
            precio=precio,
            cantidad=cantidad,
            valor_total=valor_total,
            motivo=motivo,
            pnl=pnl,
        )

        # Actualizar P&L diario
        if pnl is not None:
            self.pnl_dia += pnl

        self.operaciones_hoy.append(op)

        # Escribir al CSV
        with open(self.archivo_csv, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([
                op.timestamp, op.tipo, op.symbol, f"{op.precio:.8f}",
                f"{op.cantidad:.8f}", f"{op.valor_total:.2f}",
                op.motivo, f"{op.pnl:.2f}" if op.pnl is not None else "",
            ])

        return op

    # ─────────────────────────────────────────────────────────
    # Resumen del día
    # ─────────────────────────────────────────────────────────
    def resumen_dia(self) -> dict:
        """
        Devuelve un resumen de las operaciones del día actual.

        Returns:
            Diccionario con estadísticas del día
        """
        longs = [o for o in self.operaciones_hoy if o.tipo == "LONG"]
        shorts = [o for o in self.operaciones_hoy if o.tipo == "SHORT"]
        cierres = [o for o in self.operaciones_hoy if o.tipo.startswith("CERRAR")]
        pnl_pct = 0.0
        if self.capital_inicial_dia > 0:
            pnl_pct = (self.pnl_dia / self.capital_inicial_dia) * 100

        return {
            "fecha": self.fecha_actual.strftime("%Y-%m-%d"),
            "operaciones_total": len(self.operaciones_hoy),
            "longs": len(longs),
            "shorts": len(shorts),
            "cierres": len(cierres),
            "pnl_usdt": self.pnl_dia,
            "pnl_pct": pnl_pct,
            "capital_inicial": self.capital_inicial_dia,
            "detenido": self.detenido_por_perdida,
        }
