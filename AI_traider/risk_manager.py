"""
risk_manager.py — Расчёт размера позиции, стоп-лосса, тейк-профита и P&L.

Принципы:
  - Риск на сделку: не более risk_per_trade% от капитала
  - Стоп-лосс и тейк-профит задаются в % от цены входа
  - Комиссия снимается при открытии и закрытии позиции
  - Проскальзывание учитывается как сдвиг цены исполнения
"""

import logging

logger = logging.getLogger(__name__)


class RiskManager:
    """Менеджер риска для торгового симулятора."""

    def __init__(self, config: dict):
        self.risk_per_trade   = config.get("risk_per_trade",   0.02)   # 2%
        self.stop_loss_pct    = config.get("stop_loss_pct",    0.03)   # 3%
        self.take_profit_pct  = config.get("take_profit_pct",  0.06)   # 6%
        self.commission       = config.get("commission",       0.001)  # 0.1%
        self.slippage         = config.get("slippage",         0.0005) # 0.05%

    # ── Размер позиции ────────────────────────────────────────────────────────

    def calc_position_size(self, balance: float, entry_price: float) -> float:
        """
        Вычисляет количество единиц актива для покупки.

        Логика: риск в $ = balance * risk_per_trade
                Стоп в $ = entry_price * stop_loss_pct
                Units     = риск в $ / стоп в $
        """
        risk_amount   = balance * self.risk_per_trade
        stop_distance = entry_price * self.stop_loss_pct
        if stop_distance <= 0:
            return 0.0
        return risk_amount / stop_distance

    # ── Цены исполнения ───────────────────────────────────────────────────────

    def apply_slippage_buy(self, price: float) -> float:
        """Цена покупки с учётом проскальзывания (хуже = выше)."""
        return price * (1 + self.slippage)

    def apply_slippage_sell(self, price: float) -> float:
        """Цена продажи с учётом проскальзывания (хуже = ниже)."""
        return price * (1 - self.slippage)

    # ── Уровни SL/TP ─────────────────────────────────────────────────────────

    def calc_stop_loss(self, entry_price: float) -> float:
        return entry_price * (1 - self.stop_loss_pct)

    def calc_take_profit(self, entry_price: float) -> float:
        return entry_price * (1 + self.take_profit_pct)

    # ── Финансовые расчёты ────────────────────────────────────────────────────

    def calc_entry_cost(self, entry_price: float, units: float) -> float:
        """Стоимость открытия позиции (с комиссией)."""
        return entry_price * units * (1 + self.commission)

    def calc_pnl(self, entry_price: float, exit_price: float, units: float) -> float:
        """
        Чистый P&L с учётом комиссий на входе и выходе.

        PnL = (exit - entry) * units - комиссия_входа - комиссия_выхода
        """
        gross_pnl         = (exit_price - entry_price) * units
        entry_commission  = entry_price * units * self.commission
        exit_commission   = exit_price  * units * self.commission
        return gross_pnl - entry_commission - exit_commission

    def pnl_pct(self, entry_price: float, exit_price: float) -> float:
        """P&L в процентах (без учёта комиссии, для отображения)."""
        return (exit_price / entry_price - 1) * 100
