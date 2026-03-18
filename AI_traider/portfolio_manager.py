"""
portfolio_manager.py — Управление единым счётом и распределением капитала
                        между несколькими активами.

Ключевые функции:
  - Хранит открытые позиции по всем активам (positions dict)
  - Рассчитывает, сколько капитала выделить на каждую новую сделку
    (на основе уверенности сигнала — чем выше вероятность, тем больше лот)
  - Ранжирует торговые возможности по качеству сигнала
  - Ограничивает max_positions одновременных позиций

Алгоритм распределения капитала (Kelly-inspired):
  base_alloc  = balance / max_positions
  confidence  = (probability - 0.5) / 0.5        ← нормируем [0.5..1] → [0..1]
  scale       = 0.7 + confidence * 0.6             ← диапазон 0.7x … 1.3x
  alloc       = min(base_alloc * scale, max_alloc_pct * balance)
"""

import logging
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)


class PortfolioManager:
    """
    Менеджер единого портфеля для multi-asset торговли.

    Атрибуты:
        balance   — свободный кэш (не вложенный в позиции)
        positions — {symbol: position_dict} открытые позиции
    """

    def __init__(self, config: dict, risk_manager):
        self.rm              = risk_manager
        self.initial_balance = config.get("initial_balance", 10000.0)
        self.max_positions   = config.get("max_positions", 3)
        self.max_alloc_pct   = config.get("max_allocation_pct", 0.40)

        self.balance:   float              = self.initial_balance
        self.positions: Dict[str, dict]    = {}

    # ── Проверки ─────────────────────────────────────────────────────────────

    def can_open(self, symbol: str) -> bool:
        """Можно ли открыть позицию по данному символу."""
        return (
            symbol not in self.positions
            and len(self.positions) < self.max_positions
        )

    def total_equity(self, current_prices: Dict[str, float] = None) -> float:
        """
        Полный капитал: кэш + рыночная стоимость всех позиций.
        current_prices: {symbol: price} — если None, используем цены входа.
        """
        equity = self.balance
        for sym, pos in self.positions.items():
            price = (current_prices or {}).get(sym, pos["entry_price"])
            unrealized = self.rm.calc_pnl(pos["entry_price"], price, pos["units"])
            equity += pos["cost"] + unrealized
        return round(equity, 2)

    # ── Распределение капитала ────────────────────────────────────────────────

    def calc_allocation(self, probability: float) -> float:
        """
        Вычисляет сумму USD для новой позиции.

        Чем выше уверенность модели (probability), тем больше лот.
        Никогда не превышает max_alloc_pct * balance.
        """
        if self.balance <= 0:
            return 0.0

        # Базовая доля: делим баланс поровну на max_positions слотов
        base_alloc = self.balance / self.max_positions

        # Масштаб по уверенности: prob 0.58 → ~0.7x, prob 0.80 → ~1.3x
        confidence = max(0.0, (probability - 0.5) / 0.5)
        scale      = 0.7 + confidence * 0.6

        alloc = min(base_alloc * scale, self.max_alloc_pct * self.balance)
        return round(alloc, 4)

    # ── Ранжирование сигналов ─────────────────────────────────────────────────

    def rank_opportunities(
        self,
        scan_results: List[dict],
        buy_threshold: float = 0.58,
    ) -> List[dict]:
        """
        Из результатов сканера выбирает лучшие возможности для входа.

        Правила:
          1. Сигнал должен быть BUY (вероятность >= buy_threshold)
          2. Позиция по этому активу ещё не открыта
          3. Сортировка по убыванию вероятности (лучшая — первая)

        Returns список dict: [{symbol, probability, price, ...}]
        """
        candidates = [
            r for r in scan_results
            if r.get("signal") == "BUY"
            and self.can_open(r["symbol"])
        ]
        candidates.sort(key=lambda x: x["probability"], reverse=True)
        return candidates

    # ── Сброс состояния ───────────────────────────────────────────────────────

    def reset(self):
        """Сбрасывает портфель к начальному состоянию (используется при старте)."""
        self.balance   = self.initial_balance
        self.positions = {}
        logger.info(f"Портфель сброшен: баланс=${self.balance:.2f}, позиций=0")

    # ── Отчёт ─────────────────────────────────────────────────────────────────

    def summary(self, current_prices: Dict[str, float] = None) -> dict:
        """Сводка текущего состояния портфеля."""
        equity = self.total_equity(current_prices)
        return {
            "cash":         round(self.balance, 2),
            "equity":       equity,
            "n_positions":  len(self.positions),
            "max_positions": self.max_positions,
            "pnl":          round(equity - self.initial_balance, 2),
            "pnl_pct":      round((equity / self.initial_balance - 1) * 100, 2),
            "positions":    {
                sym: {
                    "entry_price":  round(pos["entry_price"], 6),
                    "units":        round(pos["units"], 8),
                    "cost":         round(pos["cost"], 2),
                    "stop_loss":    round(pos["stop_loss"], 6),
                    "take_profit":  round(pos["take_profit"], 6),
                    "entry_time":   str(pos["entry_time"]),
                }
                for sym, pos in self.positions.items()
            },
        }
