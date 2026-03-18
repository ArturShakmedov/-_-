"""
backtester.py — Портфельный бэктестер для нескольких активов одновременно.

Алгоритм:
  1. Принимает данные по всем активам из watchlist (OHLCV + вероятности от модели).
  2. Строит мастер-таймлайн — объединение всех временных меток.
  3. На каждом баре:
       а) Проверяет SL/TP для открытых позиций.
       б) Проверяет SELL-сигнал (вероятность < sell_threshold).
       в) Ранжирует доступные BUY-возможности.
       г) Открывает позиции для топ-N активов (при наличии слотов и капитала).
  4. В конце закрывает все оставшиеся позиции по последней цене.
  5. Рассчитывает итоговые метрики портфеля.

Размер позиции определяет PortfolioManager (Kelly-inspired, по уверенности сигнала).
"""

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from portfolio_manager import PortfolioManager
from risk_manager import RiskManager

logger = logging.getLogger(__name__)


class PortfolioBacktester:
    def __init__(self, config: dict, risk_manager: RiskManager):
        self.config          = config
        self.rm              = risk_manager
        self.initial_balance = config.get("initial_balance", 10000.0)
        self.buy_threshold   = config.get("signal_threshold_buy",  0.58)
        self.sell_threshold  = config.get("signal_threshold_sell", 0.42)
        self.max_positions   = config.get("max_positions", 3)
        self.max_alloc_pct   = config.get("max_allocation_pct", 0.40)

    def run(
        self,
        asset_data:  Dict[str, pd.DataFrame],   # {symbol: OHLCV df}
        asset_probs: Dict[str, pd.Series],       # {symbol: probability Series}
    ) -> dict:
        """
        Запускает портфельный бэктест.

        Args:
            asset_data:  {symbol: OHLCV DataFrame (индекс — datetime)}
            asset_probs: {symbol: pd.Series с вероятностями роста}

        Returns:
            {trades, equity_curve, metrics, final_balance, per_symbol_stats}
        """
        # Вспомогательный портфель (только для расчётов, без БД)
        portfolio = PortfolioManager(self.config, self.rm)
        portfolio.reset()

        trades:       List[dict] = []
        equity_curve: List[dict] = []

        # ── Мастер-таймлайн ──────────────────────────────────────────────────
        all_ts: set = set()
        for df in asset_data.values():
            all_ts.update(df.index.tolist())
        master_timeline = sorted(all_ts)

        logger.info(
            f"Бэктест: {len(asset_data)} активов | "
            f"{len(master_timeline)} уникальных баров"
        )

        for ts in master_timeline:

            # ── 1. Управление открытыми позициями ────────────────────────────
            for symbol in list(portfolio.positions.keys()):
                df   = asset_data.get(symbol)
                probs = asset_probs.get(symbol)
                if df is None or ts not in df.index:
                    continue

                row  = df.loc[ts]
                pos  = portfolio.positions[symbol]
                prob = float(probs.loc[ts]) if ts in probs.index else None

                # Стоп-лосс
                if row["low"] <= pos["stop_loss"]:
                    ep = self.rm.apply_slippage_sell(pos["stop_loss"])
                    trade = self._close(portfolio, symbol, ep, ts, "stop_loss")
                    trades.append(trade)
                    continue

                # Тейк-профит
                if row["high"] >= pos["take_profit"]:
                    ep = self.rm.apply_slippage_sell(pos["take_profit"])
                    trade = self._close(portfolio, symbol, ep, ts, "take_profit")
                    trades.append(trade)
                    continue

                # SELL-сигнал от модели
                if prob is not None and prob <= self.sell_threshold:
                    ep = self.rm.apply_slippage_sell(float(row["close"]))
                    trade = self._close(portfolio, symbol, ep, ts, "signal")
                    trades.append(trade)

            # ── 2. Поиск новых возможностей ───────────────────────────────────
            if len(portfolio.positions) < self.max_positions:
                candidates = []
                for symbol, probs in asset_probs.items():
                    if not portfolio.can_open(symbol):
                        continue
                    if ts not in probs.index:
                        continue
                    prob = float(probs.loc[ts])
                    if prob >= self.buy_threshold:
                        candidates.append((symbol, prob))

                # Лучшие возможности первыми
                candidates.sort(key=lambda x: x[1], reverse=True)

                for symbol, prob in candidates:
                    if len(portfolio.positions) >= self.max_positions:
                        break
                    if ts not in asset_data[symbol].index:
                        continue

                    price       = float(asset_data[symbol].loc[ts, "close"])
                    entry_price = self.rm.apply_slippage_buy(price)
                    alloc       = self._calc_alloc(portfolio.balance, prob)
                    units       = alloc / entry_price if entry_price > 0 else 0
                    cost        = self.rm.calc_entry_cost(entry_price, units)

                    if units > 0 and cost <= portfolio.balance * 0.98:
                        portfolio.balance -= cost
                        portfolio.positions[symbol] = {
                            "entry_time":  ts,
                            "entry_price": entry_price,
                            "units":       units,
                            "cost":        cost,
                            "stop_loss":   self.rm.calc_stop_loss(entry_price),
                            "take_profit": self.rm.calc_take_profit(entry_price),
                        }

            # ── 3. Mark-to-market equity ──────────────────────────────────────
            prices_now = {
                sym: float(asset_data[sym].loc[ts, "close"])
                for sym in portfolio.positions
                if sym in asset_data and ts in asset_data[sym].index
            }
            equity = portfolio.total_equity(prices_now)
            equity_curve.append({"timestamp": ts.isoformat(), "equity": round(equity, 2)})

        # ── Закрываем оставшиеся позиции ─────────────────────────────────────
        for symbol in list(portfolio.positions.keys()):
            df = asset_data.get(symbol)
            if df is not None:
                last_price = float(df["close"].iloc[-1])
                ep = self.rm.apply_slippage_sell(last_price)
                trade = self._close(portfolio, symbol, ep, df.index[-1], "end_of_data")
                trades.append(trade)

        metrics          = self._calc_metrics(trades, equity_curve)
        per_symbol_stats = self._per_symbol(trades)

        logger.info(
            f"Бэктест завершён: {len(trades)} сделок | "
            f"Итог: ${portfolio.balance:.2f} | "
            f"Доходность: {metrics.get('total_return_pct', 0):.1f}%"
        )

        return {
            "trades":           trades,
            "equity_curve":     equity_curve,
            "metrics":          metrics,
            "final_balance":    round(portfolio.balance, 2),
            "per_symbol_stats": per_symbol_stats,
        }

    # ── Вспомогательные методы ────────────────────────────────────────────────

    def _calc_alloc(self, balance: float, probability: float) -> float:
        """Kelly-inspired размер позиции."""
        base       = balance / self.max_positions
        confidence = max(0.0, (probability - 0.5) / 0.5)
        scale      = 0.7 + confidence * 0.6
        return min(base * scale, self.max_alloc_pct * balance)

    def _close(
        self,
        portfolio: PortfolioManager,
        symbol: str,
        exit_price: float,
        ts,
        reason: str,
    ) -> dict:
        pos = portfolio.positions.pop(symbol)
        pnl = self.rm.calc_pnl(pos["entry_price"], exit_price, pos["units"])
        portfolio.balance += pos["cost"] + pnl

        return {
            "symbol":        symbol,
            "entry_time":    pos["entry_time"].isoformat()
                             if hasattr(pos["entry_time"], "isoformat")
                             else str(pos["entry_time"]),
            "entry_price":   round(pos["entry_price"], 6),
            "exit_time":     ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "exit_price":    round(exit_price, 6),
            "units":         pos["units"],
            "pnl":           round(pnl, 4),
            "pnl_pct":       round(self.rm.pnl_pct(pos["entry_price"], exit_price), 4),
            "exit_reason":   reason,
            "balance_after": round(portfolio.balance, 2),
        }

    def _calc_metrics(self, trades: List[dict], equity_curve: List[dict]) -> dict:
        if not trades:
            return {"error": "Нет завершённых сделок"}

        pnls    = [t["pnl"] for t in trades]
        winning = [p for p in pnls if p > 0]
        losing  = [p for p in pnls if p <= 0]

        equities  = [e["equity"] for e in equity_curve]
        eq_series = pd.Series(equities, dtype=float)
        returns   = eq_series.pct_change().dropna()

        peak    = eq_series.cummax()
        dd      = (eq_series - peak) / peak
        max_dd  = float(dd.min()) * 100

        sharpe = 0.0
        if returns.std() > 0:
            sharpe = float(returns.mean() / returns.std() * np.sqrt(8760))

        profit_factor = (
            abs(sum(winning)) / abs(sum(losing))
            if losing and sum(losing) != 0 else 999.0
        )

        total_return = (equities[-1] / self.initial_balance - 1) * 100 if equities else 0

        return {
            "total_trades":     len(trades),
            "winning_trades":   len(winning),
            "losing_trades":    len(losing),
            "win_rate":         round(len(winning) / len(trades), 4),
            "total_pnl":        round(sum(pnls), 2),
            "total_return_pct": round(total_return, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio":     round(sharpe, 3),
            "profit_factor":    round(profit_factor, 3),
            "avg_win":          round(np.mean(winning), 2) if winning else 0,
            "avg_loss":         round(np.mean(losing), 2)  if losing  else 0,
            "avg_pnl_pct":      round(np.mean([t["pnl_pct"] for t in trades]), 2),
        }

    def _per_symbol(self, trades: List[dict]) -> dict:
        """Статистика по каждому символу отдельно."""
        stats: dict = {}
        for t in trades:
            sym = t["symbol"]
            if sym not in stats:
                stats[sym] = {"trades": 0, "pnl": 0.0, "wins": 0}
            stats[sym]["trades"] += 1
            stats[sym]["pnl"]    += t["pnl"]
            if t["pnl"] > 0:
                stats[sym]["wins"] += 1

        for sym, s in stats.items():
            s["pnl"]      = round(s["pnl"], 2)
            s["win_rate"] = round(s["wins"] / s["trades"], 2) if s["trades"] else 0

        return stats
