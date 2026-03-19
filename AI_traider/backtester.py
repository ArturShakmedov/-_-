"""
backtester.py — Портфельный бэктестер v3.

Новинки:
  - Кредитное плечо: 2x при prob>70%, 3x при prob>78%
  - BTC макро-фильтр: не открываем лонги когда BTC ниже EMA50
  - Trailing stop (опционально)
  - Max concurrent positions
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
        self.sell_threshold  = config.get("signal_threshold_sell", 0.30)
        self.max_positions   = config.get("max_concurrent_positions", 5)
        self.max_alloc_pct   = config.get("max_allocation_pct", 0.20)
        self.trailing_pct    = config.get("trailing_stop_pct", 0.0)
        self.trailing_act    = config.get("trailing_activation_pct", 0.0)

        # Кредитное плечо
        lev_cfg = config.get("leverage", {})
        self.leverage_enabled = lev_cfg.get("enabled", False)
        self.lev_2x_thresh    = lev_cfg.get("level_2x", 0.70)
        self.lev_3x_thresh    = lev_cfg.get("level_3x", 0.78)
        self.max_leverage     = lev_cfg.get("max_leverage", 3)

    # ── Вычисление плеча ──────────────────────────────────────────────────────
    def _get_leverage(self, prob: float) -> float:
        if not self.leverage_enabled:
            return 1.0
        if prob >= self.lev_3x_thresh and self.max_leverage >= 3:
            return 3.0
        if prob >= self.lev_2x_thresh and self.max_leverage >= 2:
            return 2.0
        return 1.0

    def run(
        self,
        asset_data:     Dict[str, pd.DataFrame],
        asset_probs:    Dict[str, pd.Series],
        asset_features: Optional[Dict[str, pd.DataFrame]] = None,
    ) -> dict:
        portfolio = PortfolioManager(self.config, self.rm)
        portfolio.reset()

        trades:       List[dict] = []
        equity_curve: List[dict] = []

        # BTC данные для макро-фильтра
        btc_data = asset_data.get("BTC-USD")
        btc_feats = asset_features.get("BTC-USD") if asset_features else None

        # ── Мастер-таймлайн ──────────────────────────────────────────────────
        all_ts: set = set()
        for df in asset_data.values():
            all_ts.update(df.index.tolist())
        master_timeline = sorted(all_ts)

        logger.info(
            f"Бэктест: {len(asset_data)} активов | "
            f"{len(master_timeline)} баров | "
            f"плечо={'вкл' if self.leverage_enabled else 'выкл'}"
        )

        for ts in master_timeline:

            # ── BTC макро-фильтр ──────────────────────────────────────────────
            # Не открываем новые позиции если BTC ниже EMA50 (медвежий рынок)
            btc_in_uptrend = True
            if btc_feats is not None and ts in btc_feats.index:
                btc_trend_ratio = btc_feats.loc[ts].get("price_ema50_ratio", 1.0)
                btc_in_uptrend  = btc_trend_ratio >= 0.97  # BTC в пределах 3% от EMA50

            # ── 1. Управление открытыми позициями ────────────────────────────
            for symbol in list(portfolio.positions.keys()):
                df    = asset_data.get(symbol)
                probs = asset_probs.get(symbol)
                if df is None or ts not in df.index:
                    continue

                row  = df.loc[ts]
                pos  = portfolio.positions[symbol]
                prob = float(probs.loc[ts]) if ts in probs.index else None

                # Обновляем trailing stop если включён
                if self.trailing_pct > 0:
                    peak = pos.get("peak_price", pos["entry_price"])
                    peak = max(peak, float(row["high"]))
                    pos["peak_price"] = peak
                    gain_pct = (peak - pos["entry_price"]) / pos["entry_price"]
                    if gain_pct >= self.trailing_act:
                        trail = peak * (1 - self.trailing_pct)
                        pos["stop_loss"] = max(pos["stop_loss"], trail)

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

                # SELL-сигнал
                if prob is not None and prob <= self.sell_threshold:
                    ep = self.rm.apply_slippage_sell(float(row["close"]))
                    trade = self._close(portfolio, symbol, ep, ts, "signal")
                    trades.append(trade)

            # ── 2. Поиск новых позиций ────────────────────────────────────────
            if len(portfolio.positions) < self.max_positions and btc_in_uptrend:
                candidates = []
                for symbol, probs in asset_probs.items():
                    if not portfolio.can_open(symbol):
                        continue
                    if ts not in probs.index:
                        continue
                    prob = float(probs.loc[ts])
                    if prob >= self.buy_threshold:
                        candidates.append((symbol, prob))

                candidates.sort(key=lambda x: x[1], reverse=True)

                for symbol, prob in candidates:
                    if len(portfolio.positions) >= self.max_positions:
                        break
                    if ts not in asset_data[symbol].index:
                        continue

                    leverage    = self._get_leverage(prob)
                    price       = float(asset_data[symbol].loc[ts, "close"])
                    entry_price = self.rm.apply_slippage_buy(price)
                    alloc       = self._calc_alloc(portfolio.balance, prob)
                    # Плечо умножает количество монет (не деньги)
                    units       = (alloc / entry_price) * leverage if entry_price > 0 else 0
                    cost        = self.rm.calc_entry_cost(entry_price, alloc / entry_price)  # комиссия с реальной суммы

                    if units > 0 and alloc <= portfolio.balance * 0.98:
                        portfolio.balance -= alloc
                        portfolio.positions[symbol] = {
                            "entry_time":  ts,
                            "entry_price": entry_price,
                            "units":       units,
                            "cost":        alloc,       # реально потраченные деньги
                            "leverage":    leverage,
                            "stop_loss":   self.rm.calc_stop_loss(entry_price),
                            "take_profit": self.rm.calc_take_profit(entry_price),
                            "peak_price":  entry_price,
                        }
                        if leverage > 1:
                            logger.debug(f"  {symbol} {leverage}x плечо prob={prob:.3f}")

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
                ep = self.rm.apply_slippage_sell(float(df["close"].iloc[-1]))
                trade = self._close(portfolio, symbol, ep, df.index[-1], "end_of_data")
                trades.append(trade)

        metrics          = self._calc_metrics(trades, equity_curve)
        per_symbol_stats = self._per_symbol(trades)

        # Статистика по плечу
        lev_trades = [t for t in trades if t.get("leverage", 1) > 1]
        lev2 = [t for t in lev_trades if t.get("leverage", 1) == 2]
        lev3 = [t for t in lev_trades if t.get("leverage", 1) == 3]
        logger.info(
            f"Бэктест завершён: {len(trades)} сделок | "
            f"Итог: ${portfolio.balance:.2f} | "
            f"Доходность: {metrics.get('total_return_pct', 0):.1f}% | "
            f"Плечо: 2x={len(lev2)} 3x={len(lev3)}"
        )

        return {
            "trades":           trades,
            "equity_curve":     equity_curve,
            "metrics":          metrics,
            "final_balance":    round(portfolio.balance, 2),
            "per_symbol_stats": per_symbol_stats,
            "leverage_stats":   {
                "trades_2x": len(lev2),
                "trades_3x": len(lev3),
                "pnl_leveraged": round(sum(t["pnl"] for t in lev_trades), 2),
            },
        }

    # ── Вспомогательные методы ────────────────────────────────────────────────

    def _calc_alloc(self, balance: float, probability: float) -> float:
        """
        Динамический размер позиции: чем выше уверенность модели, тем больше аллокация.

        prob=0.53 → scale≈0.72 (минимальная ставка)
        prob=0.65 → scale≈0.98 (полная базовая ставка)
        prob=0.75 → scale≈1.20 (повышенная ставка)
        prob=0.85 → scale≈1.43 (максимум, ограничен max_alloc_pct)
        """
        base       = balance / max(self.max_positions, 1)
        confidence = max(0.0, (probability - 0.5) / 0.5)
        scale      = 0.65 + confidence * 1.1   # было: 0.7 + confidence * 0.6
        return min(base * scale, self.max_alloc_pct * balance)

    def _close(self, portfolio, symbol: str, exit_price: float, ts, reason: str) -> dict:
        pos  = portfolio.positions.pop(symbol)
        pnl  = self.rm.calc_pnl(pos["entry_price"], exit_price, pos["units"])
        portfolio.balance += pos["cost"] + pnl

        return {
            "symbol":        symbol,
            "entry_time":    pos["entry_time"].isoformat() if hasattr(pos["entry_time"], "isoformat") else str(pos["entry_time"]),
            "entry_price":   round(pos["entry_price"], 6),
            "exit_time":     ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
            "exit_price":    round(exit_price, 6),
            "units":         pos["units"],
            "leverage":      pos.get("leverage", 1),
            "pnl":           round(pnl, 4),
            "pnl_pct":       round(self.rm.pnl_pct(pos["entry_price"], exit_price) * pos.get("leverage", 1), 4),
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

        peak   = eq_series.cummax()
        dd     = (eq_series - peak) / peak
        max_dd = float(dd.min()) * 100

        sharpe = 0.0
        if returns.std() > 0:
            sharpe = float(returns.mean() / returns.std() * np.sqrt(365))

        pf = abs(sum(winning)) / abs(sum(losing)) if losing and sum(losing) != 0 else 999.0
        total_ret = (equities[-1] / self.initial_balance - 1) * 100 if equities else 0

        return {
            "total_trades":     len(trades),
            "winning_trades":   len(winning),
            "losing_trades":    len(losing),
            "win_rate":         round(len(winning) / len(trades), 4),
            "total_pnl":        round(sum(pnls), 2),
            "total_return_pct": round(total_ret, 2),
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio":     round(sharpe, 3),
            "profit_factor":    round(pf, 3),
            "avg_win":          round(np.mean(winning), 2) if winning else 0,
            "avg_loss":         round(np.mean(losing), 2)  if losing  else 0,
            "avg_pnl_pct":      round(np.mean([t["pnl_pct"] for t in trades]), 2),
        }

    def _per_symbol(self, trades: List[dict]) -> dict:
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
