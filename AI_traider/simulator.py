"""
simulator.py — Multi-asset live trading simulator.

На каждом тике:
  1. AssetScanner параллельно скачивает последние данные по всему watchlist
     и получает сигналы от модели для каждого актива.
  2. Закрываются позиции, у которых сработал SL/TP или появился SELL-сигнал.
  3. PortfolioManager ранжирует оставшиеся BUY-возможности и открывает
     позиции для топ-N активов (при наличии свободных слотов и капитала).
  4. Весь прогресс пишется в SQLite.

Ключевые параметры:
  max_positions      — сколько позиций открыто одновременно
  max_allocation_pct — максимум X% баланса на одну позицию
  update_interval    — интервал между тиками (секунды, из config.yaml)
"""

import asyncio
import logging
import uuid
from datetime import datetime
from typing import List, Optional

from asset_scanner import AssetScanner
from database import EquityPoint, Trade
from portfolio_manager import PortfolioManager
from risk_manager import RiskManager

logger = logging.getLogger(__name__)


class LiveSimulator:
    """Асинхронный multi-asset торговый агент."""

    def __init__(self, config: dict, session_factory, predictor, risk_manager: RiskManager):
        self.config       = config
        self.SessionLocal = session_factory
        self.predictor    = predictor
        self.rm           = risk_manager

        self.watchlist       = config.get("watchlist", ["BTC-USD"])
        self.interval        = config.get("timeframe", "1h")
        self.update_interval = config.get("api", {}).get("update_interval", 300)
        self.buy_threshold   = config.get("signal_threshold_buy",  0.58)
        self.sell_threshold  = config.get("signal_threshold_sell", 0.42)

        self.scanner   = AssetScanner(self.watchlist, config)
        self.portfolio = PortfolioManager(config, risk_manager)

        # Состояние
        self.is_running: bool          = False
        self.session_id: Optional[str] = None
        self._task:      Optional[asyncio.Task] = None
        self.last_scan:  List[dict]    = []   # Последний результат скана (для API)

    # ── Свойства для обратной совместимости с main.py ─────────────────────────

    @property
    def balance(self) -> float:
        return self.portfolio.balance

    @balance.setter
    def balance(self, value: float):
        self.portfolio.balance = value

    @property
    def position(self):
        """Первая открытая позиция (для старого кода, который ждёт одну позицию)."""
        return next(iter(self.portfolio.positions.values()), None)

    # ── Управление ────────────────────────────────────────────────────────────

    def start(self):
        if self.is_running:
            logger.warning("Симулятор уже запущен")
            return
        self.is_running = True
        self.session_id = str(uuid.uuid4())[:8]
        self.portfolio.reset()
        self.last_scan = []
        self._task = asyncio.create_task(self._run_loop())
        logger.info(
            f"Multi-asset симулятор запущен (session={self.session_id}, "
            f"watchlist={len(self.watchlist)} активов, "
            f"max_positions={self.portfolio.max_positions})"
        )

    def stop(self):
        self.is_running = False
        if self._task and not self._task.done():
            self._task.cancel()
        logger.info("Симулятор остановлен")

    # ── Главный цикл ──────────────────────────────────────────────────────────

    async def _run_loop(self):
        while self.is_running:
            try:
                await self._tick()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Ошибка тика: {e}", exc_info=True)
            await asyncio.sleep(self.update_interval)

    async def _tick(self):
        """Один торговый шаг."""
        logger.info(
            f"=== Тик [{datetime.utcnow().strftime('%H:%M:%S')}] | "
            f"Баланс: ${self.portfolio.balance:.2f} | "
            f"Позиций: {len(self.portfolio.positions)}/{self.portfolio.max_positions} ==="
        )

        # ── Сканируем все активы параллельно ─────────────────────────────────
        scan_results = await asyncio.get_event_loop().run_in_executor(
            None, self.scanner.scan_all, self.predictor
        )
        self.last_scan = scan_results
        ts = datetime.utcnow()

        # Быстрый словарь {symbol: scan_result} для O(1) поиска
        scan_map = {r["symbol"]: r for r in scan_results}

        # ── Управление открытыми позициями ────────────────────────────────────
        for symbol in list(self.portfolio.positions.keys()):
            asset = scan_map.get(symbol)
            if not asset:
                continue  # Нет свежих данных — пропускаем

            price = asset["price"]
            prob  = asset["probability"]
            pos   = self.portfolio.positions[symbol]

            if price <= pos["stop_loss"]:
                await self._close_position(symbol, price, ts, "stop_loss")
            elif price >= pos["take_profit"]:
                await self._close_position(symbol, price, ts, "take_profit")
            elif prob <= self.sell_threshold:
                await self._close_position(symbol, price, ts, "signal")

        # ── Открываем новые позиции ────────────────────────────────────────────
        candidates = self.portfolio.rank_opportunities(scan_results, self.buy_threshold)
        for asset in candidates:
            if len(self.portfolio.positions) >= self.portfolio.max_positions:
                break
            await self._open_position(
                symbol      = asset["symbol"],
                price       = asset["price"],
                probability = asset["probability"],
                timestamp   = ts,
            )

        # ── Сохраняем точку кривой капитала ───────────────────────────────────
        current_prices = {r["symbol"]: r["price"] for r in scan_results}
        equity = self.portfolio.total_equity(current_prices)
        self._save_equity(ts, equity)

        self._log_portfolio(scan_map)

    # ── Операции с позициями ──────────────────────────────────────────────────

    async def _open_position(
        self,
        symbol:      str,
        price:       float,
        probability: float,
        timestamp:   datetime,
    ):
        entry_price = self.rm.apply_slippage_buy(price)
        alloc       = self.portfolio.calc_allocation(probability)
        units       = alloc / entry_price if entry_price > 0 else 0
        cost        = self.rm.calc_entry_cost(entry_price, units)

        if units <= 0 or cost > self.portfolio.balance * 0.98:
            logger.warning(
                f"  Пропуск {symbol}: недостаточно средств "
                f"(нужно ${cost:.2f}, доступно ${self.portfolio.balance:.2f})"
            )
            return

        self.portfolio.balance -= cost
        self.portfolio.positions[symbol] = {
            "entry_time":  timestamp,
            "entry_price": entry_price,
            "units":       units,
            "cost":        cost,
            "stop_loss":   self.rm.calc_stop_loss(entry_price),
            "take_profit": self.rm.calc_take_profit(entry_price),
            "db_id":       None,
        }

        # Сохраняем в БД
        db = self.SessionLocal()
        try:
            trade = Trade(
                symbol      = symbol,
                entry_time  = timestamp,
                entry_price = entry_price,
                units       = units,
                is_backtest = False,
                session_id  = self.session_id,
            )
            db.add(trade)
            db.commit()
            db.refresh(trade)
            self.portfolio.positions[symbol]["db_id"] = trade.id
        except Exception as e:
            db.rollback()
            logger.error(f"  Ошибка сохранения сделки {symbol}: {e}")
        finally:
            db.close()

        logger.info(
            f"  ОТКРЫТО  {symbol:12s}: "
            f"{units:.6f} единиц @ ${entry_price:.4f} | "
            f"Выделено: ${cost:.2f} | "
            f"SL: ${self.portfolio.positions[symbol]['stop_loss']:.4f} | "
            f"TP: ${self.portfolio.positions[symbol]['take_profit']:.4f}"
        )

    async def _close_position(
        self,
        symbol:    str,
        price:     float,
        timestamp: datetime,
        reason:    str,
    ):
        pos = self.portfolio.positions.get(symbol)
        if pos is None:
            return

        exit_price = self.rm.apply_slippage_sell(price)
        pnl        = self.rm.calc_pnl(pos["entry_price"], exit_price, pos["units"])
        pnl_pct    = self.rm.pnl_pct(pos["entry_price"], exit_price)
        self.portfolio.balance += pos["cost"] + pnl

        # Обновляем запись в БД
        db = self.SessionLocal()
        try:
            if pos.get("db_id"):
                trade = db.query(Trade).filter(Trade.id == pos["db_id"]).first()
                if trade:
                    trade.exit_time     = timestamp
                    trade.exit_price    = exit_price
                    trade.pnl           = round(pnl, 4)
                    trade.pnl_pct       = round(pnl_pct, 4)
                    trade.exit_reason   = reason
                    trade.balance_after = round(self.portfolio.balance, 2)
                    db.commit()
        except Exception as e:
            db.rollback()
            logger.error(f"  Ошибка обновления сделки {symbol}: {e}")
        finally:
            db.close()

        del self.portfolio.positions[symbol]

        sign = "+" if pnl >= 0 else ""
        logger.info(
            f"  ЗАКРЫТО  {symbol:12s} ({reason:12s}): "
            f"PnL = {sign}{pnl:.2f} USD ({sign}{pnl_pct:.2f}%) | "
            f"Баланс: ${self.portfolio.balance:.2f}"
        )

    def _save_equity(self, timestamp: datetime, equity: float):
        db = self.SessionLocal()
        try:
            db.add(EquityPoint(
                timestamp   = timestamp,
                equity      = round(equity, 2),
                session_id  = self.session_id,
                is_backtest = False,
            ))
            db.commit()
        except Exception as e:
            db.rollback()
            logger.error(f"  Ошибка сохранения equity: {e}")
        finally:
            db.close()

    def _log_portfolio(self, scan_map: dict):
        """Красивый лог состояния портфеля."""
        if not self.portfolio.positions:
            logger.info("  Открытых позиций нет")
            return
        for sym, pos in self.portfolio.positions.items():
            current = scan_map.get(sym, {}).get("price", pos["entry_price"])
            unreal  = self.rm.calc_pnl(pos["entry_price"], current, pos["units"])
            sign    = "+" if unreal >= 0 else ""
            logger.info(
                f"  {sym:12s}: вход ${pos['entry_price']:.4f} | "
                f"текущая ${current:.4f} | "
                f"unrealized {sign}{unreal:.2f} USD"
            )

    # ── Статус (для API) ───────────────────────────────────────────────────────

    def get_status(self) -> dict:
        positions_out = {}
        for sym, pos in self.portfolio.positions.items():
            positions_out[sym] = {
                "entry_time":  str(pos["entry_time"]),
                "entry_price": round(pos["entry_price"], 6),
                "units":       round(pos["units"], 8),
                "cost":        round(pos["cost"], 2),
                "stop_loss":   round(pos["stop_loss"], 6),
                "take_profit": round(pos["take_profit"], 6),
            }

        return {
            "is_running":   self.is_running,
            "balance":      round(self.portfolio.balance, 2),
            "session_id":   self.session_id,
            "n_positions":  len(self.portfolio.positions),
            "max_positions": self.portfolio.max_positions,
            "positions":    positions_out,
            "watchlist":    self.watchlist,
            "last_scan":    self.last_scan,
        }
