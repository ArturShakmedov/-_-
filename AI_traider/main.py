"""
main.py — FastAPI бэкенд для AI Trading Simulator (Multi-Asset Portfolio).

Эндпоинты:
  GET  /                   → Главная страница (dashboard)
  GET  /analytics          → Страница аналитики
  GET  /api/status         → Состояние агента, модели, позиций
  GET  /api/balance        → Текущий баланс и P&L портфеля
  GET  /api/portfolio      → Детали портфеля (все открытые позиции)
  GET  /api/scan           → Немедленный скан всех активов (watchlist)
  GET  /api/trades         → История сделок (с фильтром по символу)
  GET  /api/equity         → Кривая капитала
  GET  /api/price-data     → OHLCV для графика (любой символ)
  GET  /api/metrics        → Метрики эффективности
  POST /api/train          → Обучить модель на всём watchlist (фон)
  POST /api/backtest       → Портфельный бэктест на всём watchlist
  POST /api/start          → Запустить multi-asset live-симулятор
  POST /api/stop           → Остановить симулятор
"""

import asyncio
import logging
import os
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import yaml
from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from asset_scanner import AssetScanner
from backtester import PortfolioBacktester
from data.fetcher import fetch_latest, fetch_ohlcv
from database import EquityPoint, Trade, create_db
from features.indicators import compute_features, create_labels
from model.predictor import TradingPredictor
from model.trainer import train_model
from risk_manager import RiskManager
from simulator import LiveSimulator

# ── Логирование ────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s │ %(name)-20s │ %(levelname)-8s │ %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ── Конфигурация ───────────────────────────────────────────────────────────────
with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

# ── Инициализация компонентов ──────────────────────────────────────────────────
engine, SessionLocal = create_db(config.get("database", {}).get("path", "trading.db"))
predictor    = TradingPredictor(config.get("model", {}).get("model_path", "model/lgbm_model.pkl"))
risk_manager = RiskManager(config)
simulator    = LiveSimulator(config, SessionLocal, predictor, risk_manager)
backtester   = PortfolioBacktester(config, risk_manager)
scanner      = AssetScanner(config.get("watchlist", ["BTC-USD"]), config)

# Статус последнего обучения/бэктеста (для UI)
_training_status = {"running": False, "result": None, "error": None}
_backtest_result = {"running": False, "result": None, "error": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AI Trading Simulator запущен")
    yield
    simulator.stop()
    logger.info("AI Trading Simulator остановлен")


app = FastAPI(title="AI Trading Simulator", lifespan=lifespan)

# ── Статика ────────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── Утилиты ────────────────────────────────────────────────────────────────────

def get_db():
    db = SessionLocal()
    try:
        return db
    except Exception:
        db.close()
        raise


# ── HTML-страницы ──────────────────────────────────────────────────────────────

@app.get("/", include_in_schema=False)
async def index():
    return FileResponse("static/index.html")


@app.get("/analytics", include_in_schema=False)
async def analytics_page():
    return FileResponse("static/analytics.html")


# ── API: Состояние ─────────────────────────────────────────────────────────────

@app.get("/api/status")
async def get_status():
    return {
        "simulator":   simulator.get_status(),
        "model_ready": predictor.is_ready(),
        "training":    _training_status,
        "backtest":    _backtest_result,
        "config": {
            "watchlist":       config.get("watchlist", []),
            "timeframe":       config["timeframe"],
            "initial_balance": config["initial_balance"],
            "max_positions":   config.get("max_positions", 3),
            "stop_loss_pct":   config["stop_loss_pct"],
            "take_profit_pct": config["take_profit_pct"],
            "commission":      config["commission"],
        },
    }


@app.get("/api/portfolio")
async def get_portfolio():
    """Детальное состояние портфеля: все открытые позиции."""
    status = simulator.get_status()
    return {
        "balance":       status["balance"],
        "n_positions":   status["n_positions"],
        "max_positions": status["max_positions"],
        "positions":     status.get("positions", {}),
        "watchlist":     status.get("watchlist", []),
    }


@app.get("/api/scan")
async def scan_assets():
    """
    Немедленный скан всего watchlist.
    Загружает свежие данные, вычисляет признаки, возвращает сигналы.
    Может занять 10-30 секунд (параллельная загрузка).
    """
    if not predictor.is_ready():
        raise HTTPException(
            status_code=400,
            detail="Модель не обучена. Сначала запустите /api/train",
        )
    try:
        results = await asyncio.get_event_loop().run_in_executor(
            None, scanner.scan_all, predictor
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/balance")
async def get_balance():
    bal  = simulator.balance
    init = config["initial_balance"]
    return {
        "balance":      round(bal, 2),
        "initial":      init,
        "pnl":          round(bal - init, 2),
        "pnl_pct":      round((bal / init - 1) * 100, 2),
        "n_positions":  len(simulator.portfolio.positions),
        "max_positions": simulator.portfolio.max_positions,
    }


# ── API: Сделки ────────────────────────────────────────────────────────────────

@app.get("/api/trades")
async def get_trades(
    limit:       int            = 50,
    is_backtest: Optional[bool] = None,
    session_id:  Optional[str]  = None,
):
    db = get_db()
    try:
        query = db.query(Trade)
        if is_backtest is not None:
            query = query.filter(Trade.is_backtest == is_backtest)
        if session_id:
            query = query.filter(Trade.session_id == session_id)
        trades = query.order_by(Trade.created_at.desc()).limit(limit).all()

        return [
            {
                "id":            t.id,
                "symbol":        t.symbol,
                "entry_time":    t.entry_time.isoformat()  if t.entry_time  else None,
                "entry_price":   t.entry_price,
                "exit_time":     t.exit_time.isoformat()   if t.exit_time   else None,
                "exit_price":    t.exit_price,
                "units":         t.units,
                "pnl":           t.pnl,
                "pnl_pct":       t.pnl_pct,
                "exit_reason":   t.exit_reason,
                "balance_after": t.balance_after,
                "is_backtest":   t.is_backtest,
                "session_id":    t.session_id,
            }
            for t in trades
        ]
    finally:
        db.close()


# ── API: Кривая капитала ───────────────────────────────────────────────────────

@app.get("/api/equity")
async def get_equity(is_backtest: Optional[bool] = None):
    db = get_db()
    try:
        query = db.query(EquityPoint)
        if is_backtest is not None:
            query = query.filter(EquityPoint.is_backtest == is_backtest)
        points = query.order_by(EquityPoint.timestamp.asc()).all()
        return [
            {
                "timestamp": p.timestamp.isoformat() if p.timestamp else None,
                "equity":    p.equity,
            }
            for p in points
        ]
    finally:
        db.close()


# ── API: Ценовые данные для графика ───────────────────────────────────────────

@app.get("/api/price-data")
async def get_price_data(
    symbol: Optional[str] = None,
    period: str           = "30d",
):
    sym      = symbol or config["symbol"]
    interval = config["timeframe"]

    period_days = {"7d": 7, "14d": 14, "30d": 30, "90d": 90, "180d": 180, "365d": 365}
    days  = period_days.get(period, 30)
    end   = datetime.utcnow()
    start = end - timedelta(days=days)

    try:
        df = fetch_ohlcv(
            sym,
            start.strftime("%Y-%m-%d"),
            end.strftime("%Y-%m-%d"),
            interval,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    result = []
    for ts, row in df.iterrows():
        unix_ts = int(ts.timestamp()) if hasattr(ts, "timestamp") else int(ts.value // 1e9)
        result.append({
            "time":   unix_ts,
            "open":   round(float(row["open"]),   4),
            "high":   round(float(row["high"]),   4),
            "low":    round(float(row["low"]),    4),
            "close":  round(float(row["close"]),  4),
            "volume": round(float(row["volume"]), 2),
        })
    return result


# ── API: Метрики ───────────────────────────────────────────────────────────────

@app.get("/api/metrics")
async def get_metrics(is_backtest: Optional[bool] = True):
    db = get_db()
    try:
        query = db.query(Trade).filter(Trade.exit_price.isnot(None))
        if is_backtest is not None:
            query = query.filter(Trade.is_backtest == is_backtest)
        trades = query.all()

        if not trades:
            return {"error": "Нет завершённых сделок"}

        pnls    = [t.pnl for t in trades if t.pnl is not None]
        winning = [p for p in pnls if p > 0]
        losing  = [p for p in pnls if p <= 0]

        eq_query = db.query(EquityPoint)
        if is_backtest is not None:
            eq_query = eq_query.filter(EquityPoint.is_backtest == is_backtest)
        equity_points = eq_query.order_by(EquityPoint.timestamp.asc()).all()

        max_dd = 0.0
        sharpe = 0.0
        if equity_points:
            import pandas as pd
            equities  = [e.equity for e in equity_points]
            eq_series = pd.Series(equities, dtype=float)
            returns   = eq_series.pct_change().dropna()
            peak      = eq_series.cummax()
            drawdown  = (eq_series - peak) / peak
            max_dd    = float(drawdown.min()) * 100
            if returns.std() > 0:
                sharpe = float(returns.mean() / returns.std() * np.sqrt(8760))

        return {
            "total_trades":     len(trades),
            "winning_trades":   len(winning),
            "losing_trades":    len(losing),
            "win_rate":         round(len(winning) / len(trades), 4) if trades else 0,
            "total_pnl":        round(sum(pnls), 2),
            "avg_win":          round(np.mean(winning), 2) if winning else 0,
            "avg_loss":         round(np.mean(losing), 2)  if losing  else 0,
            "max_drawdown_pct": round(max_dd, 2),
            "sharpe_ratio":     round(sharpe, 3),
            "profit_factor": round(
                abs(sum(winning)) / abs(sum(losing))
                if losing and sum(losing) != 0 else 999,
                3,
            ),
        }
    finally:
        db.close()


# ── API: Обучение ──────────────────────────────────────────────────────────────

@app.post("/api/train")
async def train(background_tasks: BackgroundTasks):
    if _training_status["running"]:
        return JSONResponse({"message": "Обучение уже запущено"}, status_code=409)

    def do_train():
        _training_status["running"] = True
        _training_status["error"]   = None
        try:
            import pandas as pd
            data_cfg  = config.get("data", {})
            watchlist = config.get("watchlist", [config.get("symbol", "BTC-USD")])
            interval  = config["timeframe"]
            horizon   = config.get("prediction_horizon", 6)

            logger.info(f"=== Обучение на {len(watchlist)} активах: {watchlist} ===")

            all_X, all_y = [], []

            for i, symbol in enumerate(watchlist, 1):
                try:
                    logger.info(f"  [{i}/{len(watchlist)}] Загрузка {symbol}...")
                    df = fetch_ohlcv(
                        symbol,
                        data_cfg.get("train_start", "2022-01-01"),
                        data_cfg.get("train_end",   "2023-12-31"),
                        interval,
                    )
                    features = compute_features(df)
                    labels   = create_labels(df, horizon=horizon, threshold=0.005)

                    common = features.index.intersection(labels.dropna().index)
                    X_sym  = features.loc[common]
                    y_sym  = labels.loc[common]

                    all_X.append(X_sym)
                    all_y.append(y_sym)
                    logger.info(f"  ✓ {symbol}: {len(X_sym)} примеров")
                except Exception as sym_err:
                    logger.warning(f"  ✗ {symbol}: {sym_err} — пропускаем")

            if not all_X:
                raise RuntimeError("Не удалось получить данные ни по одному активу")

            # Объединяем данные всех активов в один датасет
            # (признаки нормализованы, поэтому модель обобщается между активами)
            X_combined = pd.concat(all_X, ignore_index=True)
            y_combined = pd.concat(all_y, ignore_index=True)

            logger.info(
                f"  Итого: {len(X_combined)} примеров, {len(X_combined.columns)} признаков | "
                f"Баланс классов: {y_combined.value_counts().to_dict()}"
            )

            model_path = config.get("model", {}).get("model_path", "model/lgbm_model.pkl")
            result = train_model(X_combined, y_combined, config, save_path=model_path)

            predictor.load()
            _training_status["result"] = result
            logger.info(
                f"=== Обучение завершено: CV AUC = {result['cv_auc_mean']:.4f} "
                f"({len(watchlist)} активов) ==="
            )

        except Exception as e:
            logger.error(f"Ошибка обучения: {e}", exc_info=True)
            _training_status["error"] = str(e)
        finally:
            _training_status["running"] = False

    background_tasks.add_task(do_train)
    return {"message": "Обучение запущено в фоне. Статус: /api/status"}


# ── API: Бэктест ───────────────────────────────────────────────────────────────

@app.post("/api/backtest")
async def run_backtest():
    if not predictor.is_ready():
        raise HTTPException(
            status_code=400,
            detail="Модель не обучена. Сначала запустите /api/train"
        )
    if _backtest_result["running"]:
        raise HTTPException(status_code=409, detail="Бэктест уже выполняется")

    _backtest_result["running"] = True
    _backtest_result["error"]   = None

    try:
        data_cfg  = config.get("data", {})
        watchlist = config.get("watchlist", [config.get("symbol", "BTC-USD")])
        interval  = config["timeframe"]

        logger.info(f"▶ Портфельный бэктест: {len(watchlist)} активов")

        asset_data:  dict = {}
        asset_probs: dict = {}

        for symbol in watchlist:
            try:
                logger.info(f"  Загрузка {symbol}...")
                df = fetch_ohlcv(
                    symbol,
                    data_cfg.get("test_start", "2024-01-01"),
                    data_cfg.get("test_end",   "2024-12-31"),
                    interval,
                )
                features = compute_features(df)
                if features.empty:
                    logger.warning(f"  {symbol}: пустые признаки, пропускаем")
                    continue
                probs = predictor.predict_batch(features)
                asset_data[symbol]  = df
                asset_probs[symbol] = probs
                logger.info(f"  ✓ {symbol}: {len(df)} баров")
            except Exception as sym_err:
                logger.warning(f"  ✗ {symbol}: {sym_err} — пропускаем")

        if not asset_data:
            raise RuntimeError("Нет тестовых данных ни по одному активу")

        result     = backtester.run(asset_data, asset_probs)
        db         = get_db()
        session_id = f"bt_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        try:
            db.query(Trade).filter(Trade.is_backtest == True).delete()
            db.query(EquityPoint).filter(EquityPoint.is_backtest == True).delete()

            for td in result["trades"]:
                db.add(Trade(
                    symbol        = td.get("symbol", "?"),
                    entry_time    = _parse_dt(td["entry_time"]),
                    entry_price   = td["entry_price"],
                    exit_time     = _parse_dt(td.get("exit_time")),
                    exit_price    = td.get("exit_price"),
                    units         = td["units"],
                    pnl           = td.get("pnl"),
                    pnl_pct       = td.get("pnl_pct"),
                    exit_reason   = td.get("exit_reason"),
                    balance_after = td.get("balance_after"),
                    is_backtest   = True,
                    session_id    = session_id,
                ))

            for ep in result["equity_curve"]:
                db.add(EquityPoint(
                    timestamp   = _parse_dt(ep["timestamp"]),
                    equity      = ep["equity"],
                    session_id  = session_id,
                    is_backtest = True,
                ))

            db.commit()
        finally:
            db.close()

        _backtest_result["result"] = result["metrics"]
        return {
            "metrics":           result["metrics"],
            "final_balance":     result["final_balance"],
            "n_trades":          len(result["trades"]),
            "per_symbol_stats":  result.get("per_symbol_stats", {}),
            "assets_tested":     list(asset_data.keys()),
            "session_id":        session_id,
        }

    except Exception as e:
        _backtest_result["error"] = str(e)
        logger.error(f"Ошибка бэктеста: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _backtest_result["running"] = False


# ── API: Управление симулятором ────────────────────────────────────────────────

@app.post("/api/start")
async def start_simulator():
    if not predictor.is_ready():
        raise HTTPException(
            status_code=400,
            detail="Модель не обучена. Сначала запустите /api/train"
        )
    if simulator.is_running:
        return {"message": "Симулятор уже запущен", "session_id": simulator.session_id}
    simulator.start()
    return {"message": "Симулятор запущен", "session_id": simulator.session_id}


@app.post("/api/stop")
async def stop_simulator():
    simulator.stop()
    return {"message": "Симулятор остановлен"}


# ── Вспомогательная функция ────────────────────────────────────────────────────

def _parse_dt(value) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


# ── Точка входа ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    api_cfg = config.get("api", {})
    uvicorn.run(
        "main:app",
        host    = api_cfg.get("host", "0.0.0.0"),
        port    = api_cfg.get("port", 8000),
        reload  = False,
        workers = 1,   # Один воркер — нужен для глобального состояния симулятора
    )
