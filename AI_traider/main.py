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
import re
import shutil
import time as _time_std
import xml.etree.ElementTree as _ET
import email.utils
import certifi

# ── Фикс SSL для кириллических путей (должен быть ДО импорта yfinance/curl_cffi) ──
def _patch_ssl_cert():
    src = certifi.where()
    try:
        src.encode("ascii")
        dst = src
    except UnicodeEncodeError:
        dst = "C:\\Windows\\Temp\\cacert_trading.pem"
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass
    os.environ["CURL_CA_BUNDLE"]     = dst
    os.environ["SSL_CERT_FILE"]      = dst
    os.environ["REQUESTS_CA_BUNDLE"] = dst

_patch_ssl_cert()

from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Optional

import numpy as np
import yaml
import secrets
import bcrypt
import httpx
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request, Depends
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from pydantic import BaseModel
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from adaptive import AutoTrainer, ThresholdAdapter, AdaptiveController
from asset_scanner import AssetScanner
from backtester import PortfolioBacktester
from data.fetcher import fetch_latest, fetch_ohlcv, fetch_fear_greed
from database import EquityPoint, Trade, Wallet, User, Session, Transaction, create_db
from features.indicators import compute_features, create_labels, create_labels_sltp, add_btc_features, add_fear_greed_features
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
# Скрываем спам от uvicorn (HTTP запросы каждые 5-10 сек) — видим только ошибки
logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

# ── Конфигурация ───────────────────────────────────────────────────────────────
with open("config.yaml", encoding="utf-8") as f:
    config = yaml.safe_load(f)

with open("config_ait2.yaml", encoding="utf-8") as f:
    config2 = yaml.safe_load(f)

# ── Auth ───────────────────────────────────────────────────────────────────────
_http_bearer = HTTPBearer(auto_error=False)
SESSION_TTL  = timedelta(days=30)


def get_db():
    return SessionLocal()


def _hash_pw(pw: str) -> str:
    return bcrypt.hashpw(pw.encode(), bcrypt.gensalt()).decode()


def _verify_pw(pw: str, hashed: str) -> bool:
    return bcrypt.checkpw(pw.encode(), hashed.encode())


def _new_token() -> str:
    return secrets.token_urlsafe(32)


def get_current_user(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(_http_bearer),
) -> Optional[User]:
    if not credentials:
        return None
    token = credentials.credentials
    db = get_db()
    try:
        sess = db.query(Session).filter(
            Session.token == token,
            Session.expires_at > datetime.utcnow(),
        ).first()
        if not sess:
            return None
        return db.query(User).filter(User.id == sess.user_id, User.is_active == True).first()
    finally:
        db.close()


def require_user(user: Optional[User] = Depends(get_current_user)) -> User:
    if not user:
        raise HTTPException(status_code=401, detail="Не авторизован")
    return user


# ── Инициализация компонентов AIT_1 ────────────────────────────────────────────
engine, SessionLocal = create_db(config.get("database", {}).get("path", "trading.db"))
predictor    = TradingPredictor(config.get("model", {}).get("model_path", "model/lgbm_model.pkl"))
risk_manager = RiskManager(config)
simulator    = LiveSimulator(config, SessionLocal, predictor, risk_manager)
backtester   = PortfolioBacktester(config, risk_manager)
scanner      = AssetScanner(config.get("watchlist", ["BTC-USD"]), config)

# ── Инициализация компонентов AIT_2 ────────────────────────────────────────────
predictor2    = TradingPredictor(config2.get("model", {}).get("model_path", "model/lgbm_model_ait2.pkl"))
risk_manager2 = RiskManager(config2)
simulator2    = LiveSimulator(config2, SessionLocal, predictor2, risk_manager2)
backtester2   = PortfolioBacktester(config2, risk_manager2)
scanner2      = AssetScanner(config2.get("watchlist", ["BTC-USD"]), config2)

# Статус последнего обучения/бэктеста (для UI)
_training_status  = {"running": False, "result": None, "error": None}
_backtest_result  = {"running": False, "result": None, "error": None}
_training2_status = {"running": False, "result": None, "error": None}
_backtest2_result = {"running": False, "result": None, "error": None}

# ── Адаптивная система ──────────────────────────────────────────────────────────
_auto_trainer1   = AutoTrainer("AIT_1", config,  predictor,  _training_status)
_auto_trainer2   = AutoTrainer("AIT_2", config2, predictor2, _training2_status)
_adapter1        = ThresholdAdapter(config)
_adapter2        = ThresholdAdapter(config2)
_adaptive_ctrl   = AdaptiveController(
    auto_trainer1 = _auto_trainer1,
    auto_trainer2 = _auto_trainer2,
    adapter1      = _adapter1,
    adapter2      = _adapter2,
    sim1          = simulator,
    sim2          = simulator2,
    fetch_btc_fn  = fetch_ohlcv,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("AI Trading Simulator запущен (AIT_1 + AIT_2 + Adaptive)")

    # Автозапуск агентов если модели уже обучены
    async def _auto_start():
        await asyncio.sleep(2)  # небольшая пауза чтобы всё инициализировалось
        if predictor.is_ready() and not simulator.is_running:
            simulator.start()
            logger.info("  [AutoStart] AIT_1 запущен автоматически")
        else:
            logger.info("  [AutoStart] AIT_1: модель не готова, пропускаем")
        if predictor2.is_ready() and not simulator2.is_running:
            simulator2.start()
            logger.info("  [AutoStart] AIT_2 запущен автоматически")
        else:
            logger.info("  [AutoStart] AIT_2: модель не готова, пропускаем")

    asyncio.create_task(_adaptive_ctrl.start())
    asyncio.create_task(_auto_start())
    yield
    _adaptive_ctrl.stop()
    simulator.stop()
    simulator2.stop()
    logger.info("AI Trading Simulator остановлен")


app = FastAPI(title="AI Trading Simulator", lifespan=lifespan)

# ── Статика ────────────────────────────────────────────────────────────────────
app.mount("/static", StaticFiles(directory="static"), name="static")


# ── HTML-страницы ──────────────────────────────────────────────────────────────

@app.get("/login", include_in_schema=False)
async def login_page():
    return FileResponse("static/login.html")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse("static/index.html")


@app.get("/analytics", include_in_schema=False)
async def analytics_page():
    return FileResponse("static/analytics.html")


@app.get("/portfolio", include_in_schema=False)
async def portfolio_page():
    return FileResponse("static/portfolio.html")


@app.get("/wallet", include_in_schema=False)
async def wallet_page():
    return FileResponse("static/wallet.html")


@app.get("/news", include_in_schema=False)
async def news_page():
    return FileResponse("static/news.html")


# ── News RSS cache ─────────────────────────────────────────────────────────────
_news_cache: dict = {"data": [], "ts": 0}

_NEWS_SOURCES = [
    ("CoinTelegraph", "https://cointelegraph.com/rss"),
    ("CoinDesk",      "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Decrypt",       "https://decrypt.co/feed"),
    ("Cryptonews",    "https://cryptonews.com/news/feed/"),
]

_MEDIA_NS = "http://search.yahoo.com/mrss/"


def _strip_html(text: str) -> str:
    if not text:
        return ""
    return re.sub(r"<[^>]+>", "", text).strip()[:200]


def _parse_pub_date(raw: str) -> str:
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        return dt.isoformat()
    except Exception:
        return datetime.utcnow().isoformat()


def _extract_image(item_el) -> str:
    # 1) media:content url
    media_el = item_el.find(f"{{{_MEDIA_NS}}}content")
    if media_el is not None:
        url = media_el.get("url", "")
        if url:
            return url
    # 2) enclosure with image type
    enc = item_el.find("enclosure")
    if enc is not None and (enc.get("type", "").startswith("image")):
        url = enc.get("url", "")
        if url:
            return url
    # 3) image/url inside item
    img_el = item_el.find("image")
    if img_el is not None:
        url_el = img_el.find("url")
        if url_el is not None and url_el.text:
            return url_el.text.strip()
    return ""


async def _fetch_feed(client: "httpx.AsyncClient", source_name: str, url: str) -> list:
    headers = {"User-Agent": "Mozilla/5.0 (compatible; AITrader/1.0)"}
    try:
        resp = await client.get(url, headers=headers, timeout=8.0, follow_redirects=True)
        resp.raise_for_status()
        root = _ET.fromstring(resp.text)
        channel = root.find("channel")
        if channel is None:
            channel = root
        articles = []
        for item in channel.findall("item"):
            title_el = item.find("title")
            link_el  = item.find("link")
            desc_el  = item.find("description")
            date_el  = item.find("pubDate")

            title   = (title_el.text or "").strip()   if title_el is not None else ""
            link    = (link_el.text  or "").strip()   if link_el  is not None else ""
            desc    = _strip_html(desc_el.text or "" if desc_el is not None else "")
            pub_raw = (date_el.text  or "").strip()   if date_el  is not None else ""
            pub_date = _parse_pub_date(pub_raw)
            image_url = _extract_image(item)

            articles.append({
                "title":       title,
                "link":        link,
                "description": desc,
                "pub_date":    pub_date,
                "source":      source_name,
                "image_url":   image_url,
            })
        return articles
    except Exception as exc:
        logging.warning("News feed %s failed: %s", source_name, exc)
        return []


@app.get("/api/news")
async def get_news():
    global _news_cache
    now = _time_std.time()
    if now - _news_cache["ts"] < 600 and _news_cache["data"]:
        return _news_cache["data"]

    async with httpx.AsyncClient() as client:
        tasks = [_fetch_feed(client, name, url) for name, url in _NEWS_SOURCES]
        results = await asyncio.gather(*tasks)

    articles: list = []
    for feed in results:
        articles.extend(feed)

    articles.sort(key=lambda x: x["pub_date"], reverse=True)
    articles = articles[:60]

    _news_cache["data"] = articles
    _news_cache["ts"]   = now
    return articles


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


class DepositBody(BaseModel):
    amount: float
    note:   Optional[str] = None


@app.post("/api/wallet/deposit")
async def wallet_deposit(body: DepositBody):
    """Пополнить баланс симулятора."""
    if body.amount <= 0:
        raise HTTPException(status_code=400, detail="Сумма должна быть больше 0")
    if body.amount > 10_000_000:
        raise HTTPException(status_code=400, detail="Максимальная сумма: $10,000,000")

    before = simulator.balance
    simulator.balance = round(before + body.amount, 2)
    after  = simulator.balance

    db = get_db()
    try:
        tx = Transaction(type="deposit", amount=body.amount,
                         balance_before=before, balance_after=after,
                         note=body.note)
        db.add(tx)
        db.commit()
    finally:
        db.close()

    return {"balance": after, "deposited": body.amount, "balance_before": before}


@app.post("/api/wallet/withdraw")
async def wallet_withdraw(body: DepositBody):
    """Вывести средства из баланса симулятора."""
    if body.amount <= 0:
        raise HTTPException(status_code=400, detail="Сумма должна быть больше 0")
    if body.amount > simulator.balance:
        raise HTTPException(status_code=400,
                            detail=f"Недостаточно средств. Доступно: ${simulator.balance:.2f}")

    before = simulator.balance
    simulator.balance = round(before - body.amount, 2)
    after  = simulator.balance

    db = get_db()
    try:
        tx = Transaction(type="withdraw", amount=body.amount,
                         balance_before=before, balance_after=after,
                         note=body.note)
        db.add(tx)
        db.commit()
    finally:
        db.close()

    return {"balance": after, "withdrawn": body.amount, "balance_before": before}


@app.get("/api/wallet/transactions")
async def wallet_transactions(limit: int = 30):
    db = get_db()
    try:
        txs = db.query(Transaction).order_by(Transaction.created_at.desc()).limit(limit).all()
        return [
            {
                "id":             t.id,
                "type":           t.type,
                "amount":         t.amount,
                "balance_before": t.balance_before,
                "balance_after":  t.balance_after,
                "note":           t.note,
                "created_at":     t.created_at.isoformat(),
            }
            for t in txs
        ]
    finally:
        db.close()


@app.get("/api/wallet-state")
async def get_wallet_state():
    """Внутренний кошелёк бота: кэш + открытые позиции по каждому активу."""
    status   = simulator.get_status()
    balance  = status["balance"]
    init_bal = config["initial_balance"]
    positions = status.get("positions", {})  # {symbol: {units, entry_price, ...}}

    # Получаем текущие цены для открытых позиций
    assets = []
    total_positions_usd = 0.0

    trade_watchlist = config.get("trade_watchlist", config.get("watchlist", []))

    for symbol in trade_watchlist:
        net = symbol.replace("-USD", "")
        pos = positions.get(symbol)

        if pos:
            units       = pos.get("units", 0)
            entry_price = pos.get("entry_price", 0)
            # Пробуем получить текущую цену
            try:
                from data.fetcher import fetch_latest
                df = await asyncio.get_event_loop().run_in_executor(
                    None, fetch_latest, symbol, "1h", 2
                )
                cur_price = float(df["close"].iloc[-1]) if df is not None and len(df) > 0 else entry_price
            except Exception:
                cur_price = entry_price

            cur_value   = units * cur_price
            pnl         = cur_value - units * entry_price
            pnl_pct     = (pnl / (units * entry_price) * 100) if entry_price else 0
            total_positions_usd += cur_value

            assets.append({
                "symbol":      symbol,
                "network":     net,
                "status":      "holding",
                "units":       round(units, 8),
                "entry_price": round(entry_price, 4),
                "cur_price":   round(cur_price, 4),
                "usd_value":   round(cur_value, 2),
                "pnl":         round(pnl, 2),
                "pnl_pct":     round(pnl_pct, 2),
            })
        else:
            assets.append({
                "symbol":      symbol,
                "network":     net,
                "status":      "empty",
                "units":       0,
                "entry_price": None,
                "cur_price":   None,
                "usd_value":   0,
                "pnl":         0,
                "pnl_pct":     0,
            })

    total_usd = round(balance + total_positions_usd, 2)
    pnl_total = round(total_usd - init_bal, 2)
    pnl_pct_total = round(pnl_total / init_bal * 100, 2) if init_bal else 0

    return {
        "cash":            round(balance, 2),
        "initial_balance": init_bal,
        "total_usd":       total_usd,
        "pnl":             pnl_total,
        "pnl_pct":         pnl_pct_total,
        "positions_usd":   round(total_positions_usd, 2),
        "assets":          assets,
    }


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
    sym      = symbol or config.get("watchlist", ["BTC-USD"])[0]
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


# ── API: Прибыль по периодам ───────────────────────────────────────────────────

@app.get("/api/profit-periods")
async def get_profit_periods(is_backtest: Optional[bool] = True):
    """Прибыль за день / неделю / месяц / год."""
    db = get_db()
    try:
        query = db.query(Trade).filter(Trade.exit_price.isnot(None))
        if is_backtest is not None:
            query = query.filter(Trade.is_backtest == is_backtest)
        trades = query.all()

        if not trades:
            return {}

        # Для бэктеста используем последнюю сделку как «сейчас»
        exit_times = [t.exit_time for t in trades if t.exit_time]
        now = max(exit_times) if exit_times else datetime.utcnow()

        periods = {
            "day":   timedelta(days=1),
            "week":  timedelta(weeks=1),
            "month": timedelta(days=30),
            "year":  timedelta(days=365),
        }

        result = {}
        for name, delta in periods.items():
            cutoff = now - delta
            pt     = [t for t in trades if t.exit_time and t.exit_time >= cutoff]
            pnls   = [t.pnl for t in pt if t.pnl is not None]
            winning = [p for p in pnls if p > 0]
            result[name] = {
                "pnl":      round(sum(pnls), 2) if pnls else 0,
                "trades":   len(pt),
                "win_rate": round(len(winning) / len(pnls), 4) if pnls else 0,
            }

        return result
    finally:
        db.close()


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
            # Обучение всегда на дневных данных — Yahoo Finance отдаёт 1h только
            # за последние 730 дней, поэтому для истории 2021-2024 нужен "1d"
            interval  = config.get("train_timeframe", "1d")
            horizon   = config.get("prediction_horizon", 6)

            logger.info(f"=== Обучение на {len(watchlist)} активах: {watchlist} ===")

            tp_pct    = config.get("take_profit_pct", 0.12)
            sl_pct    = config.get("stop_loss_pct",   0.03)
            max_bars  = config.get("prediction_horizon", 14)

            # 1. Загрузка и вычисление признаков
            raw_data_map: dict = {}
            features_map: dict = {}
            for i, symbol in enumerate(watchlist, 1):
                try:
                    logger.info(f"  [{i}/{len(watchlist)}] Загрузка {symbol}...")
                    df = fetch_ohlcv(
                        symbol,
                        data_cfg.get("train_start", "2017-01-01"),
                        data_cfg.get("train_end",   "2022-12-31"),
                        interval,
                    )
                    features = compute_features(df)
                    if features.empty:
                        continue
                    raw_data_map[symbol]  = df
                    features_map[symbol]  = features
                    logger.info(f"  ✓ {symbol}: {len(features)} примеров")
                except Exception as sym_err:
                    logger.warning(f"  ✗ {symbol}: {sym_err} — пропускаем")

            # 2. BTC макро-признаки + Fear & Greed для всех активов
            features_map = add_btc_features(features_map)
            try:
                fg = fetch_fear_greed(
                    start_date=data_cfg.get("train_start", "2017-01-01"),
                    end_date=data_cfg.get("train_end",   "2022-12-31"),
                )
                features_map = add_fear_greed_features(features_map, fg)
                logger.info("  ✓ Fear&Greed добавлен в признаки")
            except Exception as fg_err:
                logger.warning(f"  Fear&Greed пропущен: {fg_err}")

            # 3. Path-dependent labels: TP/SL path simulation
            all_X, all_y = [], []
            for symbol, df in raw_data_map.items():
                feats  = features_map.get(symbol)
                if feats is None:
                    continue
                labels = create_labels_sltp(df, tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)
                labels = labels.reindex(feats.index).dropna()
                feats  = feats.loc[labels.index]
                if len(feats) > max_bars:
                    feats  = feats.iloc[:-max_bars]
                    labels = labels.iloc[:len(feats)]
                if len(feats) > 0:
                    all_X.append(feats)
                    all_y.append(labels)

            if not all_X:
                raise RuntimeError("Не удалось получить данные ни по одному активу")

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


@app.get("/api/training-history")
async def get_training_history():
    """История всех сессий обучения с AUC по каждой."""
    import json as _json
    path = config.get("model", {}).get("model_path", "model/lgbm_model.pkl")
    hist_path = path.replace("lgbm_model.pkl", "training_history.json")
    try:
        if os.path.exists(hist_path):
            with open(hist_path, encoding="utf-8") as f:
                return _json.load(f)
    except Exception:
        pass
    return []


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
        # trade_watchlist — активы для торговли (без слабых AVAX/ADA), обучение на всём watchlist
        watchlist = config.get("trade_watchlist", config.get("watchlist", [config.get("symbol", "BTC-USD")]))
        # Бэктест использует тот же таймфрейм, что и обучение (для совместимости признаков)
        interval  = config.get("train_timeframe", "1d")

        logger.info(f"▶ Портфельный бэктест: {len(watchlist)} активов")

        asset_data:     dict = {}
        asset_features: dict = {}

        # 1. Загрузка OHLCV + базовые признаки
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
                asset_data[symbol]     = df
                asset_features[symbol] = features
                logger.info(f"  ✓ {symbol}: {len(df)} баров")
            except Exception as sym_err:
                logger.warning(f"  ✗ {symbol}: {sym_err} — пропускаем")

        if not asset_data:
            raise RuntimeError("Нет тестовых данных ни по одному активу")

        # 2. BTC макро-признаки (6 колонок) — обязательно как при обучении
        if "BTC-USD" not in asset_features:
            try:
                btc_df = fetch_ohlcv(
                    "BTC-USD",
                    data_cfg.get("test_start", "2024-01-01"),
                    data_cfg.get("test_end",   "2024-12-31"),
                    interval,
                )
                btc_feat = compute_features(btc_df)
                if not btc_feat.empty:
                    asset_features["BTC-USD"] = btc_feat
            except Exception as e:
                logger.warning(f"BTC макро для бэктеста: {e}")

        asset_features = add_btc_features(asset_features)
        try:
            fg = fetch_fear_greed(
                start_date=data_cfg.get("test_start", "2024-01-01"),
                end_date=data_cfg.get("test_end",   "2024-12-31"),
            )
            asset_features = add_fear_greed_features(asset_features, fg)
        except Exception as fg_err:
            logger.warning(f"Fear&Greed бэктест AIT_1: {fg_err}")

        # 3. Предсказания модели
        asset_probs: dict = {}
        for symbol in list(asset_data.keys()):
            try:
                probs = predictor.predict_batch(asset_features[symbol])
                asset_probs[symbol] = probs
            except Exception as sym_err:
                logger.warning(f"  predict {symbol}: {sym_err} — пропускаем")
                del asset_data[symbol]

        if not asset_probs:
            raise RuntimeError("Нет тестовых данных ни по одному активу")

        result     = backtester.run(asset_data, asset_probs, asset_features)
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
            "leverage_stats":    result.get("leverage_stats", {}),
            "assets_tested":     list(asset_data.keys()),
            "session_id":        session_id,
        }

    except Exception as e:
        _backtest_result["error"] = str(e)
        logger.error(f"Ошибка бэктеста: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _backtest_result["running"] = False


# ── Страница и API: Демо бот ───────────────────────────────────────────────────

@app.get("/demo", include_in_schema=False)
async def demo_page():
    return FileResponse("static/demo.html")


@app.get("/api/demo")
async def get_demo(user=Depends(get_current_user)):
    """
    Возвращает текущее состояние демо-портфеля ($10 000 виртуальных).
    Демо-бот торгует в реальном времени параллельно с живым ботом.
    """
    return simulator.get_demo_state()


@app.post("/api/demo/refresh")
async def refresh_demo(user=Depends(get_current_user)):
    """Сбросить демо-портфель к начальному состоянию $10 000."""
    simulator.demo.reset()
    return {"ok": True}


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


# ══════════════════════════════════════════════════════════════════════════════
# AIT_2 — Второй торговый бот (LTC, MATIC, TRX, UNI, ATOM, AAVE, FTM, NEAR)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/api/ait2/status")
async def ait2_status():
    """Статус AIT_2: модель, симулятор, обучение, бэктест."""
    sim = simulator2
    return {
        "model_ready": predictor2.is_ready(),
        "simulator": {
            "is_running":   sim.is_running,
            "session_id":   sim.session_id,
            "n_positions":  len(sim.portfolio.positions),
            "max_positions": sim.portfolio.max_positions,
            "positions":    {k: {"entry_price": v["entry_price"], "units": v["units"]}
                             for k, v in sim.portfolio.positions.items()},
            "watchlist":    config2.get("trade_watchlist", []),
        },
        "training": _training2_status,
        "backtest":  _backtest2_result,
    }


@app.post("/api/ait2/train")
async def ait2_train(background_tasks: BackgroundTasks):
    """Обучить AIT_2 модель на монетах второго бота."""
    if _training2_status["running"]:
        return JSONResponse({"message": "AIT_2: обучение уже запущено"}, status_code=409)

    def do_train2():
        _training2_status["running"] = True
        _training2_status["error"]   = None
        try:
            import pandas as pd
            data_cfg  = config2.get("data", {})
            watchlist = config2.get("watchlist", [])
            interval  = config2.get("train_timeframe", "1d")
            tp_pct    = config2.get("take_profit_pct", 0.08)
            sl_pct    = config2.get("stop_loss_pct",   0.05)
            max_bars  = config2.get("prediction_horizon", 5)

            logger.info(f"=== AIT_2: Обучение на {len(watchlist)} активах: {watchlist} ===")

            raw_data_map: dict = {}
            features_map: dict = {}
            for i, symbol in enumerate(watchlist, 1):
                try:
                    logger.info(f"  AIT_2 [{i}/{len(watchlist)}] Загрузка {symbol}...")
                    df = fetch_ohlcv(
                        symbol,
                        data_cfg.get("train_start", "2019-01-01"),
                        data_cfg.get("train_end",   "2022-12-31"),
                        interval,
                    )
                    features = compute_features(df)
                    if features.empty:
                        continue
                    raw_data_map[symbol]  = df
                    features_map[symbol]  = features
                    logger.info(f"  AIT_2 ✓ {symbol}: {len(features)} примеров")
                except Exception as sym_err:
                    logger.warning(f"  AIT_2 ✗ {symbol}: {sym_err} — пропускаем")

            features_map = add_btc_features(features_map)
            try:
                fg2 = fetch_fear_greed(
                    start_date=data_cfg.get("train_start", "2019-01-01"),
                    end_date=data_cfg.get("train_end",   "2022-12-31"),
                )
                features_map = add_fear_greed_features(features_map, fg2)
                logger.info("  AIT_2 ✓ Fear&Greed добавлен в признаки")
            except Exception as fg_err:
                logger.warning(f"  AIT_2 Fear&Greed пропущен: {fg_err}")

            all_X, all_y = [], []
            for symbol, df in raw_data_map.items():
                feats  = features_map.get(symbol)
                if feats is None:
                    continue
                labels = create_labels_sltp(df, tp_pct=tp_pct, sl_pct=sl_pct, max_bars=max_bars)
                labels = labels.reindex(feats.index).dropna()
                feats  = feats.loc[labels.index]
                if len(feats) > max_bars:
                    feats  = feats.iloc[:-max_bars]
                    labels = labels.iloc[:len(feats)]
                if len(feats) > 0:
                    all_X.append(feats)
                    all_y.append(labels)

            if not all_X:
                raise RuntimeError("AIT_2: нет данных ни по одному активу")

            X_combined = pd.concat(all_X, ignore_index=True)
            y_combined = pd.concat(all_y, ignore_index=True)
            logger.info(f"  AIT_2 итого: {len(X_combined)} примеров, {len(X_combined.columns)} признаков")

            model_path = config2.get("model", {}).get("model_path", "model/lgbm_model_ait2.pkl")
            result = train_model(X_combined, y_combined, config2, save_path=model_path)
            predictor2.load()
            _training2_status["result"] = result
            logger.info(f"=== AIT_2: Обучение завершено: CV AUC = {result['cv_auc_mean']:.4f} ===")

        except Exception as e:
            logger.error(f"AIT_2 ошибка обучения: {e}", exc_info=True)
            _training2_status["error"] = str(e)
        finally:
            _training2_status["running"] = False

    background_tasks.add_task(do_train2)
    return {"message": "AIT_2: обучение запущено в фоне. Статус: /api/ait2/status"}


@app.post("/api/ait2/backtest")
async def ait2_backtest():
    """Бэктест AIT_2 на тестовом периоде."""
    if not predictor2.is_ready():
        raise HTTPException(status_code=400, detail="AIT_2: модель не обучена")
    if _backtest2_result["running"]:
        raise HTTPException(status_code=409, detail="AIT_2: бэктест уже выполняется")

    _backtest2_result["running"] = True
    _backtest2_result["error"]   = None
    try:
        data_cfg  = config2.get("data", {})
        watchlist = config2.get("trade_watchlist", config2.get("watchlist", []))
        interval  = config2.get("train_timeframe", "1d")

        logger.info(f"▶ AIT_2 бэктест: {len(watchlist)} активов")

        asset_data:     dict = {}
        asset_features: dict = {}

        for symbol in watchlist:
            try:
                df = fetch_ohlcv(symbol,
                    data_cfg.get("test_start", "2023-01-01"),
                    data_cfg.get("test_end",   "2026-03-18"),
                    interval)
                features = compute_features(df)
                if features.empty:
                    continue
                asset_data[symbol]     = df
                asset_features[symbol] = features
                logger.info(f"  AIT_2 ✓ {symbol}: {len(df)} баров")
            except Exception as sym_err:
                logger.warning(f"  AIT_2 ✗ {symbol}: {sym_err}")

        # BTC для макро-признаков
        if "BTC-USD" not in asset_features:
            try:
                btc_df   = fetch_ohlcv("BTC-USD", data_cfg.get("test_start", "2023-01-01"),
                                        data_cfg.get("test_end", "2026-03-18"), interval)
                btc_feat = compute_features(btc_df)
                if not btc_feat.empty:
                    asset_features["BTC-USD"] = btc_feat
            except Exception:
                pass

        asset_features = add_btc_features(asset_features)
        try:
            fg2 = fetch_fear_greed(
                start_date=data_cfg.get("test_start", "2023-01-01"),
                end_date=data_cfg.get("test_end",   "2026-03-18"),
            )
            asset_features = add_fear_greed_features(asset_features, fg2)
        except Exception as fg_err:
            logger.warning(f"Fear&Greed бэктест AIT_2: {fg_err}")

        asset_probs: dict = {}
        for symbol in list(asset_data.keys()):
            try:
                asset_probs[symbol] = predictor2.predict_batch(asset_features[symbol])
            except Exception as e:
                logger.warning(f"  AIT_2 predict {symbol}: {e}")
                del asset_data[symbol]

        if not asset_probs:
            raise RuntimeError("AIT_2: нет тестовых данных")

        result = backtester2.run(asset_data, asset_probs, asset_features)
        _backtest2_result["result"] = result["metrics"]
        session_id = f"bt2_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
        logger.info(f"AIT_2 бэктест завершён: {result['metrics'].get('total_return_pct', 0):.1f}%")
        return {
            "metrics":          result["metrics"],
            "final_balance":    result["final_balance"],
            "n_trades":         len(result["trades"]),
            "per_symbol_stats": result.get("per_symbol_stats", {}),
            "leverage_stats":   result.get("leverage_stats", {}),
            "assets_tested":    list(asset_data.keys()),
            "session_id":       session_id,
        }

    except Exception as e:
        _backtest2_result["error"] = str(e)
        logger.error(f"AIT_2 ошибка бэктеста: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        _backtest2_result["running"] = False


@app.post("/api/ait2/start")
async def ait2_start():
    """Запустить AIT_2 симулятор."""
    if not predictor2.is_ready():
        raise HTTPException(status_code=400, detail="AIT_2: модель не обучена")
    if simulator2.is_running:
        return {"message": "AIT_2 уже запущен", "session_id": simulator2.session_id}
    simulator2.start()
    return {"message": "AIT_2 запущен", "session_id": simulator2.session_id}


@app.post("/api/ait2/stop")
async def ait2_stop():
    """Остановить AIT_2 симулятор."""
    simulator2.stop()
    return {"message": "AIT_2 остановлен"}


# ── API: Адаптивная система ─────────────────────────────────────────────────────

@app.get("/api/adaptive/status")
async def adaptive_status():
    """Статус адаптивной системы: режим рынка, пороги, расписание обучения."""
    return _adaptive_ctrl.get_status()


@app.post("/api/adaptive/retrain-now")
async def adaptive_retrain_now(background_tasks: BackgroundTasks):
    """Принудительно переобучить оба бота прямо сейчас (скользящее окно)."""
    def _retrain_both():
        _auto_trainer1.run()
        _auto_trainer2.run()
    background_tasks.add_task(_retrain_both)
    return {"message": "Принудительное переобучение запущено (AIT_1 + AIT_2)"}


@app.post("/api/adaptive/force-regime-update")
async def adaptive_force_regime(background_tasks: BackgroundTasks):
    """Принудительно обновить определение режима рынка."""
    async def _update():
        await _adaptive_ctrl._update_regime()
    background_tasks.add_task(_update)
    return {"message": "Обновление режима запущено"}


@app.get("/api/ait2/scan")
async def ait2_scan():
    """Скан всех AIT_2 активов."""
    if not predictor2.is_ready():
        raise HTTPException(status_code=400, detail="AIT_2: модель не обучена")
    try:
        results = await asyncio.get_event_loop().run_in_executor(
            None, lambda: scanner2.scan_all(predictor2)
        )
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ── API: Стресс-тест обоих ботов ───────────────────────────────────────────────

@app.post("/api/stress-test")
async def stress_test(body: dict = None):
    """
    Запускает оба бота (AIT_1 и AIT_2) на указанном периоде с заданным капиталом.
    Параметры body: start_date, end_date, initial_balance
    """
    import copy, pandas as pd

    if body is None:
        body = {}
    start_date      = body.get("start_date", "2025-01-01")
    end_date        = body.get("end_date",   "2026-03-18")
    initial_balance = float(body.get("initial_balance", 500.0))
    interval        = "1d"

    if not predictor.is_ready() or not predictor2.is_ready():
        raise HTTPException(status_code=400, detail="Одна из моделей не обучена")

    async def _run_bot(cfg: dict, pred, bt: PortfolioBacktester, label: str):
        """Загружает данные и запускает бэктест для одного бота."""
        watchlist  = cfg.get("trade_watchlist", cfg.get("watchlist", []))
        data_cfg   = cfg.get("data", {})

        # Создаём кастомный конфиг с новыми параметрами
        custom_cfg = copy.deepcopy(cfg)
        custom_cfg["initial_balance"] = initial_balance

        from risk_manager import RiskManager as RM
        custom_rm = RM(custom_cfg)
        custom_bt = PortfolioBacktester(custom_cfg, custom_rm)

        a_data: dict = {}
        a_feat: dict = {}

        for symbol in watchlist:
            try:
                df = await asyncio.get_event_loop().run_in_executor(
                    None, lambda s=symbol: fetch_ohlcv(s, start_date, end_date, interval)
                )
                feat = compute_features(df)
                if not feat.empty:
                    a_data[symbol] = df
                    a_feat[symbol] = feat
            except Exception as e:
                logger.warning(f"  {label} {symbol}: {e}")

        # BTC для макро-признаков
        if "BTC-USD" not in a_feat:
            try:
                btc_df   = await asyncio.get_event_loop().run_in_executor(
                    None, lambda: fetch_ohlcv("BTC-USD", start_date, end_date, interval)
                )
                btc_feat = compute_features(btc_df)
                if not btc_feat.empty:
                    a_feat["BTC-USD"] = btc_feat
            except Exception:
                pass

        a_feat = add_btc_features(a_feat)
        try:
            fg_st = await asyncio.get_event_loop().run_in_executor(
                None, lambda: fetch_fear_greed(start_date, end_date)
            )
            a_feat = add_fear_greed_features(a_feat, fg_st)
        except Exception:
            pass

        a_probs: dict = {}
        for symbol in list(a_data.keys()):
            try:
                a_probs[symbol] = pred.predict_batch(a_feat[symbol])
            except Exception as e:
                logger.warning(f"  {label} predict {symbol}: {e}")
                del a_data[symbol]

        if not a_probs:
            return None

        result = custom_bt.run(a_data, a_probs, a_feat)
        return result

    logger.info(f"=== СТРЕСС-ТЕСТ: {start_date} → {end_date} | Капитал: ${initial_balance} ===")

    # Запускаем оба бота параллельно
    r1, r2 = await asyncio.gather(
        _run_bot(config,  predictor,  backtester,  "AIT_1"),
        _run_bot(config2, predictor2, backtester2, "AIT_2"),
    )

    def _fmt(r, label, wl):
        if r is None:
            return {"error": "нет данных", "label": label}
        m = r["metrics"]
        fb = r["final_balance"]
        profit = round(fb - initial_balance, 2)
        return {
            "label":           label,
            "watchlist":       wl,
            "initial_balance": initial_balance,
            "final_balance":   round(fb, 2),
            "profit_usd":      profit,
            "return_pct":      m.get("total_return_pct", 0),
            "win_rate":        round(m.get("win_rate", 0) * 100, 1),
            "profit_factor":   m.get("profit_factor", 0),
            "sharpe_ratio":    m.get("sharpe_ratio", 0),
            "max_drawdown_pct": m.get("max_drawdown_pct", 0),
            "total_trades":    m.get("total_trades", 0),
            "avg_win":         m.get("avg_win", 0),
            "avg_loss":        m.get("avg_loss", 0),
            "per_symbol":      r.get("per_symbol_stats", {}),
            "equity_curve":    r.get("equity_curve", []),
        }

    ait1_wl = config.get("trade_watchlist", [])
    ait2_wl = config2.get("trade_watchlist", [])

    res1 = _fmt(r1, "AIT_1", ait1_wl)
    res2 = _fmt(r2, "AIT_2", ait2_wl)

    # Комбинированный результат (оба бота вместе)
    combined_initial = initial_balance * 2
    combined_final   = res1.get("final_balance", initial_balance) + res2.get("final_balance", initial_balance)
    combined_profit  = round(combined_final - combined_initial, 2)
    combined_pct     = round((combined_final / combined_initial - 1) * 100, 2)

    logger.info(
        f"=== СТРЕСС-ТЕСТ ЗАВЕРШЁН | "
        f"AIT_1: {res1.get('return_pct',0):.1f}% | "
        f"AIT_2: {res2.get('return_pct',0):.1f}% | "
        f"Итого: +${combined_profit} ({combined_pct:.1f}%) ==="
    )

    return {
        "period":           {"start": start_date, "end": end_date},
        "initial_per_bot":  initial_balance,
        "ait1":             res1,
        "ait2":             res2,
        "combined": {
            "initial_balance": combined_initial,
            "final_balance":   round(combined_final, 2),
            "profit_usd":      combined_profit,
            "return_pct":      combined_pct,
        },
    }


# ── Страница Маркет ────────────────────────────────────────────────────────────

@app.get("/market", include_in_schema=False)
async def market_page():
    return FileResponse("static/market.html")


# ── API: Маркет данные ─────────────────────────────────────────────────────────

# Кэш AI-сигналов (обновляется каждые 5 минут)
import time as _time
_signals_cache: dict = {"data": [], "ts": 0.0}
_SIGNALS_TTL = 300  # секунд


@app.get("/api/market")
async def get_market():
    """
    Быстрый эндпоинт: цены, изменения, объёмы, спарклайны (~3-5 сек).
    AI-сигналы подгружаются отдельно через /api/market/signals.
    """
    import concurrent.futures

    watchlist = config.get("watchlist", [])
    trade_wl  = set(config.get("trade_watchlist", []))
    positions = set(simulator.portfolio.positions.keys())

    def _fetch_coin(symbol: str):
        try:
            end   = datetime.utcnow()
            start = end - timedelta(days=12)
            df = fetch_ohlcv(
                symbol,
                start.strftime("%Y-%m-%d"),
                end.strftime("%Y-%m-%d"),
                "1d",
            )
            if df.empty or len(df) < 2:
                return None

            close = df["close"]
            high  = df["high"]
            low   = df["low"]
            vol   = df["volume"]

            cur        = float(close.iloc[-1])
            prev_close = float(close.iloc[-2])
            change_24h = round((cur / prev_close - 1) * 100, 2) if prev_close else 0.0
            change_7d  = round((cur / float(close.iloc[-7]) - 1) * 100, 2) if len(close) >= 7 else 0.0

            vol_mean  = float(vol.tail(20).mean())
            vol_ratio = round(float(vol.iloc[-1]) / vol_mean, 2) if vol_mean > 0 else 1.0
            spark7d   = [round(float(v), 6) for v in close.tail(7).tolist()]

            return {
                "symbol":        symbol,
                "price":         round(cur, 4),
                "change_24h":    change_24h,
                "change_7d":     change_7d,
                "volume_24h":    round(float(vol.iloc[-1]), 2),
                "volume_ratio":  vol_ratio,
                "high_7d":       round(float(high.tail(7).max()), 4),
                "low_7d":        round(float(low.tail(7).min()), 4),
                "spark7d":       spark7d,
                "in_trade_list": symbol in trade_wl,
                "in_position":   symbol in positions,
            }
        except Exception as e:
            logger.warning(f"market fetch {symbol}: {e}")
            return None

    def _fetch_all():
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            return list(filter(None, ex.map(_fetch_coin, watchlist)))

    loop    = asyncio.get_event_loop()
    results = await loop.run_in_executor(None, _fetch_all)
    return results


@app.get("/api/market/signals")
async def get_market_signals():
    """
    AI-сигналы для всех монет (медленный, ~15-30 сек).
    Результаты кэшируются на 5 минут.
    """
    now = _time.time()
    if _signals_cache["data"] and (now - _signals_cache["ts"]) < _SIGNALS_TTL:
        logger.info("market/signals: отдаём кэш")
        return _signals_cache["data"]

    if not predictor.is_ready():
        return []

    try:
        loop = asyncio.get_event_loop()
        scan = await loop.run_in_executor(None, scanner.scan_all, predictor)
        _signals_cache["data"] = scan
        _signals_cache["ts"]   = _time.time()
        logger.info(f"market/signals: скан завершён, {len(scan)} монет, кэш обновлён")
        return scan
    except Exception as e:
        logger.warning(f"market/signals: ошибка скана — {e}")
        return []


# ── API: Платежи ───────────────────────────────────────────────────────────────

import stripe as stripe_lib
from fastapi import Request as FastAPIRequest

_pay_cfg = config.get("payments", {})
stripe_lib.api_key = _pay_cfg.get("stripe_secret_key", "")
_NOWPAY_KEY  = _pay_cfg.get("nowpayments_api_key", "")
_SITE_URL    = _pay_cfg.get("site_url", "http://localhost:8000")


class PaymentCreateBody(BaseModel):
    amount: float          # USD
    currency: str = "usd"


@app.get("/payment", include_in_schema=False)
async def payment_page():
    return FileResponse("static/payment.html")


@app.get("/api/payment/config")
async def payment_config():
    """Возвращает публичные данные о доступных провайдерах."""
    return {
        "stripe_enabled":    bool(_pay_cfg.get("stripe_secret_key")),
        "stripe_public_key": _pay_cfg.get("stripe_public_key", ""),
        "crypto_enabled":    bool(_pay_cfg.get("nowpayments_api_key")),
    }


# ── Stripe ──────────────────────────────────────────────────────────────────

@app.post("/api/payment/stripe/create-session")
async def stripe_create_session(body: PaymentCreateBody):
    """Создаёт Stripe Checkout Session для оплаты картой."""
    if not stripe_lib.api_key:
        raise HTTPException(status_code=503, detail="Stripe не настроен. Добавьте ключи в config.yaml")
    if body.amount < 1:
        raise HTTPException(status_code=400, detail="Минимальная сумма $1")

    try:
        session = stripe_lib.checkout.Session.create(
            payment_method_types=["card"],
            line_items=[{
                "price_data": {
                    "currency":     body.currency,
                    "unit_amount":  int(body.amount * 100),  # cents
                    "product_data": {"name": "Пополнение торгового счёта AI Trader"},
                },
                "quantity": 1,
            }],
            mode="payment",
            success_url=f"{_SITE_URL}/payment/success?session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{_SITE_URL}/wallet",
            metadata={"type": "deposit"},
        )
        return {"session_id": session.id, "url": session.url}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/payment/stripe/webhook")
async def stripe_webhook(request: FastAPIRequest):
    """Stripe webhook — подтверждение успешного платежа."""
    payload = await request.body()
    sig     = request.headers.get("stripe-signature", "")
    secret  = _pay_cfg.get("stripe_webhook_secret", "")

    try:
        event = stripe_lib.Webhook.construct_event(payload, sig, secret) if secret else \
                stripe_lib.Event.construct_from(
                    {"type": "checkout.session.completed",
                     "data": {"object": stripe_lib.checkout.Session.retrieve(
                         (await request.json())["data"]["object"]["id"])}},
                    stripe_lib.api_key
                )
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

    if event["type"] == "checkout.session.completed":
        sess   = event["data"]["object"]
        amount = sess["amount_total"] / 100  # cents → USD
        _credit_balance(amount, f"Stripe #{sess['id'][:16]}")

    return {"ok": True}


@app.get("/payment/success")
async def payment_success(session_id: str):
    """Страница успешной оплаты — зачисляет средства и редиректит."""
    if not stripe_lib.api_key:
        return FileResponse("static/wallet.html")
    try:
        sess   = stripe_lib.checkout.Session.retrieve(session_id)
        if sess.payment_status == "paid":
            amount = sess.amount_total / 100
            _credit_balance(amount, f"Stripe #{session_id[:16]}")
    except Exception:
        pass
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/wallet?paid=1")


# ── NOWPayments (крипто) ─────────────────────────────────────────────────────

NOWPAY_BASE = "https://api.nowpayments.io/v1"


@app.post("/api/payment/crypto/create")
async def crypto_create(body: PaymentCreateBody):
    """Создаёт крипто-счёт через NOWPayments."""
    if not _NOWPAY_KEY:
        raise HTTPException(status_code=503, detail="NOWPayments не настроен. Добавьте API ключ в config.yaml")
    if body.amount < 1:
        raise HTTPException(status_code=400, detail="Минимальная сумма $1")

    pay_currency = body.currency.upper()  # BTC, ETH, USDT, ...

    async with httpx.AsyncClient(timeout=15, verify=False) as client:
        r = await client.post(
            f"{NOWPAY_BASE}/payment",
            headers={"x-api-key": _NOWPAY_KEY, "Content-Type": "application/json"},
            json={
                "price_amount":    body.amount,
                "price_currency":  "usd",
                "pay_currency":    pay_currency,
                "ipn_callback_url": f"{_SITE_URL}/api/payment/crypto/webhook",
                "order_description": "AI Trader deposit",
            },
        )
    if r.status_code != 201:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    data = r.json()
    return {
        "payment_id":  data["payment_id"],
        "pay_address": data["pay_address"],
        "pay_amount":  data["pay_amount"],
        "pay_currency": data["pay_currency"],
        "status":      data["payment_status"],
        "expires":     data.get("expiration_estimate_date"),
    }


@app.get("/api/payment/crypto/status/{payment_id}")
async def crypto_status(payment_id: str):
    """Проверяет статус крипто-платежа."""
    if not _NOWPAY_KEY:
        raise HTTPException(status_code=503, detail="NOWPayments не настроен")

    async with httpx.AsyncClient(timeout=10, verify=False) as client:
        r = await client.get(
            f"{NOWPAY_BASE}/payment/{payment_id}",
            headers={"x-api-key": _NOWPAY_KEY},
        )
    if r.status_code != 200:
        raise HTTPException(status_code=r.status_code, detail=r.text)

    data = r.json()
    if data["payment_status"] in ("finished", "confirmed", "complete"):
        amount = float(data.get("price_amount", 0))
        _credit_balance(amount, f"NOWPayments #{payment_id[:12]}")

    return {"status": data["payment_status"], "pay_amount": data.get("pay_amount"),
            "actually_paid": data.get("actually_paid")}


@app.post("/api/payment/crypto/webhook")
async def crypto_webhook(request: FastAPIRequest):
    """NOWPayments IPN webhook."""
    try:
        data = await request.json()
    except Exception:
        return {"ok": True}

    if data.get("payment_status") in ("finished", "confirmed", "complete"):
        amount = float(data.get("price_amount", 0))
        pid    = data.get("payment_id", "")
        _credit_balance(amount, f"NOWPayments #{str(pid)[:12]}")

    return {"ok": True}


@app.get("/api/payment/currencies")
async def payment_currencies():
    """Список доступных крипто для оплаты."""
    if not _NOWPAY_KEY:
        return []
    async with httpx.AsyncClient(timeout=10, verify=False) as client:
        r = await client.get(
            f"{NOWPAY_BASE}/currencies",
            headers={"x-api-key": _NOWPAY_KEY},
        )
    if r.status_code != 200:
        return []
    return r.json().get("currencies", [])


def _credit_balance(amount: float, note: str):
    """Зачисляет сумму на баланс и записывает транзакцию."""
    before = simulator.balance
    simulator.balance = round(before + amount, 2)
    db = get_db()
    try:
        # Проверяем — не дублируем ли платёж
        existing = db.query(Transaction).filter(Transaction.note == note).first()
        if existing:
            return
        tx = Transaction(type="deposit", amount=amount,
                         balance_before=before, balance_after=simulator.balance,
                         note=note)
        db.add(tx)
        db.commit()
        logger.info(f"Зачислено ${amount} | {note}")
    finally:
        db.close()


# ── API: Авторизация ───────────────────────────────────────────────────────────

class RegisterBody(BaseModel):
    username: str
    password: str
    email:    Optional[str] = None


class LoginBody(BaseModel):
    username: str
    password: str


@app.post("/api/auth/register")
async def register(body: RegisterBody):
    if len(body.username) < 3:
        raise HTTPException(status_code=400, detail="Имя пользователя минимум 3 символа")
    if len(body.password) < 6:
        raise HTTPException(status_code=400, detail="Пароль минимум 6 символов")

    db = get_db()
    try:
        if db.query(User).filter(User.username == body.username).first():
            raise HTTPException(status_code=400, detail="Пользователь уже существует")

        user = User(
            username        = body.username,
            email           = body.email,
            hashed_password = _hash_pw(body.password),
        )
        db.add(user)
        db.commit()
        db.refresh(user)

        # Сразу создаём сессию
        token = _new_token()
        sess  = Session(user_id=user.id, token=token, expires_at=datetime.utcnow() + SESSION_TTL)
        db.add(sess)
        db.commit()

        return {"token": token, "username": user.username, "id": user.id}
    finally:
        db.close()


@app.post("/api/auth/login")
async def login(body: LoginBody):
    db = get_db()
    try:
        user = db.query(User).filter(User.username == body.username, User.is_active == True).first()
        if not user or not _verify_pw(body.password, user.hashed_password):
            raise HTTPException(status_code=401, detail="Неверный логин или пароль")

        token = _new_token()
        sess  = Session(user_id=user.id, token=token, expires_at=datetime.utcnow() + SESSION_TTL)
        db.add(sess)
        db.commit()

        return {"token": token, "username": user.username, "id": user.id}
    finally:
        db.close()


@app.post("/api/auth/logout")
async def logout(credentials: Optional[HTTPAuthorizationCredentials] = Depends(_http_bearer)):
    if not credentials:
        return {"ok": True}
    db = get_db()
    try:
        db.query(Session).filter(Session.token == credentials.credentials).delete()
        db.commit()
        return {"ok": True}
    finally:
        db.close()


@app.get("/api/auth/me")
async def me(user: User = Depends(require_user)):
    return {"id": user.id, "username": user.username, "email": user.email,
            "created_at": user.created_at.isoformat()}


# ── API: Кошельки ──────────────────────────────────────────────────────────────

class WalletCreate(BaseModel):
    name:    str
    network: str
    address: Optional[str] = None
    notes:   Optional[str] = None


class WalletAddressUpdate(BaseModel):
    address: str


# Карта: сеть → (ticker для CoinGecko, делитель для единицы)
_NETWORK_COIN = {
    "BTC": "bitcoin",
    "ETH": "ethereum",
    "BNB": "binancecoin",
    "SOL": "solana",
    "TRX": "tron",
    "ADA": "cardano",
    "XRP": "ripple",
    "DOGE": "dogecoin",
    "AVAX": "avalanche-2",
    "DOT": "polkadot",
    "MATIC": "matic-network",
    "LINK": "chainlink",
    "LTC": "litecoin",
}


async def _fetch_balance(network: str, address: str) -> Optional[float]:
    """Пытается получить баланс кошелька из публичного API блокчейна."""
    net = network.upper()
    try:
        async with httpx.AsyncClient(timeout=10, verify=False) as client:
            if net == "BTC":
                r = await client.get(f"https://blockchain.info/q/addressbalance/{address}")
                if r.status_code == 200:
                    return int(r.text) / 1e8
            elif net == "ETH":
                r = await client.get(
                    f"https://api.ethplorer.io/getAddressInfo/{address}?apiKey=freekey"
                )
                if r.status_code == 200:
                    return r.json().get("ETH", {}).get("balance", None)
            elif net == "TRX":
                r = await client.get(
                    f"https://apilist.tronscanapi.com/api/accountv2?address={address}"
                )
                if r.status_code == 200:
                    bal = r.json().get("balance", None)
                    return bal / 1e6 if bal is not None else None
            elif net == "SOL":
                payload = {"jsonrpc": "2.0", "id": 1, "method": "getBalance",
                           "params": [address]}
                r = await client.post("https://api.mainnet-beta.solana.com", json=payload)
                if r.status_code == 200:
                    val = r.json().get("result", {}).get("value", None)
                    return val / 1e9 if val is not None else None
    except Exception:
        pass
    return None


async def _fetch_usd_price(network: str) -> Optional[float]:
    """Получает текущую цену в USD через CoinGecko."""
    coin_id = _NETWORK_COIN.get(network.upper())
    if not coin_id:
        return None
    try:
        async with httpx.AsyncClient(timeout=10, verify=False) as client:
            r = await client.get(
                f"https://api.coingecko.com/api/v3/simple/price?ids={coin_id}&vs_currencies=usd"
            )
            if r.status_code == 200:
                return r.json().get(coin_id, {}).get("usd", None)
    except Exception:
        pass
    return None


def _wallet_to_dict(w: Wallet) -> dict:
    return {
        "id":         w.id,
        "name":       w.name,
        "network":    w.network,
        "address":    w.address,
        "balance":    w.balance,
        "usd_value":  w.usd_value,
        "notes":      w.notes,
        "updated_at": w.updated_at.isoformat() if w.updated_at else None,
        "created_at": w.created_at.isoformat() if w.created_at else None,
    }


@app.get("/api/wallets")
async def list_wallets():
    db = get_db()
    try:
        wallets = db.query(Wallet).order_by(Wallet.created_at.desc()).all()
        return [_wallet_to_dict(w) for w in wallets]
    finally:
        db.close()


@app.post("/api/wallets")
async def add_wallet(body: WalletCreate):
    db = get_db()
    try:
        w = Wallet(name=body.name, network=body.network.upper(),
                   address=body.address, notes=body.notes)
        db.add(w)
        db.commit()
        db.refresh(w)
        return _wallet_to_dict(w)
    finally:
        db.close()


@app.delete("/api/wallets/{wallet_id}")
async def delete_wallet(wallet_id: int):
    db = get_db()
    try:
        w = db.query(Wallet).filter(Wallet.id == wallet_id).first()
        if not w:
            raise HTTPException(status_code=404, detail="Кошелёк не найден")
        db.delete(w)
        db.commit()
        return {"ok": True}
    finally:
        db.close()


@app.post("/api/wallets/{wallet_id}/refresh")
async def refresh_wallet(wallet_id: int):
    """Обновляет баланс кошелька из блокчейна."""
    db = get_db()
    try:
        w = db.query(Wallet).filter(Wallet.id == wallet_id).first()
        if not w:
            raise HTTPException(status_code=404, detail="Кошелёк не найден")

        balance   = await _fetch_balance(w.network, w.address)
        usd_price = await _fetch_usd_price(w.network)
        usd_value = round(balance * usd_price, 2) if (balance is not None and usd_price is not None) else None

        w.balance    = balance
        w.usd_value  = usd_value
        w.updated_at = datetime.utcnow()
        db.commit()
        db.refresh(w)
        return _wallet_to_dict(w)
    finally:
        db.close()


@app.post("/api/wallets/auto-init")
async def auto_init_wallets():
    """Создаёт кошельки для всех активов из trade_watchlist, если их ещё нет."""
    trade_watchlist = config.get("trade_watchlist", config.get("watchlist", []))
    db = get_db()
    try:
        existing_nets = {w.network for w in db.query(Wallet).all()}
        created = []
        for symbol in trade_watchlist:
            net = symbol.replace("-USD", "").upper()
            if net in existing_nets:
                continue
            w = Wallet(
                name    = f"{net} кошелёк",
                network = net,
                address = None,
                notes   = f"Торговый актив: {symbol}",
            )
            db.add(w)
            created.append(net)
        db.commit()
        wallets = db.query(Wallet).order_by(Wallet.created_at.desc()).all()
        return {"created": created, "wallets": [_wallet_to_dict(w) for w in wallets]}
    finally:
        db.close()


@app.patch("/api/wallets/{wallet_id}/address")
async def update_wallet_address(wallet_id: int, body: WalletAddressUpdate):
    """Сохраняет адрес кошелька."""
    db = get_db()
    try:
        w = db.query(Wallet).filter(Wallet.id == wallet_id).first()
        if not w:
            raise HTTPException(status_code=404, detail="Кошелёк не найден")
        w.address = body.address.strip()
        db.commit()
        db.refresh(w)
        return _wallet_to_dict(w)
    finally:
        db.close()


@app.post("/api/wallets/refresh-all")
async def refresh_all_wallets():
    """Обновляет балансы всех кошельков."""
    db = get_db()
    try:
        wallets = db.query(Wallet).all()
        for w in wallets:
            balance   = await _fetch_balance(w.network, w.address)
            usd_price = await _fetch_usd_price(w.network)
            if balance is not None:
                w.balance   = balance
                w.usd_value = round(balance * usd_price, 2) if usd_price else None
                w.updated_at = datetime.utcnow()
        db.commit()
        return [_wallet_to_dict(w) for w in wallets]
    finally:
        db.close()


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
