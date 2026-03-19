"""
data/fetcher.py — Загрузка исторических и актуальных OHLCV-данных через yfinance.

Поддерживает:
  - Криптовалюты: "BTC-USD", "ETH-USD" и т.д.
  - Акции: "AAPL", "MSFT", "TSLA" и т.д.
"""

import os
import shutil
import certifi

def _fix_ssl_cyrillic_path():
    """
    curl_cffi на Windows падает, если путь к сертификату содержит
    не-ASCII символы (кириллица в имени пользователя).
    Решение: копируем cacert.pem в C:\\Windows\\Temp — там всегда ASCII.
    """
    src = certifi.where()
    try:
        src.encode("ascii")
        # Путь ASCII — просто прописываем переменные окружения
        os.environ.setdefault("CURL_CA_BUNDLE",      src)
        os.environ.setdefault("SSL_CERT_FILE",        src)
        os.environ.setdefault("REQUESTS_CA_BUNDLE",   src)
    except UnicodeEncodeError:
        # Путь содержит кириллицу — копируем в ASCII-папку
        dst = "C:\\Windows\\Temp\\cacert_trading.pem"
        try:
            shutil.copy2(src, dst)
        except Exception:
            pass  # файл уже скопирован ранее
        os.environ["CURL_CA_BUNDLE"]    = dst
        os.environ["SSL_CERT_FILE"]     = dst
        os.environ["REQUESTS_CA_BUNDLE"] = dst

_fix_ssl_cyrillic_path()

import yfinance as yf
import pandas as pd
import logging
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)


def fetch_ohlcv(
    symbol: str,
    start: str,
    end: str,
    interval: str = "1h"
) -> pd.DataFrame:
    """
    Загружает исторические OHLCV-данные.

    Args:
        symbol:   Тикер, например "BTC-USD" или "AAPL"
        start:    Начало периода "YYYY-MM-DD"
        end:      Конец периода  "YYYY-MM-DD"
        interval: "1h", "1d", "4h" и т.д.

    Returns:
        DataFrame с колонками: open, high, low, close, volume
    """
    try:
        ticker = yf.Ticker(symbol)
        df = ticker.history(
            start=start,
            end=end,
            interval=interval,
            auto_adjust=True,
            prepost=False,
        )

        if df.empty:
            raise ValueError(f"Нет данных для {symbol} за {start}—{end}")

        # Нормализуем колонки
        df = df[["Open", "High", "Low", "Close", "Volume"]].copy()
        df.columns = ["open", "high", "low", "close", "volume"]

        # Убираем временную зону для единообразия
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)

        df = df.dropna()
        logger.info(f"Загружено {len(df)} баров {symbol} ({interval}) за {start}—{end}")
        return df

    except Exception as e:
        logger.error(f"Ошибка загрузки {symbol}: {e}")
        raise


def fetch_fear_greed(start_date: str = None, end_date: str = None) -> "pd.Series":
    """
    Загружает исторический индекс Fear & Greed (0-100) с alternative.me.
    Данные доступны с 2018-02-01. Бесплатно, без API-ключа.

    0-24:  Extreme Fear  — сигнал к покупке (недооценённость)
    25-46: Fear
    47-54: Neutral
    55-75: Greed
    76-100: Extreme Greed — осторожно, возможна коррекция
    """
    import requests

    try:
        resp = requests.get(
            "https://api.alternative.me/fng/?limit=0&format=json",
            timeout=15,
        )
        resp.raise_for_status()
        data = resp.json().get("data", [])

        series = pd.Series(
            {
                pd.Timestamp(int(d["timestamp"]), unit="s").normalize(): int(d["value"])
                for d in data
            },
            name="fear_greed",
            dtype=float,
        ).sort_index()

        if start_date:
            series = series[series.index >= pd.Timestamp(start_date)]
        if end_date:
            series = series[series.index <= pd.Timestamp(end_date)]

        logger.info(f"Fear&Greed: {len(series)} записей ({series.index[0].date()} → {series.index[-1].date()})")
        return series

    except Exception as e:
        logger.warning(f"Не удалось загрузить Fear&Greed: {e}. Возвращаю нейтральный ряд.")
        # Возвращаем нейтральный ряд (50) чтобы не ломать пайплайн
        idx = pd.date_range(
            start=start_date or "2018-02-01",
            end=end_date   or datetime.utcnow().strftime("%Y-%m-%d"),
            freq="D",
        )
        return pd.Series(50.0, index=idx, name="fear_greed")


def fetch_latest(
    symbol: str,
    interval: str = "1h",
    bars: int = 300
) -> pd.DataFrame:
    """
    Загружает последние N баров (для live-режима).

    Автоматически вычисляет нужный диапазон дат с запасом.
    """
    end = datetime.utcnow()

    # Запас x3, чтобы гарантировать нужное количество баров
    if interval == "1h":
        start = end - timedelta(hours=bars * 3)
    elif interval == "1d":
        start = end - timedelta(days=bars * 2)
    elif interval == "4h":
        start = end - timedelta(hours=bars * 6)
    else:
        start = end - timedelta(hours=bars * 3)

    df = fetch_ohlcv(
        symbol,
        start.strftime("%Y-%m-%d"),
        end.strftime("%Y-%m-%d"),
        interval,
    )
    return df.tail(bars)
