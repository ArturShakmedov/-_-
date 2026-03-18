"""
data/fetcher.py — Загрузка исторических и актуальных OHLCV-данных через yfinance.

Поддерживает:
  - Криптовалюты: "BTC-USD", "ETH-USD" и т.д.
  - Акции: "AAPL", "MSFT", "TSLA" и т.д.
"""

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
