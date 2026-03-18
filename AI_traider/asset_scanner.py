"""
asset_scanner.py — Параллельное сканирование всех активов из watchlist.

На каждом тике симулятора (или по запросу из API) загружает свежие данные
по всем активам, вычисляет признаки, получает сигнал от модели и
возвращает ранжированный список возможностей.

Параллелизм через ThreadPoolExecutor — ускоряет загрузку данных x3-5 раз
по сравнению с последовательным запросом.
"""

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import numpy as np

from data.fetcher import fetch_latest
from features.indicators import compute_features

logger = logging.getLogger(__name__)


class AssetScanner:
    """Сканирует watchlist и возвращает ранжированные торговые возможности."""

    def __init__(self, watchlist: List[str], config: dict):
        self.watchlist    = watchlist
        self.interval     = config.get("timeframe", "1h")
        self.bars         = 300          # Количество баров для загрузки (нужно для rolling-индикаторов)
        self.max_workers  = min(len(watchlist), 6)  # Параллельных потоков

    def scan_all(self, predictor) -> List[dict]:
        """
        Загружает последние данные по всем активам параллельно,
        вычисляет признаки, получает сигналы от модели.

        Returns:
            Список dict, отсортированный по вероятности (лучшие возможности первые):
            [{
                "symbol":      str,
                "signal":      "BUY" | "SELL" | "HOLD",
                "probability": float,     # вероятность роста (0..1)
                "price":       float,     # текущая цена
                "change_24h":  float,     # изменение за 24 часа (%)
                "change_7d":   float,     # изменение за 7 дней (%)
                "volume_ratio": float,    # объём / средний объём (> 1 = аномальный)
                "rsi":         float,     # последнее значение RSI-14
                "timestamp":   str,
            }]
        """
        results = []

        def _scan_one(symbol: str) -> Optional[dict]:
            try:
                df = fetch_latest(symbol, self.interval, bars=self.bars)
                if df.empty or len(df) < 60:
                    logger.debug(f"  {symbol}: недостаточно данных ({len(df)} баров)")
                    return None

                features = compute_features(df)
                if features.empty:
                    return None

                pred = predictor.predict(features)

                close  = df["close"]
                volume = df["volume"]

                # Изменение цены за 24 часа (в % )
                change_24h = 0.0
                if len(close) >= 24:
                    change_24h = round((float(close.iloc[-1]) / float(close.iloc[-24]) - 1) * 100, 2)

                # Изменение за 7 дней (168 часовых баров)
                change_7d = 0.0
                if len(close) >= 168:
                    change_7d = round((float(close.iloc[-1]) / float(close.iloc[-168]) - 1) * 100, 2)

                # Объём относительно 20-дневного среднего
                vol_mean   = float(volume.tail(20).mean())
                vol_ratio  = round(float(volume.iloc[-1]) / vol_mean, 2) if vol_mean > 0 else 1.0

                # RSI из признаков
                rsi_val = 50.0
                if "rsi_14" in features.columns:
                    rsi_val = round(float(features["rsi_14"].iloc[-1]), 1)

                return {
                    "symbol":       symbol,
                    "signal":       pred["signal"],
                    "probability":  round(pred["probability"], 4),
                    "price":        round(float(close.iloc[-1]), 6),
                    "change_24h":   change_24h,
                    "change_7d":    change_7d,
                    "volume_ratio": vol_ratio,
                    "rsi":          rsi_val,
                    "timestamp":    str(df.index[-1]),
                }

            except Exception as e:
                logger.warning(f"  Скан {symbol}: ошибка — {e}")
                return None

        # Параллельный опрос всех активов
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(_scan_one, sym): sym for sym in self.watchlist}
            for future in as_completed(futures):
                r = future.result()
                if r is not None:
                    results.append(r)

        # Сортировка: BUY-сигналы с высокой вероятностью — первые
        results.sort(key=lambda x: x["probability"], reverse=True)

        logger.info(
            f"Скан завершён: {len(results)}/{len(self.watchlist)} активов. "
            f"BUY: {sum(1 for r in results if r['signal'] == 'BUY')} | "
            f"HOLD: {sum(1 for r in results if r['signal'] == 'HOLD')} | "
            f"SELL: {sum(1 for r in results if r['signal'] == 'SELL')}"
        )
        return results

    def get_asset_data(self, symbol: str):
        """
        Загружает последние данные + признаки для одного конкретного актива.
        Используется при проверке SL/TP в симуляторе.
        """
        df       = fetch_latest(symbol, self.interval, bars=self.bars)
        features = compute_features(df)
        return df, features
