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
from features.indicators import compute_features, add_btc_features

logger = logging.getLogger(__name__)


class AssetScanner:
    """Сканирует watchlist и возвращает ранжированные торговые возможности."""

    def __init__(self, watchlist: List[str], config: dict):
        self.watchlist       = watchlist
        # Используем тот же таймфрейм, на котором обучена модель (1d)
        self.interval        = config.get("train_timeframe", "1d")
        self.bars            = 300
        self.max_workers     = min(len(watchlist), 8)
        self._bars_per_day   = 1 if self.interval == "1d" else (24 if self.interval == "1h" else 4)
        # Пороги из конфига (могут быть переданы в scan_all)
        self._buy_threshold  = config.get("signal_threshold_buy",  0.53)
        self._sell_threshold = config.get("signal_threshold_sell", 0.42)
        # BTC macro state — обновляется в scan_all (читается из simulator)
        self.btc_in_uptrend: bool  = True
        self.btc_trend_ratio: float = 1.0

    def scan_all(self, predictor, buy_threshold: float = None, sell_threshold: float = None) -> List[dict]:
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
        buy_thr  = buy_threshold  if buy_threshold  is not None else self._buy_threshold
        sell_thr = sell_threshold if sell_threshold is not None else self._sell_threshold
        results = []

        # Предзагружаем BTC-данные для макро-признаков (как при обучении)
        btc_features = None
        try:
            btc_df = fetch_latest("BTC-USD", self.interval, bars=self.bars)
            if not btc_df.empty and len(btc_df) >= 60:
                btc_features = compute_features(btc_df)
                # Обновляем BTC macro state (для фильтра в симуляторе)
                if "price_ema50_ratio" in btc_features.columns:
                    ratio = float(btc_features["price_ema50_ratio"].iloc[-1])
                    self.btc_trend_ratio = round(ratio, 4)
                    self.btc_in_uptrend  = ratio >= 0.97  # BTC в пределах 3% от EMA50
                logger.debug(f"BTC макро: trend_ratio={self.btc_trend_ratio:.3f} uptrend={self.btc_in_uptrend}")
        except Exception as e:
            logger.warning(f"BTC макро-признаки: {e}")

        def _scan_one(symbol: str) -> Optional[dict]:
            try:
                df = fetch_latest(symbol, self.interval, bars=self.bars)
                if df.empty or len(df) < 60:
                    logger.debug(f"  {symbol}: недостаточно данных ({len(df)} баров)")
                    return None

                features = compute_features(df)
                if features.empty:
                    return None

                # Добавляем BTC макро-признаки (6 колонок) — так же как при обучении
                if btc_features is not None:
                    feat_map = {symbol: features, "BTC-USD": btc_features}
                    feat_map = add_btc_features(feat_map)
                    features = feat_map[symbol]

                pred = predictor.predict(features, buy_threshold=buy_thr, sell_threshold=sell_thr)

                close  = df["close"]
                volume = df["volume"]

                # Изменение цены за 24 часа и 7 дней
                # (bars_per_day = 1 для 1d, 24 для 1h, 4 для 4h)
                bpd = self._bars_per_day
                change_24h = 0.0
                if len(close) >= bpd:
                    change_24h = round((float(close.iloc[-1]) / float(close.iloc[-bpd]) - 1) * 100, 2)

                change_7d = 0.0
                bars_7d = bpd * 7
                if len(close) >= bars_7d:
                    change_7d = round((float(close.iloc[-1]) / float(close.iloc[-bars_7d]) - 1) * 100, 2)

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
