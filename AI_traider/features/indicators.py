"""
features/indicators.py — Расчёт технических индикаторов и создание признаков для модели.

Все индикаторы используют ТОЛЬКО прошлые данные (нет смещения в будущее).
Библиотека `ta` предоставляет готовые реализации всех стандартных индикаторов.
"""

import pandas as pd
import numpy as np
import ta
import logging

logger = logging.getLogger(__name__)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Вычисляет набор технических индикаторов из OHLCV DataFrame.

    Возвращает DataFrame с признаками (строки с NaN удалены).
    Индекс совпадает с исходным df.
    """
    if len(df) < 60:
        logger.warning(f"Мало данных для расчёта признаков: {len(df)} баров")
        return pd.DataFrame()

    features = pd.DataFrame(index=df.index)
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]

    # ── Momentum ──────────────────────────────────────────────────────────────
    # RSI — индикатор перекупленности/перепроданности
    features["rsi_7"]  = ta.momentum.RSIIndicator(close, window=7).rsi()
    features["rsi_14"] = ta.momentum.RSIIndicator(close, window=14).rsi()
    features["rsi_21"] = ta.momentum.RSIIndicator(close, window=21).rsi()

    # MACD — трендовый импульс
    macd = ta.trend.MACD(close, window_slow=26, window_fast=12, window_sign=9)
    features["macd"]        = macd.macd()
    features["macd_signal"] = macd.macd_signal()
    features["macd_diff"]   = macd.macd_diff()

    # Стохастик
    stoch = ta.momentum.StochasticOscillator(high, low, close, window=14, smooth_window=3)
    features["stoch_k"] = stoch.stoch()
    features["stoch_d"] = stoch.stoch_signal()

    # Williams %R
    features["williams_r"] = ta.momentum.WilliamsRIndicator(high, low, close, lbp=14).williams_r()

    # ROC — скорость изменения цены
    features["roc_5"]  = ta.momentum.ROCIndicator(close, window=5).roc()
    features["roc_10"] = ta.momentum.ROCIndicator(close, window=10).roc()

    # ── Trend ─────────────────────────────────────────────────────────────────
    # Скользящие средние (цена относительно MA — нормализованный признак)
    for w in [10, 20, 50]:
        sma = ta.trend.SMAIndicator(close, window=w).sma_indicator()
        ema = ta.trend.EMAIndicator(close, window=w).ema_indicator()
        features[f"price_sma{w}_ratio"] = close / sma
        features[f"price_ema{w}_ratio"] = close / ema
        features[f"sma{w}"] = sma       # сами значения тоже полезны

    # Соотношения между MA — определяют структуру тренда
    sma10 = ta.trend.SMAIndicator(close, window=10).sma_indicator()
    sma20 = ta.trend.SMAIndicator(close, window=20).sma_indicator()
    sma50 = ta.trend.SMAIndicator(close, window=50).sma_indicator()
    features["sma10_sma20_ratio"] = sma10 / sma20
    features["sma20_sma50_ratio"] = sma20 / sma50

    # ADX — сила тренда
    adx = ta.trend.ADXIndicator(high, low, close, window=14)
    features["adx"]     = adx.adx()
    features["adx_pos"] = adx.adx_pos()   # +DI
    features["adx_neg"] = adx.adx_neg()   # -DI
    features["adx_diff"] = features["adx_pos"] - features["adx_neg"]

    # ── Volatility ────────────────────────────────────────────────────────────
    # Bollinger Bands — диапазон волатильности
    bb = ta.volatility.BollingerBands(close, window=20, window_dev=2)
    features["bb_pct"]   = bb.bollinger_pband()       # Позиция цены внутри полос [0..1]
    features["bb_width"] = bb.bollinger_wband()       # Ширина полос (нормализованная)
    bb_high = bb.bollinger_hband()
    bb_low  = bb.bollinger_lband()
    bb_mid  = bb.bollinger_mavg()
    features["bb_upper_dist"] = (bb_high - close) / close
    features["bb_lower_dist"] = (close - bb_low) / close

    # ATR — средний истинный диапазон (волатильность)
    atr = ta.volatility.AverageTrueRange(high, low, close, window=14)
    features["atr"]     = atr.average_true_range()
    features["atr_pct"] = features["atr"] / close     # Нормализованный ATR

    # ── Volume ────────────────────────────────────────────────────────────────
    # OBV — On-Balance Volume (накопление/распределение)
    features["obv"] = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    features["obv_sma20"] = features["obv"].rolling(20).mean()
    # Нормализованный OBV (отношение к скользящей средней)
    features["obv_ratio"] = features["obv"] / features["obv_sma20"].replace(0, np.nan)

    # Ratio объёма к его среднему
    vol_sma20 = volume.rolling(20).mean()
    features["volume_ratio"] = volume / vol_sma20.replace(0, np.nan)

    # MFI — Money Flow Index
    features["mfi"] = ta.volume.MFIIndicator(high, low, close, volume, window=14).money_flow_index()

    # ── Price Action ──────────────────────────────────────────────────────────
    # Логарифмические доходности — лаги 1, 2, 3, 5, 10
    for lag in [1, 2, 3, 5, 10]:
        features[f"ret_{lag}"] = np.log(close / close.shift(lag))

    # Диапазон свечи относительно цены
    features["hl_range"]       = (high - low) / close
    # Положение закрытия внутри свечи [0 = низ, 1 = верх]
    hl_diff = (high - low).replace(0, np.nan)
    features["close_position"] = (close - low) / hl_diff

    # Скользящая волатильность (стандартное отклонение доходностей)
    ret1 = np.log(close / close.shift(1))
    features["volatility_10"] = ret1.rolling(10).std()
    features["volatility_20"] = ret1.rolling(20).std()

    # ── Очистка ───────────────────────────────────────────────────────────────
    # Заменяем inf на NaN и удаляем строки с NaN
    features.replace([np.inf, -np.inf], np.nan, inplace=True)
    features.dropna(inplace=True)

    logger.info(f"Признаки вычислены: {len(features)} строк × {len(features.columns)} колонок")
    return features


def create_labels(df: pd.DataFrame, horizon: int = 6, threshold: float = 0.005) -> pd.Series:
    """
    Создаёт бинарные метки для обучения модели.

    Метка = 1, если цена вырастет на > threshold за следующие `horizon` баров.
    Метка = 0 в противном случае.

    ВАЖНО: сдвиг назад (shift(-horizon)) — это допустимо только при обучении.
    При инференсе (predict) мы смотрим только на текущий бар.
    """
    future_return = df["close"].shift(-horizon) / df["close"] - 1
    labels = (future_return > threshold).astype(int)
    return labels
