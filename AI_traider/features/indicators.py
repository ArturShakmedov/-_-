"""
features/indicators.py — Расширенный набор признаков для LightGBM.

Используется только прошлая информация (нет утечки данных в будущее).
"""

import pandas as pd
import numpy as np
import ta
import logging

logger = logging.getLogger(__name__)


def compute_features(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 60:
        logger.warning(f"Мало данных: {len(df)} баров")
        return pd.DataFrame()

    f      = pd.DataFrame(index=df.index)
    close  = df["close"]
    high   = df["high"]
    low    = df["low"]
    volume = df["volume"]
    ret1   = np.log(close / close.shift(1))

    # ── 1. RSI нескольких периодов ────────────────────────────────────────────
    for w in [7, 14, 21]:
        f[f"rsi_{w}"] = ta.momentum.RSIIndicator(close, window=w).rsi()

    # RSI-дивергенция прокси: цена выше хая, RSI ниже — сигнал разворота
    f["rsi_14_lag5"] = f["rsi_14"].shift(5)
    f["rsi_slope"]   = f["rsi_14"] - f["rsi_14"].shift(3)

    # ── 2. MACD ───────────────────────────────────────────────────────────────
    macd = ta.trend.MACD(close, 26, 12, 9)
    f["macd"]        = macd.macd()
    f["macd_signal"] = macd.macd_signal()
    f["macd_diff"]   = macd.macd_diff()
    f["macd_hist_slope"] = f["macd_diff"] - f["macd_diff"].shift(2)

    # ── 3. Стохастик и Williams %R ────────────────────────────────────────────
    stoch = ta.momentum.StochasticOscillator(high, low, close, 14, 3)
    f["stoch_k"]   = stoch.stoch()
    f["stoch_d"]   = stoch.stoch_signal()
    f["stoch_diff"] = f["stoch_k"] - f["stoch_d"]
    f["williams_r"] = ta.momentum.WilliamsRIndicator(high, low, close, 14).williams_r()

    # ── 4. ROC (скорость изменения цены) нескольких периодов ─────────────────
    for w in [3, 5, 10, 20]:
        f[f"roc_{w}"] = ta.momentum.ROCIndicator(close, w).roc()

    # ── 5. Скользящие средние и их соотношения ────────────────────────────────
    sma  = {}
    ema  = {}
    for w in [5, 10, 20, 50, 100, 200]:
        sma[w] = ta.trend.SMAIndicator(close, w).sma_indicator()
        ema[w] = ta.trend.EMAIndicator(close, w).ema_indicator()
        f[f"price_sma{w}_ratio"] = close / sma[w]
        f[f"price_ema{w}_ratio"] = close / ema[w]

    # Соотношения между MA — структура тренда
    f["ema5_ema20_ratio"]   = ema[5]   / ema[20]
    f["ema20_ema50_ratio"]  = ema[20]  / ema[50]
    f["ema50_ema200_ratio"] = ema[50]  / ema[200]
    f["sma10_sma50_ratio"]  = sma[10]  / sma[50]
    f["sma20_sma50_ratio"]  = sma[20]  / sma[50]
    f["sma50_sma200_ratio"] = sma[50]  / sma[200]

    # Тренд: сколько MA сонаправлены с ценой (0-6)
    f["ma_alignment"] = sum([
        (close > sma[20]).astype(int),
        (close > sma[50]).astype(int),
        (close > sma[200]).astype(int),
        (ema[20] > ema[50]).astype(int),
        (ema[50] > ema[200]).astype(int),
        (sma[50] > sma[200]).astype(int),
    ])

    # ── 6. ADX — сила тренда ─────────────────────────────────────────────────
    adx = ta.trend.ADXIndicator(high, low, close, 14)
    f["adx"]      = adx.adx()
    f["adx_pos"]  = adx.adx_pos()
    f["adx_neg"]  = adx.adx_neg()
    f["adx_diff"] = f["adx_pos"] - f["adx_neg"]
    # Сигнал: ADX растёт и DI+ > DI-
    f["adx_bull_signal"] = ((f["adx"] > 20) & (f["adx_diff"] > 0)).astype(int)

    # ── 7. Bollinger Bands ────────────────────────────────────────────────────
    for dev in [1.5, 2.0, 2.5]:
        bb = ta.volatility.BollingerBands(close, 20, dev)
        tag = str(dev).replace(".", "")
        f[f"bb_pct_{tag}"]   = bb.bollinger_pband()
        f[f"bb_width_{tag}"] = bb.bollinger_wband()

    bb2 = ta.volatility.BollingerBands(close, 20, 2)
    f["bb_upper_dist"] = (bb2.bollinger_hband() - close) / close
    f["bb_lower_dist"] = (close - bb2.bollinger_lband()) / close

    # BB squeeze: ширина уменьшается — ожидается прорыв
    bw = bb2.bollinger_wband()
    f["bb_squeeze"] = (bw < bw.rolling(20).mean()).astype(int)

    # ── 8. ATR нескольких периодов ────────────────────────────────────────────
    for w in [7, 14, 21]:
        atr = ta.volatility.AverageTrueRange(high, low, close, w)
        f[f"atr_{w}_pct"] = atr.average_true_range() / close

    # Расширение ATR: волатильность растёт
    atr14 = ta.volatility.AverageTrueRange(high, low, close, 14).average_true_range()
    f["atr_expansion"] = atr14 / atr14.rolling(14).mean()

    # ── 9. Volume ─────────────────────────────────────────────────────────────
    obv = ta.volume.OnBalanceVolumeIndicator(close, volume).on_balance_volume()
    f["obv"]          = obv
    f["obv_sma20"]    = obv.rolling(20).mean()
    f["obv_ratio"]    = obv / f["obv_sma20"].replace(0, np.nan)
    f["obv_slope"]    = obv - obv.shift(5)

    for w in [5, 10, 20, 50]:
        vol_ma = volume.rolling(w).mean()
        f[f"vol_ratio_{w}"] = volume / vol_ma.replace(0, np.nan)

    f["mfi"] = ta.volume.MFIIndicator(high, low, close, volume, 14).money_flow_index()
    f["mfi_slope"] = f["mfi"] - f["mfi"].shift(3)

    # ── 10. Доходности нескольких горизонтов ──────────────────────────────────
    for lag in [1, 2, 3, 5, 10, 20, 30, 60]:
        if lag < len(close):
            f[f"ret_{lag}"] = np.log(close / close.shift(lag))

    # ── 11. Положение цены внутри диапазонов ─────────────────────────────────
    f["hl_range"]       = (high - low) / close
    hl_diff = (high - low).replace(0, np.nan)
    f["close_position"] = (close - low) / hl_diff   # 0=низ, 1=верх свечи

    # 52-недельный высший/низший (для дневного таймфрейма)
    h52 = high.rolling(252).max()
    l52 = low.rolling(252).min()
    f["dist_52w_high"] = (close - h52) / h52     # отрицательное (близко к 0 = near high)
    f["dist_52w_low"]  = (close - l52) / l52      # положительное (больше = выше low)

    # 20/50-дневный диапазон
    f["dist_20d_high"] = (close - high.rolling(20).max()) / close
    f["dist_20d_low"]  = (close - low.rolling(20).min())  / close
    f["dist_50d_high"] = (close - high.rolling(50).max()) / close

    # ── 12. Скользящая волатильность ─────────────────────────────────────────
    for w in [5, 10, 20, 60]:
        f[f"volatility_{w}"] = ret1.rolling(w).std()

    # Режим волатильности: текущая vs историческая
    f["vol_regime"] = f["volatility_10"] / f["volatility_60"].replace(0, np.nan)

    # ── 13. Тренд-паттерны ────────────────────────────────────────────────────
    # Сколько из последних N баров закрылось вверх
    up_bars = (close > close.shift(1)).astype(int)
    f["up_bars_5"]  = up_bars.rolling(5).sum()
    f["up_bars_10"] = up_bars.rolling(10).sum()
    f["up_bars_20"] = up_bars.rolling(20).sum()

    # Последовательные бары в одну сторону (streak)
    streak = up_bars.copy().astype(float)
    for i in range(1, len(streak)):
        if streak.iloc[i] == 1:
            streak.iloc[i] = min(streak.iloc[i-1] + 1, 10)
        else:
            streak.iloc[i] = max(streak.iloc[i-1] - 1, -10)
    f["streak"] = streak

    # ── 14. Ускорение цены (2-й порядок) ─────────────────────────────────────
    f["momentum_accel"] = f["ret_5"] - f["ret_5"].shift(5)   # ускоряется ли импульс
    f["rsi_accel"]      = f["rsi_slope"] - f["rsi_slope"].shift(3)

    # ── 15. Межрыночные признаки (внутри данного актива) ─────────────────────
    # Отношение Close/Open (тело свечи)
    if "open" in df.columns:
        f["body_ratio"] = (close - df["open"]) / (high - low).replace(0, np.nan)
        f["upper_wick"] = (high - close.clip(upper=df["open"])) / (high - low).replace(0, np.nan)
        f["lower_wick"] = (close.clip(upper=df["open"]) - low)  / (high - low).replace(0, np.nan)

    # ── 16. Chaikin Money Flow — поток денег через объём ─────────────────────
    # Входит в топ-5 по важности: volume-based подтверждение тренда
    f["cmf"]       = ta.volume.ChaikinMoneyFlowIndicator(high, low, close, volume, 20).chaikin_money_flow()
    f["cmf_slope"] = f["cmf"] - f["cmf"].shift(3)

    # ── 17. Z-score нормализация ADX ──────────────────────────────────────
    # Входит в топ-3: ADX=25 в спокойном рынке ≠ ADX=25 в обвале — нормализуем
    adx_roll_mean = f["adx"].rolling(60).mean()
    adx_roll_std  = f["adx"].rolling(60).std().replace(0, np.nan)
    f["adx_zscore"] = (f["adx"] - adx_roll_mean) / adx_roll_std

    # ── 18. Supertrend ────────────────────────────────────────────────────────
    for st_mult in [2.0, 3.0]:
        atr_st = ta.volatility.AverageTrueRange(high, low, close, 10).average_true_range()
        hl_avg = (high + low) / 2
        upper  = hl_avg + st_mult * atr_st
        lower  = hl_avg - st_mult * atr_st
        fu = upper.copy(); fl = lower.copy()
        for i in range(1, len(close)):
            fu.iloc[i] = upper.iloc[i] if upper.iloc[i] < fu.iloc[i-1] or close.iloc[i-1] > fu.iloc[i-1] else fu.iloc[i-1]
            fl.iloc[i] = lower.iloc[i] if lower.iloc[i] > fl.iloc[i-1] or close.iloc[i-1] < fl.iloc[i-1] else fl.iloc[i-1]
        st = pd.Series(0.0, index=close.index)
        for i in range(1, len(close)):
            st.iloc[i] = 1.0 if close.iloc[i] > fu.iloc[i-1] else (-1.0 if close.iloc[i] < fl.iloc[i-1] else st.iloc[i-1])
        tag = str(st_mult).replace(".", "")
        f[f"supertrend_{tag}"] = st
        f[f"supertrend_{tag}_dist"] = np.where(st >= 0, (close - fl) / close, (close - fu) / close)

    # ── 19. Ichimoku Cloud ────────────────────────────────────────────────────
    ich = ta.trend.IchimokuIndicator(high, low, window1=9, window2=26, window3=52)
    f["ichi_a"]    = ich.ichimoku_a()
    f["ichi_b"]    = ich.ichimoku_b()
    f["ichi_base"] = ich.ichimoku_base_line()
    f["ichi_conv"] = ich.ichimoku_conversion_line()
    f["ichi_cloud_green"]     = (f["ichi_a"] > f["ichi_b"]).astype(int)
    f["ichi_above_cloud"]     = ((close > f["ichi_a"]) & (close > f["ichi_b"])).astype(int)
    f["ichi_tk_cross"]        = (f["ichi_conv"] > f["ichi_base"]).astype(int)
    f["ichi_cloud_thickness"] = (f["ichi_a"] - f["ichi_b"]) / close
    f["ichi_price_vs_base"]   = (close - f["ichi_base"]) / close

    # ── 20. CCI ───────────────────────────────────────────────────────────────
    f["cci_20"]    = ta.trend.CCIIndicator(high, low, close, 20).cci()
    f["cci_14"]    = ta.trend.CCIIndicator(high, low, close, 14).cci()
    f["cci_slope"] = f["cci_20"] - f["cci_20"].shift(3)

    # ── 21. VWAP прокси (20-дневный роллинг) ─────────────────────────────────
    typical = (high + low + close) / 3
    f["vwap_20"]          = (typical * volume).rolling(20).sum() / volume.rolling(20).sum().replace(0, np.nan)
    f["price_vwap_ratio"] = close / f["vwap_20"].replace(0, np.nan)

    # ── 22. BB squeeze z-score + дивергенция RSI/цены ────────────────────────
    bw_z = (bw - bw.rolling(50).mean()) / bw.rolling(50).std().replace(0, np.nan)
    f["bb_squeeze_zscore"] = bw_z
    f["bear_div_proxy"] = ((close == close.rolling(20).max()) & (f["rsi_14"] != f["rsi_14"].rolling(20).max())).astype(int)
    f["bull_div_proxy"] = ((close == close.rolling(20).min()) & (f["rsi_14"] != f["rsi_14"].rolling(20).min())).astype(int)

    # ── 23. Позиция в цикле BTC-халвинга ─────────────────────────────────────
    halving_dates = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-19"])
    cycle_days    = 1460.0
    idx_naive     = df.index.tz_localize(None) if df.index.tz is not None else df.index
    phase_vals    = np.zeros(len(df))
    for i, dt in enumerate(idx_naive):
        past = halving_dates[halving_dates <= dt]
        phase_vals[i] = min((dt - past[-1]).days / cycle_days, 1.0) if len(past) > 0 else 0.5
    f["halving_phase"] = phase_vals

    # ── Очистка ───────────────────────────────────────────────────────────────
    f.replace([np.inf, -np.inf], np.nan, inplace=True)
    f.dropna(inplace=True)

    logger.info(f"Признаки: {len(f)} строк × {len(f.columns)} колонок")
    return f


def add_btc_features(features_dict: dict) -> dict:
    """
    Добавляет BTC и ETH макро-признаки ко всем активам, плюс
    alt-relative признаки: относительная доходность, корреляция с BTC, ETH-контекст.

    Args:
        features_dict: {symbol: DataFrame} — признаки всех активов

    Returns:
        features_dict с добавленными BTC/ETH/relative признаками
    """
    btc_feat = features_dict.get("BTC-USD")
    eth_feat = features_dict.get("ETH-USD")
    if btc_feat is None:
        return features_dict

    # ── BTC макро-контекст (для всех активов) ────────────────────────────────
    btc_cols = {
        "btc_trend":      btc_feat.get("price_ema50_ratio",  pd.Series(1.0, index=btc_feat.index)),
        "btc_ma_align":   btc_feat.get("ma_alignment",       pd.Series(3.0, index=btc_feat.index)),
        "btc_rsi":        btc_feat.get("rsi_14",             pd.Series(50.0, index=btc_feat.index)),
        "btc_ret_20":     btc_feat.get("ret_20",             pd.Series(0.0, index=btc_feat.index)),
        "btc_vol_regime": btc_feat.get("vol_regime",         pd.Series(1.0, index=btc_feat.index)),
        "btc_adx":        btc_feat.get("adx",                pd.Series(20.0, index=btc_feat.index)),
    }

    for symbol, feat_df in features_dict.items():
        # ── BTC базовые фичи ─────────────────────────────────────────────────
        for col_name, btc_series in btc_cols.items():
            aligned = btc_series.reindex(feat_df.index).ffill().bfill()
            feat_df[col_name] = aligned.values


        features_dict[symbol] = feat_df

    return features_dict


def add_fear_greed_features(features_dict: dict, fg_series: "pd.Series") -> dict:
    """
    Добавляет индекс Fear & Greed как признаки ко всем активам.

    Args:
        features_dict: {symbol: DataFrame} — признаки всех активов
        fg_series:     pd.Series с дневным индексом (0-100)

    Признаки:
        fg_value      — нормированное значение 0.0-1.0
        fg_above50    — бинарный: жадность (>50) vs страх
        fg_greed      — бинарный: явная жадность (>60)
        fg_fear       — бинарный: явный страх (<40)
        fg_change_7d  — изменение настроений за 7 дней (нормировано)
        fg_zscore     — z-score за 30 дней (насколько необычен текущий уровень)
    """
    if fg_series is None or len(fg_series) == 0:
        return features_dict

    for symbol, feat_df in features_dict.items():
        # Выравниваем по индексу фич (forward-fill — используем только прошлые данные)
        aligned = fg_series.reindex(feat_df.index, method="ffill").fillna(50.0)
        fg_vals = aligned.values.astype(float)

        feat_df["fg_value"]   = fg_vals / 100.0
        feat_df["fg_above50"] = (fg_vals > 50).astype(int)
        feat_df["fg_greed"]   = (fg_vals > 60).astype(int)
        feat_df["fg_fear"]    = (fg_vals < 40).astype(int)

        fg_s = pd.Series(fg_vals)
        feat_df["fg_change_7d"] = (fg_s - fg_s.shift(7).fillna(50.0)).values / 100.0

        roll_mean = fg_s.rolling(30, min_periods=5).mean().fillna(50.0)
        roll_std  = fg_s.rolling(30, min_periods=5).std().fillna(20.0).clip(lower=1.0)
        feat_df["fg_zscore"] = ((fg_s - roll_mean) / roll_std).values

        features_dict[symbol] = feat_df

    return features_dict


def create_labels(df: pd.DataFrame, horizon: int = 10, threshold: float = 0.03) -> pd.Series:
    """
    Бинарная метка = 1, если цена вырастет на > threshold за horizon баров.
    """
    future_return = df["close"].shift(-horizon) / df["close"] - 1
    return (future_return > threshold).astype(int)


def create_labels_sltp(
    df: pd.DataFrame,
    tp_pct: float = 0.12,
    sl_pct: float = 0.03,
    max_bars: int = 14,
) -> pd.Series:
    """
    Path-dependent label: 1 если цена достигает TP раньше, чем SL
    в течение max_bars баров. Имитирует реальную торговлю с SL/TP.

    Намного точнее простого return-based label — напрямую оптимизирует
    то, что происходит при торговле.
    """
    close_arr = df["close"].values
    high_arr  = df["high"].values
    low_arr   = df["low"].values
    n         = len(df)
    labels    = np.zeros(n, dtype=int)

    for i in range(n - max_bars):
        entry = close_arr[i]
        tp    = entry * (1.0 + tp_pct)
        sl    = entry * (1.0 - sl_pct)

        for j in range(i + 1, i + max_bars + 1):
            if j >= n:
                break
            if high_arr[j] >= tp:
                labels[i] = 1
                break
            if low_arr[j] <= sl:
                labels[i] = 0
                break
        # Если ни TP ни SL не сработали — метка 0 (нет чёткого движения)

    return pd.Series(labels, index=df.index)
