"""
adaptive.py — Адаптивная система управления моделями.

Три компонента:
  1. MarketRegimeDetector  — определяет BULL / BEAR / SIDEWAYS по BTC-данным
  2. ThresholdAdapter      — подстраивает buy/sell пороги под режим + свежую статистику
  3. AutoTrainer           — автоматически переобучает модели по расписанию
                             (скользящее окно последних 3 лет, каждые 7 дней)

Интеграция:
  - simulator._tick() вызывает ThresholdAdapter.apply(sim) каждый тик
  - main.py запускает AutoTrainer в фоновой корутине при старте сервера
"""

import asyncio
import copy
import json
import logging
import os
import time
from datetime import date, datetime, timedelta
from typing import Optional

import pandas as pd

logger = logging.getLogger(__name__)

# ── Файл состояния адаптера ───────────────────────────────────────────────────
_STATE_PATH = "model/adaptive_state.json"


def _load_state(key: str) -> dict:
    try:
        if os.path.exists(_STATE_PATH):
            with open(_STATE_PATH, encoding="utf-8") as f:
                return json.load(f).get(key, {})
    except Exception:
        pass
    return {}


def _save_state(key: str, data: dict):
    os.makedirs("model", exist_ok=True)
    try:
        state = {}
        if os.path.exists(_STATE_PATH):
            with open(_STATE_PATH, encoding="utf-8") as f:
                state = json.load(f)
        state[key] = data
        with open(_STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
    except Exception as e:
        logger.warning(f"adaptive: не удалось сохранить состояние: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# 1. MarketRegimeDetector
# ══════════════════════════════════════════════════════════════════════════════

class MarketRegimeDetector:
    """
    Определяет режим рынка по ценам BTC.

    Режимы:
      BULL     — BTC выше EMA200, растёт >5% за 30 дней → стандартная торговля
      SIDEWAYS — BTC в диапазоне, нет чёткого тренда   → умеренно
      BEAR     — BTC ниже EMA200 или падает >10% за месяц → защитный режим
    """

    def detect(self, btc_close: pd.Series) -> dict:
        if len(btc_close) < 30:
            return {"regime": "BULL", "note": "мало данных — по умолчанию BULL"}

        ema50  = btc_close.ewm(span=50,  adjust=False).mean()
        ema200 = btc_close.ewm(span=200, adjust=False).mean()

        price      = float(btc_close.iloc[-1])
        e50        = float(ema50.iloc[-1])
        e200       = float(ema200.iloc[-1])
        ret_30d    = float((price / btc_close.iloc[-31] - 1) * 100) if len(btc_close) > 31 else 0.0
        ret_7d     = float((price / btc_close.iloc[-8]  - 1) * 100) if len(btc_close) > 8  else 0.0

        above_ema200 = price > e200
        above_ema50  = price > e50
        ema50_rising = float(ema50.iloc[-1]) > float(ema50.iloc[-5]) if len(ema50) > 5 else True

        if above_ema200 and above_ema50 and ret_30d > 5.0:
            regime = "BULL"
        elif (not above_ema200) or (ret_30d < -15.0):
            regime = "BEAR"
        else:
            regime = "SIDEWAYS"

        return {
            "regime":       regime,
            "btc_price":    round(price, 2),
            "btc_ema50":    round(e50, 2),
            "btc_ema200":   round(e200, 2),
            "above_ema200": above_ema200,
            "above_ema50":  above_ema50,
            "ret_7d_pct":   round(ret_7d, 2),
            "ret_30d_pct":  round(ret_30d, 2),
            "ema50_rising": ema50_rising,
        }


# ══════════════════════════════════════════════════════════════════════════════
# 2. ThresholdAdapter
# ══════════════════════════════════════════════════════════════════════════════

REGIME_PARAMS = {
    # regime → (buy_delta, sell_delta, max_lev, max_pos_factor, note)
    "BULL":     ( 0.00,  0.00, 3, 1.0, "стандартный режим"),
    "SIDEWAYS": (+0.03, +0.02, 2, 0.7, "умеренно — меньше позиций, 2x плечо"),
    "BEAR":     (+0.06, +0.05, 1, 0.5, "защитный — высокий порог, без плеча"),
}


class ThresholdAdapter:
    """
    Применяет адаптивные пороги к симулятору на основе:
      - Текущего режима рынка
      - Недавней статистики сделок (последние 20)
    """

    def __init__(self, base_config: dict):
        self.base_buy  = base_config.get("signal_threshold_buy",  0.53)
        self.base_sell = base_config.get("signal_threshold_sell", 0.42)
        self.base_max_pos = base_config.get("max_concurrent_positions", 6)
        self.base_max_lev = base_config.get("leverage", {}).get("max_leverage", 3)
        self._last_regime = "BULL"
        self._regime_info: dict = {}

    def compute(self, regime: str, recent_trades: list) -> dict:
        delta_buy, delta_sell, max_lev, pos_factor, note = REGIME_PARAMS.get(
            regime, REGIME_PARAMS["BULL"]
        )

        buy_thr  = self.base_buy  + delta_buy
        sell_thr = self.base_sell + delta_sell
        max_pos  = max(2, int(self.base_max_pos * pos_factor))

        # Дополнительная коррекция по последним 20 сделкам
        if len(recent_trades) >= 20:
            last20   = recent_trades[-20:]
            wins     = sum(1 for t in last20 if (t.get("pnl") or 0) > 0)
            win_rate = wins / 20
            if win_rate < 0.40:
                # Плохая полоса — ужесточаем вход ещё на 3%
                buy_thr  = min(buy_thr  + 0.03, 0.70)
                note += f" | КОРР: win_rate={win_rate:.0%} < 40%, +3% порог"
            elif win_rate > 0.65 and regime == "BULL":
                # Хорошая полоса в бычьем — чуть смягчаем для большего количества сделок
                buy_thr  = max(buy_thr  - 0.01, self.base_buy - 0.02)
                note += f" | КОРР: win_rate={win_rate:.0%} > 65%, -1% порог"

        return {
            "buy_threshold":  round(min(max(buy_thr,  0.50), 0.72), 3),
            "sell_threshold": round(min(max(sell_thr, 0.38), 0.58), 3),
            "max_leverage":   max_lev,
            "max_positions":  max_pos,
            "regime":         regime,
            "note":           note,
        }

    def apply(self, sim, regime_info: dict, recent_trades: list):
        """Применяет адаптивные параметры к LiveSimulator."""
        regime    = regime_info.get("regime", "BULL")
        params    = self.compute(regime, recent_trades)
        prev_reg  = self._last_regime

        sim.buy_threshold  = params["buy_threshold"]
        sim.sell_threshold = params["sell_threshold"]
        sim.max_leverage   = params["max_leverage"]
        sim.portfolio.max_positions = params["max_positions"]

        self._last_regime = regime
        self._regime_info = {**regime_info, **params}

        if prev_reg != regime:
            logger.info(
                f"  [ADAPTIVE] Режим изменился: {prev_reg} → {regime} | "
                f"buy={params['buy_threshold']} sell={params['sell_threshold']} "
                f"lev={params['max_leverage']}x pos={params['max_positions']} | "
                f"{params['note']}"
            )
        return params

    def get_status(self) -> dict:
        return self._regime_info


# ══════════════════════════════════════════════════════════════════════════════
# 3. AutoTrainer
# ══════════════════════════════════════════════════════════════════════════════

RETRAIN_INTERVAL_DAYS = 7    # Переобучаем раз в неделю
ROLLING_WINDOW_YEARS  = 3    # Используем данные за последние 3 года
HOLDOUT_DAYS          = 30   # Последние 30 дней не используем в обучении (как тест)


class AutoTrainer:
    """
    Автоматически переобучает модели по расписанию.

    Принцип скользящего окна:
      train_start = сегодня - 3 года
      train_end   = сегодня - 30 дней

    Модель всегда знает актуальные паттерны, никогда не устаревает.
    """

    def __init__(self, label: str, cfg: dict, predictor, status_dict: dict):
        self.label      = label         # "AIT_1" или "AIT_2"
        self.cfg        = cfg
        self.predictor  = predictor
        self.status     = status_dict
        self._state_key = f"autotrain_{label.lower()}"

    def _model_path(self) -> str:
        return self.cfg.get("model", {}).get("model_path", "model/lgbm_model.pkl")

    def seconds_since_training(self) -> float:
        mp = self._model_path()
        if not os.path.exists(mp):
            return float("inf")
        return time.time() - os.path.getmtime(mp)

    def days_since_training(self) -> float:
        return self.seconds_since_training() / 86400

    def needs_retrain(self) -> bool:
        return self.days_since_training() >= RETRAIN_INTERVAL_DAYS

    def next_retrain_in(self) -> str:
        days = RETRAIN_INTERVAL_DAYS - self.days_since_training()
        if days <= 0:
            return "сейчас"
        h = int(days * 24)
        return f"через {h}ч"

    def _rolling_config(self) -> dict:
        """Возвращает конфиг с обновлёнными датами скользящего окна."""
        today      = date.today()
        win_start  = (today - timedelta(days=365 * ROLLING_WINDOW_YEARS)).strftime("%Y-%m-%d")
        train_end  = (today - timedelta(days=HOLDOUT_DAYS)).strftime("%Y-%m-%d")
        cfg        = copy.deepcopy(self.cfg)
        cfg.setdefault("data", {})
        cfg["data"]["train_start"] = win_start
        cfg["data"]["train_end"]   = train_end
        return cfg, win_start, train_end

    def run(self):
        """Синхронная функция переобучения (запускать в executor)."""
        from data.fetcher import fetch_ohlcv, fetch_fear_greed
        from features.indicators import compute_features, create_labels_sltp, add_btc_features, add_fear_greed_features
        from model.trainer import train_model
        import pandas as pd

        if self.status.get("running"):
            logger.info(f"[AutoTrain {self.label}] Пропуск — обучение уже идёт")
            return

        self.status["running"] = True
        self.status["error"]   = None

        try:
            cfg, win_start, train_end = self._rolling_config()
            watchlist = cfg.get("watchlist", [])
            interval  = cfg.get("train_timeframe", "1d")
            tp_pct    = cfg.get("take_profit_pct", 0.08)
            sl_pct    = cfg.get("stop_loss_pct",   0.05)
            max_bars  = cfg.get("prediction_horizon", 5)

            logger.info(
                f"[AutoTrain {self.label}] Скользящее окно: {win_start} → {train_end} "
                f"| {len(watchlist)} активов"
            )

            raw_map:  dict = {}
            feat_map: dict = {}
            for symbol in watchlist:
                try:
                    df   = fetch_ohlcv(symbol, win_start, train_end, interval)
                    feat = compute_features(df)
                    if not feat.empty:
                        raw_map[symbol]  = df
                        feat_map[symbol] = feat
                        logger.info(f"  [AutoTrain {self.label}] ✓ {symbol}: {len(feat)} строк")
                except Exception as e:
                    logger.warning(f"  [AutoTrain {self.label}] ✗ {symbol}: {e}")

            if not raw_map:
                raise RuntimeError("Нет данных")

            feat_map = add_btc_features(feat_map)
            try:
                fg = fetch_fear_greed(start_date=win_start, end_date=train_end)
                feat_map = add_fear_greed_features(feat_map, fg)
                logger.info(f"[AutoTrain {self.label}] ✓ Fear&Greed добавлен")
            except Exception as fg_err:
                logger.warning(f"[AutoTrain {self.label}] Fear&Greed пропущен: {fg_err}")

            all_X, all_y = [], []
            for symbol, df in raw_map.items():
                feats = feat_map.get(symbol)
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
                raise RuntimeError("Нет обучающих примеров")

            X = pd.concat(all_X, ignore_index=True)
            y = pd.concat(all_y, ignore_index=True)

            model_path = cfg.get("model", {}).get("model_path", self._model_path())
            result = train_model(X, y, cfg, save_path=model_path)
            self.predictor.load()
            self.status["result"] = result

            _save_state(self._state_key, {
                "last_train_date": datetime.utcnow().isoformat(),
                "train_window":    f"{win_start} → {train_end}",
                "cv_auc":          result.get("cv_auc_mean"),
                "n_samples":       result.get("n_samples"),
            })

            logger.info(
                f"[AutoTrain {self.label}] Готово: AUC={result['cv_auc_mean']:.4f} "
                f"| окно {win_start} → {train_end}"
            )

        except Exception as e:
            logger.error(f"[AutoTrain {self.label}] Ошибка: {e}", exc_info=True)
            self.status["error"] = str(e)
        finally:
            self.status["running"] = False

    def get_status(self) -> dict:
        st = _load_state(self._state_key)
        return {
            "label":             self.label,
            "days_since_train":  round(self.days_since_training(), 1),
            "next_retrain_in":   self.next_retrain_in(),
            "needs_retrain":     self.needs_retrain(),
            "last_train_date":   st.get("last_train_date"),
            "train_window":      st.get("train_window"),
            "cv_auc":            st.get("cv_auc"),
            "n_samples":         st.get("n_samples"),
        }


# ══════════════════════════════════════════════════════════════════════════════
# 4. AdaptiveController — единая точка управления
# ══════════════════════════════════════════════════════════════════════════════

class AdaptiveController:
    """
    Объединяет все адаптивные компоненты.
    Запускается как фоновая корутина в main.py.
    """

    REGIME_CHECK_INTERVAL = 3600    # проверяем режим каждый час
    RETRAIN_CHECK_INTERVAL = 3600   # проверяем нужен ли ретрейн каждый час

    def __init__(
        self,
        auto_trainer1:  AutoTrainer,
        auto_trainer2:  AutoTrainer,
        adapter1:       ThresholdAdapter,
        adapter2:       ThresholdAdapter,
        sim1,
        sim2,
        fetch_btc_fn,   # callable: (start, end, interval) -> df
    ):
        self.at1   = auto_trainer1
        self.at2   = auto_trainer2
        self.adp1  = adapter1
        self.adp2  = adapter2
        self.sim1  = sim1
        self.sim2  = sim2
        self._fetch_btc = fetch_btc_fn
        self._regime_detector = MarketRegimeDetector()
        self._running = False
        self._last_regime_check = 0.0
        self._last_retrain_check = 0.0
        self.current_regime: dict = {"regime": "BULL"}

    async def start(self):
        """Запускает адаптивный контроллер как вечную корутину."""
        self._running = True
        logger.info("[Adaptive] Контроллер запущен")

        # Сразу при старте — проверяем нужно ли переобучение
        await asyncio.sleep(10)
        await self._check_retrain()
        await self._update_regime()

        while self._running:
            try:
                now = time.time()

                # Обновляем режим рынка каждый час
                if now - self._last_regime_check >= self.REGIME_CHECK_INTERVAL:
                    await self._update_regime()
                    self._last_regime_check = now

                # Проверяем нужен ли ретрейн каждый час
                if now - self._last_retrain_check >= self.RETRAIN_CHECK_INTERVAL:
                    await self._check_retrain()
                    self._last_retrain_check = now

            except Exception as e:
                logger.error(f"[Adaptive] Ошибка контроллера: {e}", exc_info=True)

            await asyncio.sleep(60)  # тик каждую минуту

    def stop(self):
        self._running = False

    async def _update_regime(self):
        """Скачивает свежие BTC данные и обновляет режим рынка."""
        try:
            today  = date.today().strftime("%Y-%m-%d")
            start  = (date.today() - timedelta(days=300)).strftime("%Y-%m-%d")
            btc_df = await asyncio.get_event_loop().run_in_executor(
                None, lambda: self._fetch_btc("BTC-USD", start, today, "1d")
            )
            regime_info = self._regime_detector.detect(btc_df["close"])
            self.current_regime = regime_info

            # Получаем последние сделки из симуляторов
            trades1 = self.sim1.demo.trades[-50:] if hasattr(self.sim1, "demo") else []
            trades2 = self.sim2.demo.trades[-50:] if hasattr(self.sim2, "demo") else []

            # Применяем адаптивные пороги к обоим симуляторам
            self.adp1.apply(self.sim1, regime_info, trades1)
            self.adp2.apply(self.sim2, regime_info, trades2)

            logger.info(
                f"[Adaptive] Режим: {regime_info['regime']} | "
                f"BTC ${regime_info['btc_price']:,.0f} | "
                f"ret30d={regime_info['ret_30d_pct']:+.1f}% | "
                f"Пороги AIT_1: buy={self.sim1.buy_threshold} sell={self.sim1.sell_threshold}"
            )
        except Exception as e:
            logger.warning(f"[Adaptive] Ошибка обновления режима: {e}")

    async def _check_retrain(self):
        """Запускает переобучение если модель устарела."""
        loop = asyncio.get_event_loop()
        for trainer in (self.at1, self.at2):
            if trainer.needs_retrain():
                days = trainer.days_since_training()
                logger.info(
                    f"[AutoTrain] {trainer.label} устарела ({days:.1f} дн.) — "
                    f"запускаю переобучение"
                )
                await loop.run_in_executor(None, trainer.run)
            else:
                logger.info(
                    f"[AutoTrain] {trainer.label} актуальна, "
                    f"следующее обучение: {trainer.next_retrain_in()}"
                )

    def get_status(self) -> dict:
        return {
            "regime":   self.current_regime,
            "ait1_thresholds": self.adp1.get_status(),
            "ait2_thresholds": self.adp2.get_status(),
            "ait1_trainer":    self.at1.get_status(),
            "ait2_trainer":    self.at2.get_status(),
        }
