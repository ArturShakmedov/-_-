"""
model/predictor.py — Загрузка обученной модели и получение торговых сигналов.

TradingPredictor инкапсулирует:
  - Загрузку модели из файла
  - Одиночное предсказание для последнего бара (live-режим)
  - Пакетное предсказание для всего датасета (бэктест)
"""

import joblib
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)


class TradingPredictor:
    """Обёртка вокруг обученной LightGBM-модели."""

    def __init__(self, model_path: str = "model/lgbm_model.pkl"):
        self.model_path = model_path
        self.model = None
        self.load()

    def load(self) -> bool:
        """Загружает модель с диска. Возвращает True при успехе."""
        try:
            self.model = joblib.load(self.model_path)
            logger.info(f"Модель загружена: {self.model_path}")
            return True
        except FileNotFoundError:
            logger.warning(f"Модель не найдена: {self.model_path}. Запустите обучение (/api/train).")
            self.model = None
            return False

    def is_ready(self) -> bool:
        return self.model is not None

    def predict(
        self,
        features: pd.DataFrame,
        buy_threshold: float = 0.58,
        sell_threshold: float = 0.42,
    ) -> dict:
        """
        Предсказание для ПОСЛЕДНЕГО бара (используется в live-режиме).

        Returns:
            {
              "signal":      "BUY" | "SELL" | "HOLD",
              "probability": float,   # вероятность роста
              "timestamp":   str
            }
        """
        if not self.is_ready():
            raise RuntimeError("Модель не загружена. Сначала запустите обучение.")

        X = features.iloc[[-1]]  # Только последняя строка
        prob = float(self.model.predict_proba(X)[0, 1])

        if prob >= buy_threshold:
            signal = "BUY"
        elif prob <= sell_threshold:
            signal = "SELL"
        else:
            signal = "HOLD"

        return {
            "signal":      signal,
            "probability": prob,
            "timestamp":   str(features.index[-1]),
        }

    def predict_batch(self, features: pd.DataFrame) -> pd.Series:
        """
        Предсказание вероятностей для ВСЕГО датасета (для бэктеста).

        Returns:
            pd.Series с вероятностями роста (значения 0..1),
            индекс совпадает с features.index
        """
        if not self.is_ready():
            raise RuntimeError("Модель не загружена.")

        probs = self.model.predict_proba(features)[:, 1]
        return pd.Series(probs, index=features.index, name="probability")
