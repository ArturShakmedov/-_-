"""
model/trainer.py — Обучение LightGBM-классификатора.

Алгоритм:
  1. Time-series кросс-валидация (5 фолдов) для оценки качества.
  2. Обучение финальной модели на всех данных.
  3. Сохранение модели на диск через joblib.

Модель предсказывает вероятность того, что цена вырастет
на prediction_horizon баров вперёд.
"""

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score, classification_report
import joblib
import logging
import os

logger = logging.getLogger(__name__)


def train_model(
    X: pd.DataFrame,
    y: pd.Series,
    config: dict,
    save_path: str = "model/lgbm_model.pkl"
) -> dict:
    """
    Обучает LightGBM и сохраняет модель.

    Args:
        X:         Матрица признаков (временной ряд)
        y:         Метки (0/1)
        config:    Конфигурационный словарь
        save_path: Путь для сохранения модели

    Returns:
        Словарь с метриками обучения
    """
    model_cfg = config.get("model", {})

    params = dict(
        objective        = "binary",
        metric           = "binary_logloss",
        n_estimators     = model_cfg.get("n_estimators", 300),
        learning_rate    = model_cfg.get("learning_rate", 0.05),
        max_depth        = model_cfg.get("max_depth", 5),
        num_leaves       = model_cfg.get("num_leaves", 31),
        feature_fraction = model_cfg.get("feature_fraction", 0.8),
        bagging_fraction = model_cfg.get("bagging_fraction", 0.8),
        bagging_freq     = model_cfg.get("bagging_freq", 5),
        min_child_samples= model_cfg.get("min_child_samples", 20),
        class_weight     = "balanced",   # Важно при дисбалансе классов
        verbose          = -1,
        n_jobs           = -1,
    )

    logger.info(f"Начало обучения: {len(X)} примеров, {len(X.columns)} признаков")
    logger.info(f"Распределение классов: {y.value_counts().to_dict()}")

    # ── Time-Series Cross-Validation ──────────────────────────────────────────
    # TimeSeriesSplit гарантирует, что test всегда ПОСЛЕ train
    tscv = TimeSeriesSplit(n_splits=5)
    cv_scores = []

    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = lgb.LGBMClassifier(**params)
        model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)],
        )

        prob = model.predict_proba(X_val)[:, 1]
        auc  = roc_auc_score(y_val, prob)
        cv_scores.append(auc)
        logger.info(f"  Фолд {fold+1}/5: AUC = {auc:.4f}")

    mean_auc = float(np.mean(cv_scores))
    std_auc  = float(np.std(cv_scores))
    logger.info(f"CV AUC: {mean_auc:.4f} ± {std_auc:.4f}")

    # ── Финальное обучение на всех данных ────────────────────────────────────
    final_model = lgb.LGBMClassifier(**params)
    final_model.fit(X, y, callbacks=[lgb.log_evaluation(0)])

    # Отчёт по финальным предсказаниям (на train — только для контроля)
    train_pred = (final_model.predict_proba(X)[:, 1] >= 0.5).astype(int)
    logger.info("\n" + classification_report(y, train_pred, target_names=["HOLD/SELL", "BUY"]))

    # ── Важность признаков ───────────────────────────────────────────────────
    importance_df = pd.DataFrame({
        "feature":    X.columns,
        "importance": final_model.feature_importances_,
    }).sort_values("importance", ascending=False)

    top_features = importance_df.head(10).to_dict("records")
    logger.info("Топ-10 признаков:")
    for f in top_features:
        logger.info(f"  {f['feature']}: {f['importance']:.0f}")

    # ── Сохранение ───────────────────────────────────────────────────────────
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    joblib.dump(final_model, save_path)
    logger.info(f"Модель сохранена: {save_path}")

    return {
        "cv_auc_mean":  mean_auc,
        "cv_auc_std":   std_auc,
        "n_samples":    len(X),
        "n_features":   len(X.columns),
        "top_features": top_features,
        "model_path":   save_path,
        "class_balance": y.value_counts().to_dict(),
    }
