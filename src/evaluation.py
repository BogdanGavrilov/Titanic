"""
Оценка моделей. Запускает кросс-валидацию для каждой модели и собирает метрики точности.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score


def accuracy_cv(model, X, y, n_folds: int = 5, random_state: int = 42) -> np.ndarray:
    """
    Запускает стратифицированную k-fold CV и возвращает accuracy по каждому фолду.

    StratifiedKFold (а не обычный KFold) используется для сохранения пропорции
    классов в каждом фолде — важно при несбалансированных данных о выживаемости.
    """
    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X, y, scoring='accuracy', cv=cv)
    return scores


def evaluate_models(
    models: dict,
    X,
    y,
    n_folds: int = 5,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Оценивает все модели через CV и возвращает DataFrame,
    отсортированный по средней точности (по убыванию).

    Колонки результата: model_name, cv_accuracy_mean.
    Строка 0 — всегда лучшая модель.
    """
    results = []

    for model_name, model in models.items():
        scores = accuracy_cv(model=model, X=X, y=y, n_folds=n_folds, random_state=random_state)
        results.append({
            "model_name": model_name,
            "cv_accuracy_mean": scores.mean(),
        })

    result_df = (
        pd.DataFrame(results)
        .sort_values("cv_accuracy_mean", ascending=False)
        .reset_index(drop=True)
    )
    return result_df
