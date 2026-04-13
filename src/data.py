"""
Загрузка данных. Читает исходные CSV и разделяет признаки, целевую переменную и идентификаторы.
"""

from pathlib import Path

import pandas as pd


def load_data(train_path: Path, test_path: Path, target_col: str, id_col: str):
    """
    Загружает train и test из CSV-файлов.

    ID пассажиров сохраняются отдельно до любых преобразований —
    модели их не видят, но они нужны для восстановления индекса в submission.

    Возвращает
    ----------
    X_train, y_train, X_test : матрицы признаков и вектор целевой переменной
    train_ids, test_ids       : идентификаторы пассажиров
    """
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)

    # Сохраняем ID до дропа — они понадобятся для submission
    train_ids = train_df[id_col].copy()
    test_ids = test_df[id_col].copy()

    X_train = train_df.drop(target_col, axis=1).copy()
    y_train = train_df[target_col].copy()
    X_test = test_df.copy()

    return X_train, y_train, X_test, train_ids, test_ids
