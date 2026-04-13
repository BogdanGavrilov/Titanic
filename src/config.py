"""
Центральная конфигурация. Все пути, гиперпараметры и флаги хранятся здесь.
Менять настройки эксперимента нужно только в этом файле.
"""

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:

    # --- Пути ---
    project_dir: Path = Path(".")
    data_dir: Path = project_dir / "datas"
    output_dir: Path = project_dir / "outputs"

    train_path: Path = data_dir / "train.csv"
    test_path: Path = data_dir / "test.csv"

    metrics_dir: Path = output_dir / "metrics"
    models_dir: Path = output_dir / "models"
    submissions_dir: Path = output_dir / "submissions"

    # --- Колонки датасета ---
    target_col: str = "Survived"
    id_col: str = "PassengerId"

    # --- Кросс-валидация ---
    n_folds: int = 5
    random_state: int = 42

    # --- Выбор модели ---
    # Не используется в коде; фактический бейзлайн — "dummy_classifier" в get_models()
    bassline_model: str = "dummy_constant"
    # Применяется только когда use_best_cv_model_for_final_fit = False
    main_model_name: str = "XGBoost"
    # True  — автоматически выбрать лучшую по CV модель
    # False — использовать main_model_name
    use_best_cv_model_for_final_fit: bool = True

    # --- Флаги сохранения ---
    save_metrics: bool = True
    save_model: bool = True
    save_submission: bool = True

    # --- Гиперпараметры нейросети ---
    nn_hidden_dims: list = field(default_factory=lambda: [64, 32])
    nn_dropout: float = 0.3
    nn_lr: float = 1e-3
    nn_epochs: int = 200
    nn_batch_size: int = 32
    nn_patience: int = 15
