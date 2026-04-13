"""
Нейросетевой классификатор для табличной бинарной классификации.

TitanicMLP        — определение модели на PyTorch (nn.Module).
TitanicNeuralNet  — sklearn-совместимая обёртка со встроенной нормализацией и ранней остановкой.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


class TitanicMLP(nn.Module):
    """
    MLP для бинарной классификации.
    Архитектура: Linear → BatchNorm → ReLU → Dropout (повторяется для каждого слоя) → Linear выход.
    """

    def __init__(self, input_dim: int, hidden_dims: list[int], dropout: float):
        super().__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = hidden_dim

        layers.append(nn.Linear(prev_dim, 2))
        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


class TitanicNeuralNet(BaseEstimator, ClassifierMixin):
    """
    Sklearn-совместимая обёртка вокруг TitanicMLP.

    Встроенный StandardScaler предотвращает утечку данных внутри CV-фолдов.
    Поддерживает раннюю остановку по потерям на отложенной валидационной выборке.

    Параметры
    ----------
    hidden_dims : list[int]
        Размеры скрытых слоёв, например [64, 32].
    dropout : float
        Вероятность дропаута после каждого скрытого слоя.
    lr : float
        Скорость обучения для оптимизатора Adam.
    epochs : int
        Максимальное число эпох обучения.
    batch_size : int
        Размер мини-батча.
    patience : int
        Число эпох без улучшения до ранней остановки.
    val_fraction : float
        Доля обучающих данных, откладываемая для ранней остановки.
    random_state : int
        Зерно генератора случайных чисел для воспроизводимости.
    """

    def __init__(
        self,
        hidden_dims: list[int] | None = None,
        dropout: float = 0.3,
        lr: float = 1e-3,
        epochs: int = 200,
        batch_size: int = 32,
        patience: int = 15,
        val_fraction: float = 0.15,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.val_fraction = val_fraction
        self.random_state = random_state

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)

        hidden_dims = self.hidden_dims if self.hidden_dims is not None else [64, 32]

        X = np.array(X, dtype=np.float32)
        y = np.array(y, dtype=np.int64)

        self.classes_ = np.unique(y)

        # Масштабирование выполняется внутри fit(), чтобы каждый CV-фолд
        # получал свой собственный скейлер и не было утечки из валидации
        self.scaler_ = StandardScaler()
        X_scaled = self.scaler_.fit_transform(X)

        # Отделяем небольшую валидационную часть только для ранней остановки
        # (не для итоговой оценки CV)
        X_train, X_val, y_train, y_val = train_test_split(
            X_scaled,
            y,
            test_size=self.val_fraction,
            random_state=self.random_state,
            stratify=y,
        )

        input_dim = X_train.shape[1]
        self.model_ = TitanicMLP(
            input_dim=input_dim,
            hidden_dims=hidden_dims,
            dropout=self.dropout,
        )

        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        criterion = nn.CrossEntropyLoss()

        X_train_t = torch.tensor(X_train, dtype=torch.float32)
        y_train_t = torch.tensor(y_train, dtype=torch.long)
        X_val_t   = torch.tensor(X_val,   dtype=torch.float32)
        y_val_t   = torch.tensor(y_val,   dtype=torch.long)

        train_loader = DataLoader(
            TensorDataset(X_train_t, y_train_t),
            batch_size=self.batch_size,
            shuffle=True,
        )

        best_val_loss = float("inf")
        patience_counter = 0
        best_state: dict | None = None

        for _ in range(self.epochs):
            # --- Шаг обучения ---
            self.model_.train()
            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                loss = criterion(self.model_(X_batch), y_batch)
                loss.backward()
                optimizer.step()

            # --- Шаг валидации ---
            self.model_.eval()
            with torch.no_grad():
                val_loss = criterion(self.model_(X_val_t), y_val_t).item()

            # Сохраняем лучшие веса; восстанавливаем их по окончании обучения
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                best_state = {k: v.clone() for k, v in self.model_.state_dict().items()}
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)

        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.array(X, dtype=np.float32)
        X_scaled = self.scaler_.transform(X)
        X_t = torch.tensor(X_scaled, dtype=torch.float32)

        self.model_.eval()
        with torch.no_grad():
            proba = torch.softmax(self.model_(X_t), dim=1).numpy()

        return proba

    def predict(self, X) -> np.ndarray:
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
