"""
Точка входа. Загружает конфигурацию и запускает полный цикл обучения:
загрузка данных → предобработка → сравнение моделей → финальное обучение → сохранение результатов.
"""

from src.config import Config
from src.training import run_training_pipeline


def main():
    config = Config()
    run_training_pipeline(config)


if __name__ == '__main__':
    main()
