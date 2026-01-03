# -*- coding: utf-8 -*-
"""
Регрессор для предсказания качества вина
Использует нейронные сети с различными архитектурами
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Для сохранения графиков без отображения
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
import pickle
import json
from datetime import datetime

import config


class WineQualityRegressor:
    """
    Класс для обучения и оценки регрессора качества вина
    """

    def __init__(self, data_dict):
        """
        Инициализация регрессора

        Args:
            data_dict: Словарь с предобработанными данными
        """
        self.X_train = data_dict['X_train']
        self.X_val = data_dict['X_val']
        self.X_test = data_dict['X_test']
        self.y_train = data_dict['y_train']
        self.y_val = data_dict['y_val']
        self.y_test = data_dict['y_test']
        self.feature_names = data_dict['feature_names']

        self.input_dim = self.X_train.shape[1]
        self.models = {}
        self.histories = {}
        self.results = {}

        # Установка random seed для воспроизводимости
        np.random.seed(config.RANDOM_STATE)
        tf.random.set_seed(config.RANDOM_STATE)

        print(f"\nРегрессор качества вина инициализирован")
        print(f"Размерность входных данных: {self.input_dim}")
        print(f"Размер обучающей выборки: {len(self.X_train)}")
        print(f"Размер валидационной выборки: {len(self.X_val)}")
        print(f"Размер тестовой выборки: {len(self.X_test)}")

    def build_model(self, architecture):
        """
        Построение модели нейронной сети

        Args:
            architecture: Словарь с параметрами архитектуры

        Returns:
            Скомпилированная модель Keras
        """
        model = models.Sequential()

        # Добавление входного слоя
        model.add(layers.Input(shape=(self.input_dim,)))

        # Добавление скрытых слоев
        for i, (units, activation, dropout) in enumerate(
                zip(architecture['layers'],
                    architecture['activations'],
                    architecture['dropout_rates'])):
            model.add(layers.Dense(units, activation=activation,
                                   name=f'hidden_{i+1}'))
            if dropout > 0:
                model.add(layers.Dropout(dropout, name=f'dropout_{i+1}'))

        # Выходной слой (линейная активация для регрессии)
        model.add(layers.Dense(1, activation='linear', name='output'))

        # Выбор оптимизатора
        if architecture['optimizer'] == 'adam':
            optimizer = optimizers.Adam(learning_rate=architecture['learning_rate'])
        elif architecture['optimizer'] == 'rmsprop':
            optimizer = optimizers.RMSprop(learning_rate=architecture['learning_rate'])
        elif architecture['optimizer'] == 'sgd':
            optimizer = optimizers.SGD(learning_rate=architecture['learning_rate'])
        else:
            optimizer = 'adam'

        # Компиляция модели
        model.compile(
            optimizer=optimizer,
            loss='mse',
            metrics=['mae', 'mse']
        )

        return model

    def train_model(self, architecture):
        """
        Обучение модели с заданной архитектурой

        Args:
            architecture: Словарь с параметрами архитектуры

        Returns:
            Обученная модель и история обучения
        """
        model_name = architecture['name']
        print(f"\n{'='*80}")
        print(f"Обучение модели: {model_name}")
        print(f"{'='*80}")

        # Построение модели
        model = self.build_model(architecture)

        # Вывод архитектуры модели
        print("\nАрхитектура модели:")
        model.summary()

        # Callbacks
        callback_list = [
            callbacks.EarlyStopping(
                monitor='val_loss',
                patience=config.TRAINING_SETTINGS['early_stopping_patience'],
                restore_best_weights=True,
                verbose=1
            ),
            callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=config.TRAINING_SETTINGS['reduce_lr_factor'],
                patience=config.TRAINING_SETTINGS['reduce_lr_patience'],
                min_lr=config.TRAINING_SETTINGS['min_lr'],
                verbose=1
            )
        ]

        # Обучение модели
        print("\nНачало обучения...")
        history = model.fit(
            self.X_train, self.y_train,
            batch_size=architecture['batch_size'],
            epochs=architecture['epochs'],
            validation_data=(self.X_val, self.y_val),
            callbacks=callback_list,
            verbose=config.TRAINING_SETTINGS['verbose']
        )

        print(f"\nОбучение модели {model_name} завершено!")

        # Сохранение модели
        model_path = os.path.join(config.MODELS_DIR, f'regressor_{model_name}.h5')
        model.save(model_path)
        print(f"Модель сохранена: {model_path}")

        # Сохранение истории обучения
        history_path = os.path.join(config.MODELS_DIR, f'regressor_{model_name}_history.pkl')
        with open(history_path, 'wb') as f:
            pickle.dump(history.history, f)

        return model, history

    def evaluate_model(self, model, model_name):
        """
        Оценка качества модели на тестовой выборке

        Args:
            model: Обученная модель
            model_name: Название модели

        Returns:
            Словарь с метриками качества
        """
        print(f"\n{'-'*80}")
        print(f"Оценка модели: {model_name}")
        print(f"{'-'*80}")

        # Предсказания на тестовой выборке
        y_pred = model.predict(self.X_test, verbose=0).flatten()

        # Вычисление метрик
        mse = mean_squared_error(self.y_test, y_pred)
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)
        rmse = np.sqrt(mse)

        metrics = {
            'model_name': model_name,
            'MSE': mse,
            'RMSE': rmse,
            'MAE': mae,
            'R2': r2,
            'y_pred': y_pred
        }

        print(f"\nМетрики качества:")
        print(f"  MSE: {mse:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  MAE: {mae:.4f}")
        print(f"  R²: {r2:.4f}")

        return metrics

    def plot_training_history(self, history, model_name):
        """
        Построение графиков обучения модели

        Args:
            history: История обучения модели
            model_name: Название модели
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        fig.suptitle(f'История обучения модели: {model_name}', fontsize=16)

        # График потерь (MSE)
        axes[0].plot(history.history['loss'], label='Обучающая выборка', linewidth=2)
        axes[0].plot(history.history['val_loss'], label='Валидационная выборка', linewidth=2)
        axes[0].set_title('Функция потерь (MSE)')
        axes[0].set_xlabel('Эпоха')
        axes[0].set_ylabel('MSE')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # График MAE
        axes[1].plot(history.history['mae'], label='Обучающая выборка', linewidth=2)
        axes[1].plot(history.history['val_mae'], label='Валидационная выборка', linewidth=2)
        axes[1].set_title('Средняя абсолютная ошибка (MAE)')
        axes[1].set_xlabel('Эпоха')
        axes[1].set_ylabel('MAE')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'regressor_{model_name}_training.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"График обучения сохранен: {plot_path}")

    def plot_predictions(self, metrics, model_name):
        """
        Построение графика предсказаний vs истинных значений

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f'Анализ предсказаний модели: {model_name}', fontsize=16)

        # Scatter plot предсказанных vs истинных значений
        axes[0].scatter(self.y_test, metrics['y_pred'], alpha=0.5, s=20)
        axes[0].plot([self.y_test.min(), self.y_test.max()],
                     [self.y_test.min(), self.y_test.max()],
                     'r--', lw=2, label='Идеальное предсказание')
        axes[0].set_xlabel('Истинные значения', fontsize=12)
        axes[0].set_ylabel('Предсказанные значения', fontsize=12)
        axes[0].set_title('Предсказания vs Истинные значения')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # Добавление текста с метриками
        textstr = f'R² = {metrics["R2"]:.4f}\nMAE = {metrics["MAE"]:.4f}\nRMSE = {metrics["RMSE"]:.4f}'
        props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
        axes[0].text(0.05, 0.95, textstr, transform=axes[0].transAxes,
                     fontsize=10, verticalalignment='top', bbox=props)

        # Гистограмма ошибок
        errors = metrics['y_pred'] - self.y_test
        axes[1].hist(errors, bins=50, edgecolor='black', alpha=0.7)
        axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2, label='Нулевая ошибка')
        axes[1].set_xlabel('Ошибка предсказания', fontsize=12)
        axes[1].set_ylabel('Частота', fontsize=12)
        axes[1].set_title('Распределение ошибок')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'regressor_{model_name}_predictions.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"График предсказаний сохранен: {plot_path}")

    def plot_residuals(self, metrics, model_name):
        """
        Построение графика остатков (residuals)

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        residuals = self.y_test - metrics['y_pred']

        fig, axes = plt.subplots(1, 2, figsize=(15, 6))
        fig.suptitle(f'Анализ остатков модели: {model_name}', fontsize=16)

        # Residual plot
        axes[0].scatter(metrics['y_pred'], residuals, alpha=0.5, s=20)
        axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
        axes[0].set_xlabel('Предсказанные значения', fontsize=12)
        axes[0].set_ylabel('Остатки', fontsize=12)
        axes[0].set_title('График остатков')
        axes[0].grid(True, alpha=0.3)

        # Q-Q plot (проверка нормальности остатков)
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[1])
        axes[1].set_title('Q-Q график (нормальность остатков)')
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'regressor_{model_name}_residuals.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"График остатков сохранен: {plot_path}")

    def train_all_architectures(self):
        """
        Обучение всех архитектур из конфигурации
        """
        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР РЕГРЕССОРА")
        print("=" * 80)

        for architecture in config.REGRESSOR['architectures']:
            model_name = architecture['name']

            # Обучение модели
            model, history = self.train_model(architecture)
            self.models[model_name] = model
            self.histories[model_name] = history

            # Оценка модели
            metrics = self.evaluate_model(model, model_name)
            self.results[model_name] = metrics

            # Построение графиков
            self.plot_training_history(history, model_name)
            self.plot_predictions(metrics, model_name)
            self.plot_residuals(metrics, model_name)

        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР ЗАВЕРШЕНО")
        print("=" * 80)

    def save_results_table(self):
        """
        Сохранение таблицы с результатами всех моделей
        """
        # Создание DataFrame с результатами
        results_data = []
        for model_name, metrics in self.results.items():
            results_data.append({
                'Модель': model_name,
                'MSE': metrics['MSE'],
                'RMSE': metrics['RMSE'],
                'MAE': metrics['MAE'],
                'R2': metrics['R2']
            })

        df_results = pd.DataFrame(results_data)
        df_results = df_results.sort_values('R2', ascending=False)

        # Сохранение в CSV
        csv_path = os.path.join(config.REPORTS_DIR, 'regressor_results.csv')
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\nТаблица результатов сохранена: {csv_path}")

        # Сохранение в текстовый файл
        txt_path = os.path.join(config.REPORTS_DIR, 'regressor_results.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("РЕЗУЛЬТАТЫ РЕГРЕССОРА КАЧЕСТВА ВИНА\n")
            f.write("=" * 80 + "\n\n")
            f.write(df_results.to_string(index=False))
            f.write("\n\n" + "=" * 80 + "\n\n")

            # Лучшая модель
            best_model = df_results.iloc[0]
            f.write(f"ЛУЧШАЯ МОДЕЛЬ: {best_model['Модель']}\n")
            f.write("-" * 80 + "\n")
            f.write(f"MSE: {best_model['MSE']:.4f}\n")
            f.write(f"RMSE: {best_model['RMSE']:.4f}\n")
            f.write(f"MAE: {best_model['MAE']:.4f}\n")
            f.write(f"R²: {best_model['R2']:.4f}\n")

        print(f"Детальный отчет сохранен: {txt_path}")

        # Построение диаграммы сравнения моделей
        self.plot_models_comparison(df_results)

        return df_results

    def plot_models_comparison(self, df_results):
        """
        Построение диаграммы сравнения моделей

        Args:
            df_results: DataFrame с результатами моделей
        """
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        fig.suptitle('Сравнение моделей регрессора', fontsize=16)

        metrics_to_plot = ['MSE', 'RMSE', 'MAE', 'R2']
        colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']

        for idx, (metric, color) in enumerate(zip(metrics_to_plot, colors)):
            row = idx // 2
            col = idx % 2

            ax = axes[row, col]
            bars = ax.bar(df_results['Модель'], df_results[metric], color=color, alpha=0.7)

            # Добавление значений на столбцах
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                        f'{height:.4f}',
                        ha='center', va='bottom', fontsize=10)

            ax.set_xlabel('Модель', fontsize=12)
            ax.set_ylabel(metric, fontsize=12)
            ax.set_title(f'Сравнение по метрике: {metric}', fontsize=14)
            ax.tick_params(axis='x', rotation=45)
            ax.grid(True, alpha=0.3, axis='y')

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, 'regressor_comparison.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Диаграмма сравнения моделей сохранена: {plot_path}")

    def generate_report(self):
        """
        Генерация полного отчета о работе регрессора
        """
        report_path = os.path.join(config.REPORTS_DIR, 'regressor_full_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ПОЛНЫЙ ОТЧЕТ: РЕГРЕССОР КАЧЕСТВА ВИНА\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Дата создания отчета: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # 1. Описание набора данных
            f.write("1. ОПИСАНИЕ НАБОРА ДАННЫХ\n")
            f.write("-" * 80 + "\n")
            f.write("Набор данных: Wine Quality Dataset (White Wine)\n")
            f.write("Источник: https://archive.ics.uci.edu/ml/datasets/Wine+Quality\n")
            f.write(f"Размер обучающей выборки: {len(self.X_train)}\n")
            f.write(f"Размер валидационной выборки: {len(self.X_val)}\n")
            f.write(f"Размер тестовой выборки: {len(self.X_test)}\n")
            f.write(f"Количество признаков: {self.input_dim}\n")
            f.write(f"Целевая переменная: Quality (качество вина от 0 до 10)\n\n")

            # 2. Признаки
            f.write("2. ПРИЗНАКИ, ИСПОЛЬЗОВАННЫЕ ДЛЯ АНАЛИЗА\n")
            f.write("-" * 80 + "\n")
            for i, feature in enumerate(self.feature_names, 1):
                f.write(f"{i}. {feature}\n")
            f.write("\n")

            # 3. Архитектуры моделей
            f.write("3. ПАРАМЕТРЫ АРХИТЕКТУР И ОБУЧЕНИЯ НЕЙРОННЫХ СЕТЕЙ\n")
            f.write("-" * 80 + "\n")
            for i, arch in enumerate(config.REGRESSOR['architectures'], 1):
                f.write(f"\nМодель {i}: {arch['name']}\n")
                f.write(f"  Слои: {arch['layers']}\n")
                f.write(f"  Функции активации: {arch['activations']}\n")
                f.write(f"  Dropout: {arch['dropout_rates']}\n")
                f.write(f"  Оптимизатор: {arch['optimizer']}\n")
                f.write(f"  Learning rate: {arch['learning_rate']}\n")
                f.write(f"  Batch size: {arch['batch_size']}\n")
                f.write(f"  Epochs: {arch['epochs']}\n")
            f.write("\n")

            # 4. Результаты моделей
            f.write("4. РЕЗУЛЬТАТЫ ОЦЕНКИ МОДЕЛЕЙ НА ТЕСТОВОЙ ВЫБОРКЕ\n")
            f.write("-" * 80 + "\n\n")

            for model_name, metrics in self.results.items():
                f.write(f"Модель: {model_name}\n")
                f.write(f"  MSE: {metrics['MSE']:.4f}\n")
                f.write(f"  RMSE: {metrics['RMSE']:.4f}\n")
                f.write(f"  MAE: {metrics['MAE']:.4f}\n")
                f.write(f"  R²: {metrics['R2']:.4f}\n\n")

            # 5. Выводы
            f.write("5. ВЫВОДЫ\n")
            f.write("-" * 80 + "\n")

            # Нахождение лучшей модели
            best_model_name = max(self.results.keys(),
                                  key=lambda k: self.results[k]['R2'])
            best_metrics = self.results[best_model_name]

            f.write(f"Лучшая модель: {best_model_name}\n")
            f.write(f"  R²: {best_metrics['R2']:.4f}\n")
            f.write(f"  MSE: {best_metrics['MSE']:.4f}\n")
            f.write(f"  RMSE: {best_metrics['RMSE']:.4f}\n")
            f.write(f"  MAE: {best_metrics['MAE']:.4f}\n\n")

            f.write("Анализ результатов:\n")
            f.write("- Регрессор успешно предсказывает качество вина на основе химических свойств\n")
            f.write("- R² показывает долю объясненной дисперсии целевой переменной\n")
            f.write("- MAE дает среднюю абсолютную ошибку в единицах качества вина\n")
            f.write("- График остатков позволяет оценить качество модели и выявить паттерны\n")
            f.write("- Модели с большим количеством слоев могут давать лучшие результаты\n\n")

            f.write("Рекомендации:\n")
            f.write(f"- Рекомендуется использовать модель '{best_model_name}' для практического применения\n")
            f.write("- Для улучшения результатов можно попробовать:\n")
            f.write("  * Провести feature engineering (создание новых признаков)\n")
            f.write("  * Применить нормализацию целевой переменной\n")
            f.write("  * Использовать ансамблевые методы\n")
            f.write("  * Провести более детальную настройку гиперпараметров\n")
            f.write("  * Исследовать нелинейные зависимости между признаками\n\n")

            f.write("=" * 80 + "\n")
            f.write("КОНЕЦ ОТЧЕТА\n")
            f.write("=" * 80 + "\n")

        print(f"\nПолный отчет сохранен: {report_path}")


def run_regressor():
    """
    Главная функция для запуска регрессора
    """
    print("\n" + "=" * 80)
    print("ЗАПУСК РЕГРЕССОРА КАЧЕСТВА ВИНА")
    print("=" * 80)

    # Загрузка предобработанных данных
    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'wine_quality_processed.pkl')

    if not os.path.exists(processed_file):
        print("ОШИБКА: Предобработанные данные не найдены!")
        print("Сначала запустите data_loader.py")
        return

    with open(processed_file, 'rb') as f:
        data_dict = pickle.load(f)

    # Создание и обучение регрессора
    regressor = WineQualityRegressor(data_dict)
    regressor.train_all_architectures()

    # Сохранение результатов
    df_results = regressor.save_results_table()
    regressor.generate_report()

    print("\n" + "=" * 80)
    print("РЕГРЕССОР КАЧЕСТВА ВИНА: РАБОТА ЗАВЕРШЕНА")
    print("=" * 80)

    print("\nЛучшая модель:", df_results.iloc[0]['Модель'])
    print(f"R²: {df_results.iloc[0]['R2']:.4f}")

    return regressor


if __name__ == '__main__':
    run_regressor()
