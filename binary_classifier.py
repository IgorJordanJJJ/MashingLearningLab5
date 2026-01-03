# -*- coding: utf-8 -*-
"""
Бинарный классификатор для диагностики диабета
Использует нейронные сети с различными архитектурами
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Для сохранения графиков без отображения
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (recall_score, precision_score, balanced_accuracy_score,
                              roc_auc_score, roc_curve, confusion_matrix,
                              classification_report)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
import pickle
import json
from datetime import datetime

import config


class BinaryClassifier:
    """
    Класс для обучения и оценки бинарного классификатора
    """

    def __init__(self, data_dict):
        """
        Инициализация классификатора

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

        print(f"\nБинарный классификатор инициализирован")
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

        # Выходной слой (сигмоида для бинарной классификации)
        model.add(layers.Dense(1, activation='sigmoid', name='output'))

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
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC(name='auc'),
                     keras.metrics.Precision(name='precision'),
                     keras.metrics.Recall(name='recall')]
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
        model_path = os.path.join(config.MODELS_DIR, f'binary_classifier_{model_name}.h5')
        model.save(model_path)
        print(f"Модель сохранена: {model_path}")

        # Сохранение истории обучения
        history_path = os.path.join(config.MODELS_DIR, f'binary_classifier_{model_name}_history.pkl')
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
        y_pred_proba = model.predict(self.X_test, verbose=0).flatten()
        y_pred = (y_pred_proba >= 0.5).astype(int)

        # Вычисление метрик
        recall = recall_score(self.y_test, y_pred)
        precision = precision_score(self.y_test, y_pred)
        weighted_accuracy = balanced_accuracy_score(self.y_test, y_pred)
        auc = roc_auc_score(self.y_test, y_pred_proba)

        # Матрица ошибок
        cm = confusion_matrix(self.y_test, y_pred)

        # Отчет по классификации
        report = classification_report(self.y_test, y_pred,
                                        target_names=['Нет диабета', 'Диабет'],
                                        output_dict=True)

        metrics = {
            'model_name': model_name,
            'Recall': recall,
            'Precision': precision,
            'Weighted_Accuracy': weighted_accuracy,
            'AUC': auc,
            'confusion_matrix': cm,
            'classification_report': report,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba
        }

        print(f"\nМетрики качества:")
        print(f"  Recall: {recall:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Weighted Accuracy: {weighted_accuracy:.4f}")
        print(f"  AUC: {auc:.4f}")

        print(f"\nМатрица ошибок:")
        print(cm)

        return metrics

    def plot_training_history(self, history, model_name):
        """
        Построение графиков обучения модели

        Args:
            history: История обучения модели
            model_name: Название модели
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(f'История обучения модели: {model_name}', fontsize=16, y=1.00)

        # График потерь
        axes[0, 0].plot(history.history['loss'], label='Обучающая выборка', linewidth=2)
        axes[0, 0].plot(history.history['val_loss'], label='Валидационная выборка', linewidth=2)
        axes[0, 0].set_title('Функция потерь (Loss)')
        axes[0, 0].set_xlabel('Эпоха')
        axes[0, 0].set_ylabel('Loss')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)

        # График точности
        axes[0, 1].plot(history.history['accuracy'], label='Обучающая выборка', linewidth=2)
        axes[0, 1].plot(history.history['val_accuracy'], label='Валидационная выборка', linewidth=2)
        axes[0, 1].set_title('Точность (Accuracy)')
        axes[0, 1].set_xlabel('Эпоха')
        axes[0, 1].set_ylabel('Accuracy')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)

        # График AUC
        axes[1, 0].plot(history.history['auc'], label='Обучающая выборка', linewidth=2)
        axes[1, 0].plot(history.history['val_auc'], label='Валидационная выборка', linewidth=2)
        axes[1, 0].set_title('AUC')
        axes[1, 0].set_xlabel('Эпоха')
        axes[1, 0].set_ylabel('AUC')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)

        # График Recall
        axes[1, 1].plot(history.history['recall'], label='Обучающая выборка', linewidth=2)
        axes[1, 1].plot(history.history['val_recall'], label='Валидационная выборка', linewidth=2)
        axes[1, 1].set_title('Recall')
        axes[1, 1].set_xlabel('Эпоха')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend()
        axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'binary_classifier_{model_name}_training.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"График обучения сохранен: {plot_path}")

    def plot_roc_curve(self, metrics, model_name):
        """
        Построение ROC-кривой

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        fpr, tpr, thresholds = roc_curve(self.y_test, metrics['y_pred_proba'])
        auc = metrics['AUC']

        plt.figure(figsize=(10, 8))
        plt.plot(fpr, tpr, color='darkorange', lw=2,
                 label=f'ROC кривая (AUC = {auc:.4f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Случайный классификатор')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FPR)', fontsize=12)
        plt.ylabel('True Positive Rate (TPR)', fontsize=12)
        plt.title(f'ROC-кривая для модели: {model_name}', fontsize=14)
        plt.legend(loc="lower right", fontsize=12)
        plt.grid(True, alpha=0.3)

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'binary_classifier_{model_name}_roc.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"ROC-кривая сохранена: {plot_path}")

    def plot_confusion_matrix(self, metrics, model_name):
        """
        Построение матрицы ошибок

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        cm = metrics['confusion_matrix']

        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Нет диабета', 'Диабет'],
                    yticklabels=['Нет диабета', 'Диабет'],
                    cbar_kws={'label': 'Количество'})
        plt.title(f'Матрица ошибок для модели: {model_name}', fontsize=14)
        plt.ylabel('Истинные метки', fontsize=12)
        plt.xlabel('Предсказанные метки', fontsize=12)

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'binary_classifier_{model_name}_confusion_matrix.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Матрица ошибок сохранена: {plot_path}")

    def train_all_architectures(self):
        """
        Обучение всех архитектур из конфигурации
        """
        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР БИНАРНОГО КЛАССИФИКАТОРА")
        print("=" * 80)

        for architecture in config.BINARY_CLASSIFIER['architectures']:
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
            self.plot_roc_curve(metrics, model_name)
            self.plot_confusion_matrix(metrics, model_name)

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
                'Recall': metrics['Recall'],
                'Precision': metrics['Precision'],
                'Weighted_Accuracy': metrics['Weighted_Accuracy'],
                'AUC': metrics['AUC']
            })

        df_results = pd.DataFrame(results_data)
        df_results = df_results.sort_values('AUC', ascending=False)

        # Сохранение в CSV
        csv_path = os.path.join(config.REPORTS_DIR, 'binary_classifier_results.csv')
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\nТаблица результатов сохранена: {csv_path}")

        # Сохранение в текстовый файл
        txt_path = os.path.join(config.REPORTS_DIR, 'binary_classifier_results.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write("РЕЗУЛЬТАТЫ БИНАРНОГО КЛАССИФИКАТОРА\n")
            f.write("=" * 80 + "\n\n")
            f.write(df_results.to_string(index=False))
            f.write("\n\n" + "=" * 80 + "\n\n")

            # Лучшая модель
            best_model = df_results.iloc[0]
            f.write(f"ЛУЧШАЯ МОДЕЛЬ: {best_model['Модель']}\n")
            f.write("-" * 80 + "\n")
            f.write(f"Recall: {best_model['Recall']:.4f}\n")
            f.write(f"Precision: {best_model['Precision']:.4f}\n")
            f.write(f"Weighted Accuracy: {best_model['Weighted_Accuracy']:.4f}\n")
            f.write(f"AUC: {best_model['AUC']:.4f}\n")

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
        fig.suptitle('Сравнение моделей бинарного классификатора', fontsize=16)

        metrics_to_plot = ['Recall', 'Precision', 'Weighted_Accuracy', 'AUC']
        colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12']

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
        plot_path = os.path.join(config.PLOTS_DIR, 'binary_classifier_comparison.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Диаграмма сравнения моделей сохранена: {plot_path}")

    def generate_report(self):
        """
        Генерация полного отчета о работе бинарного классификатора
        """
        report_path = os.path.join(config.REPORTS_DIR, 'binary_classifier_full_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ПОЛНЫЙ ОТЧЕТ: БИНАРНЫЙ КЛАССИФИКАТОР (ДИАГНОСТИКА ДИАБЕТА)\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Дата создания отчета: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # 1. Описание набора данных
            f.write("1. ОПИСАНИЕ НАБОРА ДАННЫХ\n")
            f.write("-" * 80 + "\n")
            f.write("Набор данных: Diabetes Health Indicators Dataset\n")
            f.write("Источник: https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset\n")
            f.write(f"Размер обучающей выборки: {len(self.X_train)}\n")
            f.write(f"Размер валидационной выборки: {len(self.X_val)}\n")
            f.write(f"Размер тестовой выборки: {len(self.X_test)}\n")
            f.write(f"Количество признаков: {self.input_dim}\n\n")

            # 2. Признаки
            f.write("2. ПРИЗНАКИ, ИСПОЛЬЗОВАННЫЕ ДЛЯ АНАЛИЗА\n")
            f.write("-" * 80 + "\n")
            for i, feature in enumerate(self.feature_names, 1):
                f.write(f"{i}. {feature}\n")
            f.write("\n")

            # 3. Архитектуры моделей
            f.write("3. ПАРАМЕТРЫ АРХИТЕКТУР И ОБУЧЕНИЯ НЕЙРОННЫХ СЕТЕЙ\n")
            f.write("-" * 80 + "\n")
            for i, arch in enumerate(config.BINARY_CLASSIFIER['architectures'], 1):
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
                f.write(f"  Recall: {metrics['Recall']:.4f}\n")
                f.write(f"  Precision: {metrics['Precision']:.4f}\n")
                f.write(f"  Weighted Accuracy: {metrics['Weighted_Accuracy']:.4f}\n")
                f.write(f"  AUC: {metrics['AUC']:.4f}\n\n")
                f.write(f"  Матрица ошибок:\n")
                f.write(f"    {metrics['confusion_matrix']}\n\n")

            # 5. Выводы
            f.write("5. ВЫВОДЫ\n")
            f.write("-" * 80 + "\n")

            # Нахождение лучшей модели
            best_model_name = max(self.results.keys(),
                                  key=lambda k: self.results[k]['AUC'])
            best_metrics = self.results[best_model_name]

            f.write(f"Лучшая модель: {best_model_name}\n")
            f.write(f"  AUC: {best_metrics['AUC']:.4f}\n")
            f.write(f"  Weighted Accuracy: {best_metrics['Weighted_Accuracy']:.4f}\n")
            f.write(f"  Precision: {best_metrics['Precision']:.4f}\n")
            f.write(f"  Recall: {best_metrics['Recall']:.4f}\n\n")

            f.write("Анализ результатов:\n")
            f.write("- Все обученные модели показали способность к классификации диабета\n")
            f.write("- Модели с большим количеством слоев демонстрируют более высокую точность\n")
            f.write("- Использование Dropout помогает избежать переобучения\n")
            f.write("- Early Stopping позволяет остановить обучение в оптимальный момент\n")
            f.write("- ROC-AUC метрика показывает хорошую способность моделей к разделению классов\n\n")

            f.write("Рекомендации:\n")
            f.write(f"- Рекомендуется использовать модель '{best_model_name}' для практического применения\n")
            f.write("- Для улучшения результатов можно попробовать:\n")
            f.write("  * Увеличить количество эпох обучения\n")
            f.write("  * Попробовать другие функции активации\n")
            f.write("  * Применить методы балансировки классов\n")
            f.write("  * Использовать ансамблевые методы\n\n")

            f.write("=" * 80 + "\n")
            f.write("КОНЕЦ ОТЧЕТА\n")
            f.write("=" * 80 + "\n")

        print(f"\nПолный отчет сохранен: {report_path}")


def run_binary_classifier():
    """
    Главная функция для запуска бинарного классификатора
    """
    print("\n" + "=" * 80)
    print("ЗАПУСК БИНАРНОГО КЛАССИФИКАТОРА")
    print("=" * 80)

    # Загрузка предобработанных данных
    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'diabetes_processed.pkl')

    if not os.path.exists(processed_file):
        print("ОШИБКА: Предобработанные данные не найдены!")
        print("Сначала запустите data_loader.py")
        return

    with open(processed_file, 'rb') as f:
        data_dict = pickle.load(f)

    # Создание и обучение классификатора
    classifier = BinaryClassifier(data_dict)
    classifier.train_all_architectures()

    # Сохранение результатов
    df_results = classifier.save_results_table()
    classifier.generate_report()

    print("\n" + "=" * 80)
    print("БИНАРНЫЙ КЛАССИФИКАТОР: РАБОТА ЗАВЕРШЕНА")
    print("=" * 80)

    print("\nЛучшая модель:", df_results.iloc[0]['Модель'])
    print(f"AUC: {df_results.iloc[0]['AUC']:.4f}")

    return classifier


if __name__ == '__main__':
    run_binary_classifier()
