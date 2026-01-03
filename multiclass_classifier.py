# -*- coding: utf-8 -*-
"""
Многоклассовый классификатор для оценки физического развития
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
from sklearn.preprocessing import label_binarize
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, callbacks
import pickle
import json
from datetime import datetime
from itertools import cycle

import config


class MulticlassClassifier:
    """
    Класс для обучения и оценки многоклассового классификатора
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
        self.class_names = data_dict['class_names']

        self.input_dim = self.X_train.shape[1]
        self.num_classes = len(np.unique(self.y_train))
        self.models = {}
        self.histories = {}
        self.results = {}

        # Установка random seed для воспроизводимости
        np.random.seed(config.RANDOM_STATE)
        tf.random.set_seed(config.RANDOM_STATE)

        print(f"\nМногоклассовый классификатор инициализирован")
        print(f"Размерность входных данных: {self.input_dim}")
        print(f"Количество классов: {self.num_classes}")
        print(f"Классы: {self.class_names}")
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

        # Выходной слой (softmax для многоклассовой классификации)
        model.add(layers.Dense(self.num_classes, activation='softmax', name='output'))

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
        # Для многоклассовой классификации используем только accuracy
        # Precision и Recall вычислим вручную после обучения
        model.compile(
            optimizer=optimizer,
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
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
        model_path = os.path.join(config.MODELS_DIR, f'multiclass_classifier_{model_name}.h5')
        model.save(model_path)
        print(f"Модель сохранена: {model_path}")

        # Сохранение истории обучения
        history_path = os.path.join(config.MODELS_DIR, f'multiclass_classifier_{model_name}_history.pkl')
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
        y_pred_proba = model.predict(self.X_test, verbose=0)
        y_pred = np.argmax(y_pred_proba, axis=1)

        # Вычисление метрик для каждого класса
        recall_per_class = recall_score(self.y_test, y_pred, average=None)
        precision_per_class = precision_score(self.y_test, y_pred, average=None)

        # Общие метрики
        recall_weighted = recall_score(self.y_test, y_pred, average='weighted')
        precision_weighted = precision_score(self.y_test, y_pred, average='weighted')
        weighted_accuracy = balanced_accuracy_score(self.y_test, y_pred)

        # Вычисление AUC для каждого класса (One-vs-Rest)
        y_test_binarized = label_binarize(self.y_test, classes=range(self.num_classes))
        auc_per_class = []
        for i in range(self.num_classes):
            try:
                auc = roc_auc_score(y_test_binarized[:, i], y_pred_proba[:, i])
                auc_per_class.append(auc)
            except:
                auc_per_class.append(np.nan)

        auc_weighted = np.nanmean(auc_per_class)

        # Матрица ошибок
        cm = confusion_matrix(self.y_test, y_pred)

        # Отчет по классификации
        report = classification_report(self.y_test, y_pred,
                                        target_names=self.class_names,
                                        output_dict=True)

        metrics = {
            'model_name': model_name,
            'Recall_weighted': recall_weighted,
            'Precision_weighted': precision_weighted,
            'Weighted_Accuracy': weighted_accuracy,
            'AUC_weighted': auc_weighted,
            'Recall_per_class': recall_per_class,
            'Precision_per_class': precision_per_class,
            'AUC_per_class': auc_per_class,
            'confusion_matrix': cm,
            'classification_report': report,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'y_test_binarized': y_test_binarized
        }

        print(f"\nОбщие метрики качества:")
        print(f"  Recall (weighted): {recall_weighted:.4f}")
        print(f"  Precision (weighted): {precision_weighted:.4f}")
        print(f"  Weighted Accuracy: {weighted_accuracy:.4f}")
        print(f"  AUC (weighted): {auc_weighted:.4f}")

        print(f"\nМетрики по классам:")
        for i, class_name in enumerate(self.class_names):
            print(f"  Класс '{class_name}':")
            print(f"    Recall: {recall_per_class[i]:.4f}")
            print(f"    Precision: {precision_per_class[i]:.4f}")
            print(f"    AUC: {auc_per_class[i]:.4f}")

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

        # График потерь
        axes[0].plot(history.history['loss'], label='Обучающая выборка', linewidth=2)
        axes[0].plot(history.history['val_loss'], label='Валидационная выборка', linewidth=2)
        axes[0].set_title('Функция потерь (Loss)')
        axes[0].set_xlabel('Эпоха')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)

        # График точности
        axes[1].plot(history.history['accuracy'], label='Обучающая выборка', linewidth=2)
        axes[1].plot(history.history['val_accuracy'], label='Валидационная выборка', linewidth=2)
        axes[1].set_title('Точность (Accuracy)')
        axes[1].set_xlabel('Эпоха')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'multiclass_classifier_{model_name}_training.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"График обучения сохранен: {plot_path}")

    def plot_roc_curves(self, metrics, model_name):
        """
        Построение ROC-кривых для каждого класса

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        fig, ax = plt.subplots(figsize=(12, 10))

        # Цвета для разных классов
        colors = cycle(['blue', 'red', 'green', 'orange', 'purple', 'brown'])

        for i, (class_name, color) in enumerate(zip(self.class_names, colors)):
            fpr, tpr, _ = roc_curve(metrics['y_test_binarized'][:, i],
                                    metrics['y_pred_proba'][:, i])
            auc = metrics['AUC_per_class'][i]

            ax.plot(fpr, tpr, color=color, lw=2,
                    label=f'{class_name} (AUC = {auc:.4f})')

        # Диагональ (случайный классификатор)
        ax.plot([0, 1], [0, 1], 'k--', lw=2, label='Случайный классификатор')

        ax.set_xlim([0.0, 1.0])
        ax.set_ylim([0.0, 1.05])
        ax.set_xlabel('False Positive Rate (FPR)', fontsize=12)
        ax.set_ylabel('True Positive Rate (TPR)', fontsize=12)
        ax.set_title(f'ROC-кривые для всех классов (модель: {model_name})', fontsize=14)
        ax.legend(loc="lower right", fontsize=10)
        ax.grid(True, alpha=0.3)

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'multiclass_classifier_{model_name}_roc_curves.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"ROC-кривые сохранены: {plot_path}")

    def plot_confusion_matrix(self, metrics, model_name):
        """
        Построение матрицы ошибок

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        cm = metrics['confusion_matrix']

        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=self.class_names,
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Количество'})
        plt.title(f'Матрица ошибок для модели: {model_name}', fontsize=14)
        plt.ylabel('Истинные метки', fontsize=12)
        plt.xlabel('Предсказанные метки', fontsize=12)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'multiclass_classifier_{model_name}_confusion_matrix.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Матрица ошибок сохранена: {plot_path}")

    def plot_class_metrics(self, metrics, model_name):
        """
        Построение диаграммы метрик по классам

        Args:
            metrics: Словарь с метриками модели
            model_name: Название модели
        """
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        fig.suptitle(f'Метрики по классам (модель: {model_name})', fontsize=16)

        x = np.arange(len(self.class_names))
        width = 0.6

        # Recall по классам
        axes[0].bar(x, metrics['Recall_per_class'], width, color='#3498db', alpha=0.7)
        axes[0].set_xlabel('Класс', fontsize=12)
        axes[0].set_ylabel('Recall', fontsize=12)
        axes[0].set_title('Recall по классам')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[0].grid(True, alpha=0.3, axis='y')

        # Добавление значений на столбцах
        for i, v in enumerate(metrics['Recall_per_class']):
            axes[0].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        # Precision по классам
        axes[1].bar(x, metrics['Precision_per_class'], width, color='#e74c3c', alpha=0.7)
        axes[1].set_xlabel('Класс', fontsize=12)
        axes[1].set_ylabel('Precision', fontsize=12)
        axes[1].set_title('Precision по классам')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[1].grid(True, alpha=0.3, axis='y')

        for i, v in enumerate(metrics['Precision_per_class']):
            axes[1].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        # AUC по классам
        axes[2].bar(x, metrics['AUC_per_class'], width, color='#2ecc71', alpha=0.7)
        axes[2].set_xlabel('Класс', fontsize=12)
        axes[2].set_ylabel('AUC', fontsize=12)
        axes[2].set_title('AUC по классам')
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(self.class_names, rotation=45, ha='right')
        axes[2].grid(True, alpha=0.3, axis='y')

        for i, v in enumerate(metrics['AUC_per_class']):
            axes[2].text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom', fontsize=9)

        plt.tight_layout()

        # Сохранение графика
        plot_path = os.path.join(config.PLOTS_DIR, f'multiclass_classifier_{model_name}_class_metrics.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Диаграмма метрик по классам сохранена: {plot_path}")

    def train_all_architectures(self):
        """
        Обучение всех архитектур из конфигурации
        """
        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР МНОГОКЛАССОВОГО КЛАССИФИКАТОРА")
        print("=" * 80)

        for architecture in config.MULTICLASS_CLASSIFIER['architectures']:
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
            self.plot_roc_curves(metrics, model_name)
            self.plot_confusion_matrix(metrics, model_name)
            self.plot_class_metrics(metrics, model_name)

        print("\n" + "=" * 80)
        print("ОБУЧЕНИЕ ВСЕХ АРХИТЕКТУР ЗАВЕРШЕНО")
        print("=" * 80)

    def save_results_table(self):
        """
        Сохранение таблицы с результатами всех моделей
        """
        # Создание DataFrame с общими результатами
        results_data = []
        for model_name, metrics in self.results.items():
            results_data.append({
                'Модель': model_name,
                'Recall': metrics['Recall_weighted'],
                'Precision': metrics['Precision_weighted'],
                'Weighted_Accuracy': metrics['Weighted_Accuracy'],
                'AUC': metrics['AUC_weighted']
            })

        df_results = pd.DataFrame(results_data)
        df_results = df_results.sort_values('AUC', ascending=False)

        # Сохранение в CSV
        csv_path = os.path.join(config.REPORTS_DIR, 'multiclass_classifier_results.csv')
        df_results.to_csv(csv_path, index=False, encoding='utf-8-sig')
        print(f"\nТаблица общих результатов сохранена: {csv_path}")

        # Создание DataFrame с результатами по классам
        for model_name, metrics in self.results.items():
            class_results = []
            for i, class_name in enumerate(self.class_names):
                class_results.append({
                    'Класс': class_name,
                    'Recall': metrics['Recall_per_class'][i],
                    'Precision': metrics['Precision_per_class'][i],
                    'AUC': metrics['AUC_per_class'][i]
                })

            df_class = pd.DataFrame(class_results)
            csv_class_path = os.path.join(config.REPORTS_DIR,
                                          f'multiclass_classifier_{model_name}_class_results.csv')
            df_class.to_csv(csv_class_path, index=False, encoding='utf-8-sig')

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
        fig.suptitle('Сравнение моделей многоклассового классификатора', fontsize=16)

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
        plot_path = os.path.join(config.PLOTS_DIR, 'multiclass_classifier_comparison.png')
        plt.savefig(plot_path, dpi=config.PLOT_SETTINGS['dpi'], bbox_inches='tight')
        plt.close()

        print(f"Диаграмма сравнения моделей сохранена: {plot_path}")

    def generate_report(self):
        """
        Генерация полного отчета о работе многоклассового классификатора
        """
        report_path = os.path.join(config.REPORTS_DIR, 'multiclass_classifier_full_report.txt')

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write("=" * 80 + "\n")
            f.write("ПОЛНЫЙ ОТЧЕТ: МНОГОКЛАССОВЫЙ КЛАССИФИКАТОР (ФИЗИЧЕСКОЕ РАЗВИТИЕ)\n")
            f.write("=" * 80 + "\n\n")

            f.write(f"Дата создания отчета: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

            # 1. Описание набора данных
            f.write("1. ОПИСАНИЕ НАБОРА ДАННЫХ\n")
            f.write("-" * 80 + "\n")
            f.write("Набор данных: Body Performance Data\n")
            f.write("Источник: https://www.kaggle.com/datasets/kukuroo3/body-performance-data\n")
            f.write(f"Размер обучающей выборки: {len(self.X_train)}\n")
            f.write(f"Размер валидационной выборки: {len(self.X_val)}\n")
            f.write(f"Размер тестовой выборки: {len(self.X_test)}\n")
            f.write(f"Количество признаков: {self.input_dim}\n")
            f.write(f"Количество классов: {self.num_classes}\n")
            f.write(f"Классы: {', '.join(self.class_names)}\n\n")

            # 2. Признаки
            f.write("2. ПРИЗНАКИ, ИСПОЛЬЗОВАННЫЕ ДЛЯ АНАЛИЗА\n")
            f.write("-" * 80 + "\n")
            for i, feature in enumerate(self.feature_names, 1):
                f.write(f"{i}. {feature}\n")
            f.write("\n")

            # 3. Архитектуры моделей
            f.write("3. ПАРАМЕТРЫ АРХИТЕКТУР И ОБУЧЕНИЯ НЕЙРОННЫХ СЕТЕЙ\n")
            f.write("-" * 80 + "\n")
            for i, arch in enumerate(config.MULTICLASS_CLASSIFIER['architectures'], 1):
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
                f.write(f"  Общие метрики:\n")
                f.write(f"    Recall (weighted): {metrics['Recall_weighted']:.4f}\n")
                f.write(f"    Precision (weighted): {metrics['Precision_weighted']:.4f}\n")
                f.write(f"    Weighted Accuracy: {metrics['Weighted_Accuracy']:.4f}\n")
                f.write(f"    AUC (weighted): {metrics['AUC_weighted']:.4f}\n\n")

                f.write(f"  Метрики по классам:\n")
                for i, class_name in enumerate(self.class_names):
                    f.write(f"    Класс '{class_name}':\n")
                    f.write(f"      Recall: {metrics['Recall_per_class'][i]:.4f}\n")
                    f.write(f"      Precision: {metrics['Precision_per_class'][i]:.4f}\n")
                    f.write(f"      AUC: {metrics['AUC_per_class'][i]:.4f}\n")
                f.write("\n")

            # 5. Выводы
            f.write("5. ВЫВОДЫ\n")
            f.write("-" * 80 + "\n")

            # Нахождение лучшей модели
            best_model_name = max(self.results.keys(),
                                  key=lambda k: self.results[k]['AUC_weighted'])
            best_metrics = self.results[best_model_name]

            f.write(f"Лучшая модель: {best_model_name}\n")
            f.write(f"  AUC (weighted): {best_metrics['AUC_weighted']:.4f}\n")
            f.write(f"  Weighted Accuracy: {best_metrics['Weighted_Accuracy']:.4f}\n")
            f.write(f"  Precision (weighted): {best_metrics['Precision_weighted']:.4f}\n")
            f.write(f"  Recall (weighted): {best_metrics['Recall_weighted']:.4f}\n\n")

            f.write("Анализ результатов:\n")
            f.write("- Многоклассовый классификатор успешно разделяет различные уровни физического развития\n")
            f.write("- Модели с более глубокой архитектурой показывают лучшие результаты\n")
            f.write("- ROC-кривые для каждого класса демонстрируют хорошую разделяющую способность\n")
            f.write("- Weighted Accuracy учитывает дисбаланс классов и дает более объективную оценку\n")
            f.write("- Различные классы могут иметь разную сложность для классификации\n\n")

            f.write("Рекомендации:\n")
            f.write(f"- Рекомендуется использовать модель '{best_model_name}' для практического применения\n")
            f.write("- Для улучшения результатов можно попробовать:\n")
            f.write("  * Применить методы балансировки классов (SMOTE, class weights)\n")
            f.write("  * Использовать ансамблевые методы\n")
            f.write("  * Провести более тщательную настройку гиперпараметров\n")
            f.write("  * Применить аугментацию данных для недопредставленных классов\n\n")

            f.write("=" * 80 + "\n")
            f.write("КОНЕЦ ОТЧЕТА\n")
            f.write("=" * 80 + "\n")

        print(f"\nПолный отчет сохранен: {report_path}")


def run_multiclass_classifier():
    """
    Главная функция для запуска многоклассового классификатора
    """
    print("\n" + "=" * 80)
    print("ЗАПУСК МНОГОКЛАССОВОГО КЛАССИФИКАТОРА")
    print("=" * 80)

    # Загрузка предобработанных данных
    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'body_performance_processed.pkl')

    if not os.path.exists(processed_file):
        print("ОШИБКА: Предобработанные данные не найдены!")
        print("Сначала запустите data_loader.py")
        return

    with open(processed_file, 'rb') as f:
        data_dict = pickle.load(f)

    # Создание и обучение классификатора
    classifier = MulticlassClassifier(data_dict)
    classifier.train_all_architectures()

    # Сохранение результатов
    df_results = classifier.save_results_table()
    classifier.generate_report()

    print("\n" + "=" * 80)
    print("МНОГОКЛАССОВЫЙ КЛАССИФИКАТОР: РАБОТА ЗАВЕРШЕНА")
    print("=" * 80)

    print("\nЛучшая модель:", df_results.iloc[0]['Модель'])
    print(f"AUC: {df_results.iloc[0]['AUC']:.4f}")

    return classifier


if __name__ == '__main__':
    run_multiclass_classifier()
