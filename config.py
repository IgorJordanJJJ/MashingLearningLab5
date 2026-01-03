# -*- coding: utf-8 -*-
"""
Конфигурационный файл для лабораторной работы №5
Обучение нейросетевых регрессора и классификаторов
"""

import os

# ==================== ОБЩИЕ НАСТРОЙКИ ====================
# Корневая директория проекта
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Директории для данных
DATA_DIR = os.path.join(BASE_DIR, 'data')
RAW_DATA_DIR = os.path.join(DATA_DIR, 'raw')
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, 'processed')

# Директории для результатов
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MODELS_DIR = os.path.join(RESULTS_DIR, 'models')
PLOTS_DIR = os.path.join(RESULTS_DIR, 'plots')
REPORTS_DIR = os.path.join(RESULTS_DIR, 'reports')

# Создание директорий
for directory in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR,
                  RESULTS_DIR, MODELS_DIR, PLOTS_DIR, REPORTS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Случайное состояние для воспроизводимости результатов
RANDOM_STATE = 42

# ==================== НАСТРОЙКИ ДАННЫХ ====================
# Размеры выборок
TRAIN_SIZE = 0.7
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# ==================== НАСТРОЙКИ БИНАРНОГО КЛАССИФИКАТОРА (ДИАБЕТ) ====================
BINARY_CLASSIFIER = {
    'name': 'diabetes_classifier',
    'dataset_url': 'https://www.kaggle.com/datasets/alexteboul/diabetes-health-indicators-dataset',
    'dataset_file': 'diabetes_012_health_indicators_BRFSS2015.csv',
    'target_column': 'Diabetes_012',

    # Параметры архитектур для тестирования
    'architectures': [
        {
            'name': 'simple',
            'layers': [64, 32],
            'activations': ['relu', 'relu'],
            'dropout_rates': [0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'medium',
            'layers': [128, 64, 32],
            'activations': ['relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'deep',
            'layers': [256, 128, 64, 32],
            'activations': ['relu', 'relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.0005,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'tanh_variant',
            'layers': [128, 64],
            'activations': ['tanh', 'tanh'],
            'dropout_rates': [0.2, 0.2],
            'optimizer': 'rmsprop',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        }
    ],

    # Метрики для оценки
    'metrics': ['Recall', 'Precision', 'Weighted_Accuracy', 'AUC']
}

# ==================== НАСТРОЙКИ МНОГОКЛАССОВОГО КЛАССИФИКАТОРА (ФИЗИЧЕСКОЕ РАЗВИТИЕ) ====================
MULTICLASS_CLASSIFIER = {
    'name': 'body_performance_classifier',
    'dataset_url': 'https://www.kaggle.com/datasets/kukuroo3/body-performance-data',
    'dataset_file': 'bodyPerformance.csv',
    'target_column': 'class',

    # Параметры архитектур для тестирования
    'architectures': [
        {
            'name': 'simple',
            'layers': [64, 32],
            'activations': ['relu', 'relu'],
            'dropout_rates': [0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'medium',
            'layers': [128, 64, 32],
            'activations': ['relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'deep',
            'layers': [256, 128, 64, 32],
            'activations': ['relu', 'relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.0005,
            'batch_size': 64,
            'epochs': 50
        },
        {
            'name': 'wide',
            'layers': [256, 128],
            'activations': ['relu', 'relu'],
            'dropout_rates': [0.3, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 50
        }
    ],

    # Метрики для оценки
    'metrics': ['Recall', 'Precision', 'Weighted_Accuracy', 'AUC']
}

# ==================== НАСТРОЙКИ РЕГРЕССОРА (КАЧЕСТВО ВИНА) ====================
REGRESSOR = {
    'name': 'wine_quality_regressor',
    'dataset_url': 'https://archive.ics.uci.edu/ml/datasets/Wine+Quality',
    'dataset_file': 'winequality-white.csv',
    'target_column': 'quality',

    # Параметры архитектур для тестирования
    'architectures': [
        {
            'name': 'simple',
            'layers': [64, 32],
            'activations': ['relu', 'relu'],
            'dropout_rates': [0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 100
        },
        {
            'name': 'medium',
            'layers': [128, 64, 32],
            'activations': ['relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 100
        },
        {
            'name': 'deep',
            'layers': [256, 128, 64, 32],
            'activations': ['relu', 'relu', 'relu', 'relu'],
            'dropout_rates': [0.3, 0.3, 0.2, 0.2],
            'optimizer': 'adam',
            'learning_rate': 0.0005,
            'batch_size': 64,
            'epochs': 100
        },
        {
            'name': 'wide',
            'layers': [256, 128],
            'activations': ['relu', 'relu'],
            'dropout_rates': [0.3, 0.2],
            'optimizer': 'rmsprop',
            'learning_rate': 0.001,
            'batch_size': 64,
            'epochs': 100
        }
    ],

    # Метрики для оценки
    'metrics': ['MSE', 'MAE', 'R2']
}

# ==================== НАСТРОЙКИ ВИЗУАЛИЗАЦИИ ====================
PLOT_SETTINGS = {
    'figure_size': (12, 8),
    'dpi': 300,
    'style': 'seaborn-v0_8-darkgrid',
    'font_size': 12,
    'title_font_size': 14,
    'label_font_size': 12
}

# ==================== НАСТРОЙКИ ОБУЧЕНИЯ ====================
TRAINING_SETTINGS = {
    'early_stopping_patience': 15,
    'reduce_lr_patience': 10,
    'reduce_lr_factor': 0.5,
    'min_lr': 1e-7,
    'verbose': 1
}
