# -*- coding: utf-8 -*-
"""
Главный скрипт для запуска всех моделей
Лабораторная работа №5: Обучение нейросетевых регрессора и классификаторов
"""

import os
import sys
import time
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Импорт модулей проекта
import config
from data_loader import load_or_prepare_data
from binary_classifier import run_binary_classifier
from multiclass_classifier import run_multiclass_classifier
from regressor import run_regressor


def print_header():
    """
    Печать заголовка программы
    """
    print("\n" + "=" * 80)
    print(" " * 20 + "ЛАБОРАТОРНАЯ РАБОТА №5")
    print(" " * 10 + "ОБУЧЕНИЕ НЕЙРОСЕТЕВЫХ РЕГРЕССОРА И КЛАССИФИКАТОРОВ")
    print("=" * 80)
    print(f"\nДата запуска: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Рабочая директория: {config.BASE_DIR}")
    print("\n" + "=" * 80)


def create_summary_report():
    """
    Создание сводного отчета по всем моделям
    """
    print("\n" + "=" * 80)
    print("СОЗДАНИЕ СВОДНОГО ОТЧЕТА")
    print("=" * 80)

    report_path = os.path.join(config.REPORTS_DIR, 'SUMMARY_REPORT.txt')

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("СВОДНЫЙ ОТЧЕТ ПО ЛАБОРАТОРНОЙ РАБОТЕ №5\n")
        f.write("ОБУЧЕНИЕ НЕЙРОСЕТЕВЫХ РЕГРЕССОРА И КЛАССИФИКАТОРОВ\n")
        f.write("=" * 80 + "\n\n")

        f.write(f"Дата создания: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("КРАТКОЕ ОПИСАНИЕ\n")
        f.write("-" * 80 + "\n")
        f.write("В рамках лабораторной работы были реализованы и обучены:\n")
        f.write("1. Бинарный классификатор - диагностика диабета\n")
        f.write("2. Многоклассовый классификатор - оценка физического развития\n")
        f.write("3. Регрессор - предсказание качества вина\n\n")

        f.write("СТРУКТУРА ПРОЕКТА\n")
        f.write("-" * 80 + "\n")
        f.write("├── config.py                    # Конфигурационный файл\n")
        f.write("├── data_loader.py               # Загрузка и предобработка данных\n")
        f.write("├── binary_classifier.py         # Бинарный классификатор\n")
        f.write("├── multiclass_classifier.py     # Многоклассовый классификатор\n")
        f.write("├── regressor.py                 # Регрессор\n")
        f.write("├── main.py                      # Главный скрипт запуска\n")
        f.write("├── data/                        # Данные\n")
        f.write("│   ├── raw/                     # Исходные данные\n")
        f.write("│   └── processed/               # Предобработанные данные\n")
        f.write("├── results/                     # Результаты\n")
        f.write("│   ├── models/                  # Сохраненные модели\n")
        f.write("│   ├── plots/                   # Графики\n")
        f.write("│   └── reports/                 # Отчеты\n\n")

        f.write("ФАЙЛЫ РЕЗУЛЬТАТОВ\n")
        f.write("-" * 80 + "\n\n")

        f.write("БИНАРНЫЙ КЛАССИФИКАТОР (ДИАБЕТ):\n")
        f.write("  Отчеты:\n")
        f.write("    - binary_classifier_results.csv         # Таблица результатов\n")
        f.write("    - binary_classifier_results.txt         # Текстовый отчет\n")
        f.write("    - binary_classifier_full_report.txt     # Полный отчет\n")
        f.write("  Графики:\n")
        f.write("    - binary_classifier_*_training.png      # Графики обучения\n")
        f.write("    - binary_classifier_*_roc.png           # ROC-кривые\n")
        f.write("    - binary_classifier_*_confusion_matrix.png # Матрицы ошибок\n")
        f.write("    - binary_classifier_comparison.png      # Сравнение моделей\n\n")

        f.write("МНОГОКЛАССОВЫЙ КЛАССИФИКАТОР (ФИЗИЧЕСКОЕ РАЗВИТИЕ):\n")
        f.write("  Отчеты:\n")
        f.write("    - multiclass_classifier_results.csv     # Таблица результатов\n")
        f.write("    - multiclass_classifier_*_class_results.csv # Результаты по классам\n")
        f.write("    - multiclass_classifier_full_report.txt # Полный отчет\n")
        f.write("  Графики:\n")
        f.write("    - multiclass_classifier_*_training.png  # Графики обучения\n")
        f.write("    - multiclass_classifier_*_roc_curves.png # ROC-кривые всех классов\n")
        f.write("    - multiclass_classifier_*_confusion_matrix.png # Матрицы ошибок\n")
        f.write("    - multiclass_classifier_*_class_metrics.png # Метрики по классам\n")
        f.write("    - multiclass_classifier_comparison.png  # Сравнение моделей\n\n")

        f.write("РЕГРЕССОР (КАЧЕСТВО ВИНА):\n")
        f.write("  Отчеты:\n")
        f.write("    - regressor_results.csv                 # Таблица результатов\n")
        f.write("    - regressor_results.txt                 # Текстовый отчет\n")
        f.write("    - regressor_full_report.txt             # Полный отчет\n")
        f.write("  Графики:\n")
        f.write("    - regressor_*_training.png              # Графики обучения\n")
        f.write("    - regressor_*_predictions.png           # Графики предсказаний\n")
        f.write("    - regressor_*_residuals.png             # Графики остатков\n")
        f.write("    - regressor_comparison.png              # Сравнение моделей\n\n")

        f.write("КЛЮЧЕВЫЕ МЕТРИКИ\n")
        f.write("-" * 80 + "\n")
        f.write("Бинарный классификатор:\n")
        f.write("  - Recall (полнота)\n")
        f.write("  - Precision (точность)\n")
        f.write("  - Weighted Accuracy (взвешенная точность)\n")
        f.write("  - AUC (площадь под ROC-кривой)\n\n")

        f.write("Многоклассовый классификатор:\n")
        f.write("  - Recall (weighted) для всех классов\n")
        f.write("  - Precision (weighted) для всех классов\n")
        f.write("  - Weighted Accuracy\n")
        f.write("  - AUC (weighted) для всех классов\n")
        f.write("  - ROC-кривые для каждого класса отдельно\n\n")

        f.write("Регрессор:\n")
        f.write("  - MSE (средняя квадратичная ошибка)\n")
        f.write("  - RMSE (корень из средней квадратичной ошибки)\n")
        f.write("  - MAE (средняя абсолютная ошибка)\n")
        f.write("  - R² (коэффициент детерминации)\n\n")

        f.write("РЕКОМЕНДАЦИИ ПО ИСПОЛЬЗОВАНИЮ\n")
        f.write("-" * 80 + "\n")
        f.write("1. Для запуска всех моделей: python main.py\n")
        f.write("2. Для запуска отдельных моделей:\n")
        f.write("   - python binary_classifier.py\n")
        f.write("   - python multiclass_classifier.py\n")
        f.write("   - python regressor.py\n")
        f.write("3. Все результаты сохраняются автоматически в директории results/\n")
        f.write("4. Данные кэшируются после первой загрузки в директории data/\n\n")

        f.write("ТЕХНОЛОГИИ\n")
        f.write("-" * 80 + "\n")
        f.write("- Python 3.x\n")
        f.write("- TensorFlow / Keras (построение нейронных сетей)\n")
        f.write("- Scikit-learn (метрики, предобработка)\n")
        f.write("- Pandas (работа с данными)\n")
        f.write("- NumPy (численные вычисления)\n")
        f.write("- Matplotlib / Seaborn (визуализация)\n\n")

        f.write("=" * 80 + "\n")
        f.write("КОНЕЦ СВОДНОГО ОТЧЕТА\n")
        f.write("=" * 80 + "\n")

    print(f"Сводный отчет создан: {report_path}")


def create_readme():
    """
    Создание файла README с инструкциями
    """
    readme_path = os.path.join(config.BASE_DIR, 'README.txt')

    with open(readme_path, 'w', encoding='utf-8') as f:
        f.write("=" * 80 + "\n")
        f.write("ЛАБОРАТОРНАЯ РАБОТА №5\n")
        f.write("ОБУЧЕНИЕ НЕЙРОСЕТЕВЫХ РЕГРЕССОРА И КЛАССИФИКАТОРОВ\n")
        f.write("=" * 80 + "\n\n")

        f.write("ОПИСАНИЕ\n")
        f.write("-" * 80 + "\n")
        f.write("Проект реализует три типа нейросетевых моделей:\n")
        f.write("1. Бинарный классификатор для диагностики диабета\n")
        f.write("2. Многоклассовый классификатор для оценки физического развития\n")
        f.write("3. Регрессор для предсказания качества вина\n\n")

        f.write("ТРЕБОВАНИЯ\n")
        f.write("-" * 80 + "\n")
        f.write("pip install tensorflow\n")
        f.write("pip install scikit-learn\n")
        f.write("pip install pandas\n")
        f.write("pip install numpy\n")
        f.write("pip install matplotlib\n")
        f.write("pip install seaborn\n")
        f.write("pip install scipy\n\n")

        f.write("БЫСТРЫЙ СТАРТ\n")
        f.write("-" * 80 + "\n")
        f.write("1. Установите все зависимости (см. выше)\n")
        f.write("2. Запустите главный скрипт:\n")
        f.write("   python main.py\n\n")
        f.write("3. Результаты будут сохранены в директории results/\n\n")

        f.write("СТРУКТУРА ФАЙЛОВ\n")
        f.write("-" * 80 + "\n")
        f.write("config.py                    - Настройки проекта\n")
        f.write("data_loader.py               - Загрузка данных\n")
        f.write("binary_classifier.py         - Бинарный классификатор\n")
        f.write("multiclass_classifier.py     - Многоклассовый классификатор\n")
        f.write("regressor.py                 - Регрессор\n")
        f.write("main.py                      - Главный скрипт\n\n")

        f.write("РЕЗУЛЬТАТЫ\n")
        f.write("-" * 80 + "\n")
        f.write("Все результаты сохраняются в директории results/:\n")
        f.write("- models/    - Обученные модели (.h5)\n")
        f.write("- plots/     - Графики (.png)\n")
        f.write("- reports/   - Отчеты (.txt, .csv)\n\n")

        f.write("ДОПОЛНИТЕЛЬНАЯ ИНФОРМАЦИЯ\n")
        f.write("-" * 80 + "\n")
        f.write("Подробная информация находится в файле:\n")
        f.write("results/reports/SUMMARY_REPORT.txt\n\n")

        f.write("=" * 80 + "\n")

    print(f"README создан: {readme_path}")


def main():
    """
    Главная функция программы
    """
    start_time = time.time()

    # Печать заголовка
    print_header()

    try:
        # Шаг 1: Загрузка и предобработка данных
        print("\n" + "=" * 80)
        print("ШАГ 1: ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ")
        print("=" * 80)
        datasets = load_or_prepare_data()
        print("\n✓ Данные успешно загружены и подготовлены")

        # Шаг 2: Обучение бинарного классификатора
        print("\n" + "=" * 80)
        print("ШАГ 2: ОБУЧЕНИЕ БИНАРНОГО КЛАССИФИКАТОРА")
        print("=" * 80)
        binary_classifier = run_binary_classifier()
        print("\n✓ Бинарный классификатор обучен")

        # Шаг 3: Обучение многоклассового классификатора
        print("\n" + "=" * 80)
        print("ШАГ 3: ОБУЧЕНИЕ МНОГОКЛАССОВОГО КЛАССИФИКАТОРА")
        print("=" * 80)
        multiclass_classifier = run_multiclass_classifier()
        print("\n✓ Многоклассовый классификатор обучен")

        # Шаг 4: Обучение регрессора
        print("\n" + "=" * 80)
        print("ШАГ 4: ОБУЧЕНИЕ РЕГРЕССОРА")
        print("=" * 80)
        regressor = run_regressor()
        print("\n✓ Регрессор обучен")

        # Шаг 5: Создание сводных отчетов
        print("\n" + "=" * 80)
        print("ШАГ 5: СОЗДАНИЕ СВОДНЫХ ОТЧЕТОВ")
        print("=" * 80)
        create_summary_report()
        create_readme()
        print("\n✓ Сводные отчеты созданы")

        # Вывод итоговой информации
        elapsed_time = time.time() - start_time
        print("\n" + "=" * 80)
        print("ЛАБОРАТОРНАЯ РАБОТА УСПЕШНО ЗАВЕРШЕНА!")
        print("=" * 80)
        print(f"\nОбщее время выполнения: {elapsed_time/60:.2f} минут")
        print(f"\nРезультаты сохранены в:")
        print(f"  - Модели: {config.MODELS_DIR}")
        print(f"  - Графики: {config.PLOTS_DIR}")
        print(f"  - Отчеты: {config.REPORTS_DIR}")

        print("\n" + "=" * 80)
        print("КРАТКАЯ СВОДКА РЕЗУЛЬТАТОВ")
        print("=" * 80)

        # Чтение результатов из файлов и вывод кратких итогов
        try:
            import pandas as pd

            # Бинарный классификатор
            binary_results = pd.read_csv(os.path.join(config.REPORTS_DIR, 'binary_classifier_results.csv'))
            best_binary = binary_results.iloc[0]
            print(f"\nБинарный классификатор (Диабет):")
            print(f"  Лучшая модель: {best_binary['Модель']}")
            print(f"  AUC: {best_binary['AUC']:.4f}")
            print(f"  Weighted Accuracy: {best_binary['Weighted_Accuracy']:.4f}")

            # Многоклассовый классификатор
            multiclass_results = pd.read_csv(os.path.join(config.REPORTS_DIR, 'multiclass_classifier_results.csv'))
            best_multiclass = multiclass_results.iloc[0]
            print(f"\nМногоклассовый классификатор (Физическое развитие):")
            print(f"  Лучшая модель: {best_multiclass['Модель']}")
            print(f"  AUC: {best_multiclass['AUC']:.4f}")
            print(f"  Weighted Accuracy: {best_multiclass['Weighted_Accuracy']:.4f}")

            # Регрессор
            regressor_results = pd.read_csv(os.path.join(config.REPORTS_DIR, 'regressor_results.csv'))
            best_regressor = regressor_results.iloc[0]
            print(f"\nРегрессор (Качество вина):")
            print(f"  Лучшая модель: {best_regressor['Модель']}")
            print(f"  R²: {best_regressor['R2']:.4f}")
            print(f"  MAE: {best_regressor['MAE']:.4f}")

        except Exception as e:
            print(f"\nНе удалось загрузить итоговую статистику: {e}")

        print("\n" + "=" * 80)
        print("Спасибо за использование программы!")
        print("=" * 80 + "\n")

    except KeyboardInterrupt:
        print("\n\nПрограмма прервана пользователем")
        sys.exit(1)

    except Exception as e:
        print(f"\n\nОШИБКА: {str(e)}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
