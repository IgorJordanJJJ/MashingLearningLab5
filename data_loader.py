# -*- coding: utf-8 -*-
"""
Модуль для загрузки и предобработки данных
Загружает данные из интернета и сохраняет локально для последующей работы
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import config
import pickle
import urllib.request
import sys


def try_download_from_url(url, save_path, **kwargs):
    """
    Попытка загрузки файла с URL

    Args:
        url: URL для загрузки
        save_path: Путь для сохранения файла
        **kwargs: Дополнительные параметры для pd.read_csv

    Returns:
        DataFrame или None в случае ошибки
    """
    try:
        print(f"  Попытка загрузки с: {url}")
        df = pd.read_csv(url, **kwargs)
        # Сохраняем данные локально
        if 'sep' in kwargs:
            df.to_csv(save_path, index=False, sep=kwargs['sep'])
        else:
            df.to_csv(save_path, index=False)
        print(f"  ✓ Успешно загружено и сохранено")
        return df
    except Exception as e:
        print(f"  ✗ Ошибка: {e}")
        return None


def download_diabetes_data():
    """
    Загрузка данных о диабете
    Если данные уже загружены - используем локальную копию
    """
    print("=" * 80)
    print("ЗАГРУЗКА ДАННЫХ О ДИАБЕТЕ")
    print("=" * 80)

    raw_file_path = os.path.join(config.RAW_DATA_DIR, config.BINARY_CLASSIFIER['dataset_file'])

    # Проверяем, есть ли уже файл
    if os.path.exists(raw_file_path):
        print(f"Данные уже загружены: {raw_file_path}")
        df = pd.read_csv(raw_file_path)
        return df

    print("Попытка загрузки данных...")
    df = None

    # Метод 1: Использование kagglehub (рекомендуется)
    if df is None:
        print("\n1. Попытка загрузки через kagglehub...")
        try:
            import kagglehub
            print("  Загрузка данных с Kaggle...")
            path = kagglehub.dataset_download("alexteboul/diabetes-health-indicators-dataset")
            print(f"  Данные загружены в: {path}")

            # Ищем нужный файл в загруженной папке
            import glob
            csv_files = glob.glob(os.path.join(path, "*.csv"))
            target_file = None
            for file in csv_files:
                if "diabetes_012" in file.lower() or "brfss2015" in file.lower():
                    target_file = file
                    break

            if target_file is None and csv_files:
                target_file = csv_files[0]

            if target_file:
                df = pd.read_csv(target_file)
                df.to_csv(raw_file_path, index=False)
                print(f"  ✓ Данные успешно загружены и сохранены")
            else:
                print("  ✗ Не найден CSV файл в загруженных данных")
        except ImportError:
            print("  ✗ kagglehub не установлен. Установите: pip install kagglehub")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")

    # Метод 2: Использование Kaggle API
    if df is None:
        print("\n2. Попытка загрузки через Kaggle API...")
        try:
            import kaggle
            kaggle.api.dataset_download_files(
                'alexteboul/diabetes-health-indicators-dataset',
                path=config.RAW_DATA_DIR,
                unzip=True
            )

            # Ищем файл после распаковки
            import glob
            csv_files = glob.glob(os.path.join(config.RAW_DATA_DIR, "*.csv"))
            for file in csv_files:
                if "diabetes" in file.lower():
                    df = pd.read_csv(file)
                    if not os.path.exists(raw_file_path):
                        df.to_csv(raw_file_path, index=False)
                    print(f"  ✓ Данные успешно загружены через Kaggle API")
                    break
        except ImportError:
            print("  ✗ kaggle не установлен. Установите: pip install kaggle")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")

    # Метод 3: Прямая загрузка через URL
    if df is None:
        print("\n3. Попытка загрузки через прямые ссылки...")
        urls = [
            "https://raw.githubusercontent.com/plotly/datasets/master/diabetes.csv",
        ]

        for url in urls:
            df = try_download_from_url(url, raw_file_path)
            if df is not None and ('Outcome' in df.columns or 'Diabetes_012' in df.columns):
                break
            else:
                df = None

    # Если данные не удалось загрузить - выдаем инструкции
    if df is None:
        print("\n" + "=" * 80)
        print("❌ ОШИБКА: НЕ УДАЛОСЬ ЗАГРУЗИТЬ ДАННЫЕ О ДИАБЕТЕ")
        print("=" * 80)
        print("\n📥 ИНСТРУКЦИЯ ПО РУЧНОЙ ЗАГРУЗКЕ:")
        print("\n" + "-" * 80)
        print("ВАРИАНТ 1: Использование kagglehub (РЕКОМЕНДУЕТСЯ)")
        print("-" * 80)
        print("1. Установите библиотеку:")
        print("   pip install kagglehub")
        print("\n2. Перезапустите программу")
        print("   python main.py")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 2: Ручная загрузка с Kaggle")
        print("-" * 80)
        print("1. Перейдите по ссылке:")
        print(f"   {config.BINARY_CLASSIFIER['dataset_url']}")
        print("\n2. Нажмите кнопку 'Download' (требуется регистрация)")
        print("\n3. Распакуйте архив и найдите файл:")
        print("   diabetes_012_health_indicators_BRFSS2015.csv")
        print("\n4. Скопируйте файл в папку:")
        print(f"   {raw_file_path}")
        print("\n5. Перезапустите программу")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 3: Использование Kaggle API")
        print("-" * 80)
        print("1. Получите API токен на https://www.kaggle.com/settings")
        print("2. Установите: pip install kaggle")
        print("3. Разместите kaggle.json в ~/.kaggle/ (Linux/Mac) или C:\\Users\\<User>\\.kaggle\\ (Windows)")
        print("4. Перезапустите программу")
        print("\n" + "=" * 80)

        sys.exit(1)

    return df


def download_body_performance_data():
    """
    Загрузка данных о физическом развитии
    Если данные уже загружены - используем локальную копию
    """
    print("\n" + "=" * 80)
    print("ЗАГРУЗКА ДАННЫХ О ФИЗИЧЕСКОМ РАЗВИТИИ")
    print("=" * 80)

    raw_file_path = os.path.join(config.RAW_DATA_DIR, config.MULTICLASS_CLASSIFIER['dataset_file'])

    if os.path.exists(raw_file_path):
        print(f"Данные уже загружены: {raw_file_path}")
        df = pd.read_csv(raw_file_path)
        return df

    print("Попытка загрузки данных...")
    df = None

    # Метод 1: Использование kagglehub (рекомендуется)
    if df is None:
        print("\n1. Попытка загрузки через kagglehub...")
        try:
            import kagglehub
            print("  Загрузка данных с Kaggle...")
            path = kagglehub.dataset_download("kukuroo3/body-performance-data")
            print(f"  Данные загружены в: {path}")

            # Ищем нужный файл
            import glob
            csv_files = glob.glob(os.path.join(path, "*.csv"))
            target_file = None
            for file in csv_files:
                if "body" in file.lower() or "performance" in file.lower():
                    target_file = file
                    break

            if target_file is None and csv_files:
                target_file = csv_files[0]

            if target_file:
                df = pd.read_csv(target_file)
                df.to_csv(raw_file_path, index=False)
                print(f"  ✓ Данные успешно загружены и сохранены")
            else:
                print("  ✗ Не найден CSV файл в загруженных данных")
        except ImportError:
            print("  ✗ kagglehub не установлен. Установите: pip install kagglehub")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")

    # Метод 2: Использование Kaggle API
    if df is None:
        print("\n2. Попытка загрузки через Kaggle API...")
        try:
            import kaggle
            kaggle.api.dataset_download_files(
                'kukuroo3/body-performance-data',
                path=config.RAW_DATA_DIR,
                unzip=True
            )

            # Ищем файл после распаковки
            import glob
            csv_files = glob.glob(os.path.join(config.RAW_DATA_DIR, "*.csv"))
            for file in csv_files:
                if "body" in file.lower() or "performance" in file.lower():
                    df = pd.read_csv(file)
                    if not os.path.exists(raw_file_path):
                        df.to_csv(raw_file_path, index=False)
                    print(f"  ✓ Данные успешно загружены через Kaggle API")
                    break
        except ImportError:
            print("  ✗ kaggle не установлен. Установите: pip install kaggle")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")

    # Метод 3: Прямая загрузка через URL
    if df is None:
        print("\n3. Попытка загрузки через прямые ссылки...")
        urls = [
            "https://raw.githubusercontent.com/Sid-darthvader/BodyPerformance-Dataset/main/bodyPerformance.csv",
        ]

        for url in urls:
            df = try_download_from_url(url, raw_file_path)
            if df is not None and 'class' in df.columns:
                break
            else:
                df = None

    # Если данные не удалось загрузить - выдаем инструкции
    if df is None:
        print("\n" + "=" * 80)
        print("❌ ОШИБКА: НЕ УДАЛОСЬ ЗАГРУЗИТЬ ДАННЫЕ О ФИЗИЧЕСКОМ РАЗВИТИИ")
        print("=" * 80)
        print("\n📥 ИНСТРУКЦИЯ ПО РУЧНОЙ ЗАГРУЗКЕ:")
        print("\n" + "-" * 80)
        print("ВАРИАНТ 1: Использование kagglehub (РЕКОМЕНДУЕТСЯ)")
        print("-" * 80)
        print("1. Установите библиотеку:")
        print("   pip install kagglehub")
        print("\n2. Перезапустите программу")
        print("   python main.py")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 2: Ручная загрузка с Kaggle")
        print("-" * 80)
        print("1. Перейдите по ссылке:")
        print(f"   {config.MULTICLASS_CLASSIFIER['dataset_url']}")
        print("\n2. Нажмите кнопку 'Download' (требуется регистрация)")
        print("\n3. Распакуйте архив и найдите файл:")
        print("   bodyPerformance.csv")
        print("\n4. Скопируйте файл в папку:")
        print(f"   {raw_file_path}")
        print("\n5. Перезапустите программу")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 3: Использование Kaggle API")
        print("-" * 80)
        print("1. Получите API токен на https://www.kaggle.com/settings")
        print("2. Установите: pip install kaggle")
        print("3. Разместите kaggle.json в ~/.kaggle/ (Linux/Mac) или C:\\Users\\<User>\\.kaggle\\ (Windows)")
        print("4. Перезапустите программу")
        print("\n" + "=" * 80)

        sys.exit(1)

    return df


def download_wine_quality_data():
    """
    Загрузка данных о качестве вина
    Если данные уже загружены - используем локальную копию
    """
    print("\n" + "=" * 80)
    print("ЗАГРУЗКА ДАННЫХ О КАЧЕСТВЕ ВИНА")
    print("=" * 80)

    raw_file_path = os.path.join(config.RAW_DATA_DIR, config.REGRESSOR['dataset_file'])

    if os.path.exists(raw_file_path):
        print(f"Данные уже загружены: {raw_file_path}")
        df = pd.read_csv(raw_file_path, sep=';')
        return df

    print("Попытка загрузки данных...")
    df = None

    # Метод 1: Использование ucimlrepo (рекомендуется для UCI ML Repository)
    if df is None:
        print("\n1. Попытка загрузки через ucimlrepo...")
        try:
            from ucimlrepo import fetch_ucirepo
            print("  Загрузка Wine Quality dataset (ID=186)...")
            wine_quality = fetch_ucirepo(id=186)

            # Получаем данные (features и target)
            X = wine_quality.data.features
            y = wine_quality.data.targets

            # Объединяем в один DataFrame
            df = pd.concat([X, y], axis=1)

            # Фильтруем только белое вино, если нужно
            if 'color' in df.columns:
                df = df[df['color'] == 'white'].drop('color', axis=1)

            # Сохраняем
            df.to_csv(raw_file_path, index=False, sep=';')
            print(f"  ✓ Данные успешно загружены через ucimlrepo")
            print(f"  Количество образцов: {len(df)}")
        except ImportError:
            print("  ✗ ucimlrepo не установлен. Установите: pip install ucimlrepo")
        except Exception as e:
            print(f"  ✗ Ошибка: {e}")

    # Метод 2: Прямая загрузка через URL
    if df is None:
        print("\n2. Попытка загрузки через прямые ссылки...")
        urls = [
            ("https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv", ';'),
            ("https://raw.githubusercontent.com/datasciencedojo/datasets/master/WineQuality-White.csv", ','),
        ]

        for url, sep in urls:
            df = try_download_from_url(url, raw_file_path, sep=sep)
            if df is not None and 'quality' in df.columns:
                break
            else:
                df = None

    # Если данные не удалось загрузить - выдаем инструкции
    if df is None:
        print("\n" + "=" * 80)
        print("❌ ОШИБКА: НЕ УДАЛОСЬ ЗАГРУЗИТЬ ДАННЫЕ О КАЧЕСТВЕ ВИНА")
        print("=" * 80)
        print("\n📥 ИНСТРУКЦИЯ ПО РУЧНОЙ ЗАГРУЗКЕ:")
        print("\n" + "-" * 80)
        print("ВАРИАНТ 1: Использование ucimlrepo (РЕКОМЕНДУЕТСЯ)")
        print("-" * 80)
        print("1. Установите библиотеку:")
        print("   pip install ucimlrepo")
        print("\n2. Перезапустите программу")
        print("   python main.py")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 2: Ручная загрузка с UCI ML Repository")
        print("-" * 80)
        print("1. Перейдите по ссылке:")
        print(f"   {config.REGRESSOR['dataset_url']}")
        print("\n2. Скачайте файл:")
        print("   winequality-white.csv")
        print("\n3. Скопируйте файл в папку:")
        print(f"   {raw_file_path}")
        print("\n4. Перезапустите программу")

        print("\n" + "-" * 80)
        print("ВАРИАНТ 3: Прямая загрузка")
        print("-" * 80)
        print("1. Скачайте файл по ссылке:")
        print("   https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-white.csv")
        print("\n2. Сохраните как:")
        print(f"   {raw_file_path}")
        print("\n3. Перезапустите программу")
        print("\n" + "=" * 80)

        sys.exit(1)

    return df


def preprocess_diabetes_data(df):
    """
    Предобработка данных о диабете
    - Преобразование целевой переменной в бинарную (0 - нет диабета, 1 - диабет/преддиабет)
    - Нормализация признаков
    - Разделение на обучающую, валидационную и тестовую выборки
    """
    print("\n" + "-" * 80)
    print("ПРЕДОБРАБОТКА ДАННЫХ О ДИАБЕТЕ")
    print("-" * 80)

    # Сохраняем информацию о данных
    info_file = os.path.join(config.REPORTS_DIR, 'diabetes_data_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("ИНФОРМАЦИЯ О НАБОРЕ ДАННЫХ: ДИАБЕТ\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Размер исходного датасета: {df.shape[0]} строк, {df.shape[1]} столбцов\n\n")
        f.write("Столбцы датасета:\n")
        f.write(str(df.columns.tolist()) + "\n\n")
        f.write("Первые 5 строк:\n")
        f.write(df.head().to_string() + "\n\n")
        f.write("Статистика:\n")
        f.write(df.describe().to_string() + "\n\n")
        f.write("Распределение целевой переменной:\n")
        f.write(df[config.BINARY_CLASSIFIER['target_column']].value_counts().to_string() + "\n\n")

    # Преобразование целевой переменной (0 - нет диабета, 1,2 - диабет/преддиабет)
    y = (df[config.BINARY_CLASSIFIER['target_column']] > 0).astype(int)
    X = df.drop(columns=[config.BINARY_CLASSIFIER['target_column']])

    print(f"Размер признаков: {X.shape}")
    print(f"Распределение классов:\n{y.value_counts()}")

    # Нормализация признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Разделение на обучающую, валидационную и тестовую выборки
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=config.VAL_SIZE / (config.TRAIN_SIZE + config.VAL_SIZE),
        random_state=config.RANDOM_STATE,
        stratify=y_temp
    )

    print(f"\nРазмеры выборок:")
    print(f"Обучающая: {X_train.shape[0]}")
    print(f"Валидационная: {X_val.shape[0]}")
    print(f"Тестовая: {X_test.shape[0]}")

    # Сохранение предобработанных данных
    data_dict = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': X.columns.tolist()
    }

    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'diabetes_processed.pkl')
    with open(processed_file, 'wb') as f:
        pickle.dump(data_dict, f)

    print(f"\nПредобработанные данные сохранены в: {processed_file}")
    print(f"Информация о данных сохранена в: {info_file}")

    return data_dict


def preprocess_body_performance_data(df):
    """
    Предобработка данных о физическом развитии
    - Кодирование категориальных признаков
    - Нормализация признаков
    - Разделение на обучающую, валидационную и тестовую выборки
    """
    print("\n" + "-" * 80)
    print("ПРЕДОБРАБОТКА ДАННЫХ О ФИЗИЧЕСКОМ РАЗВИТИИ")
    print("-" * 80)

    # Сохраняем информацию о данных
    info_file = os.path.join(config.REPORTS_DIR, 'body_performance_data_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("ИНФОРМАЦИЯ О НАБОРЕ ДАННЫХ: ФИЗИЧЕСКОЕ РАЗВИТИЕ\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Размер исходного датасета: {df.shape[0]} строк, {df.shape[1]} столбцов\n\n")
        f.write("Столбцы датасета:\n")
        f.write(str(df.columns.tolist()) + "\n\n")
        f.write("Первые 5 строк:\n")
        f.write(df.head().to_string() + "\n\n")
        f.write("Статистика:\n")
        f.write(df.describe().to_string() + "\n\n")
        f.write("Распределение целевой переменной:\n")
        f.write(df[config.MULTICLASS_CLASSIFIER['target_column']].value_counts().to_string() + "\n\n")

    # Обработка пропущенных значений
    df = df.dropna()

    # Кодирование категориальных признаков
    label_encoders = {}
    for column in df.select_dtypes(include=['object']).columns:
        if column != config.MULTICLASS_CLASSIFIER['target_column']:
            le = LabelEncoder()
            df[column] = le.fit_transform(df[column])
            label_encoders[column] = le

    # Кодирование целевой переменной
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(df[config.MULTICLASS_CLASSIFIER['target_column']])
    X = df.drop(columns=[config.MULTICLASS_CLASSIFIER['target_column']])

    print(f"Размер признаков: {X.shape}")
    print(f"Количество классов: {len(np.unique(y))}")
    print(f"Распределение классов:\n{pd.Series(y).value_counts()}")

    # Нормализация признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Разделение на обучающую, валидационную и тестовую выборки
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=config.VAL_SIZE / (config.TRAIN_SIZE + config.VAL_SIZE),
        random_state=config.RANDOM_STATE,
        stratify=y_temp
    )

    print(f"\nРазмеры выборок:")
    print(f"Обучающая: {X_train.shape[0]}")
    print(f"Валидационная: {X_val.shape[0]}")
    print(f"Тестовая: {X_test.shape[0]}")

    # Сохранение предобработанных данных
    data_dict = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'target_encoder': target_encoder,
        'label_encoders': label_encoders,
        'feature_names': X.columns.tolist(),
        'class_names': target_encoder.classes_
    }

    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'body_performance_processed.pkl')
    with open(processed_file, 'wb') as f:
        pickle.dump(data_dict, f)

    print(f"\nПредобработанные данные сохранены в: {processed_file}")
    print(f"Информация о данных сохранена в: {info_file}")

    return data_dict


def preprocess_wine_quality_data(df):
    """
    Предобработка данных о качестве вина
    - Нормализация признаков
    - Разделение на обучающую, валидационную и тестовую выборки
    """
    print("\n" + "-" * 80)
    print("ПРЕДОБРАБОТКА ДАННЫХ О КАЧЕСТВЕ ВИНА")
    print("-" * 80)

    # Сохраняем информацию о данных
    info_file = os.path.join(config.REPORTS_DIR, 'wine_quality_data_info.txt')
    with open(info_file, 'w', encoding='utf-8') as f:
        f.write("ИНФОРМАЦИЯ О НАБОРЕ ДАННЫХ: КАЧЕСТВО ВИНА\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"Размер исходного датасета: {df.shape[0]} строк, {df.shape[1]} столбцов\n\n")
        f.write("Столбцы датасета:\n")
        f.write(str(df.columns.tolist()) + "\n\n")
        f.write("Первые 5 строк:\n")
        f.write(df.head().to_string() + "\n\n")
        f.write("Статистика:\n")
        f.write(df.describe().to_string() + "\n\n")
        f.write("Распределение целевой переменной:\n")
        f.write(df[config.REGRESSOR['target_column']].value_counts().to_string() + "\n\n")

    # Обработка пропущенных значений
    df = df.dropna()

    y = df[config.REGRESSOR['target_column']].values
    X = df.drop(columns=[config.REGRESSOR['target_column']])

    print(f"Размер признаков: {X.shape}")
    print(f"Статистика целевой переменной:")
    print(f"  Минимум: {y.min()}")
    print(f"  Максимум: {y.max()}")
    print(f"  Среднее: {y.mean():.2f}")
    print(f"  Стандартное отклонение: {y.std():.2f}")

    # Нормализация признаков
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Разделение на обучающую, валидационную и тестовую выборки
    X_temp, X_test, y_temp, y_test = train_test_split(
        X_scaled, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp,
        test_size=config.VAL_SIZE / (config.TRAIN_SIZE + config.VAL_SIZE),
        random_state=config.RANDOM_STATE
    )

    print(f"\nРазмеры выборок:")
    print(f"Обучающая: {X_train.shape[0]}")
    print(f"Валидационная: {X_val.shape[0]}")
    print(f"Тестовая: {X_test.shape[0]}")

    # Сохранение предобработанных данных
    data_dict = {
        'X_train': X_train,
        'X_val': X_val,
        'X_test': X_test,
        'y_train': y_train,
        'y_val': y_val,
        'y_test': y_test,
        'scaler': scaler,
        'feature_names': X.columns.tolist()
    }

    processed_file = os.path.join(config.PROCESSED_DATA_DIR, 'wine_quality_processed.pkl')
    with open(processed_file, 'wb') as f:
        pickle.dump(data_dict, f)

    print(f"\nПредобработанные данные сохранены в: {processed_file}")
    print(f"Информация о данных сохранена в: {info_file}")

    return data_dict


def load_or_prepare_data():
    """
    Главная функция для загрузки и подготовки всех данных
    Если данные уже обработаны - загружает из файлов
    Иначе - загружает из интернета, обрабатывает и сохраняет
    """
    print("\n" + "=" * 80)
    print("НАЧАЛО ЗАГРУЗКИ И ПОДГОТОВКИ ДАННЫХ")
    print("=" * 80)

    # Проверяем наличие обработанных данных
    diabetes_processed = os.path.join(config.PROCESSED_DATA_DIR, 'diabetes_processed.pkl')
    body_processed = os.path.join(config.PROCESSED_DATA_DIR, 'body_performance_processed.pkl')
    wine_processed = os.path.join(config.PROCESSED_DATA_DIR, 'wine_quality_processed.pkl')

    datasets = {}

    # Данные о диабете
    if os.path.exists(diabetes_processed):
        print("\nЗагрузка обработанных данных о диабете из файла...")
        with open(diabetes_processed, 'rb') as f:
            datasets['diabetes'] = pickle.load(f)
        print(f"Данные о диабете загружены: {diabetes_processed}")
    else:
        print("\nОбработанные данные о диабете не найдены. Начинаем обработку...")
        df_diabetes = download_diabetes_data()
        datasets['diabetes'] = preprocess_diabetes_data(df_diabetes)

    # Данные о физическом развитии
    if os.path.exists(body_processed):
        print("\nЗагрузка обработанных данных о физическом развитии из файла...")
        with open(body_processed, 'rb') as f:
            datasets['body_performance'] = pickle.load(f)
        print(f"Данные о физическом развитии загружены: {body_processed}")
    else:
        print("\nОбработанные данные о физическом развитии не найдены. Начинаем обработку...")
        df_body = download_body_performance_data()
        datasets['body_performance'] = preprocess_body_performance_data(df_body)

    # Данные о качестве вина
    if os.path.exists(wine_processed):
        print("\nЗагрузка обработанных данных о качестве вина из файла...")
        with open(wine_processed, 'rb') as f:
            datasets['wine_quality'] = pickle.load(f)
        print(f"Данные о качестве вина загружены: {wine_processed}")
    else:
        print("\nОбработанные данные о качестве вина не найдены. Начинаем обработку...")
        df_wine = download_wine_quality_data()
        datasets['wine_quality'] = preprocess_wine_quality_data(df_wine)

    print("\n" + "=" * 80)
    print("ВСЕ ДАННЫЕ УСПЕШНО ЗАГРУЖЕНЫ И ПОДГОТОВЛЕНЫ")
    print("=" * 80 + "\n")

    return datasets


if __name__ == '__main__':
    # Тестирование модуля
    datasets = load_or_prepare_data()
    print("\nТестирование завершено успешно!")
