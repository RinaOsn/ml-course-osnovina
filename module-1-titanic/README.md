# 🚢 Module 1 — Titanic: EDA и бинарная классификация

**Автор:** Основина Екатерина Алексеевна, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/RinaOsn/ml-course-osnovina](https://github.com/RinaOsn/ml-course-osnovina)

---

## 🎯 Описание проекта

Полный цикл ML-проекта по задаче бинарной классификации на классическом датасете **Titanic — Machine Learning from Disaster**: разведочный анализ данных (EDA), обработка пропусков, Feature Engineering, кодирование и масштабирование признаков, обучение базовых и бонусных моделей, оценка качества, интерпретация результатов, функция предсказания `predict_passenger()` и сериализация моделей для быстрого инференса из репозитория.

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|--------|----------|-----------|--------|----------|---------|
| **Logistic Regression (L2, C=1.0)** | 0.8045 | 0.7833 | **0.6812** | **0.7287** | **0.8486** |
| Decision Tree (`max_depth=5`) | 0.7821 | 0.7419 | 0.6667 | 0.7023 | 0.8132 |
| **Random Forest (GridSearchCV, бонус)** | **0.8101** | **0.8302** | 0.6377 | 0.7213 | 0.8475 |
| XGBoost (бонус) | 0.7933 | 0.7759 | 0.6522 | 0.7087 | 0.8434 |

- **Лучшая модель по ROC-AUC и F1:** `Logistic Regression` (**ROC-AUC = 0.8486**, **F1 = 0.7287**).
- **Лучшая модель по Accuracy и Precision:** `Random Forest (GridSearchCV)` (**Accuracy = 0.8101**, **CV ROC-AUC = 0.8811**).
- **Время обучения:** Logistic Regression ~0.005 сек, Decision Tree ~0.003 сек, XGBoost ~0.16 сек, Random Forest (GridSearchCV, 5-fold) ~10 сек.

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/RinaOsn/ml-course-osnovina/main/module-1-titanic"

# Загрузка обученной модели, scaler, кодировщика пола и списка признаков
lr_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lr_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
le_sex = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/le_sex.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-1-titanic/
├── README.md                  # Описание и результаты Модуля 1
├── notebook.ipynb             # Полный отчёт (14 разделов)
├── requirements.txt           # Зависимости модуля
├── data/
│   ├── train.csv              # Обучающая выборка (891 строка)
│   ├── test.csv               # Тестовая выборка (418 строк)
│   └── titanic_info.md        # Подробное описание датасета
├── models/
│   ├── lr_model.pkl           # Logistic Regression
│   ├── dt_model.pkl           # Decision Tree
│   ├── rf_model.pkl           # Random Forest (GridSearchCV)
│   ├── xgb_model.pkl          # XGBoost
│   ├── scaler.pkl             # StandardScaler
│   ├── le_sex.pkl             # LabelEncoder для Sex
│   ├── feature_cols.json      # Список признаков в строгом порядке
│   └── metrics.json           # Метрики всех моделей
└── examples/
    ├── eda_plots.png          # Сетка 2x3 графиков EDA
    ├── confusion_matrices.png # Матрицы ошибок моделей
    └── roc_curves.png         # Сравнение ROC-кривых
```
