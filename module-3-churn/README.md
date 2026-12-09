# 📉 Module 3 — Customer Churn: Ансамблевые методы

**Автор:** Основина Екатерина Алексеевна, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/RinaOsn/ml-course-osnovina](https://github.com/RinaOsn/ml-course-osnovina)

---

## 🎯 Описание проекта

Полный цикл моделирования оттока клиентов на датасете **Telco Customer Churn** (7 043 клиента, 19 исходных признаков → 23 после Feature Engineering): разведочный анализ (EDA), обработка скрытых пропусков в `TotalCharges`, генерация поведенческих признаков (`TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`), обучение и сравнение 4 ансамблевых алгоритмов (`Random Forest`, `XGBoost`, `LightGBM`, `CatBoost`), бонусный `StackingClassifier` + оптимизация порога, байесовский тюнинг гиперпараметров в **Optuna** (35 trials, 5-fold `StratifiedKFold`) и глобальная/локальная интерпретация модели через **SHAP**.

## 📊 Результаты моделей (тестовая выборка, 20%, `stratify=y`)

| Модель | Accuracy | Precision | Recall | F1-score | ROC-AUC | Время обучения |
|--------|----------|-----------|--------|----------|---------|----------------|
| Random Forest | 0.7622 | 0.5373 | 0.7513 | 0.6265 | 0.8383 | ~0.38 сек |
| XGBoost | 0.7630 | 0.5417 | 0.6952 | 0.6089 | 0.8278 | ~0.27 сек |
| LightGBM (baseline) | 0.7601 | 0.5344 | 0.7487 | 0.6236 | 0.8379 | **~0.13 сек** |
| CatBoost | 0.7559 | 0.5279 | 0.7594 | 0.6228 | 0.8381 | ~0.79 сек |
| **LightGBM (Optuna, 35 trials)** | 0.7445 | 0.5118 | **0.8102** | **0.6273** | **0.8492** | ~0.33 сек |
| **Stacking (4 ансамбля, бонус)** | **0.8055** | **0.6506** | 0.5775 | 0.6119 | 0.8480 | ~5.7 сек |

- **Лучшая модель по ROC-AUC и Recall:** `LightGBM (Optuna)` — **ROC-AUC = 0.8492** (прирост **+1.13 п.п.** к baseline на тесте и **+1.03 п.п.** на 5-fold CV: `0.8399 → 0.8501`), **Recall = 0.8102** (выявляет 81% реально уходящих клиентов). При оптимизации порога до `0.60` метрика **F1** достигает **0.6423**.
- **Лучшая модель по Accuracy и Precision:** бонусный `StackingClassifier` (**Accuracy = 0.8055**, **Precision = 0.6506**, **ROC-AUC = 0.8480**).

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/RinaOsn/ml-course-osnovina/main/module-3-churn"

# Загрузка лучшей модели (LightGBM Optuna) и списка признаков
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-3-churn/
├── README.md                    # Описание и результаты Модуля 3
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── telco_churn.csv          # Датасет Telco Customer Churn (7043 × 21)
│   └── churn_info.md            # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (LightGBM Optuna)
│   ├── rf_model.pkl             # Random Forest
│   ├── xgb_model.pkl            # XGBoost
│   ├── lgbm_model.pkl           # LightGBM (baseline)
│   ├── cat_model.pkl            # CatBoost
│   ├── stacking_model.pkl       # StackingClassifier (бонус)
│   ├── scaler.pkl               # StandardScaler
│   ├── label_encoders.pkl       # Словарь LabelEncoder для категориальных признаков
│   ├── feature_cols.json        # 23 признака в строгом порядке
│   └── metrics.json             # Метрики всех моделей и параметры Optuna
└── examples/
    ├── eda_plots.png            # Сетка 2x3 графиков EDA
    ├── roc_curves.png           # Сравнение ROC-кривых ансамблей
    ├── feature_importance.png   # Важность признаков (RF vs LightGBM)
    ├── shap_summary.png         # Глобальный SHAP Summary plot
    └── shap_waterfall.png       # Локальный SHAP Waterfall plot для клиента с макс. риском
```
