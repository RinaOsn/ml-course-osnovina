# 🏠 Module 2 — House Prices: Предобработка данных и регрессия

**Автор:** Основина Екатерина Алексеевна, группа АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Дата обучения и сдачи:** 2026-12-09  
**Репозиторий:** [https://github.com/RinaOsn/ml-course-osnovina](https://github.com/RinaOsn/ml-course-osnovina)

---

## 🎯 Описание проекта

Полный цикл ML-проекта для задачи регрессии на датасете **House Prices — Advanced Regression Techniques** (Ames Housing Dataset, 1 460 домов, 79 признаков): разведочный анализ (EDA), обработка трёх типов пропусков (MNAR / MAR / MCAR), выявление и удаление аномальных выбросов, логарифмирование целевой переменной (`np.log1p`), Feature Engineering (16 новых признаков), кодирование порядковых и номинальных категорий, подбор гиперпараметров (`KFold` + `GridSearchCV`), регуляризованные линейные модели (`Linear Regression`, `Ridge`, `Lasso`, `ElasticNet`), бонусные модели (`XGBoost`, `StackingRegressor`), диагностика остатков, интерпретация коэффициентов и функция `predict_price()`.

## 📊 Результаты моделей (тестовая выборка, 20%)

| Модель | RMSE (log) | MAE (log) | R² (log) | RMSE ($) | MAE ($) | R² ($) |
|--------|------------|-----------|----------|----------|---------|--------|
| Linear Regression (OLS) | 0.1321 | 0.0922 | 0.8964 | \$22 478 | \$15 680 | 0.9085 |
| Ridge (`alpha=300.0`, GridSearchCV) | 0.1320 | 0.0896 | 0.8967 | \$22 080 | \$15 381 | 0.9117 |
| **Lasso (`alpha=0.003`, GridSearchCV)** | **0.1221** | **0.0834** | **0.9116** | **\$19 879** | \$14 138 | **0.9285** |
| ElasticNet (`alpha=0.01`, `l1_ratio=0.3`) | 0.1224 | 0.0834 | 0.9112 | \$19 880 | \$14 115 | 0.9284 |
| XGBoost Regressor *(бонус)* | 0.1237 | 0.0822 | 0.9092 | \$20 187 | \$14 263 | 0.9262 |
| **Stacking (Ridge+Lasso+ENet+XGB)** *(бонус)* | **0.1195** | **0.0797** | **0.9153** | **\$19 261** | **\$13 593** | **0.9328** |

- **Лучшая линейная модель:** `Lasso` (**R² (log) = 0.9116**, **R² ($) = 0.9285**, **RMSE = \$19 879**), автоматически обнулила **127 из 220** малоинформативных признаков.
- **Лучшая модель в целом:** `StackingRegressor` (**R² (log) = 0.9153**, **R² ($) = 0.9328**, **RMSE = \$19 261**, **MAE = \$13 593**).

## 🚀 Быстрый старт (загрузка модели из репозитория)

```python
import joblib
import requests
from io import BytesIO

BASE_URL = "https://raw.githubusercontent.com/RinaOsn/ml-course-osnovina/main/module-2-house-prices"

# Загрузка лучшей линейной модели (Lasso), ансамбля (best_model), scaler и списка признаков
lasso_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/lasso_model.pkl").content))
best_model = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/best_model.pkl").content))
scaler = joblib.load(BytesIO(requests.get(f"{BASE_URL}/models/scaler.pkl").content))
feature_cols = requests.get(f"{BASE_URL}/models/feature_cols.json").json()
```

## 📁 Структура модуля

```text
module-2-house-prices/
├── README.md                    # Описание и результаты Модуля 2
├── notebook.ipynb               # Полный отчёт (14 разделов)
├── requirements.txt             # Зависимости модуля
├── data/
│   ├── train.csv                # Обучающая выборка (1460 × 81)
│   ├── test.csv                 # Тестовая выборка (1459 × 80)
│   └── house_prices_info.md     # Подробное описание датасета
├── models/
│   ├── best_model.pkl           # Лучшая модель (StackingRegressor)
│   ├── lr_model.pkl             # Linear Regression (OLS)
│   ├── ridge_model.pkl          # Ridge (GridSearchCV)
│   ├── lasso_model.pkl          # Lasso (GridSearchCV)
│   ├── enet_model.pkl           # ElasticNet (GridSearchCV)
│   ├── xgb_model.pkl            # XGBoost Regressor
│   ├── scaler.pkl               # StandardScaler
│   ├── feature_cols.json        # 220 признаков в строгом порядке
│   └── metrics.json             # Метрики всех моделей
└── examples/
    ├── eda_plots.png            # Сетка 2x3 графиков EDA
    ├── predictions_scatter.png  # Реальные vs Предсказанные цены
    └── residuals.png            # Диагностика остатков и QQ-plot
```
