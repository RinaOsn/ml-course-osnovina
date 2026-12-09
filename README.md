# 🎓 ML Course — Портфолио проектов

**Студент:** Основина Екатерина Алексеевна  
**Группа:** АСОиУбз-23-2  
**Преподаватель:** Спирин Игорь Сергеевич  
**Дисциплина:** Машинное обучение и искусственный интеллект  
**Учебный год:** 2026/2027  
**Репозиторий:** [https://github.com/RinaOsn/ml-course-osnovina](https://github.com/RinaOsn/ml-course-osnovina)

---

## 📚 Модули курса

| # | Модуль | Тема | Статус | Ссылка |
|---|--------|------|--------|--------|
| 1 | `module-1-titanic` | EDA + бинарная классификация | ✅ Готово | [Открыть](./module-1-titanic/) · [Ноутбук](./module-1-titanic/notebook.ipynb) |
| 2 | `module-2-house-prices` | Предобработка + регрессия | ✅ Готово | [Открыть](./module-2-house-prices/) · [Ноутбук](./module-2-house-prices/notebook.ipynb) |
| 3 | `module-3-churn` | Ансамблевые методы (Optuna + SHAP) | ✅ Готово | [Открыть](./module-3-churn/) · [Ноутбук](./module-3-churn/notebook.ipynb) |
| 4 | `module-4-features` | Инженерия признаков | ⏳ Ожидается | — |
| 5 | `module-5-timeseries` | Временные ряды | ⏳ Ожидается | — |
| 6 | `module-6-neural` | Нейросетевые архитектуры | ⏳ Ожидается | — |
| 7 | `module-7-mlops` | MLOps и деплой | ⏳ Ожидается | — |

---

## 📊 Сводная таблица результатов

| Модуль | Датасет | Лучшая модель | Основная метрика | Доп. метрики / бонусы | Дата сдачи |
|--------|---------|---------------|------------------|-----------------------|------------|
| **1** | Titanic | Logistic Regression (`C=1.0`, L2) | **ROC-AUC = 0.8486** | Accuracy = 0.8045, F1 = 0.7287 · Бонус: Random Forest (`GridSearchCV`, Acc = 0.8101), XGBoost | 2026-12-09 |
| **2** | House Prices | Stacking (`Ridge+Lasso+ENet+XGB`) / Lasso (`α=0.003`) | **R² (log) = 0.9153** (Lasso: **0.9116**) | R² ($) = 0.9328, RMSE = \$19 261, MAE = \$13 593 · Lasso отобрал 93 из 220 признаков | 2026-12-09 |
| **3** | Telco Customer Churn | LightGBM (`Optuna`, 35 trials) | **ROC-AUC = 0.8492** (CV: **0.8501**) | Recall = 0.8102, F1 = 0.6273 (0.6423 при пороге 0.60) · Бонус: Stacking (Acc = 0.8055) + SHAP | 2026-12-09 |

---

## 📁 Структура репозитория

```text
ml-course-osnovina/
├── README.md                      # Общее описание курса и сводка результатов
├── .gitignore                     # Исключения служебных файлов
├── module-1-titanic/              # Модуль 1: EDA и бинарная классификация
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, titanic_info.md
│   ├── models/                    # .pkl модели, scaler, le_sex, feature_cols.json, metrics.json
│   └── examples/                  # eda_plots.png, roc_curves.png, confusion_matrices.png
├── module-2-house-prices/         # Модуль 2: Предобработка и регрессия
│   ├── README.md
│   ├── notebook.ipynb
│   ├── requirements.txt
│   ├── data/                      # train.csv, test.csv, house_prices_info.md
│   ├── models/                    # best_model, lr, ridge, lasso, enet, xgb, scaler, json
│   └── examples/                  # eda_plots.png, predictions_scatter.png, residuals.png
└── module-3-churn/                # Модуль 3: Ансамблевые методы, Optuna и SHAP
    ├── README.md
    ├── notebook.ipynb
    ├── requirements.txt
    ├── data/                      # telco_churn.csv, churn_info.md
    ├── models/                    # best_model, rf, xgb, lgbm, cat, stacking, scaler, encoders, json
    └── examples/                  # eda_plots.png, roc_curves.png, feature_importance.png, shap_*.png
```
