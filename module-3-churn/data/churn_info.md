# Описание датасета «Telco Customer Churn»

## Общая информация

- **Название:** Telco Customer Churn (IBM Sample Data Sets)
- **Источник:** [Kaggle Dataset — Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) / [IBM GitHub](https://github.com/IBM/telco-customer-churn-on-icp4d)
- **Предметная область:** Телекоммуникационная компания (прогнозирование оттока абонентов).
- **Тип задачи:** Бинарная классификация (обучение с учителем).
- **Целевая переменная:** `Churn` (`No` / `0` — клиент остался, `Yes` / `1` — клиент ушёл в последний месяц).

## Структура файла

| Параметр | Значение |
|----------|----------|
| Файл | `telco_churn.csv` |
| Всего записей | 7 043 |
| Всего столбцов | 21 (`customerID` + 19 признаков + `Churn`) |
| Числовые признаки | 3 (`tenure`, `MonthlyCharges`, `TotalCharges` после приведения к `float` + бинарный `SeniorCitizen`) |
| Категориальные признаки | 16 (включая `TotalCharges` в сыром виде `object` из-за пробелов) |

## Распределение классов (`Churn`)

- **`No` (0 — клиент остался):** 5 174 клиентов (**73.46%**)
- **`Yes` (1 — клиент ушёл):** 1 869 клиентов (**26.54%**)

Присутствует **умеренный дисбаланс классов (~73.5% / 26.5%)**. В обучении обязательно используются стратификация (`stratify=y`), взвешивание классов (`class_weight='balanced'`, `scale_pos_weight`, `auto_class_weights='Balanced'`) и метрики **ROC-AUC**, **F1-score**, **Precision**, **Recall**.

## Подробное описание всех 21 столбца

| № | Столбец | Группа | Исходный тип | Описание | Пропуски |
|---|---------|--------|--------------|----------|----------|
| 1 | `customerID` | ID | `object` | Уникальный идентификатор клиента | 0% |
| 2 | `gender` | Демография | `object` | Пол клиента (`Male` / `Female`) | 0% |
| 3 | `SeniorCitizen` | Демография | `int64` | Пенсионер (`0` — нет, `1` — да) | 0% |
| 4 | `Partner` | Демография | `object` | Наличие партнёра (`Yes` / `No`) | 0% |
| 5 | `Dependents` | Демография | `object` | Наличие иждивенцев (`Yes` / `No`) | 0% |
| 6 | `tenure` | Аккаунт | `int64` | Стаж обслуживания в компании (месяцев, 0–72) | 0% |
| 7 | `PhoneService` | Услуги | `object` | Подключена ли телефонная связь | 0% |
| 8 | `MultipleLines` | Услуги | `object` | Несколько телефонных линий | 0% |
| 9 | `InternetService` | Услуги | `object` | Тип интернета (`DSL`, `Fiber optic`, `No`) | 0% |
| 10 | `OnlineSecurity` | Услуги | `object` | Услуга онлайн-безопасности | 0% |
| 11 | `OnlineBackup` | Услуги | `object` | Облачное резервное копирование | 0% |
| 12 | `DeviceProtection` | Услуги | `object` | Защита устройств | 0% |
| 13 | `TechSupport` | Услуги | `object` | Техническая поддержка | 0% |
| 14 | `StreamingTV` | Услуги | `object` | Стриминг ТВ | 0% |
| 15 | `StreamingMovies` | Услуги | `object` | Стриминг фильмов | 0% |
| 16 | `Contract` | Аккаунт | `object` | Тип контракта (`Month-to-month`, `One year`, `Two year`) | 0% |
| 17 | `PaperlessBilling` | Аккаунт | `object` | Электронный биллинг (`Yes` / `No`) | 0% |
| 18 | `PaymentMethod` | Аккаунт | `object` | Способ оплаты (4 категории) | 0% |
| 19 | `MonthlyCharges` | Аккаунт | `float64` | Ежемесячный платёж ($) | 0% |
| 20 | `TotalCharges` | Аккаунт | `object` → `float64` | Общая сумма платежей ($) | **11 скрытых пропусков (0.16%, пробелы при `tenure=0`)** |
| 21 | `Churn` | Целевая | `object` → `int` | Отток клиента (`Yes`=1 / `No`=0) | 0% |

## Особенности предобработки

1. `TotalCharges` содержит 11 пустых строк (`" "`) для новых клиентов с `tenure == 0` — преобразуется через `pd.to_numeric(..., errors='coerce')` и заполняется медианой.
2. Feature Engineering: `TenureYears`, `AvgMonthlyCharge`, `IsNewClient`, `HasMultipleServices`.
3. Категориальные признаки кодируются `LabelEncoder` с сохранением словаря кодировщиков (`label_encoders.pkl`) для воспроизводимого инференса.
