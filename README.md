# Home Credit Default Risk — Кредитный скоринг

Модель оценивает вероятность дефолта клиента и помогает банку принимать решения по выдаче кредитов.

**Ключевые результаты:**
- **Gini = 0.576** (AUC = 0.788) — финальная модель
- **395 признаков** из 7 таблиц после Feature Engineering
- **A/B тест:** +66 млн руб. прибыли на 100 000 клиентов, ROI = +380%

---

## Бизнес-задача

Банк выдаёт потребительские кредиты. Часть клиентов не возвращает деньги (дефолт). Нужна модель которая:

1. Оценивает **вероятность дефолта** каждого клиента (0–1)
2. Позволяет **отсеивать высокорисковых** заявителей до выдачи кредита
3. Помогает **оптимизировать маркетинг** — звонить тем, кто с большей вероятностью станет хорошим клиентом

**Метрики:** AUC (Area Under ROC Curve) и Gini (= 2×AUC − 1) — стандарт банковской отрасли.

---

## Данные

Источник: [Kaggle — Home Credit Default Risk](https://www.kaggle.com/c/home-credit-default-risk)

| Таблица | Записей | Описание |
|---------|---------|----------|
| `application_train.csv` | 307 507 | Основная — заявки клиентов, **TARGET** |
| `bureau.csv` | 1 716 428 | Кредитная история в других банках |
| `bureau_balance.csv` | 27 299 925 | Ежемесячные балансы кредитов из bureau |
| `previous_application.csv` | 1 670 214 | Прошлые заявки в Home Credit |
| `installments_payments.csv` | 13 605 401 | История платежей по кредитам |
| `POS_CASH_balance.csv` | 10 001 358 | Балансы POS-кредитов и кэша |
| `credit_card_balance.csv` | 3 840 312 | Балансы кредитных карт |

**Дисбаланс классов:** 91.9% хороших / 8.1% дефолтных (1:11).

---

## Архитектура решения

```
application_train.csv ─────┐
bureau.csv ─────────────────┤
bureau_balance.csv ─────────┤
previous_application.csv ───┼──→ Feature Engineering ──→ LightGBM (5-fold CV)
installments_payments.csv ──┤         (395 признаков)     CatBoost
POS_CASH_balance.csv ───────┤                              │
credit_card_balance.csv ────┘                         Weighted Blend
                                                           │
                                                      Gini = 0.576
```

---

## Результаты

| Шаг | Модель | AUC | Gini | Что добавлено |
|-----|--------|-----|------|---------------|
| 1 | Logistic Regression | 0.698 | 0.396 | Baseline |
| 2 | XGBoost | 0.764 | 0.529 | Деревья + дисбаланс |
| 3 | LightGBM + FE | 0.764 | 0.528 | Feature Engineering |
| 4 | + bureau.csv | 0.774 | 0.547 | Кредитная история |
| 5 | + prev + installments | 0.785 | 0.569 | История заявок/платежей |
| 6 | + POS + credit_card | 0.786 | 0.571 | Все 7 таблиц |
| 7 | + тренды + bureau time | 0.788 | 0.576 | Временные признаки |
| 8 | + Blend LGBM/CatBoost | 0.788 | 0.576 | Блендинг алгоритмов |

**Вывод:** подключение внешних таблиц дало +0.022 AUC — в 4 раза больше чем смена алгоритма.

---

## Структура проекта

```
├── notebooks/
│   ├── 01_EDA.ipynb                  # Разведочный анализ данных
│   ├── 02_Hypothesis_Testing.ipynb   # Проверка статистических гипотез
│   ├── 03_Scoring_Model.ipynb        # Базовая модель (LogReg + XGBoost)
│   ├── 04_AB_Test.ipynb              # A/B тест скоринговой модели
│   └── 05_Advanced_Model.ipynb       # LightGBM + CatBoost + Optuna
├── data/
│   └── raw/                          # Исходные CSV (не в репозитории)
├── reports/
│   └── figures/                      # Графики и визуализации
├── requirements.txt
└── README.md
```

---

## Стек технологий

| Категория | Технологии |
|-----------|------------|
| **ML** | LightGBM, XGBoost, CatBoost, Scikit-learn |
| **Данные** | Pandas, NumPy |
| **Визуализация** | Matplotlib, Seaborn, Plotly |
| **Интерпретируемость** | SHAP |
| **Статистика** | SciPy (Chi-square, t-test, Mann-Whitney), Bootstrap CI |
| **Оптимизация** | Optuna (TPE Sampler, 30 trials) |
| **Ансамбли** | Weighted Blending (LGBM + CatBoost), Stacking |

---

## Как запустить

```bash
# 1. Клонировать репозиторий
git clone https://github.com/ArtemBerdnikov3234/Home-Credit-Default-Risk.git
cd Home-Credit-Default-Risk

# 2. Установить зависимости
pip install -r requirements.txt

# 3. Скачать данные с Kaggle
# https://www.kaggle.com/c/home-credit-default-risk/data
# Положить CSV файлы в data/raw/

# 4. Запустить ноутбуки последовательно
jupyter notebook notebooks/
```

---

## Ключевые выводы

**По данным:**
- Самые сильные предикторы — внешние кредитные скоринги (`EXT_SOURCE_1/2/3`)
- Молодые клиенты (20–30 лет) дефолтируют в 2 раза чаще пожилых
- Поведенческие признаки (история просрочек) дают значительный прирост

**По методологии:**
- Feature Engineering важнее выбора алгоритма
- 5-fold StratifiedKFold — стабильная оценка без утечки данных
- Все гипотезы подтверждены: p-value < 0.001

**По бизнесу:**
- Модель с Gini 0.57 сокращает затраты на привлечение на 38%
- ROI внедрения скоринга — сотни процентов
- A/B тест: +66 млн руб. при масштабе 100 000 клиентов
