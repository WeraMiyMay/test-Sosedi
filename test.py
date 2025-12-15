import pandas as pd
import numpy as np
import lightgbm as lgb
from datetime import timedelta

# настройки вывода pandas
# нужны, чтобы в консоли данные не обрезались

pd.set_option("display.max_rows", None)
pd.set_option("display.max_columns", None)
pd.set_option("display.width", None)
pd.set_option("display.max_colwidth", None)
pd.set_option("display.float_format", "{:.2f}".format)

# загрузка исходных данных из Excel

FILE = "Печень_трески_прогноз_акции.xlsx"
PRODUCT_CODE = 741656  # код товара (sku), по которому строится прогноз

# продажи и остатки по дням и магазинам
df_sales = pd.read_excel(FILE, sheet_name="Остатки++продажи 24г")

# таблица с периодами проведения акций
df_promos = pd.read_excel(FILE, sheet_name="акции")

# таблица с ценами и периодами их действия
df_prices = pd.read_excel(FILE, sheet_name="цены", header=1)

# подготовка и преобразование дат
# без этого нельзя корректно сравнивать даты между собой

df_sales["Дата"] = pd.to_datetime(df_sales["Дата"])

df_prices["Дата/время c"] = pd.to_datetime(
    df_prices["Дата/время c"], dayfirst=True
)
df_prices["Дата/время по"] = pd.to_datetime(
    df_prices["Дата/время по"], dayfirst=True
)

# из текстового поля "Акция" извлекаем даты начала и конца акции
df_promos["Дата_начала"] = pd.to_datetime(
    df_promos["Акция"].str.extract(r'(\d{2}\.\d{2}\.\d{4})')[0],
    dayfirst=True
)
df_promos["Дата_конца"] = pd.to_datetime(
    df_promos["Акция"].str.extract(r'-(\d{2}\.\d{2}\.\d{4})')[0],
    dayfirst=True
)

# фильтрация по нужному товару
df = df_sales[df_sales["Код товара"] == PRODUCT_CODE].copy()

# переименовываем колонку, чтобы дальше было проще работать
df = df.rename(columns={"ТО (в количестве)": "Продажи"})

# сортировка обязательна для корректного расчёта лагов
df = df.sort_values(["Код магазина", "Дата"])

# добавление цены на каждый день
# цена выбирается по интервалу её действия

def get_price(date):
    """Возвращает цену, действующую на указанную дату"""
    row = df_prices[
        (df_prices["Дата/время c"] <= date) &
        (df_prices["Дата/время по"] >= date)
    ]
    return row["Цена"].iloc[0] if len(row) else np.nan

df["Цена"] = df["Дата"].apply(get_price)

# удаляем строки, где цену определить не удалось
df = df.dropna(subset=["Цена"])

# признак акции
# показывает, попадает ли дата в любой акционный период

def is_promo(date):
    """Возвращает 1, если дата попадает в период акции"""
    return int(
        ((df_promos["Дата_начала"] <= date) &
         (df_promos["Дата_конца"] >= date)).any()
    )

df["Акция"] = df["Дата"].apply(is_promo)

# календарные признаки
# помогают модели учитывать недельную сезонность

df["ДеньНед"] = df["Дата"].dt.weekday      # 0 — понедельник
df["Неделя"] = df["Дата"].dt.isocalendar().week.astype(int)

# лаговые признаки
# используются только прошлые продажи

df["ЛАГ_7д"] = (
    df.groupby("Код магазина")["Продажи"]
      .transform(lambda x: x.shift(1).rolling(7, min_periods=7).sum())
)

df["ЛАГ_14д"] = (
    df.groupby("Код магазина")["Продажи"]
      .transform(lambda x: x.shift(1).rolling(14, min_periods=14).sum())
)

# целевая переменная
# продажи следующих 7 дней
df["TARGET_7д"] = (
    df.groupby("Код магазина")["Продажи"]
      .transform(lambda x: x.shift(-1).rolling(7, min_periods=7).sum())
)

# подготовка датасета для обучения
FEATURES = [
    "Цена",
    "Акция",
    "ДеньНед",
    "Неделя",
    "ЛАГ_7д",
    "ЛАГ_14д"
]

df_train = df.dropna(subset=FEATURES + ["TARGET_7д"])

X = df_train[FEATURES]
y = df_train["TARGET_7д"]

# обучение модели LightGBM
model = lgb.LGBMRegressor(
    objective="tweedie",
    tweedie_variance_power=1.3,
    n_estimators=600,
    learning_rate=0.04,
    num_leaves=64,
    min_data_in_leaf=30,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbosity=-1
)

model.fit(X, y)

# вывод важности признаков
print("\nFeature importance:")
print(
    pd.Series(model.feature_importances_, index=FEATURES)
      .sort_values(ascending=False)
)

# прогноз продаж на 14 дней акции
# прогноз считается последовательно по неделям

def forecast_2week_promo(start_date, promo_price):
    result = []

    for shop in df["Код магазина"].unique():
        # последняя историческая точка по магазину
        hist = (
            df[df["Код магазина"] == shop]
            .sort_values("Дата")
            .iloc[-1]
        )

        # признаки для первой недели акции
        row = {
            "Цена": promo_price,
            "Акция": 1,
            "ДеньНед": start_date.weekday(),
            "Неделя": start_date.isocalendar().week,
            "ЛАГ_7д": hist["ЛАГ_7д"],
            "ЛАГ_14д": hist["ЛАГ_14д"]
        }

        week1 = max(model.predict(pd.DataFrame([row]))[0], 0)

        # обновление лагов для второй недели
        row["ЛАГ_14д"] = row["ЛАГ_7д"]
        row["ЛАГ_7д"] = week1
        row["Неделя"] += 1

        week2 = max(model.predict(pd.DataFrame([row]))[0], 0)

        result.append({
            "Код магазина": shop,
            "Итого_14д": round(week1 + week2, 1)
        })

    return pd.DataFrame(result)

# запуск прогноза

PROMO_START = pd.to_datetime("2025-02-01")
PROMO_PRICE = 10.99

forecast = forecast_2week_promo(PROMO_START, PROMO_PRICE)

forecast = forecast.sort_values(
    by="Итого_14д",
    ascending=False
)

print("\n--- Прогноз по магазинам (итого за 14 дней) ---")
print(forecast.to_string(index=False))

print("\n--- Потребность РЦ на 14 дней ---")
print(int(round(forecast["Итого_14д"].sum())))

# сохранение результата в Excel

forecast.to_excel(
    "Прогноз_акции_14д_итог.xlsx",
    index=False
)
