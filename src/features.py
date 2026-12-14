from typing import Dict, List, Tuple
import numpy as np
import pandas as pd


def load_sales_chunked(csv_path: str, chunksize: int = 50_000) -> pd.DataFrame:
    """Пакетная загрузка CSV с приведением типов для экономии памяти."""
    dtypes = {
        "store_id": "category",
        "product_id": "category",
        "category": "category",
        "price": "float32",
        "discount": "float32",
        "inventory_start": "int32",
        "units_sold": "int32",
    }
    chunks = []
    for chunk in pd.read_csv(
        csv_path,
        dtype=dtypes,
        parse_dates=["date"],
        chunksize=chunksize,
    ):
        chunks.append(chunk)
    df = pd.concat(chunks, ignore_index=True)
    for col in ["store_id", "product_id", "category"]:
        df[col] = df[col].astype("category")
    return df


def restore_calendar_grid(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """
    Восстанавливает непрерывную ежедневную сетку (store_id, product_id, date).
    Возвращает очищенный DataFrame и статистику по найденным пропускам дат.
    """
    raw_rows = len(df)
    min_date, max_date = df["date"].min(), df["date"].max()
    all_dates = pd.date_range(min_date, max_date, freq="D")

    pairs = df[["store_id", "product_id", "category"]].drop_duplicates()
    grid = (
        pairs.assign(_key=1)
        .merge(pd.DataFrame({"date": all_dates, "_key": 1}), on="_key")
        .drop(columns="_key")
    )

    merged = grid.merge(
        df,
        on=["store_id", "product_id", "category", "date"],
        how="left",
    ).sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

    missing_mask = merged["units_sold"].isna()
    missing_count = int(missing_mask.sum())
    merged["is_missing_date"] = missing_mask.astype(np.int8)

    # Пропуски продаж заполняем 0, цены и остатки — последним известным значением внутри SKU
    merged["units_sold"] = merged["units_sold"].fillna(0).astype(np.int32)
    merged["discount"] = merged["discount"].fillna(0.0).astype(np.float32)

    grp = merged.groupby(["store_id", "product_id"], observed=True)
    merged["price"] = grp["price"].ffill().bfill().astype(np.float32)
    merged["inventory_start"] = grp["inventory_start"].ffill().bfill().astype(np.int32)

    stats = {
        "raw_rows": raw_rows,
        "full_grid_rows": len(merged),
        "missing_dates_filled": missing_count,
        "missing_dates_pct": round(100.0 * missing_count / len(merged), 2),
    }
    return merged, stats


def build_features(df: pd.DataFrame, horizon: int = 7) -> Tuple[pd.DataFrame, List[str]]:
    """
    Генерирует календарные, ценовые, остаточные и лаговые признаки
    строго без утечки будущего для горизонта прогноза `horizon` дней.
    """
    data = df.sort_values(["store_id", "product_id", "date"]).copy()

    # Календарные признаки (известны на целевую дату t заранее)
    dow = data["date"].dt.dayofweek
    month = data["date"].dt.month
    doy = data["date"].dt.dayofyear

    data["dayofweek"] = dow.astype(np.int8)
    data["is_weekend"] = (dow >= 5).astype(np.int8)
    data["month"] = month.astype(np.int8)
    data["sin_dow"] = np.sin(2 * np.pi * dow / 7.0).astype(np.float32)
    data["cos_dow"] = np.cos(2 * np.pi * dow / 7.0).astype(np.float32)
    data["sin_doy"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    data["cos_doy"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
    data["is_holiday_season"] = ((month == 12) & (data["date"].dt.day >= 20)).astype(np.int8)

    # Лаги продаж и остатков строго >= horizon (нет утечки из интервала [t-horizon+1 .. t])
    grp = data.groupby(["store_id", "product_id"], observed=True)
    for lag in [horizon, horizon + 7, horizon + 14, horizon + 21]:
        data[f"sales_lag_{lag}"] = grp["units_sold"].shift(lag).astype(np.float32)

    # Скользящие статистики по прошлым продажам с отступом на horizon
    shifted_sales = grp["units_sold"].shift(horizon)
    data["rolling_mean_7"] = (
        shifted_sales.groupby([data["store_id"], data["product_id"]], observed=True)
        .transform(lambda s: s.rolling(7, min_periods=3).mean())
        .astype(np.float32)
    )
    data["rolling_std_7"] = (
        shifted_sales.groupby([data["store_id"], data["product_id"]], observed=True)
        .transform(lambda s: s.rolling(7, min_periods=3).std())
        .fillna(0.0)
        .astype(np.float32)
    )
    data["rolling_mean_28"] = (
        shifted_sales.groupby([data["store_id"], data["product_id"]], observed=True)
        .transform(lambda s: s.rolling(28, min_periods=7).mean())
        .astype(np.float32)
    )

    # Остаток на момент формирования прогноза (t - horizon) и плановые цена/скидка
    data["inventory_known"] = grp["inventory_start"].shift(horizon).astype(np.float32)
    data["low_stock_flag"] = (data["inventory_known"] < data["rolling_mean_7"].fillna(0) * 1.5).astype(np.int8)
    data["is_promo"] = (data["discount"] > 0).astype(np.int8)

    # Кодируем категориальные признаки для табличных моделей
    data["store_code"] = data["store_id"].cat.codes.astype(np.int16)
    data["category_code"] = data["category"].cat.codes.astype(np.int16)
    data["product_code"] = data["product_id"].cat.codes.astype(np.int16)

    feature_cols = [
        "dayofweek", "is_weekend", "month", "sin_dow", "cos_dow",
        "sin_doy", "cos_doy", "is_holiday_season",
        "price", "discount", "is_promo",
        "inventory_known", "low_stock_flag",
        f"sales_lag_{horizon}", f"sales_lag_{horizon + 7}",
        f"sales_lag_{horizon + 14}", f"sales_lag_{horizon + 21}",
        "rolling_mean_7", "rolling_std_7", "rolling_mean_28",
        "store_code", "category_code", "product_code",
    ]

    # Удаляем начальный период прогрева, где не хватает лагов
    data = data.dropna(subset=feature_cols).reset_index(drop=True)
    return data, feature_cols
