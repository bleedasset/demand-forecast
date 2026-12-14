from pathlib import Path
import numpy as np
import pandas as pd


def generate_retail_dataset(
    output_path: str = "data/retail_sales_2023_2024.csv",
    seed: int = 42,
    missing_date_rate: float = 0.03,
) -> pd.DataFrame:
    """
    Генерирует учебный набор данных ежедневных продаж розничной сети
    (10 магазинов, 5 категорий, 4 товара в каждой = 200 рядов за 2023-2024 гг.)
    с сезонностью, ценами, скидками, остатками и пропусками дат (~3%).
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2023-01-01", "2024-12-31", freq="D")
    stores = [f"S{i:02d}" for i in range(1, 11)]
    categories = {
        "Beverages": {"base": 38, "price": 120.0, "season_amp": 0.35},
        "Dairy": {"base": 45, "price": 150.0, "season_amp": 0.15},
        "Snacks": {"base": 30, "price": 95.0, "season_amp": 0.20},
        "Bakery": {"base": 42, "price": 80.0, "season_amp": 0.12},
        "Household": {"base": 18, "price": 320.0, "season_amp": 0.10},
    }

    store_mult = {s: rng.uniform(0.75, 1.35) for s in stores}
    rows = []

    n_days = len(dates)
    dow = dates.dayofweek.values
    doy = dates.dayofyear.values
    # Недельная сезонность: пик в пт-вс
    weekly_factor = np.where(dow >= 4, 1.25, 0.92)
    weekly_factor = np.where(dow == 5, 1.35, weekly_factor)
    # Годовая сезонность (синусоида + предновогодний всплеск)
    annual_wave = np.sin(2 * np.pi * (doy - 90) / 365.25)
    holiday_boost = np.where((dates.month == 12) & (dates.day >= 20), 1.45, 1.0)

    for store_id in stores:
        s_mult = store_mult[store_id]
        for cat, cfg in categories.items():
            for sku_idx in range(1, 5):
                product_id = f"{cat[:3].upper()}_{sku_idx:02d}"
                sku_mult = rng.uniform(0.7, 1.4)
                base_price = cfg["price"] * rng.uniform(0.85, 1.2)

                # Скидки (промо-кампании ~8% дней)
                promo = (rng.random(n_days) < 0.08).astype(np.int8)
                discount = np.where(promo == 1, rng.choice([0.10, 0.15, 0.25], size=n_days), 0.0)
                price = np.round(base_price * (1.0 - discount) * rng.normal(1.0, 0.015, n_days), 2)

                # Базовый спрос (lambda для Пуассона)
                lam = (
                    cfg["base"]
                    * s_mult
                    * sku_mult
                    * weekly_factor
                    * (1.0 + cfg["season_amp"] * annual_wave)
                    * holiday_boost
                    * (1.0 + 1.6 * discount)
                )
                demand = rng.poisson(np.clip(lam, 1.0, None))

                # Остатки на начало дня: периодическое пополнение каждые 5 дней, возможен дефицит (out-of-stock)
                inventory = np.zeros(n_days, dtype=np.int32)
                units_sold = np.zeros(n_days, dtype=np.int32)
                inv = int(cfg["base"] * s_mult * 4)

                for i in range(n_days):
                    if i % 5 == 0 and inv < int(cfg["base"] * s_mult * 3):
                        inv += int(cfg["base"] * s_mult * rng.uniform(4.0, 6.0))
                    # Редкие сбои поставки (3%)
                    if rng.random() < 0.015:
                        inv = max(0, inv // 3)
                    inventory[i] = inv
                    sold = min(demand[i], inv)
                    units_sold[i] = sold
                    inv = max(0, inv - sold)

                df_sku = pd.DataFrame(
                    {
                        "date": dates,
                        "store_id": store_id,
                        "product_id": product_id,
                        "category": cat,
                        "price": price.astype(np.float32),
                        "discount": discount.astype(np.float32),
                        "inventory_start": inventory.astype(np.int32),
                        "units_sold": units_sold.astype(np.int32),
                    }
                )
                rows.append(df_sku)

    df = pd.concat(rows, ignore_index=True)

    # Намеренно удаляем ~3% случайных строк, чтобы смоделировать пропуски дат в выгрузках
    keep_mask = rng.random(len(df)) >= missing_date_rate
    df = df.loc[keep_mask].sort_values(["store_id", "product_id", "date"]).reset_index(drop=True)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    df_gen = generate_retail_dataset()
    print(f"Сгенерирован датасет: {len(df_gen):,} строк, период {df_gen['date'].min().date()} — {df_gen['date'].max().date()}")
