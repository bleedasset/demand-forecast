from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from src.models import PyTorchMLPRegressor, build_hgbr_model, build_ridge_pipeline


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(root_mean_squared_error(y_true, y_pred))
    denom = float(np.sum(np.abs(y_true)))
    wape = float(100.0 * np.sum(np.abs(y_true - y_pred)) / denom) if denom > 0 else 0.0
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "WAPE_pct": round(wape, 2)}


def make_chronological_windows(
    dates: pd.Series,
    n_windows: int = 4,
    test_days: int = 28,
) -> List[Tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]]:
    """
    Формирует последовательные расширяющиеся контрольные окна (train_end, test_start, test_end).
    """
    max_date = dates.max()
    windows = []
    for i in range(n_windows, 0, -1):
        test_end = max_date - pd.Timedelta(days=(i - 1) * test_days)
        test_start = test_end - pd.Timedelta(days=test_days - 1)
        train_end = test_start - pd.Timedelta(days=1)
        windows.append((train_end, test_start, test_end))
    return windows


def run_walk_forward_evaluation(
    df: pd.DataFrame,
    feature_cols: List[str],
    horizon: int = 7,
    n_windows: int = 4,
    test_days: int = 28,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Единый повторяемый цикл оценки моделей на последовательных хронологических окнах.
    Возвращает таблицу метрик по окнам и объединённый DataFrame прогнозов на всех окнах.
    """
    windows = make_chronological_windows(df["date"], n_windows=n_windows, test_days=test_days)
    n_stores = int(df["store_code"].max()) + 1
    n_cats = int(df["category_code"].max()) + 1
    n_prods = int(df["product_code"].max()) + 1

    metrics_rows = []
    oof_preds = []

    for w_idx, (train_end, test_start, test_end) in enumerate(windows, start=1):
        train_df = df[df["date"] <= train_end]
        test_df = df[(df["date"] >= test_start) & (df["date"] <= test_end)].copy()

        y_train = train_df["units_sold"].values
        y_test = test_df["units_sold"].values

        # 1. Сезонный наивный прогноз (продажи ровно horizon дней назад)
        pred_naive = np.clip(test_df[f"sales_lag_{horizon}"].values, 0.0, None)

        # 2. Линейная регрессия (Ridge)
        ridge = build_ridge_pipeline(feature_cols)
        ridge.fit(train_df[feature_cols], y_train)
        pred_ridge = np.clip(ridge.predict(test_df[feature_cols]), 0.0, None)

        # 3. Композиция деревьев (HistGradientBoostingRegressor)
        hgbr = build_hgbr_model(feature_cols)
        hgbr.fit(train_df[feature_cols], y_train)
        pred_hgbr = np.clip(hgbr.predict(test_df[feature_cols]), 0.0, None)

        # 4. PyTorch MLP
        mlp = PyTorchMLPRegressor(feature_cols, n_stores=n_stores, n_cats=n_cats, n_prods=n_prods)
        mlp.fit(train_df[feature_cols], y_train)
        pred_mlp = mlp.predict(test_df[feature_cols])

        preds_map = {
            "Seasonal_Naive": pred_naive,
            "Ridge_Linear": pred_ridge,
            "HistGBR_Trees": pred_hgbr,
            "PyTorch_MLP": pred_mlp,
        }

        for model_name, y_pred in preds_map.items():
            m = compute_metrics(y_test, y_pred)
            metrics_rows.append(
                {
                    "window": w_idx,
                    "test_start": str(test_start.date()),
                    "test_end": str(test_end.date()),
                    "model": model_name,
                    **m,
                }
            )
            test_df[f"pred_{model_name}"] = y_pred

        test_df["window"] = w_idx
        oof_preds.append(test_df)

    metrics_df = pd.DataFrame(metrics_rows)
    oof_df = pd.concat(oof_preds, ignore_index=True)
    return metrics_df, oof_df


def analyze_errors(oof_df: pd.DataFrame, best_model: str = "HistGBR_Trees") -> Dict[str, pd.DataFrame]:
    """Разбор ошибок по категориям товаров, периодам недели, промо-скачкам и пропускам дат."""
    pred_col = f"pred_{best_model}"
    df = oof_df.copy()
    df["abs_err"] = np.abs(df["units_sold"] - df[pred_col])

    by_category = (
        df.groupby("category", observed=True)
        .agg(
            mean_sales=("units_sold", "mean"),
            MAE=("abs_err", "mean"),
            n_rows=("units_sold", "size"),
        )
        .reset_index()
        .sort_values("MAE", ascending=False)
    )
    by_category["WAPE_pct"] = (
        df.groupby("category", observed=True)["abs_err"].sum().values
        / df.groupby("category", observed=True)["units_sold"].sum().values
        * 100.0
    )

    df["period_type"] = np.where(
        df["is_promo"] == 1,
        "Промо-дни (резкий скачок)",
        np.where(df["is_weekend"] == 1, "Выходные (Сб-Вс)", "Будни (Пн-Пт)"),
    )
    by_period = (
        df.groupby("period_type")
        .agg(mean_sales=("units_sold", "mean"), MAE=("abs_err", "mean"), n_rows=("units_sold", "size"))
        .reset_index()
    )

    by_window = (
        df.groupby("window")
        .agg(
            test_start=("date", "min"),
            test_end=("date", "max"),
            MAE=("abs_err", "mean"),
        )
        .reset_index()
    )

    return {"by_category": by_category, "by_period": by_period, "by_window": by_window}
