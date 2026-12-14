import time
import tracemalloc
from typing import Dict, List
import pandas as pd

from src.features import build_features, restore_calendar_grid
from src.models import PyTorchMLPRegressor, build_hgbr_model, build_ridge_pipeline


def _measure_single_scope(raw_df: pd.DataFrame, label: str, horizon: int = 7) -> Dict:
    tracemalloc.start()
    t0 = time.perf_counter()

    grid_df, _ = restore_calendar_grid(raw_df)
    feat_df, feature_cols = build_features(grid_df, horizon=horizon)
    t_prep = time.perf_counter() - t0

    cutoff = feat_df["date"].max() - pd.Timedelta(days=28)
    train_df = feat_df[feat_df["date"] <= cutoff]
    test_df = feat_df[feat_df["date"] > cutoff]

    t1 = time.perf_counter()
    ridge = build_ridge_pipeline(feature_cols)
    ridge.fit(train_df[feature_cols], train_df["units_sold"].values)
    _ = ridge.predict(test_df[feature_cols])
    t_ridge = time.perf_counter() - t1

    t2 = time.perf_counter()
    hgbr = build_hgbr_model(feature_cols)
    hgbr.fit(train_df[feature_cols], train_df["units_sold"].values)
    _ = hgbr.predict(test_df[feature_cols])
    t_hgbr = time.perf_counter() - t2

    t3 = time.perf_counter()
    mlp = PyTorchMLPRegressor(
        feature_cols,
        n_stores=int(feat_df["store_code"].max()) + 1,
        n_cats=int(feat_df["category_code"].max()) + 1,
        n_prods=int(feat_df["product_code"].max()) + 1,
        epochs=8,
    )
    mlp.fit(train_df[feature_cols], train_df["units_sold"].values)
    _ = mlp.predict(test_df[feature_cols])
    t_mlp = time.perf_counter() - t3

    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    return {
        "scope": label,
        "rows_after_prep": len(feat_df),
        "prep_time_s": round(t_prep, 3),
        "ridge_time_s": round(t_ridge, 3),
        "hgbr_time_s": round(t_hgbr, 3),
        "mlp_time_s": round(t_mlp, 3),
        "total_time_s": round(t_prep + t_ridge + t_hgbr + t_mlp, 3),
        "peak_memory_mb": round(peak_bytes / (1024 * 1024), 2),
    }


def run_scaling_benchmark(raw_df: pd.DataFrame, horizon: int = 7) -> pd.DataFrame:
    """Сравнивает время и пиковую память на 1 торговой точке и на всей сети (10 точек)."""
    one_store = raw_df[raw_df["store_id"] == "S01"].copy()
    one_store["store_id"] = one_store["store_id"].cat.remove_unused_categories()

    results: List[Dict] = [
        _measure_single_scope(one_store, "1 магазин (S01)", horizon=horizon),
        _measure_single_scope(raw_df, "10 магазинов (вся сеть)", horizon=horizon),
    ]
    return pd.DataFrame(results)
