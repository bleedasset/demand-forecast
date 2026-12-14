import json
from pathlib import Path
import pandas as pd

from src.benchmark import run_scaling_benchmark
from src.evaluate import analyze_errors, run_walk_forward_evaluation
from src.features import build_features, load_sales_chunked, restore_calendar_grid
from src.generate_data import generate_retail_dataset
from src.visualize import generate_all_charts


def main(horizon: int = 7):
    data_path = Path("data/retail_sales_2023_2024.csv")
    if not data_path.exists():
        print("1/6 Генерация учебного датасета продаж...")
        generate_retail_dataset(str(data_path), seed=42)

    print("2/6 Пакетная загрузка и восстановление календарной сетки...")
    raw_df = load_sales_chunked(str(data_path))
    grid_df, grid_stats = restore_calendar_grid(raw_df)
    print("Статистика сетки дат:", grid_stats)

    print(f"3/6 Генерация признаков без утечек (горизонт = {horizon} дн.)...")
    feat_df, feature_cols = build_features(grid_df, horizon=horizon)

    print("4/6 Хронологическая оценка на 4 контрольных окнах...")
    metrics_df, oof_df = run_walk_forward_evaluation(
        feat_df,
        feature_cols,
        horizon=horizon,
        n_windows=4,
        test_days=28,
    )

    summary_models = (
        metrics_df.groupby("model")[["MAE", "RMSE", "WAPE_pct"]]
        .mean()
        .round(3)
        .sort_values("MAE")
        .reset_index()
    )
    print("\nСредние метрики по 4 контрольным окнам:")
    print(summary_models.to_string(index=False))

    best_model = summary_models.iloc[0]["model"]
    error_tables = analyze_errors(oof_df, best_model=best_model)

    print("\n5/6 Замер масштабируемости (1 магазин vs 10 магазинов)...")
    bench_df = run_scaling_benchmark(raw_df, horizon=horizon)
    print(bench_df.to_string(index=False))

    print("\n6/6 Построение графиков и сохранение результатов...")
    generate_all_charts(feat_df, oof_df, error_tables, bench_df, out_dir="reports/figures")

    res_dir = Path("results")
    res_dir.mkdir(exist_ok=True)
    metrics_df.to_csv(res_dir / "window_metrics.csv", index=False)
    summary_models.to_csv(res_dir / "model_summary.csv", index=False)
    bench_df.to_csv(res_dir / "scaling_benchmark.csv", index=False)
    error_tables["by_category"].to_csv(res_dir / "error_by_category.csv", index=False)
    error_tables["by_period"].to_csv(res_dir / "error_by_period.csv", index=False)

    # Сохраняем компактный JSON для веб-дашборда
    last_win = oof_df["window"].max()
    daily_series = (
        oof_df[oof_df["window"] == last_win]
        .groupby("date")[
            ["units_sold", "pred_Seasonal_Naive", "pred_Ridge_Linear", "pred_HistGBR_Trees", "pred_PyTorch_MLP"]
        ]
        .sum()
        .reset_index()
    )
    daily_series["date"] = daily_series["date"].dt.strftime("%Y-%m-%d")

    payload = {
        "grid_stats": grid_stats,
        "best_model": best_model,
        "model_summary": summary_models.to_dict(orient="records"),
        "window_metrics": metrics_df.to_dict(orient="records"),
        "error_by_category": error_tables["by_category"].round(3).to_dict(orient="records"),
        "error_by_period": error_tables["by_period"].round(3).to_dict(orient="records"),
        "benchmark": bench_df.to_dict(orient="records"),
        "daily_last_window": daily_series.round(1).to_dict(orient="records"),
    }
    (res_dir / "summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nГотово! Все результаты сохранены в results/ и reports/figures/.")


if __name__ == "__main__":
    main()
