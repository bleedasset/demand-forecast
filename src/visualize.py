from pathlib import Path
from typing import Dict
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import seaborn as sns


sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["axes.unicode_minus"] = False


def generate_all_charts(
    feat_df: pd.DataFrame,
    oof_df: pd.DataFrame,
    error_tables: Dict[str, pd.DataFrame],
    bench_df: pd.DataFrame,
    out_dir: str = "reports/figures",
) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # 1. Распределение дневного спроса по категориям товаров
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=150)
    sns.boxplot(
        data=feat_df,
        x="category",
        y="units_sold",
        hue="category",
        palette="Set2",
        legend=False,
        showfliers=False,
        ax=ax,
    )
    ax.set_title("Распределение дневного объёма продаж по категориям товаров", fontsize=12, fontweight="bold")
    ax.set_xlabel("Категория товаров")
    ax.set_ylabel("Объём продаж, шт./день")
    fig.tight_layout()
    fig.savefig(out / "01_demand_distribution.png")
    plt.close(fig)

    # 2. Фактическая и прогнозная динамика (агрегат по сети на последнем контрольном окне)
    last_win = oof_df["window"].max()
    win_df = oof_df[oof_df["window"] == last_win]
    daily = (
        win_df.groupby("date")[
            ["units_sold", "pred_Seasonal_Naive", "pred_Ridge_Linear", "pred_HistGBR_Trees", "pred_PyTorch_MLP"]
        ]
        .sum()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.0), dpi=150)
    ax.plot(daily["date"], daily["units_sold"], label="Факт", color="#111827", linewidth=2.3)
    ax.plot(daily["date"], daily["pred_Seasonal_Naive"], label="Наивный (t-7)", color="#9CA3AF", linestyle="--", linewidth=1.4)
    ax.plot(daily["date"], daily["pred_Ridge_Linear"], label="Ridge (линейная)", color="#F59E0B", linewidth=1.6)
    ax.plot(daily["date"], daily["pred_HistGBR_Trees"], label="HistGBR (деревья)", color="#2563EB", linewidth=2.0)
    ax.plot(daily["date"], daily["pred_PyTorch_MLP"], label="PyTorch MLP", color="#10B981", linewidth=1.8, linestyle="-.")

    ax.set_title(f"Факт и прогноз суммарного спроса по сети (контрольное окно №{last_win})", fontsize=12, fontweight="bold")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Суммарные продажи, шт./день")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d.%m"))
    ax.legend(frameon=True, ncol=3, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "02_actual_vs_forecast.png")
    plt.close(fig)

    # 3. Разбор ошибок: по группам товаров и по периодам (будни/выходные/промо)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6), dpi=150)

    cat_df = error_tables["by_category"].sort_values("MAE", ascending=True)
    axes[0].barh(cat_df["category"], cat_df["MAE"], color="#3B82F6")
    axes[0].set_title("MAE по группам товаров (HistGBR)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("MAE, шт.")
    axes[0].set_ylabel("Категория")
    for idx, v in enumerate(cat_df["MAE"]):
        axes[0].text(v + 0.1, idx, f"{v:.2f}", va="center", fontsize=9)

    per_df = error_tables["by_period"]
    axes[1].bar(per_df["period_type"], per_df["MAE"], color=["#64748B", "#0EA5E9", "#EF4444"])
    axes[1].set_title("MAE по периодам и промо-скачкам", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Тип периода")
    axes[1].set_ylabel("MAE, шт.")
    axes[1].tick_params(axis="x", rotation=12)
    for idx, v in enumerate(per_df["MAE"]):
        axes[1].text(idx, v + 0.15, f"{v:.2f}", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out / "03_errors_by_category_and_period.png")
    plt.close(fig)

    # 4. Масштабирование: время и память (1 магазин vs 10 магазинов)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), dpi=150)
    axes[0].bar(bench_df["scope"], bench_df["total_time_s"], color=["#22C55E", "#6366F1"])
    axes[0].set_title("Время полного цикла (подготовка + обучение)", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Время, сек.")
    for idx, v in enumerate(bench_df["total_time_s"]):
        axes[0].text(idx, v + 0.1, f"{v:.2f} с", ha="center", fontsize=9)

    axes[1].bar(bench_df["scope"], bench_df["peak_memory_mb"], color=["#14B8A6", "#F97316"])
    axes[1].set_title("Пиковое потребление памяти (tracemalloc)", fontsize=11, fontweight="bold")
    axes[1].set_ylabel("Память, МБ")
    for idx, v in enumerate(bench_df["peak_memory_mb"]):
        axes[1].text(idx, v + 0.5, f"{v:.1f} МБ", ha="center", fontsize=9)

    fig.tight_layout()
    fig.savefig(out / "04_scaling_benchmark.png")
    plt.close(fig)
