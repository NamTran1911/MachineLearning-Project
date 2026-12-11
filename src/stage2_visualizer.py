from pathlib import Path
from typing import List, Tuple
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd


def _usd_formatter(x: float, _pos: int) -> str:
    return f"${x / 1000:,.0f}k"


def plot_model_comparison(comparison_df: pd.DataFrame, output_path: Path) -> Path:
    """Vẽ biểu đồ so sánh Validation RMSE, MAE, R2 và RMSLE giữa Baseline và các mô hình Giai đoạn 2."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df = comparison_df.sort_values("Val_RMSE", ascending=True).reset_index(drop=True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    colors = ["#2E86AB" if "Baseline" not in m else "#D9534F" for m in df["Model"]]

    # 1. Val RMSE
    ax = axes[0, 0]
    bars = ax.barh(df["Model"], df["Val_RMSE"], color=colors, edgecolor="black", alpha=0.88)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(_usd_formatter))
    ax.set_title("Validation RMSE (Thấp hơn là tốt hơn)")
    ax.set_xlabel("RMSE (USD)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df["Val_RMSE"]):
        ax.text(val + 400, bar.get_y() + bar.get_height() / 2, f"${val:,.0f}", va="center", fontsize=9)

    # 2. Val MAE
    ax = axes[0, 1]
    bars = ax.barh(df["Model"], df["Val_MAE"], color=colors, edgecolor="black", alpha=0.88)
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(FuncFormatter(_usd_formatter))
    ax.set_title("Validation MAE (Thấp hơn là tốt hơn)")
    ax.set_xlabel("MAE (USD)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df["Val_MAE"]):
        ax.text(val + 300, bar.get_y() + bar.get_height() / 2, f"${val:,.0f}", va="center", fontsize=9)

    # 3. Val R2
    ax = axes[1, 0]
    bars = ax.barh(df["Model"], df["Val_R2"], color=colors, edgecolor="black", alpha=0.88)
    ax.invert_yaxis()
    ax.set_xlim(max(0.0, df["Val_R2"].min() - 0.08), 1.0)
    ax.set_title("Validation R² Score (Cao hơn là tốt hơn)")
    ax.set_xlabel("R²")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df["Val_R2"]):
        ax.text(val + 0.004, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    # 4. Val RMSLE
    ax = axes[1, 1]
    bars = ax.barh(df["Model"], df["Val_RMSLE"], color=colors, edgecolor="black", alpha=0.88)
    ax.invert_yaxis()
    ax.set_title("Validation RMSLE (Thấp hơn là tốt hơn)")
    ax.set_xlabel("RMSLE")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    for bar, val in zip(bars, df["Val_RMSLE"]):
        ax.text(val + 0.003, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=9)

    fig.suptitle("So sánh hiệu suất mô hình: Giai đoạn 1 (Baseline) vs Giai đoạn 2 (Tối ưu)", fontsize=14, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_best_vs_baseline_scatter(
    y_val: np.ndarray,
    baseline_pred: np.ndarray,
    best_pred: np.ndarray,
    best_model_name: str,
    output_path: Path,
) -> Path:
    """So sánh trực tiếp Actual vs Predicted trên tập Validation giữa Baseline và Mô hình tốt nhất."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    min_val = min(float(np.min(y_val)), float(np.min(baseline_pred)), float(np.min(best_pred)))
    max_val = max(float(np.max(y_val)), float(np.max(baseline_pred)), float(np.max(best_pred)))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharex=True, sharey=True)

    for ax, pred, title, color in [
        (axes[0], baseline_pred, "Giai đoạn 1: Baseline (Linear Regression)", "#D9534F"),
        (axes[1], best_pred, f"Giai đoạn 2: {best_model_name}", "#2E86AB"),
    ]:
        ax.scatter(y_val, pred, alpha=0.6, edgecolors="k", linewidths=0.4, s=28, color=color)
        ax.plot([min_val, max_val], [min_val, max_val], "k--", lw=1.5, label="Lý tưởng (y = x)")
        ax.xaxis.set_major_formatter(FuncFormatter(_usd_formatter))
        ax.yaxis.set_major_formatter(FuncFormatter(_usd_formatter))
        ax.set_xlabel("Giá thực tế (USD)")
        ax.set_ylabel("Giá dự đoán (USD)")
        ax.set_title(title)
        ax.legend()
        ax.grid(linestyle="--", alpha=0.4)

    fig.suptitle("Đối chiếu Actual vs Predicted trên tập Validation (20%)", fontsize=13, fontweight="bold")
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_best_model_residuals(
    y_val: np.ndarray,
    best_pred: np.ndarray,
    best_model_name: str,
    output_path: Path,
) -> Path:
    """Vẽ phân phối phần dư và phần dư theo giá dự đoán của mô hình tốt nhất."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    residuals = y_val - best_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    ax1 = axes[0]
    ax1.hist(residuals, bins=30, color="#2E86AB", edgecolor="black", alpha=0.82)
    ax1.axvline(0.0, color="red", linestyle="--", lw=1.5, label="Zero Residual")
    ax1.xaxis.set_major_formatter(FuncFormatter(_usd_formatter))
    ax1.set_title(f"Phân phối phần dư ({best_model_name})")
    ax1.set_xlabel("Phần dư = Thực tế - Dự đoán (USD)")
    ax1.set_ylabel("Số lượng mẫu")
    ax1.legend()
    ax1.grid(linestyle="--", alpha=0.4)

    ax2 = axes[1]
    ax2.scatter(best_pred, residuals, alpha=0.6, edgecolors="k", linewidths=0.4, s=28, color="#2E86AB")
    ax2.axhline(0.0, color="red", linestyle="--", lw=1.5)
    ax2.xaxis.set_major_formatter(FuncFormatter(_usd_formatter))
    ax2.yaxis.set_major_formatter(FuncFormatter(_usd_formatter))
    ax2.set_title(f"Phần dư vs Giá dự đoán ({best_model_name})")
    ax2.set_xlabel("Giá dự đoán (USD)")
    ax2.set_ylabel("Phần dư (USD)")
    ax2.grid(linestyle="--", alpha=0.4)

    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def plot_top_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    model_name: str,
    output_path: Path,
    top_n: int = 20,
) -> Path:
    """Vẽ biểu đồ Top N đặc trưng quan trọng nhất của mô hình tốt nhất."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pairs: List[Tuple[str, float]] = sorted(
        zip(feature_names, np.abs(importances)),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    names = [p[0] for p in pairs]
    vals = [p[1] for p in pairs]

    fig, ax = plt.subplots(figsize=(10, 7.5))
    ax.barh(names, vals, color="#2E86AB", edgecolor="black", alpha=0.88)
    ax.invert_yaxis()
    ax.set_title(f"Top {len(names)} đặc trưng quan trọng nhất ({model_name})")
    ax.set_xlabel("Mức độ quan trọng (Importance / |Coef|)")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
