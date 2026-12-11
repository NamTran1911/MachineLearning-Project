from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib

# Thiết lập backend 'Agg' trước khi import pyplot để chạy an toàn trên terminal/headless
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    mean_squared_log_error,
    r2_score,
)

from src.config import ID_COL


def _validate_eval_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_t = np.asarray(y_true, dtype=np.float64).ravel()
    y_p = np.asarray(y_pred, dtype=np.float64).ravel()
    if len(y_t) == 0 or len(y_t) != len(y_p):
        raise ValueError(f"Kích thước y_true ({len(y_t)}) và y_pred ({len(y_p)}) không hợp lệ.")
    if np.isnan(y_t).any() or np.isinf(y_t).any():
        raise ValueError("y_true chứa NaN hoặc Inf.")
    if np.isnan(y_p).any() or np.isinf(y_p).any():
        raise ValueError("y_pred chứa NaN hoặc Inf.")
    return y_t, y_p


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, Any]:
    """
    Tính bộ 6 chỉ số đánh giá cho bài toán Hồi quy giá nhà:
    MSE, RMSE (USD), MAE (USD), MAPE (%), R2, RMSLE.
    """
    y_t, y_p = _validate_eval_arrays(y_true, y_pred)

    mse = float(mean_squared_error(y_t, y_p))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_t, y_p))
    r2 = float(r2_score(y_t, y_p))

    # MAPE (%): chỉ tính trên các mẫu y_true > 0
    pos_true_mask = y_t > 0.0
    if pos_true_mask.any():
        mape_pct = float(np.mean(np.abs((y_t[pos_true_mask] - y_p[pos_true_mask]) / y_t[pos_true_mask])) * 100.0)
    else:
        mape_pct = float("nan")

    # RMSLE: yêu cầu cả y_true >= 0 và y_pred >= 0
    valid_log_mask = (y_t >= 0.0) & (y_p >= 0.0)
    n_log_valid = int(valid_log_mask.sum())
    n_log_skipped = int(len(y_t) - n_log_valid)
    if n_log_valid > 0:
        rmsle = float(np.sqrt(mean_squared_log_error(y_t[valid_log_mask], y_p[valid_log_mask])))
    else:
        rmsle = float("nan")

    return {
        "n_samples": int(len(y_t)),
        "MSE": mse,
        "RMSE": rmse,
        "MAE": mae,
        "MAPE_pct": mape_pct,
        "R2": r2,
        "RMSLE": rmsle,
        "rmsle_valid_count": n_log_valid,
        "rmsle_skipped_count": n_log_skipped,
    }


def compare_train_val_metrics(
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
) -> pd.DataFrame:
    """Lập bảng đối chiếu 6 chỉ số giữa Train 80% và Validation 20%."""
    metric_keys = [
        ("MSE", "USD^2"),
        ("RMSE", "USD"),
        ("MAE", "USD"),
        ("MAPE_pct", "%"),
        ("R2", "score"),
        ("RMSLE", "log_score"),
    ]
    rows: List[Dict[str, Any]] = []
    for key, unit in metric_keys:
        tr_val = float(train_metrics[key])
        va_val = float(val_metrics[key])
        diff = va_val - tr_val
        ratio = (va_val / tr_val) if tr_val != 0.0 else float("nan")
        rows.append(
            {
                "Metric": key,
                "Unit": unit,
                "Train_80%": tr_val,
                "Val_20%": va_val,
                "Diff (Val - Train)": diff,
                "Ratio (Val / Train)": ratio,
            }
        )
    return pd.DataFrame(rows)


def analyze_residuals_by_price_segment(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> pd.DataFrame:
    """
    Phân tích sai số trên Validation theo 3 phân khúc giá dựa trên tứ phân vị Q1/Q3 thực tế
    từ Task 1 (< 130k USD, 130k - 214k USD, > 214k USD).
    """
    y_t, y_p = _validate_eval_arrays(y_true, y_pred)
    df = pd.DataFrame({"y_true": y_t, "y_pred": y_p})
    df["abs_err"] = np.abs(df["y_true"] - df["y_pred"])
    df["sq_err"] = (df["y_true"] - df["y_pred"]) ** 2
    df["pct_err"] = df["abs_err"] / df["y_true"] * 100.0
    df["residual"] = df["y_true"] - df["y_pred"]

    bins = [0, 130000, 214000, np.inf]
    labels = ["1. Thấp (< $130k)", "2. Trung bình ($130k - $214k)", "3. Cao (> $214k)"]
    df["Segment"] = pd.cut(df["y_true"], bins=bins, labels=labels, right=True)

    summary_rows: List[Dict[str, Any]] = []
    for seg in labels:
        sub = df[df["Segment"] == seg]
        if sub.empty:
            continue
        summary_rows.append(
            {
                "Segment": seg,
                "Count": int(len(sub)),
                "RMSE (USD)": float(np.sqrt(sub["sq_err"].mean())),
                "MAE (USD)": float(sub["abs_err"].mean()),
                "MAPE (%)": float(sub["pct_err"].mean()),
                "Mean_Bias (True-Pred)": float(sub["residual"].mean()),
            }
        )
    return pd.DataFrame(summary_rows)


def analyze_worst_errors(
    raw_val_df: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    top_n: int = 10,
) -> pd.DataFrame:
    """Trích xuất Top N ngôi nhà có sai số tuyệt đối lớn nhất trên tập Validation."""
    y_t, y_p = _validate_eval_arrays(y_true, y_pred)
    if len(raw_val_df) != len(y_t):
        raise ValueError("Độ dài raw_val_df không khớp y_true/y_pred.")

    context_cols = [c for c in [ID_COL, "Neighborhood", "OverallQual", "GrLivArea", "YearBuilt"] if c in raw_val_df.columns]
    result_df = raw_val_df[context_cols].copy().reset_index(drop=True)

    result_df["SalePrice_True"] = y_t
    result_df["SalePrice_Pred"] = y_p
    result_df["Residual"] = y_t - y_p
    result_df["Abs_Error"] = np.abs(y_t - y_p)
    result_df["Pct_Error(%)"] = (result_df["Abs_Error"] / y_t) * 100.0

    return result_df.sort_values(by="Abs_Error", ascending=False).head(top_n).reset_index(drop=True)


def _set_plot_style() -> None:
    try:
        plt.style.use("seaborn-v0_8-whitegrid")
    except OSError:
        plt.style.use("ggplot")


def generate_diagnostic_plots(
    y_train: np.ndarray,
    y_train_pred: np.ndarray,
    y_val: np.ndarray,
    y_val_pred: np.ndarray,
    val_ids: pd.Series,
    val_metrics: Dict[str, Any],
    feature_names: List[str],
    coefs: np.ndarray,
    figures_dir: Path,
    top_n_coef: int = 10,
) -> List[Path]:
    """
    Xuất 4 biểu đồ chẩn đoán mô hình cơ sở lưu dưới dạng .png trong reports/figures/.
    """
    figures_dir.mkdir(parents=True, exist_ok=True)
    _set_plot_style()

    usd_k_formatter = FuncFormatter(lambda x, _pos: f"${x / 1000:,.0f}k")
    saved_paths: List[Path] = []

    # Actual vs. Predicted SalePrice
    fig, ax = plt.subplots(figsize=(8.5, 7))
    ax.scatter(y_train, y_train_pred, alpha=0.28, s=22, color="#4C72B0", label=f"Train 80% (n={len(y_train):,})")
    ax.scatter(y_val, y_val_pred, alpha=0.75, s=34, color="#DD8452", edgecolor="white", linewidth=0.4, label=f"Validation 20% (n={len(y_val):,})")

    min_v = min(float(np.min(y_train)), float(np.min(y_val)), float(np.min(y_val_pred)))
    max_v = max(float(np.max(y_train)), float(np.max(y_val)), float(np.max(y_val_pred)))
    ax.plot([min_v, max_v], [min_v, max_v], "k--", linewidth=1.5, label="Đường chuẩn y = ŷ")

    ax.xaxis.set_major_formatter(usd_k_formatter)
    ax.yaxis.set_major_formatter(usd_k_formatter)
    ax.set_xlabel("Giá thực tế - Actual SalePrice (USD)", fontsize=11)
    ax.set_ylabel("Giá dự đoán - Predicted SalePrice (USD)", fontsize=11)
    ax.set_title("1. Actual vs. Predicted SalePrice (Baseline Linear Regression)", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper left")

    metrics_text = (
        f"Validation Metrics:\n"
        f"RMSE  = ${val_metrics['RMSE']:,.0f}\n"
        f"MAE   = ${val_metrics['MAE']:,.0f}\n"
        f"R²    = {val_metrics['R2']:.4f}\n"
        f"RMSLE = {val_metrics['RMSLE']:.4f}"
    )
    ax.text(
        0.97,
        0.05,
        metrics_text,
        transform=ax.transAxes,
        fontsize=9.5,
        va="bottom",
        ha="right",
        bbox=dict(boxstyle="round,pad=0.45", facecolor="white", edgecolor="#999999", alpha=0.9),
    )
    path_1 = figures_dir / "01_actual_vs_predicted.png"
    fig.savefig(path_1, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_1)

    # Residuals Distribution
    val_residuals = y_val - y_val_pred
    res_mean = float(np.mean(val_residuals))
    res_med = float(np.median(val_residuals))
    res_std = float(np.std(val_residuals))

    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.hist(val_residuals, bins=32, density=True, color="#4C72B0", alpha=0.65, edgecolor="white", label="Residuals Histogram")

    if res_std > 0:
        x_grid = np.linspace(float(np.min(val_residuals)), float(np.max(val_residuals)), 300)
        normal_pdf = (1.0 / (res_std * np.sqrt(2.0 * np.pi))) * np.exp(-0.5 * ((x_grid - res_mean) / res_std) ** 2)
        ax.plot(x_grid, normal_pdf, color="#C44E52", linewidth=1.8, label="Đường phân phối chuẩn tham chiếu")

    ax.axvline(0.0, color="black", linestyle="--", linewidth=1.3, label="Zero Error (0)")
    ax.axvline(res_mean, color="#C44E52", linestyle=":", linewidth=1.5, label=f"Mean = ${res_mean:,.0f}")
    ax.axvline(res_med, color="#55A868", linestyle="-.", linewidth=1.5, label=f"Median = ${res_med:,.0f}")

    ax.xaxis.set_major_formatter(usd_k_formatter)
    ax.set_xlabel("Phần dư: Residual = Actual - Predicted (USD)", fontsize=11)
    ax.set_ylabel("Mật độ (Density)", fontsize=11)
    ax.set_title("2. Phân phối phần dư trên Validation 20%", fontsize=12.5, fontweight="bold")
    ax.legend(loc="upper right", fontsize=9)

    path_2 = figures_dir / "02_residuals_distribution.png"
    fig.savefig(path_2, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_2)

    # Residuals vs. Predicted SalePrice
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.scatter(y_val_pred, val_residuals, alpha=0.7, s=32, color="#4C72B0", edgecolor="white", linewidth=0.4)
    ax.axhline(0.0, color="#C44E52", linestyle="--", linewidth=1.5)

    # Đánh dấu Top 3 điểm sai số lớn nhất trên Validation
    abs_err = np.abs(val_residuals)
    top3_idx = np.argsort(abs_err)[-3:][::-1]
    val_ids_arr = val_ids.to_numpy()
    for idx in top3_idx:
        ax.scatter(y_val_pred[idx], val_residuals[idx], color="#C44E52", s=60, zorder=5)
        ax.annotate(
            f"Id {int(val_ids_arr[idx])}",
            xy=(y_val_pred[idx], val_residuals[idx]),
            xytext=(6, 4),
            textcoords="offset points",
            fontsize=8.5,
            fontweight="bold",
            color="#8B0000",
        )

    ax.xaxis.set_major_formatter(usd_k_formatter)
    ax.yaxis.set_major_formatter(usd_k_formatter)
    ax.set_xlabel("Giá dự đoán - Predicted SalePrice (USD)", fontsize=11)
    ax.set_ylabel("Phần dư - Residual (USD)", fontsize=11)
    ax.set_title("3. Residuals vs. Predicted (Kiểm tra phương sai sai số trên Validation)", fontsize=12.5, fontweight="bold")

    path_3 = figures_dir / "03_residuals_vs_predicted.png"
    fig.savefig(path_3, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_3)

    # Top Positive & Negative Coefficients
    coef_df = pd.DataFrame({"feature": feature_names, "coef": coefs})
    top_pos = coef_df.sort_values(by="coef", ascending=False).head(top_n_coef)
    top_neg = coef_df.sort_values(by="coef", ascending=True).head(top_n_coef)
    top_combined = pd.concat([top_neg, top_pos], axis=0).sort_values(by="coef", ascending=True)

    colors = ["#C44E52" if val < 0 else "#55A868" for val in top_combined["coef"]]
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    ax.barh(top_combined["feature"], top_combined["coef"], color=colors, edgecolor="white", linewidth=0.5)
    ax.axvline(0.0, color="black", linewidth=1.0)
    ax.xaxis.set_major_formatter(usd_k_formatter)
    ax.set_xlabel("Trọng số hồi quy (USD)", fontsize=11)
    ax.set_title(f"4. Top {top_n_coef} hệ số Âm & Top {top_n_coef} hệ số Dương lớn nhất", fontsize=12.5, fontweight="bold")

    path_4 = figures_dir / "04_top_coefficients.png"
    fig.savefig(path_4, dpi=150, bbox_inches="tight")
    plt.close(fig)
    saved_paths.append(path_4)

    return saved_paths