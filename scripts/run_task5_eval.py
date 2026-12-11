import sys
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_MODEL_FILENAME,
    DATA_DIR,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data_cleaner import filter_train_outliers, split_train_validation
from src.data_loader import DataValidationError, load_ames_data
from src.evaluator import (
    analyze_residuals_by_price_segment,
    analyze_worst_errors,
    compare_train_val_metrics,
    compute_regression_metrics,
    generate_diagnostic_plots,
)
from src.model_trainer import BaselineModelTrainer
from src.preprocessor import extract_features_and_target


def _section_header(title: str) -> str:
    line = "=" * 90
    return f"\n{line}\n{title}\n{line}"


def build_task5_report(
    metadata: Dict[str, Any],
    comparison_df: pd.DataFrame,
    train_metrics: Dict[str, Any],
    val_metrics: Dict[str, Any],
    val_residuals: np.ndarray,
    segment_df: pd.DataFrame,
    worst_errors_df: pd.DataFrame,
    saved_plot_paths: List[str],
) -> str:
    lines: List[str] = ["BÁO CÁO ĐÁNH GIÁ MÔ HÌNH CƠ SỞ & TRỰC QUAN HÓA - TASK 5 (GIAI ĐOẠN 1)"]

    lines.append(_section_header("1. THÔNG TIN MÔ HÌNH ĐƯỢC NẠP TỪ ARTIFACT (.JOBLIB)"))
    lines.append(f"- Model Type: {metadata.get('model_type', 'LinearRegression')}")
    lines.append(f"- Thời điểm huấn luyện: {metadata.get('created_at', 'N/A')}")
    lines.append(
        f"- Tham số chia tập: VAL_SIZE={metadata.get('val_size')}, RANDOM_STATE={metadata.get('random_state')} | "
        f"Đơn vị mục tiêu: {metadata.get('target_unit', 'USD')}"
    )
    lines.append(
        f"- Số mẫu đánh giá: Train 80% (sau lọc outlier) = {train_metrics['n_samples']:,} | "
        f"Validation 20% = {val_metrics['n_samples']:,}"
    )

    lines.append(_section_header("2. BẢNG ĐỐI CHIẾU 6 CHỈ SỐ HỒI QUY (TRAIN 80% VS VALIDATION 20%)"))
    formatted_comp = comparison_df.copy()
    for col in ["Train_80%", "Val_20%", "Diff (Val - Train)"]:
        formatted_comp[col] = formatted_comp.apply(
            lambda r: f"{r[col]:,.4f}" if r["Metric"] in ("R2", "RMSLE", "MAPE_pct") else f"{r[col]:,.2f}",
            axis=1,
        )
    formatted_comp["Ratio (Val / Train)"] = formatted_comp["Ratio (Val / Train)"].map(lambda v: f"{v:.4f}")
    lines.append(formatted_comp.to_string(index=False))

    rmse_ratio = val_metrics["RMSE"] / train_metrics["RMSE"] if train_metrics["RMSE"] > 0 else float("nan")
    r2_gap = train_metrics["R2"] - val_metrics["R2"]
    lines.append("\n- Chẩn đoán Overfitting sơ bộ:")
    lines.append(
        f"  * Tỷ lệ RMSE (Val / Train) = {rmse_ratio:.3f} "
        f"(Val cao hơn Train ${val_metrics['RMSE'] - train_metrics['RMSE']:,.2f} USD)"
    )
    lines.append(f"  * Độ sụt giảm R² (Train - Val) = {r2_gap:.4f}")
    lines.append(
        f"  * RMSLE hợp lệ: Train={train_metrics['rmsle_valid_count']}/{train_metrics['n_samples']}, "
        f"Val={val_metrics['rmsle_valid_count']}/{val_metrics['n_samples']}"
    )

    lines.append(_section_header("3. PHÂN TÍCH PHẦN DƯ (RESIDUALS = TRUE - PRED) TRÊN VALIDATION 20%"))
    res_series = pd.Series(val_residuals)
    lines.append(
        f"- Min: ${res_series.min():,.2f} | P05: ${res_series.quantile(0.05):,.2f} | "
        f"Median: ${res_series.median():,.2f} | Mean: ${res_series.mean():,.2f} | "
        f"P95: ${res_series.quantile(0.95):,.2f} | Max: ${res_series.max():,.2f}"
    )
    lines.append(f"- Std: ${res_series.std():,.2f} | Skewness: {res_series.skew():.4f}")

    lines.append("\n--- Sai số Validation phân theo 3 phân khúc giá thực tế ---")
    lines.append(segment_df.round(2).to_string(index=False))

    lines.append(_section_header("4. TOP 10 NGÔI NHÀ CÓ SAI SỐ TUYỆT ĐỐI LỚN NHẤT TRÊN VALIDATION 20%"))
    lines.append(worst_errors_df.round(2).to_string(index=False))

    lines.append(_section_header("5. BIỂU ĐỒ CHẨN ĐOÁN ĐÃ XUẤT (REPORTS/FIGURES/)"))
    for p in saved_plot_paths:
        lines.append(f"- {p}")

    lines.append(_section_header("6. TỔNG KẾT GIAI ĐOẠN 1 & HƯỚNG CẢI THIỆN CHO GIAI ĐOẠN 2"))
    lines.append(
        f"- Mốc chuẩn Baseline (Linear Regression trên 79 features gốc -> 237 cột, target USD):\n"
        f"  * Val RMSE = ${val_metrics['RMSE']:,.2f} | Val MAE = ${val_metrics['MAE']:,.2f} | "
        f"Val R² = {val_metrics['R2']:.4f} | Val RMSLE = {val_metrics['RMSLE']:.4f}"
    )
    lines.append(
        "- Các hướng cải tiến trọng tâm cho Giai đoạn 2:\n"
        "  1. Biến đổi log biến mục tiêu: áp dụng np.log1p(SalePrice) để giảm Skewness (1.88 -> 0.12) "
        "và tối ưu trực tiếp sai số tương đối (RMSLE), hạn chế bị chi phối bởi phân khúc nhà siêu cao.\n"
        "  2. Regularization (Ridge, Lasso, ElasticNet): kiểm soát đa cộng tuyến (29 bậc suy biến) "
        "và thu nhỏ trọng số của các nhãn One-Hot hiếm để giảm khoảng cách Train-Val (Overfitting).\n"
        "  3. Feature Engineering & Selection: tạo các đặc trưng tổng hợp có ý nghĩa bất động sản "
        "(TotalSF, HouseAge, RemodAge, TotalBath, HasPool/HasGarage) và gom nhóm/lọc các nhãn quá hiếm.\n"
        "  4. Thử nghiệm các mô hình phi tuyến & Ensemble (Random Forest, Gradient Boosting, XGBoost/LightGBM) "
        "để nắm bắt tương tác phi tuyến giữa chất lượng, khu vực và diện tích."
    )

    return "\n".join(lines)


def main() -> int:
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 150)

    model_path = MODELS_DIR / BASELINE_MODEL_FILENAME
    try:
        raw_train, _, _ = load_ames_data(DATA_DIR)
        bundle = BaselineModelTrainer.load_bundle(model_path)
    except (FileNotFoundError, IsADirectoryError, DataValidationError, RuntimeError, ValueError) as exc:
        print(f"[LỖI] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[LỖI KHÔNG MONG ĐỢI] {exc}", file=sys.stderr)
        return 1

    train_split_raw, val_split_raw = split_train_validation(raw_train)
    train_split_no_outliers, _ = filter_train_outliers(train_split_raw)

    cleaner = bundle["cleaner"]
    preprocessor = bundle["preprocessor"]
    model = bundle["model"]
    metadata = bundle.get("metadata", {})

    train_clean = cleaner.transform(train_split_no_outliers)
    val_clean = cleaner.transform(val_split_raw)

    _, y_train, _ = extract_features_and_target(train_clean)
    _, y_val, val_ids = extract_features_and_target(val_clean)
    if y_train is None or y_val is None:
        print(f"[LỖI] Thiếu cột mục tiêu '{TARGET_COL}'.", file=sys.stderr)
        return 1

    X_train = preprocessor.transform(train_clean)
    X_val = preprocessor.transform(val_clean)

    y_train_pred = np.clip(model.predict(X_train), a_min=0.0, a_max=None)
    y_val_pred = np.clip(model.predict(X_val), a_min=0.0, a_max=None)

    train_metrics = compute_regression_metrics(y_train, y_train_pred)
    val_metrics = compute_regression_metrics(y_val, y_val_pred)
    comparison_df = compare_train_val_metrics(train_metrics, val_metrics)

    val_residuals = y_val - y_val_pred
    segment_df = analyze_residuals_by_price_segment(y_val, y_val_pred)
    worst_errors_df = analyze_worst_errors(val_split_raw, y_val, y_val_pred, top_n=10)

    feature_names = preprocessor.get_feature_names_out()
    coefs = np.asarray(model.coef_, dtype=np.float64)
    saved_plots = generate_diagnostic_plots(
        y_train=y_train,
        y_train_pred=y_train_pred,
        y_val=y_val,
        y_val_pred=y_val_pred,
        val_ids=val_ids,
        val_metrics=val_metrics,
        feature_names=feature_names,
        coefs=coefs,
        figures_dir=FIGURES_DIR,
        top_n_coef=10,
    )

    report_text = build_task5_report(
        metadata=metadata,
        comparison_df=comparison_df,
        train_metrics=train_metrics,
        val_metrics=val_metrics,
        val_residuals=val_residuals,
        segment_df=segment_df,
        worst_errors_df=worst_errors_df,
        saved_plot_paths=[str(p) for p in saved_plots],
    )

    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "task5_eval_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nĐã lưu báo cáo đánh giá tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
