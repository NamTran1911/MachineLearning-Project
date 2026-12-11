import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, GridSearchCV
from sklearn.neighbors import KNeighborsRegressor
from sklearn.tree import DecisionTreeRegressor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_MODEL_FILENAME,
    CV_FOLDS,
    DATA_DIR,
    FIGURES_DIR,
    FINAL_MODEL_FILENAME,
    FINAL_SUBMISSION_FILENAME,
    ID_COL,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SUBMISSION_FILENAME,
    TARGET_COL,
    VAL_SIZE,
)
from src.data_cleaner import filter_train_outliers, split_train_validation
from src.data_loader import load_ames_data, load_csv_safely
from src.evaluator import (
    analyze_residuals_by_price_segment,
    compute_regression_metrics,
)
from src.model_trainer import BaselineModelTrainer, generate_submission
from src.stage2_pipeline import build_stage2_pipeline
from src.stage2_visualizer import (
    plot_best_model_residuals,
    plot_best_vs_baseline_scatter,
    plot_model_comparison,
    plot_top_feature_importance,
)


def _evaluate_baseline_from_stage1(
    train_filtered: pd.DataFrame,
    val_split: pd.DataFrame,
) -> tuple[Dict[str, Any], Dict[str, Any], np.ndarray]:
    """Nạp mô hình Baseline Giai đoạn 1 và đánh giá lại trên đúng tập Train/Val để đối chiếu công bằng."""
    baseline_path = MODELS_DIR / BASELINE_MODEL_FILENAME
    bundle = joblib.load(baseline_path)
    cleaner = bundle["cleaner"]
    preprocessor = bundle["preprocessor"]
    trainer = BaselineModelTrainer()
    trainer.model = bundle["model"]
    trainer.feature_names_ = bundle.get("feature_names", [])
    trainer.is_trained_ = True

    train_clean = cleaner.transform(train_filtered)
    val_clean = cleaner.transform(val_split)

    X_tr = preprocessor.transform(train_clean)
    trainer.n_features_in_ = int(getattr(bundle["model"], "n_features_in_", X_tr.shape[1]))
    y_tr = train_clean[TARGET_COL].to_numpy(dtype=np.float64)
    X_va = preprocessor.transform(val_clean)
    y_va = val_clean[TARGET_COL].to_numpy(dtype=np.float64)

    tr_pred = trainer.predict(X_tr, clip_non_negative=True)
    va_pred = trainer.predict(X_va, clip_non_negative=True)

    return (
        compute_regression_metrics(y_tr, tr_pred),
        compute_regression_metrics(y_va, va_pred),
        va_pred,
    )


def _extract_feature_importances(best_pipeline: Any) -> tuple[List[str], np.ndarray] | None:
    """Trích xuất tên đặc trưng và trọng số/importance từ Pipeline tốt nhất."""
    preprocessor = best_pipeline.named_steps["preprocessor"]
    feature_names = [str(n) for n in preprocessor.get_feature_names_out()]

    reg_wrapper = best_pipeline.named_steps["regressor"]
    inner_reg = getattr(reg_wrapper, "regressor_", reg_wrapper)

    if hasattr(inner_reg, "feature_importances_"):
        return feature_names, np.asarray(inner_reg.feature_importances_, dtype=np.float64)
    if hasattr(inner_reg, "coef_"):
        return feature_names, np.asarray(inner_reg.coef_, dtype=np.float64)
    return None


def main() -> None:
    print("[Stage 2] Đang nạp dữ liệu Ames Housing...")
    train_df, test_df, _ = load_ames_data(DATA_DIR)
    sample_sub_df = load_csv_safely(DATA_DIR / SUBMISSION_FILENAME)

    # Tách Train 80% / Val 20% và lọc outlier trên Train giống hệt Giai đoạn 1
    train_split, val_split = split_train_validation(train_df, val_size=VAL_SIZE, random_state=RANDOM_STATE)
    train_filtered, removed_outliers = filter_train_outliers(train_split)

    X_train_raw = train_filtered.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    y_train = train_filtered[TARGET_COL].to_numpy(dtype=np.float64)

    X_val_raw = val_split.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    y_val = val_split[TARGET_COL].to_numpy(dtype=np.float64)

    X_test_raw = test_df.drop(columns=[ID_COL, TARGET_COL], errors="ignore")
    test_ids = test_df[ID_COL].copy()

    print(
        f"[Stage 2] Train={len(X_train_raw)} (đã lọc {len(removed_outliers)} outliers) | "
        f"Val={len(X_val_raw)} | Test={len(X_test_raw)}"
    )

    # Đánh giá Baseline Giai đoạn 1
    base_tr_metrics, base_va_metrics, base_va_pred = _evaluate_baseline_from_stage1(
        train_filtered, val_split
    )

    # Danh sách các mô hình & không gian siêu tham số cho GridSearchCV
    cv_splitter = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    model_specs = [
        (
            "KNN",
            KNeighborsRegressor(),
            {
                "regressor__regressor__n_neighbors": [3, 5, 7, 11, 15],
                "regressor__regressor__weights": ["uniform", "distance"],
                "regressor__regressor__p": [1, 2],
            },
        ),
        (
            "Decision Tree",
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {
                "regressor__regressor__max_depth": [5, 8, 12, 16, None],
                "regressor__regressor__min_samples_split": [2, 5, 10],
                "regressor__regressor__min_samples_leaf": [1, 3, 5],
            },
        ),
        (
            "Random Forest",
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
            {
                "regressor__regressor__n_estimators": [150, 300],
                "regressor__regressor__max_depth": [15, None],
                "regressor__regressor__max_features": ["sqrt", 0.5],
                "regressor__regressor__min_samples_leaf": [1, 2],
            },
        ),
        (
            "Ridge",
            Ridge(random_state=RANDOM_STATE),
            {
                "regressor__regressor__alpha": [1.0, 5.0, 10.0, 15.0, 25.0, 50.0],
            },
        ),
        (
            "Gradient Boosting",
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "regressor__regressor__n_estimators": [150, 300],
                "regressor__regressor__learning_rate": [0.05, 0.1],
                "regressor__regressor__max_depth": [3, 4],
                "regressor__regressor__subsample": [0.8],
            },
        ),
    ]

    comparison_rows: List[Dict[str, Any]] = [
        {
            "Model": "Baseline (Linear Regression)",
            "CV_RMSE": float("nan"),
            "Train_RMSE": base_tr_metrics["RMSE"],
            "Val_RMSE": base_va_metrics["RMSE"],
            "Val_MAE": base_va_metrics["MAE"],
            "Val_MAPE_pct": base_va_metrics["MAPE_pct"],
            "Val_R2": base_va_metrics["R2"],
            "Val_RMSLE": base_va_metrics["RMSLE"],
            "Best_Params": "OLS (Stage 1)",
            "Search_Time_s": 0.0,
        }
    ]

    fitted_models: Dict[str, Dict[str, Any]] = {}

    for name, estimator, param_grid in model_specs:
        print(f"[Stage 2] Đang chạy GridSearchCV (5-Fold) cho {name}...")
        t0 = time.perf_counter()
        pipe = build_stage2_pipeline(estimator, use_log_target=True, use_feature_engineering=True)
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=param_grid,
            scoring="neg_root_mean_squared_error",
            cv=cv_splitter,
            n_jobs=-1,
            refit=True,
        )
        grid.fit(X_train_raw, y_train)
        elapsed = time.perf_counter() - t0

        best_pipe = grid.best_estimator_
        cv_rmse = float(-grid.best_score_)

        tr_pred = np.clip(best_pipe.predict(X_train_raw), 0.0, None)
        va_pred = np.clip(best_pipe.predict(X_val_raw), 0.0, None)

        tr_metrics = compute_regression_metrics(y_train, tr_pred)
        va_metrics = compute_regression_metrics(y_val, va_pred)

        clean_params = {
            k.replace("regressor__regressor__", ""): v for k, v in grid.best_params_.items()
        }
        print(
            f"  -> {name}: CV_RMSE=${cv_rmse:,.2f} | Val_RMSE=${va_metrics['RMSE']:,.2f} | "
            f"Val_R2={va_metrics['R2']:.4f} | Val_RMSLE={va_metrics['RMSLE']:.4f} ({elapsed:.1f}s)"
        )

        comparison_rows.append(
            {
                "Model": name,
                "CV_RMSE": cv_rmse,
                "Train_RMSE": tr_metrics["RMSE"],
                "Val_RMSE": va_metrics["RMSE"],
                "Val_MAE": va_metrics["MAE"],
                "Val_MAPE_pct": va_metrics["MAPE_pct"],
                "Val_R2": va_metrics["R2"],
                "Val_RMSLE": va_metrics["RMSLE"],
                "Best_Params": str(clean_params),
                "Search_Time_s": round(elapsed, 2),
            }
        )
        fitted_models[name] = {
            "pipeline": best_pipe,
            "best_params": clean_params,
            "cv_rmse": cv_rmse,
            "tr_metrics": tr_metrics,
            "va_metrics": va_metrics,
            "va_pred": va_pred,
        }

    comparison_df = pd.DataFrame(comparison_rows).sort_values("Val_RMSE", ascending=True).reset_index(drop=True)

    # Chọn mô hình tốt nhất (không tính Baseline)
    stage2_only = [row for row in comparison_rows if row["Model"] != "Baseline (Linear Regression)"]
    best_row = min(stage2_only, key=lambda r: r["Val_RMSE"])
    best_name = best_row["Model"]
    best_info = fitted_models[best_name]
    best_pipeline = best_info["pipeline"]
    best_va_pred = best_info["va_pred"]

    # Đóng gói mô hình ra file .pkl bằng joblib
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    final_model_path = MODELS_DIR / FINAL_MODEL_FILENAME
    joblib.dump(best_pipeline, final_model_path)

    # Kiểm chứng nạp lại .pkl và dự đoán khớp hoàn toàn
    loaded_pipeline = joblib.load(final_model_path)
    reloaded_va_pred = np.clip(loaded_pipeline.predict(X_val_raw), 0.0, None)
    reload_match = bool(np.allclose(best_va_pred, reloaded_va_pred, atol=1e-6))

    # Xuất file dự đoán cuối cùng trên test.csv
    test_pred = np.clip(loaded_pipeline.predict(X_test_raw), 0.0, None)
    submission_path = OUTPUTS_DIR / FINAL_SUBMISSION_FILENAME
    generate_submission(ids=test_ids, predictions=test_pred, output_path=submission_path, expected_rows=len(sample_sub_df))
    verified_sub = load_csv_safely(submission_path)
    sub_aligned = bool(
        len(verified_sub) == len(sample_sub_df)
        and (verified_sub[ID_COL].values == sample_sub_df[ID_COL].values).all()
        and not verified_sub[TARGET_COL].isna().any()
        and (verified_sub[TARGET_COL] >= 0).all()
    )

    # Vẽ các biểu đồ so sánh & chẩn đoán cho Giai đoạn 2
    fig_comp = plot_model_comparison(comparison_df, FIGURES_DIR / "05_stage2_model_comparison.png")
    fig_scatter = plot_best_vs_baseline_scatter(
        y_val, base_va_pred, best_va_pred, best_name, FIGURES_DIR / "06_best_model_actual_vs_predicted.png"
    )
    fig_res = plot_best_model_residuals(
        y_val, best_va_pred, best_name, FIGURES_DIR / "07_best_model_residuals.png"
    )
    fi_res = _extract_feature_importances(best_pipeline)
    fig_fi = None
    if fi_res is not None:
        f_names, f_vals = fi_res
        fig_fi = plot_top_feature_importance(
            f_names, f_vals, best_name, FIGURES_DIR / "08_best_model_feature_importance.png"
        )

    # Phân tích sai số theo phân khúc giá của mô hình tốt nhất
    seg_df = analyze_residuals_by_price_segment(y_val, best_va_pred)

    # Ghi báo cáo kỹ thuật Giai đoạn 2
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "stage2_report.txt"
    rmse_improve_pct = (base_va_metrics["RMSE"] - best_info["va_metrics"]["RMSE"]) / base_va_metrics["RMSE"] * 100.0
    rmsle_improve_pct = (base_va_metrics["RMSLE"] - best_info["va_metrics"]["RMSLE"]) / base_va_metrics["RMSLE"] * 100.0

    lines = [
        "BÁO CÁO TỐI ƯU HÓA & HOÀN THIỆN DỰ ÁN - GIAI ĐOẠN 2",
        f"Thời điểm chạy: {datetime.now().isoformat(timespec='seconds')}",
        "=" * 96,
        "1. BẢNG SO SÁNH HIỆU SUẤT CÁC MÔ HÌNH (TRÊN CÙNG TẬP TRAIN 80% / VAL 20%, RANDOM_STATE=42)",
        "=" * 96,
        comparison_df[
            ["Model", "CV_RMSE", "Train_RMSE", "Val_RMSE", "Val_MAE", "Val_MAPE_pct", "Val_R2", "Val_RMSLE", "Search_Time_s"]
        ].round(4).to_string(index=False),
        "",
        "=" * 96,
        "2. SIÊU THAM SỐ TỐI ƯU TỪ GRIDSEARCHCV (5-FOLD CV)",
        "=" * 96,
    ]
    for row in stage2_only:
        lines.append(f"- {row['Model']}: {row['Best_Params']}")

    lines.extend(
        [
            "",
            "=" * 96,
            f"3. MÔ HÌNH TỐT NHẤT ĐƯỢC CHỌN: {best_name}",
            "=" * 96,
            f"- Val RMSE: ${best_info['va_metrics']['RMSE']:,.2f} (giảm {rmse_improve_pct:.2f}% so với Baseline ${base_va_metrics['RMSE']:,.2f})",
            f"- Val MAE:  ${best_info['va_metrics']['MAE']:,.2f} (Baseline: ${base_va_metrics['MAE']:,.2f})",
            f"- Val R²:   {best_info['va_metrics']['R2']:.4f} (Baseline: {base_va_metrics['R2']:.4f})",
            f"- Val RMSLE:{best_info['va_metrics']['RMSLE']:.4f} (giảm {rmsle_improve_pct:.2f}% so với Baseline {base_va_metrics['RMSLE']:.4f})",
            "",
            "--- Sai số Validation theo 3 phân khúc giá ---",
            seg_df.round(2).to_string(index=False),
            "",
            "=" * 96,
            "4. ĐÓNG GÓI SẢN PHẨM & KIỂM CHỨNG",
            "=" * 96,
            f"- File mô hình Pipeline (.pkl): {final_model_path} | Kiểm chứng nạp lại khớp 100%: {reload_match}",
            f"- File dự đoán Test (.csv):     {submission_path} | Số dòng={len(verified_sub)}, khớp sample_submission={sub_aligned}",
            f"- Biểu đồ đã xuất: {fig_comp}, {fig_scatter}, {fig_res}" + (f", {fig_fi}" if fig_fi else ""),
        ]
    )

    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"\n[Stage 2] Hoàn tất! Báo cáo đã lưu tại: {report_path}")
    print(f"[Stage 2] Mô hình tốt nhất: {best_name} | Val_RMSE=${best_info['va_metrics']['RMSE']:,.2f} | Val_R2={best_info['va_metrics']['R2']:.4f}")


if __name__ == "__main__":
    main()
