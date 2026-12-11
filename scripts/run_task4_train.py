import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    BASELINE_MODEL_FILENAME,
    BASELINE_SUBMISSION_FILENAME,
    DATA_DIR,
    ID_COL,
    MODELS_DIR,
    OUTPUTS_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    SUBMISSION_FILENAME,
    TARGET_COL,
    VAL_SIZE,
)
from src.data_cleaner import (
    AmesDataCleaner,
    filter_train_outliers,
    split_train_validation,
)
from src.data_loader import DataValidationError, load_ames_data, load_csv_safely
from src.model_trainer import BaselineModelTrainer, generate_submission
from src.preprocessor import AmesPreprocessor, extract_features_and_target


def _section_header(title: str) -> str:
    line = "=" * 90
    return f"\n{line}\n{title}\n{line}"


def build_task4_report(
    diagnostics: Dict[str, Any],
    top_pos_df: pd.DataFrame,
    top_neg_df: pd.DataFrame,
    train_audit: Dict[str, Any],
    val_audit: Dict[str, Any],
    test_audit: Dict[str, Any],
    model_path_str: str,
    bundle_verify_match: bool,
    bundle_max_diff: float,
    submission_path_str: str,
    verified_sub_df: pd.DataFrame,
    sample_sub_aligned: str,
) -> str:
    lines: List[str] = ["BÁO CÁO HUẤN LUYỆN MÔ HÌNH CƠ SỞ - TASK 4 (LINEAR REGRESSION)"]

    lines.append(_section_header("1. HUẤN LUYỆN & CHẨN ĐOÁN ĐỘ ỔN ĐỊNH HỆ SỐ (STABILITY DIAGNOSTICS)"))
    lines.append(f"- Mô hình: sklearn.linear_model.LinearRegression (OLS)")
    lines.append(
        f"- Dữ liệu huấn luyện: {diagnostics['n_samples']:,} mẫu x {diagnostics['n_features']} cột "
        f"| Thời gian fit: {diagnostics['train_time_sec']:.4f} giây"
    )
    lines.append(
        f"- Hạng ma trận (matrix_rank): {diagnostics['matrix_rank']} / {diagnostics['n_features']} "
        f"(rank_deficiency = {diagnostics['rank_deficiency']} do đa cộng tuyến cấu trúc)"
    )
    lines.append(f"- Chỉ số điều kiện (condition_number): {diagnostics['condition_number']:.3e}")
    lines.append(
        f"- Cột có phương sai = 0 trên Train 80%: {diagnostics['zero_var_count']} "
        f"({diagnostics['zero_var_cols']})"
    )
    lines.append(
        f"- Hệ số chặn (intercept_): {diagnostics['intercept']:,.2f} USD"
    )
    lines.append(
        f"- Thống kê trọng số (coef_): Min = {diagnostics['coef_min']:,.2f} | "
        f"Max = {diagnostics['coef_max']:,.2f} | Max(|coef|) = {diagnostics['coef_abs_max']:,.2f} | "
        f"L2-norm = {diagnostics['coef_l2_norm']:,.2f}"
    )

    thresh = diagnostics["coef_explosion_threshold"]
    large_cnt = diagnostics["large_coef_count"]
    lines.append(
        f"- Số hệ số vượt ngưỡng cảnh báo (|coef| > {thresh:,.0f} USD): {large_cnt}"
    )
    if large_cnt > 0:
        lines.append("  [CẢNH BÁO] Phát hiện các hệ số có độ lớn bất thường:")
        lines.append(pd.DataFrame(diagnostics["large_coef_details"]).head(15).to_string(index=False))

    lines.append("\n--- Top 10 hệ số DƯƠNG lớn nhất (USD) ---")
    lines.append(top_pos_df.round(2).to_string(index=False))

    lines.append("\n--- Top 10 hệ số ÂM lớn nhất (USD) ---")
    lines.append(top_neg_df.round(2).to_string(index=False))

    lines.append(_section_header("2. KIỂM TRA PHÂN PHỐI GIÁ DỰ ĐOÁN (CLIP >= 0.0 USD)"))
    for label, audit in [
        ("Train 80%", train_audit),
        ("Val   20%", val_audit),
        ("Test     ", test_audit),
    ]:
        lines.append(
            f"- {label} (n={audit['n_samples']:,}): "
            f"âm trước clip={audit['n_negative_raw']} (raw_min={audit['raw_min']:,.2f}) | "
            f"Sau clip -> Min={audit['final_min']:,.2f} | Median={audit['final_median']:,.2f} | "
            f"Mean={audit['final_mean']:,.2f} | Max={audit['final_max']:,.2f}"
        )

    lines.append(_section_header("3. KIỂM CHỨNG LƯU & TẢI TRỌN BỘ ARTIFACT (.JOBLIB)"))
    lines.append(f"- Đường dẫn model bundle: {model_path_str}")
    lines.append(
        f"- Kiểm tra suy luận end-to-end từ raw_test sau khi tải lại bundle: "
        f"khớp 100% = {bundle_verify_match} (max_abs_diff = {bundle_max_diff:.3e})"
    )

    lines.append(_section_header("4. KIỂM CHỨNG FILE DỰ ĐOÁN TEST (SUBMISSION)"))
    lines.append(f"- Đường dẫn file: {submission_path_str}")
    lines.append(
        f"- Kích thước: {verified_sub_df.shape[0]:,} dòng x {verified_sub_df.shape[1]} cột "
        f"| Tên cột: {list(verified_sub_df.columns)}"
    )
    lines.append(
        f"- Phạm vi {ID_COL}: [{verified_sub_df[ID_COL].min()} .. {verified_sub_df[ID_COL].max()}] "
        f"| NaN: {int(verified_sub_df.isna().sum().sum())}"
    )
    lines.append(f"- Đối chiếu với {SUBMISSION_FILENAME}: {sample_sub_aligned}")
    lines.append("\n--- 5 dòng đầu của outputs/baseline_submission.csv ---")
    lines.append(verified_sub_df.head(5).to_string(index=False))

    return "\n".join(lines)


def main() -> int:
    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 140)

    try:
        raw_train, raw_test, _ = load_ames_data(DATA_DIR)
    except (FileNotFoundError, IsADirectoryError, DataValidationError) as exc:
        print(f"[LỖI DỮ LIỆU] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[LỖI KHÔNG MONG ĐỢI] {exc}", file=sys.stderr)
        return 1

    train_split_raw, val_split_raw = split_train_validation(raw_train)
    train_split_no_outliers, _ = filter_train_outliers(train_split_raw)

    cleaner = AmesDataCleaner()
    train_clean = cleaner.fit_transform(train_split_no_outliers)
    val_clean = cleaner.transform(val_split_raw)
    test_clean = cleaner.transform(raw_test)

    _, y_train, _ = extract_features_and_target(train_clean)
    _, y_val, _ = extract_features_and_target(val_clean)
    _, _, test_ids = extract_features_and_target(test_clean)

    if y_train is None or y_val is None:
        print(f"[LỖI] Thiếu cột mục tiêu '{TARGET_COL}' ở tập Train/Val.", file=sys.stderr)
        return 1

    preprocessor = AmesPreprocessor()
    X_train = preprocessor.fit_transform(train_clean)
    X_val = preprocessor.transform(val_clean)
    X_test = preprocessor.transform(test_clean)
    feature_names = preprocessor.get_feature_names_out()

    trainer = BaselineModelTrainer()
    diagnostics = trainer.train(X_train, y_train, feature_names=feature_names)
    top_pos_df, top_neg_df = trainer.get_top_coefficients(feature_names, top_n=10)

    train_audit = trainer.predict_with_audit(X_train, clip_non_negative=True)
    val_audit = trainer.predict_with_audit(X_val, clip_non_negative=True)
    test_audit = trainer.predict_with_audit(X_test, clip_non_negative=True)

    model_path = MODELS_DIR / BASELINE_MODEL_FILENAME
    metadata = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "model_type": "LinearRegression",
        "random_state": RANDOM_STATE,
        "val_size": VAL_SIZE,
        "target_unit": "USD",
        "n_raw_features": 79,
        "n_encoded_features": len(feature_names),
    }
    trainer.save_bundle(
        save_path=model_path,
        cleaner=cleaner,
        preprocessor=preprocessor,
        metadata=metadata,
    )

    reloaded_bundle = BaselineModelTrainer.load_bundle(model_path)
    reloaded_test_clean = reloaded_bundle["cleaner"].transform(raw_test)
    reloaded_X_test = reloaded_bundle["preprocessor"].transform(reloaded_test_clean)
    reloaded_raw_preds = reloaded_bundle["model"].predict(reloaded_X_test)
    reloaded_preds = np.clip(reloaded_raw_preds, a_min=0.0, a_max=None)

    max_abs_diff = float(np.max(np.abs(test_audit["predictions"] - reloaded_preds)))
    bundle_verify_match = bool(np.allclose(test_audit["predictions"], reloaded_preds, atol=1e-9))
    if not bundle_verify_match:
        print(
            f"[LỖI] Dự đoán sau khi tải lại bundle không khớp (max_diff={max_abs_diff})!",
            file=sys.stderr,
        )
        return 1

    submission_path = OUTPUTS_DIR / BASELINE_SUBMISSION_FILENAME
    verified_sub_df = generate_submission(
        ids=test_ids,
        predictions=test_audit["predictions"],
        output_path=submission_path,
        expected_rows=len(raw_test),
    )

    sample_sub_path = DATA_DIR / SUBMISSION_FILENAME
    if sample_sub_path.exists():
        sample_df = load_csv_safely(sample_sub_path)
        cols_ok = list(verified_sub_df.columns) == list(sample_df.columns)
        rows_ok = len(verified_sub_df) == len(sample_df)
        ids_ok = verified_sub_df[ID_COL].equals(sample_df[ID_COL])
        sample_sub_aligned = (
            f"columns_match={cols_ok}, row_count_match={rows_ok}, id_exact_match={ids_ok}"
        )
    else:
        sample_sub_aligned = "Không tìm thấy sample_submission.csv trong data/ để đối chiếu."

    report_text = build_task4_report(
        diagnostics=diagnostics,
        top_pos_df=top_pos_df,
        top_neg_df=top_neg_df,
        train_audit=train_audit,
        val_audit=val_audit,
        test_audit=test_audit,
        model_path_str=str(model_path),
        bundle_verify_match=bundle_verify_match,
        bundle_max_diff=max_abs_diff,
        submission_path_str=str(submission_path),
        verified_sub_df=verified_sub_df,
        sample_sub_aligned=sample_sub_aligned,
    )

    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "task4_train_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nĐã lưu báo cáo huấn luyện tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
