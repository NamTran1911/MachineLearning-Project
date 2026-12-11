import sys
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATA_DIR,
    ID_COL,
    REPORTS_DIR,
    TARGET_COL,
)
from src.data_cleaner import (
    AmesDataCleaner,
    filter_train_outliers,
    split_train_validation,
)
from src.data_loader import DataValidationError, load_ames_data
from src.preprocessor import AmesPreprocessor, extract_features_and_target


def _section_header(title: str) -> str:
    line = "=" * 90
    return f"\n{line}\n{title}\n{line}"


def build_task3_report(
    preprocessor: AmesPreprocessor,
    X_train_df: pd.DataFrame,
    X_val_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
    y_train: np.ndarray,
    y_val: np.ndarray,
    test_clean: pd.DataFrame,
) -> str:
    lines: List[str] = ["BÁO CÁO KIỂM CHỨNG TIỀN XỬ LÝ DỮ LIỆU - TASK 3 (AMES HOUSING)"]

    feature_names = preprocessor.get_feature_names_out()
    n_num = len(preprocessor.numeric_cols_)
    n_ord = len(preprocessor.ordinal_cols_)
    n_scaled = preprocessor.n_scaled_features_
    n_ohe = len(feature_names) - n_scaled

    lines.append(_section_header("1. KÍCH THƯỚC MA TRẬN ĐẦU RA & CƠ CẤU CỘT SAU ENCODING"))
    lines.append(
        f"- Đầu vào gốc: {n_num} numeric + {n_ord} ordinal + {len(preprocessor.nominal_cols_)} nominal "
        f"(24 Nominal + MSSubClass) = {n_num + n_ord + len(preprocessor.nominal_cols_)} features"
    )
    lines.append(
        f"- Đầu ra sau Encoding: {n_num} (numeric scaled) + {n_ord} (ordinal scaled) + {n_ohe} (One-Hot 0/1) "
        f"= {len(feature_names)} cột đặc trưng"
    )
    lines.append(f"- X_train shape: {X_train_df.shape} | y_train shape: {y_train.shape} (đơn vị: USD)")
    lines.append(f"- X_val   shape: {X_val_df.shape} | y_val   shape: {y_val.shape} (đơn vị: USD)")
    lines.append(f"- X_test  shape: {X_test_df.shape}")

    lines.append(_section_header("2. KIỂM TRA TÍNH TOÀN VẸN SỐ HỌC (0 NaN, 0 Inf, DTYPE & ONE-HOT)"))
    for name, df in [("X_train", X_train_df), ("X_val", X_val_df), ("X_test", X_test_df)]:
        arr = df.to_numpy()
        n_nan = int(np.isnan(arr).sum())
        n_inf = int(np.isinf(arr).sum())
        ohe_arr = arr[:, n_scaled:]
        ohe_unique = np.unique(ohe_arr)
        lines.append(
            f"- {name:7s}: dtype={arr.dtype}, NaN={n_nan}, Inf={n_inf}, "
            f"One-Hot unique values={ohe_unique.tolist()}"
        )

    lines.append(_section_header("3. KIỂM CHỨNG CHỐNG DATA LEAKAGE TRÊN 54 CỘT SCALED (35 NUMERIC + 19 ORDINAL)"))
    scaled_cols = feature_names[:n_scaled]

    tr_means = X_train_df[scaled_cols].mean(axis=0)
    tr_stds = X_train_df[scaled_cols].std(axis=0, ddof=0)
    va_means = X_val_df[scaled_cols].mean(axis=0)
    va_stds = X_val_df[scaled_cols].std(axis=0, ddof=0)
    te_means = X_test_df[scaled_cols].mean(axis=0)
    te_stds = X_test_df[scaled_cols].std(axis=0, ddof=0)

    lines.append(
        f"- Train 80% (fit StandardScaler): min(mean)={tr_means.min():.6f}, max(mean)={tr_means.max():.6f} | "
        f"min(std)={tr_stds.min():.6f}, max(std)={tr_stds.max():.6f}"
    )
    lines.append(
        f"- Val   20% (transform only)    : min(mean)={va_means.min():.4f}, max(mean)={va_means.max():.4f} | "
        f"min(std)={va_stds.min():.4f}, max(std)={va_stds.max():.4f}"
    )
    lines.append(
        f"- Test      (transform only)    : min(mean)={te_means.min():.4f}, max(mean)={te_means.max():.4f} | "
        f"min(std)={te_stds.min():.4f}, max(std)={te_stds.max():.4f}"
    )

    sample_cols = ["LotFrontage", "LotArea", "GrLivArea", "OverallQual", "ExterQual", "KitchenQual"]
    sample_stats = []
    for col in sample_cols:
        sample_stats.append(
            {
                "column": col,
                "train_mean": round(float(tr_means[col]), 6),
                "train_std": round(float(tr_stds[col]), 6),
                "val_mean": round(float(va_means[col]), 4),
                "val_std": round(float(va_stds[col]), 4),
                "test_mean": round(float(te_means[col]), 4),
                "test_std": round(float(te_stds[col]), 4),
            }
        )
    lines.append("\n- Minh họa 6 cột tiêu biểu (3 Numeric + OverallQual + 2 Ordinal):")
    lines.append(pd.DataFrame(sample_stats).to_string(index=False))

    lines.append(_section_header("4. KIỂM TRA XỬ LÝ GIÁ TRỊ LẠ (MSSubClass = 150 & UNSEEN CATEGORIES)"))
    mssub_ohe_cols = [c for c in feature_names if c.startswith("MSSubClass_")]
    lines.append(f"- Số cột One-Hot sinh ra cho MSSubClass từ Train 80%: {len(mssub_ohe_cols)}")
    lines.append(f"  Danh sách: {mssub_ohe_cols}")

    idx_150 = test_clean.index[test_clean["MSSubClass"] == 150]
    if len(idx_150) > 0:
        row_150_ids = test_clean.loc[idx_150, ID_COL].tolist()
        row_150_ohe_sums = X_test_df.loc[idx_150, mssub_ohe_cols].sum(axis=1).tolist()
        lines.append(
            f"- Dòng có MSSubClass = 150 trong test.csv: Id={row_150_ids} -> "
            f"Tổng vector One-Hot MSSubClass_* = {row_150_ohe_sums} (kỳ vọng = 0.0, không lỗi)"
        )
    else:
        lines.append("- Không tìm thấy MSSubClass = 150 trong test_clean.")

    unseen_summary = []
    for nom_col in preprocessor.nominal_cols_:
        ohe_group = [c for c in feature_names if c.startswith(f"{nom_col}_")]
        val_zero_rows = int((X_val_df[ohe_group].sum(axis=1) == 0).sum())
        test_zero_rows = int((X_test_df[ohe_group].sum(axis=1) == 0).sum())
        if val_zero_rows > 0 or test_zero_rows > 0:
            unseen_summary.append(
                {
                    "column": nom_col,
                    "val_unknown_rows": val_zero_rows,
                    "test_unknown_rows": test_zero_rows,
                }
            )
    if unseen_summary:
        lines.append("\n- Tổng hợp các cột có nhãn chỉ xuất hiện ở Val hoặc Test (đã xử lý an toàn thành all-0):")
        lines.append(pd.DataFrame(unseen_summary).to_string(index=False))
    else:
        lines.append("\n- Không có thêm nhãn lạ nào ngoài MSSubClass=150.")

    lines.append(_section_header("5. BIẾN MỤC TIÊU SalePrice (GIỮ NGUYÊN THANG ĐO USD)"))
    lines.append(
        f"- y_train (n={len(y_train):,}): Min={y_train.min():,.0f} | "
        f"Mean={y_train.mean():,.2f} | Median={np.median(y_train):,.0f} | Max={y_train.max():,.0f}"
    )
    lines.append(
        f"- y_val   (n={len(y_val):,}): Min={y_val.min():,.0f} | "
        f"Mean={y_val.mean():,.2f} | Median={np.median(y_val):,.0f} | Max={y_val.max():,.0f}"
    )

    return "\n".join(lines)


def main() -> int:
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.width", 160)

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
    if y_train is None or y_val is None:
        print(f"[LỖI] Không tìm thấy cột '{TARGET_COL}' ở tập Train/Val.", file=sys.stderr)
        return 1

    preprocessor = AmesPreprocessor()
    preprocessor.fit(train_clean)

    X_train_df = preprocessor.transform_to_dataframe(train_clean)
    X_val_df = preprocessor.transform_to_dataframe(val_clean)
    X_test_df = preprocessor.transform_to_dataframe(test_clean)

    report_text = build_task3_report(
        preprocessor=preprocessor,
        X_train_df=X_train_df,
        X_val_df=X_val_df,
        X_test_df=X_test_df,
        y_train=y_train,
        y_val=y_val,
        test_clean=test_clean,
    )

    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "task3_preprocess_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nĐã lưu báo cáo tiền xử lý tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
