import io
from typing import Any, Dict, List
import numpy as np
import pandas as pd

from src.config import (
    ID_COL,
    MEANINGFUL_NA_COLS,
    NUMERIC_AS_CATEGORICAL_COLS,
    TARGET_COL,
)


def _section_header(title: str) -> str:
    line = "=" * 90
    return f"\n{line}\n{title}\n{line}"


def get_dataframe_info_str(df: pd.DataFrame, name: str) -> str:
    """Trích xuất kết quả chuẩn của df.info() thành chuỗi."""
    buffer = io.StringIO()
    df.info(buf=buffer, verbose=True, show_counts=True)
    return f"--- {name}.info() ---\n{buffer.getvalue().strip()}"


def profile_shape_and_duplicates(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Kiểm tra kích thước, phạm vi Id và dòng trùng lặp."""
    lines = [_section_header("1. KÍCH THƯỚC DỮ LIỆU (SHAPE) & KIỂM TRA TRÙNG LẶP")]

    train_dup_all = int(train_df.duplicated().sum())
    test_dup_all = int(test_df.duplicated().sum())

    train_feat_cols = [c for c in train_df.columns if c != ID_COL]
    test_feat_cols = [c for c in test_df.columns if c != ID_COL]
    train_dup_no_id = int(train_df.duplicated(subset=train_feat_cols).sum())
    test_dup_no_id = int(test_df.duplicated(subset=test_feat_cols).sum())

    lines.append(f"- train.csv shape: {train_df.shape[0]:,} dòng x {train_df.shape[1]} cột")
    lines.append(f"- test.csv  shape: {test_df.shape[0]:,} dòng x {test_df.shape[1]} cột")
    lines.append(
        f"- Phạm vi {ID_COL}: train [{train_df[ID_COL].min()} .. {train_df[ID_COL].max()}], "
        f"test [{test_df[ID_COL].min()} .. {test_df[ID_COL].max()}]"
    )
    lines.append(
        f"- Dòng trùng lặp hoàn toàn: train = {train_dup_all}, test = {test_dup_all}"
    )
    lines.append(
        f"- Dòng trùng lặp (bỏ qua '{ID_COL}'): train = {train_dup_no_id}, test = {test_dup_no_id}"
    )
    return "\n".join(lines)


def profile_schema_and_info(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    validation_summary: Dict[str, Any],
) -> str:
    """Kiểm tra schema, kiểu dữ liệu thực tế và df.info()."""
    lines = [_section_header("2. KIỂM TRA SCHEMA, KIỂU DỮ LIỆU & PANDAS INFO()")]

    lines.append(
        f"- Số lượng features: train = {validation_summary['train_feature_count']}, "
        f"test = {validation_summary['test_feature_count']}"
    )
    lines.append(
        f"- Tính duy nhất của '{ID_COL}': "
        f"train_unique={validation_summary['train_id_unique']} (null={validation_summary['train_id_nulls']}), "
        f"test_unique={validation_summary['test_id_unique']} (null={validation_summary['test_id_nulls']}), "
        f"overlap={validation_summary['id_overlap_count']}"
    )
    lines.append(f"- Thứ tự cột features khớp nhau: {validation_summary['same_feature_order']}")
    lines.append(f"- Cột có ở train nhưng thiếu ở test: {validation_summary['missing_in_test']}")
    lines.append(f"- Cột dư ở test: {validation_summary['extra_in_test']}")

    sub_check = validation_summary.get("submission_check", {})
    if sub_check.get("present"):
        lines.append(
            f"- Kiểm tra sample_submission.csv: shape={sub_check['shape']}, "
            f"columns_match={sub_check['columns_match']}, "
            f"row_count_match_test={sub_check['row_count_match_test']}, "
            f"id_exact_match_test={sub_check['id_exact_match_test']}"
        )
    else:
        lines.append("- sample_submission.csv: Không tìm thấy trong thư mục data/ (bỏ qua kiểm tra).")

    mismatches = validation_summary.get("dtype_mismatches", [])
    lines.append(f"\n- Số cột bị lệch dtype giữa train và test: {len(mismatches)}")
    if mismatches:
        mismatch_df = pd.DataFrame(mismatches)
        lines.append(mismatch_df.to_string(index=False))

    lines.append("\n- Tổng hợp số cột theo kiểu dữ liệu (train.csv):")
    lines.append(train_df.dtypes.astype(str).value_counts().to_string())

    lines.append("\n- Tổng hợp số cột theo kiểu dữ liệu (test.csv):")
    lines.append(test_df.dtypes.astype(str).value_counts().to_string())

    lines.append("\n" + get_dataframe_info_str(train_df, "train_df"))
    lines.append("\n" + get_dataframe_info_str(test_df, "test_df"))
    return "\n".join(lines)


def profile_target(train_df: pd.DataFrame) -> str:
    """Phân tích biến mục tiêu SalePrice trên tập train."""
    lines = [_section_header(f"3. PHÂN PHỐI BIẾN MỤC TIÊU ({TARGET_COL})")]
    target = train_df[TARGET_COL]

    n_missing = int(target.isna().sum())
    n_non_pos = int((target <= 0).sum())
    quantiles = target.quantile([0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99])

    raw_skew = float(target.skew())
    raw_kurt = float(target.kurt())

    lines.append(f"- Kiểu dữ liệu: {target.dtype} | Số mẫu: {len(target):,}")
    lines.append(f"- Giá trị thiếu (NaN): {n_missing} | Giá trị <= 0: {n_non_pos}")
    lines.append(
        f"- Min: {target.min():,.2f} | Mean: {target.mean():,.2f} | "
        f"Median: {target.median():,.2f} | Max: {target.max():,.2f} | Std: {target.std():,.2f}"
    )
    lines.append(f"- Độ lệch (Skewness): {raw_skew:.4f} | Độ nhọn (Kurtosis): {raw_kurt:.4f}")

    if n_non_pos == 0 and n_missing == 0:
        log_target = np.log1p(target)
        lines.append(
            f"- Sau biến đổi thử nghiệm np.log1p({TARGET_COL}) (tham khảo cho các bước sau): "
            f"Skewness = {log_target.skew():.4f}, Kurtosis = {log_target.kurt():.4f}"
        )

    q_str = " | ".join([f"P{int(k * 100):02d}={v:,.0f}" for k, v in quantiles.items()])
    lines.append(f"- Các phân vị (USD): {q_str}")
    return "\n".join(lines)


def profile_numeric_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Thống kê mô tả (describe) cho nhóm biến số."""
    lines = [_section_header("4. THỐNG KÊ MÔ TẢ BIẾN SỐ (NUMERIC DESCRIBE)")]

    num_cols = [
        c
        for c in train_df.select_dtypes(include=[np.number]).columns
        if c not in (ID_COL, TARGET_COL)
    ]

    desc_train = train_df[num_cols].describe().T
    desc_train["missing"] = train_df[num_cols].isna().sum()
    desc_train["zero_pct"] = (train_df[num_cols] == 0).mean() * 100
    desc_train["skew"] = train_df[num_cols].skew(numeric_only=True)

    cols_order = ["count", "missing", "mean", "std", "min", "50%", "max", "zero_pct", "skew"]
    lines.append(f"--- Tập TRAIN ({len(num_cols)} numeric features, loại '{ID_COL}' & '{TARGET_COL}') ---")
    lines.append(desc_train[cols_order].round(3).to_string())

    # Tóm tắt nhanh các biến số ở tập test có chênh lệch lớn hoặc có missing
    desc_test = test_df[num_cols].describe().T
    desc_test["missing"] = test_df[num_cols].isna().sum()
    lines.append(f"\n--- Tập TEST ({len(num_cols)} numeric features) ---")
    lines.append(
        desc_test[["count", "missing", "mean", "std", "min", "50%", "max"]].round(3).to_string()
    )

    # Kiểm tra các cột số mang bản chất categorical (ví dụ MSSubClass)
    for col in NUMERIC_AS_CATEGORICAL_COLS:
        if col in train_df.columns:
            tr_vals = set(train_df[col].dropna().unique())
            te_vals = set(test_df[col].dropna().unique())
            unseen = sorted(te_vals - tr_vals)
            lines.append(
                f"\n- Lưu ý cột '{col}' (int nhưng là categorical): "
                f"train unique={len(tr_vals)}, test unique={len(te_vals)}, "
                f"giá trị chỉ có ở test={unseen}"
            )
    return "\n".join(lines)


def profile_categorical_features(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Thống kê mô tả (describe) cho nhóm biến phân loại (object/string)."""
    lines = [_section_header("5. THỐNG KÊ MÔ TẢ BIẾN PHÂN LOẠI (CATEGORICAL DESCRIBE)")]

    cat_cols = list(train_df.select_dtypes(include=["object", "string", "category"]).columns)
    records: List[Dict[str, Any]] = []

    for col in cat_cols:
        tr_ser = train_df[col].dropna().astype(str)
        te_ser = test_df[col].dropna().astype(str)

        tr_n = len(tr_ser)
        tr_unique = tr_ser.nunique()
        top_val = tr_ser.mode().iloc[0] if tr_n > 0 else None
        top_freq = int((tr_ser == top_val).sum()) if top_val is not None else 0
        top_pct = (top_freq / tr_n * 100) if tr_n > 0 else 0.0

        unseen_in_test = sorted(set(te_ser.unique()) - set(tr_ser.unique()))

        records.append(
            {
                "column": col,
                "train_non_null": tr_n,
                "train_missing": int(train_df[col].isna().sum()),
                "train_unique": tr_unique,
                "top_value": top_val,
                "top_pct(%)": round(top_pct, 2),
                "test_missing": int(test_df[col].isna().sum()),
                "unseen_in_test": unseen_in_test if unseen_in_test else "-",
            }
        )

    cat_summary_df = pd.DataFrame(records).set_index("column")
    lines.append(f"Tổng số cột phân loại: {len(cat_cols)}")
    lines.append(cat_summary_df.to_string())

    dominant_cols = cat_summary_df[cat_summary_df["top_pct(%)"] >= 95.0]
    if not dominant_cols.empty:
        lines.append("\n- Cảnh báo biến ít biến thiên (1 giá trị chiếm >= 95% trên train):")
        lines.append(dominant_cols[["train_unique", "top_value", "top_pct(%)"]].to_string())

    return "\n".join(lines)


def profile_missing_values(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """Thống kê đầy đủ các cột có giá trị thiếu ở train hoặc test, phân loại rõ 2 nhóm."""
    lines = [_section_header("6. KIỂM KÊ GIÁ TRỊ KHUYẾT THIẾU (MISSING VALUES)")]

    feature_cols = [c for c in train_df.columns if c not in (ID_COL, TARGET_COL)]
    records: List[Dict[str, Any]] = []

    for col in feature_cols:
        tr_miss = int(train_df[col].isna().sum())
        te_miss = int(test_df[col].isna().sum()) if col in test_df.columns else -1
        if tr_miss > 0 or te_miss > 0:
            category = (
                "Meaningful NA (Không có tiện ích -> 'None')"
                if col in MEANINGFUL_NA_COLS
                else "True Missing (Cần Impute ở Task 2)"
            )
            records.append(
                {
                    "column": col,
                    "dtype_train": str(train_df[col].dtype),
                    "train_missing": tr_miss,
                    "train_pct(%)": round(tr_miss / len(train_df) * 100, 2),
                    "test_missing": te_miss,
                    "test_pct(%)": round(te_miss / len(test_df) * 100, 2) if te_miss >= 0 else None,
                    "classification": category,
                }
            )

    if not records:
        lines.append("Không phát hiện giá trị khuyết thiếu ở cả train và test.")
        return "\n".join(lines)

    miss_df = (
        pd.DataFrame(records)
        .sort_values(by=["classification", "train_missing", "test_missing"], ascending=[True, False, False])
        .set_index("column")
    )
    lines.append(f"Tổng số cột có ít nhất 1 giá trị NaN (train hoặc test): {len(miss_df)}")
    lines.append(miss_df.to_string())
    return "\n".join(lines)


def profile_outliers_and_anomalies(train_df: pd.DataFrame, test_df: pd.DataFrame) -> str:
    """
    Phát hiện dấu hiệu ngoại lệ (Outliers) trên tập train bằng IQR (1.5x & 3.0x),
    tương quan với SalePrice và các kiểm tra logic nghiệp vụ bất động sản.
    """
    lines = [_section_header("7. DẤU HIỆU NGOẠI LỆ (OUTLIERS) & BẤT THƯỜNG NGHIỆP VỤ")]

    num_cols = [
        c
        for c in train_df.select_dtypes(include=[np.number]).columns
        if c not in (ID_COL,)
    ]

    # 7.1 Thống kê IQR trên train
    iqr_records: List[Dict[str, Any]] = []
    correlations = train_df[num_cols].corr(numeric_only=True)[TARGET_COL]

    for col in num_cols:
        if col in NUMERIC_AS_CATEGORICAL_COLS:
            continue
        series = train_df[col].dropna()
        if series.empty:
            continue

        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        zero_pct = float((series == 0).mean() * 100)

        lower_15 = q1 - 1.5 * iqr
        upper_15 = q3 + 1.5 * iqr
        lower_30 = q1 - 3.0 * iqr
        upper_30 = q3 + 3.0 * iqr

        out_15 = int(((series < lower_15) | (series > upper_15)).sum())
        out_30 = int(((series < lower_30) | (series > upper_30)).sum())

        iqr_records.append(
            {
                "column": col,
                "corr_SalePrice": round(float(correlations.get(col, np.nan)), 4),
                "min": round(float(series.min()), 2),
                "Q1": round(q1, 2),
                "Q3": round(q3, 2),
                "max": round(float(series.max()), 2),
                "zero_pct(%)": round(zero_pct, 1),
                "outliers_1.5IQR": out_15,
                "outliers_3.0IQR": out_30,
            }
        )

    iqr_df = (
        pd.DataFrame(iqr_records)
        .sort_values(by=["outliers_3.0IQR", "outliers_1.5IQR"], ascending=False)
        .set_index("column")
    )
    lines.append("--- Bảng phát hiện ngoại lệ theo IQR trên tập TRAIN (sắp xếp theo mức cực đoan 3.0xIQR) ---")
    lines.append("(Lưu ý: Các cột có zero_pct > 75% như PoolArea, EnclosedPorch bị IQR gắn cờ do Q1=Q3=0)")
    lines.append(iqr_df.to_string())

    # 7.2 Kiểm tra top 5 giá trị lớn nhất ở các biến liên tục có tương quan cao & có dấu hiệu outlier
    lines.append("\n--- Top 5 giá trị cao nhất ở các biến quan trọng có tương quan mạnh với SalePrice ---")
    top_corr_features = [
        col
        for col, corr in correlations.drop(labels=[TARGET_COL], errors="ignore")
        .abs()
        .sort_values(ascending=False)
        .items()
        if col not in NUMERIC_AS_CATEGORICAL_COLS and float(train_df[col].nunique()) > 20
    ][:5]

    # Bổ sung LotArea nếu chưa nằm trong top 5 để kiểm tra diện tích đất ngoại lệ
    if "LotArea" in train_df.columns and "LotArea" not in top_corr_features:
        top_corr_features.append("LotArea")

    for col in top_corr_features:
        top5 = train_df.nlargest(5, col)[[ID_COL, col, "OverallQual", TARGET_COL]]
        lines.append(f"\nTop 5 '{col}' cao nhất (corr={correlations[col]:.3f}):")
        lines.append(top5.to_string(index=False))

    # 7.3 Kiểm tra bất thường logic nghiệp vụ trên cả train và test
    lines.append("\n--- Kiểm tra logic nghiệp vụ (Sanity Checks) ---")
    for name, df in [("train.csv", train_df), ("test.csv", test_df)]:
        anomalies: List[str] = []

        # Giá trị âm ở các biến không thể âm
        non_neg_cols = [c for c in num_cols if c in df.columns and c != TARGET_COL]
        neg_cols = [c for c in non_neg_cols if (df[c].dropna() < 0).any()]
        if neg_cols:
            anomalies.append(f"Cột có giá trị âm: {neg_cols}")

        # Năm xây/sửa/garage bất thường so với YrSold hoặc năm tương lai
        for yr_col in ["YearBuilt", "YearRemodAdd", "GarageYrBlt"]:
            if yr_col in df.columns and "YrSold" in df.columns:
                bad_future = df[df[yr_col] > df["YrSold"]][[ID_COL, yr_col, "YrSold"]]
                if not bad_future.empty:
                    anomalies.append(
                        f"{yr_col} > YrSold ({len(bad_future)} dòng): "
                        f"{bad_future.head(5).to_dict(orient='records')}"
                    )

        # Kiểm tra Tổng diện tích tầng 1 + tầng 2 + LowQualFinSF == GrLivArea
        if all(c in df.columns for c in ["1stFlrSF", "2ndFlrSF", "LowQualFinSF", "GrLivArea"]):
            diff_grliv = (
                df["1stFlrSF"] + df["2ndFlrSF"] + df["LowQualFinSF"] - df["GrLivArea"]
            ).abs()
            mismatch_grliv = int((diff_grliv > 0).sum())
            if mismatch_grliv > 0:
                anomalies.append(f"1stFlrSF + 2ndFlrSF + LowQualFinSF != GrLivArea: {mismatch_grliv} dòng")

        # Kiểm tra Tổng diện tích hầm BsmtFinSF1 + BsmtFinSF2 + BsmtUnfSF == TotalBsmtSF
        if all(c in df.columns for c in ["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF"]):
            bsmt_sub = df[["BsmtFinSF1", "BsmtFinSF2", "BsmtUnfSF", "TotalBsmtSF"]].dropna()
            diff_bsmt = (
                bsmt_sub["BsmtFinSF1"]
                + bsmt_sub["BsmtFinSF2"]
                + bsmt_sub["BsmtUnfSF"]
                - bsmt_sub["TotalBsmtSF"]
            ).abs()
            mismatch_bsmt = int((diff_bsmt > 0).sum())
            if mismatch_bsmt > 0:
                anomalies.append(f"Tổng thành phần hầm != TotalBsmtSF: {mismatch_bsmt} dòng")

        if anomalies:
            lines.append(f"[{name}] Phát hiện bất thường:")
            for item in anomalies:
                lines.append(f"  * {item}")
        else:
            lines.append(f"[{name}] Không phát hiện bất thường ở các kiểm tra logic cơ bản.")

    return "\n".join(lines)


def generate_full_eda_report(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    validation_summary: Dict[str, Any],
) -> str:
    """Tổng hợp toàn bộ báo cáo khám phá dữ liệu cho Task 1."""
    sections = [
        "BÁO CÁO KHÁM PHÁ DỮ LIỆU THỰC TẾ - TASK 1 (AMES HOUSING)",
        profile_shape_and_duplicates(train_df, test_df),
        profile_schema_and_info(train_df, test_df, validation_summary),
        profile_target(train_df),
        profile_numeric_features(train_df, test_df),
        profile_categorical_features(train_df, test_df),
        profile_missing_values(train_df, test_df),
        profile_outliers_and_anomalies(train_df, test_df),
    ]
    return "\n".join(sections)