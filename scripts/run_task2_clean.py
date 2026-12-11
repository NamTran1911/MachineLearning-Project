import sys
from pathlib import Path
from typing import List
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import (
    DATA_DIR,
    ID_COL,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COL,
    VAL_SIZE,
)
from src.data_cleaner import (
    AmesDataCleaner,
    filter_train_outliers,
    split_train_validation,
)
from src.data_loader import DataValidationError, load_ames_data


def _section_header(title: str) -> str:
    line = "=" * 90
    return f"\n{line}\n{title}\n{line}"


def build_task2_verification_report(
    raw_train: pd.DataFrame,
    raw_test: pd.DataFrame,
    train_split_raw: pd.DataFrame,
    val_split_raw: pd.DataFrame,
    removed_outliers: pd.DataFrame,
    cleaner: AmesDataCleaner,
    train_clean: pd.DataFrame,
    val_clean: pd.DataFrame,
    test_clean: pd.DataFrame,
) -> str:
    lines: List[str] = ["BÁO CÁO KIỂM CHỨNG LÀM SẠCH DỮ LIỆU - TASK 2 (AMES HOUSING)"]

    lines.append(_section_header("1. CHIA TẬP TRAIN/VALIDATION & LỌC OUTLIERS (CHỈ TRÊN TRAIN 80%)"))
    lines.append(f"- Cấu hình: VAL_SIZE = {VAL_SIZE}, RANDOM_STATE = {RANDOM_STATE}")
    lines.append(f"- train.csv gốc: {raw_train.shape[0]:,} dòng x {raw_train.shape[1]} cột")
    lines.append(f"- Train 80% trước lọc outlier: {train_split_raw.shape[0]:,} dòng")
    lines.append(f"- Validation 20% (giữ nguyên không lọc outlier): {val_split_raw.shape[0]:,} dòng")
    lines.append(f"- test.csv (giữ nguyên toàn bộ dòng): {raw_test.shape[0]:,} dòng")

    lines.append(f"\n- Số dòng outlier bị loại khỏi Train 80%: {len(removed_outliers)}")
    if not removed_outliers.empty:
        lines.append(
            removed_outliers[[ID_COL, "GrLivArea", "TotalBsmtSF", "OverallQual", TARGET_COL]].to_string(
                index=False
            )
        )

    val_extreme = val_split_raw[
        (val_split_raw["GrLivArea"] > 4000) & (val_split_raw[TARGET_COL] < 300000)
    ]
    lines.append(
        f"- Điểm cực đoan (GrLivArea > 4000 & SalePrice < 300000) nằm trong Validation 20% "
        f"(được GIỮ NGUYÊN để đánh giá khách quan): {len(val_extreme)}"
    )
    if not val_extreme.empty:
        lines.append(
            val_extreme[[ID_COL, "GrLivArea", "TotalBsmtSF", "OverallQual", TARGET_COL]].to_string(
                index=False
            )
        )

    lines.append(f"- Train 80% sau lọc outlier: {train_clean.shape[0]:,} dòng x {train_clean.shape[1]} cột")

    lines.append(_section_header("2. KIỂM TRA MISSING VALUES SAU KHI LÀM SẠCH (PHẢI = 0)"))
    tr_nulls = int(train_clean.isna().sum().sum())
    va_nulls = int(val_clean.isna().sum().sum())
    te_nulls = int(test_clean.isna().sum().sum())
    lines.append(f"- Tổng số ô NaN còn lại trên Train 80% clean: {tr_nulls}")
    lines.append(f"- Tổng số ô NaN còn lại trên Validation 20% clean: {va_nulls}")
    lines.append(f"- Tổng số ô NaN còn lại trên Test clean: {te_nulls}")

    lines.append(_section_header("3. KIỂM TRA ĐỒNG BỘ SCHEMA & DTYPE GIỮA TRAIN / VAL / TEST"))
    feat_cols = [c for c in train_clean.columns if c not in (ID_COL, TARGET_COL)]
    val_feat_cols = [c for c in val_clean.columns if c not in (ID_COL, TARGET_COL)]
    test_feat_cols = [c for c in test_clean.columns if c != ID_COL]

    lines.append(f"- Khớp danh sách & thứ tự 79 features: "
                 f"Train==Val: {feat_cols == val_feat_cols}, Train==Test: {feat_cols == test_feat_cols}")

    dtype_diffs = []
    for col in feat_cols:
        dt_tr = str(train_clean[col].dtype)
        dt_va = str(val_clean[col].dtype)
        dt_te = str(test_clean[col].dtype)
        if not (dt_tr == dt_va == dt_te):
            dtype_diffs.append({"column": col, "train": dt_tr, "val": dt_va, "test": dt_te})
    lines.append(f"- Số cột bị lệch dtype giữa Train / Val / Test: {len(dtype_diffs)}")
    if dtype_diffs:
        lines.append(pd.DataFrame(dtype_diffs).to_string(index=False))

    lines.append(_section_header("4. KIỂM TOÁN CÁC TRƯỜNG HỢP ĐẶC BIỆT & THAM SỐ HỌC TỪ TRAIN 80%"))

    id_2593_raw = raw_test.loc[raw_test[ID_COL] == 2593, [ID_COL, "YearBuilt", "GarageYrBlt", "YrSold"]]
    id_2593_clean = test_clean.loc[test_clean[ID_COL] == 2593, [ID_COL, "YearBuilt", "GarageYrBlt", "YrSold"]]
    lines.append("- Kiểm tra Id = 2593 (test.csv) trước và sau khi sửa lỗi năm 2207.0:")
    lines.append("  Trước: " + id_2593_raw.to_dict(orient="records").__str__())
    lines.append("  Sau:   " + id_2593_clean.to_dict(orient="records").__str__())

    no_garage_sample = test_clean.loc[
        test_clean["GarageType"] == "None",
        [ID_COL, "GarageType", "YearBuilt", "GarageYrBlt", "GarageCars", "GarageArea"],
    ].head(3)
    lines.append("\n- Kiểm tra mẫu 3 dòng không có Garage trên test_clean (GarageYrBlt == YearBuilt, Cars/Area == 0):")
    lines.append(no_garage_sample.to_string(index=False))

    test_special_garage = raw_test.loc[
        raw_test["GarageType"].notna() & raw_test["GarageYrBlt"].isna(),
        [ID_COL],
    ][ID_COL].tolist()
    if test_special_garage:
        lines.append(
            f"\n- Kiểm tra các dòng test có GarageType nhưng thiếu chi tiết ({test_special_garage}) sau khi làm sạch:"
        )
        lines.append(
            test_clean.loc[
                test_clean[ID_COL].isin(test_special_garage),
                [ID_COL, "GarageType", "GarageYrBlt", "GarageFinish", "GarageQual", "GarageCars", "GarageArea"],
            ].to_string(index=False)
        )

    lines.append("\n- Thống kê LotFrontage trước vs sau Impute theo Neighborhood (chỉ fit trên Train 80%):")
    lines.append(
        f"  Số Neighborhood học được median: {len(cleaner.lot_frontage_by_neighborhood_)} | "
        f"Global fallback median (Train 80%): {cleaner.global_lot_frontage_median_:.2f}"
    )
    for label, raw_df, clean_df in [
        ("Train 80%", train_split_raw, train_clean),
        ("Val 20%", val_split_raw, val_clean),
        ("Test", raw_test, test_clean),
    ]:
        lines.append(
            f"  * {label}: Before(mean={raw_df['LotFrontage'].mean():.2f}, std={raw_df['LotFrontage'].std():.2f}, "
            f"missing={raw_df['LotFrontage'].isna().sum()}) -> "
            f"After(mean={clean_df['LotFrontage'].mean():.2f}, std={clean_df['LotFrontage'].std():.2f}, "
            f"missing={clean_df['LotFrontage'].isna().sum()})"
        )

    test_missing_cols = [
        c for c in raw_test.columns
        if c != ID_COL and raw_test[c].isna().sum() > 0 and c not in ("LotFrontage", "GarageYrBlt")
    ]
    learned_summary = []
    for col in test_missing_cols:
        if col in cleaner.numeric_medians_:
            learned_summary.append({"column": col, "type": "numeric_median", "fill_value": cleaner.numeric_medians_[col]})
        elif col in cleaner.categorical_modes_:
            learned_summary.append({"column": col, "type": "categorical_mode", "fill_value": cleaner.categorical_modes_[col]})
    if learned_summary:
        lines.append("\n- Giá trị fallback học từ Train 80% dùng cho các cột thiếu ở Test:")
        lines.append(pd.DataFrame(learned_summary).to_string(index=False))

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
    train_split_no_outliers, removed_outliers = filter_train_outliers(train_split_raw)

    cleaner = AmesDataCleaner()
    train_clean = cleaner.fit_transform(train_split_no_outliers)
    val_clean = cleaner.transform(val_split_raw)
    test_clean = cleaner.transform(raw_test)

    report_text = build_task2_verification_report(
        raw_train=raw_train,
        raw_test=raw_test,
        train_split_raw=train_split_raw,
        val_split_raw=val_split_raw,
        removed_outliers=removed_outliers,
        cleaner=cleaner,
        train_clean=train_clean,
        val_clean=val_clean,
        test_clean=test_clean,
    )

    print(report_text)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "task2_clean_report.txt"
    report_path.write_text(report_text, encoding="utf-8")
    print(f"\nĐã lưu báo cáo làm sạch dữ liệu tại: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
