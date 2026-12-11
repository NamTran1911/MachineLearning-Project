from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import pandas as pd

from src.config import (
    DATA_DIR,
    ID_COL,
    SUBMISSION_FILENAME,
    TARGET_COL,
    TEST_FILENAME,
    TRAIN_FILENAME,
)


class DataValidationError(ValueError):
    """Ngoại lệ tùy chỉnh khi dữ liệu đầu vào sai cấu trúc hoặc không hợp lệ."""


def load_csv_safely(file_path: Path) -> pd.DataFrame:
    """
    Đọc file CSV bằng Pandas kèm kiểm tra đường dẫn, file rỗng, lỗi encoding và lỗi định dạng.
    Giữ nguyên cơ chế nhận diện 'NA' mặc định của Pandas (keep_default_na=True).
    """
    if not file_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu tại: {file_path}")
    if not file_path.is_file():
        raise IsADirectoryError(f"Đường dẫn không phải là file: {file_path}")
    if file_path.stat().st_size == 0:
        raise DataValidationError(f"File dữ liệu bị rỗng (0 bytes): {file_path}")

    encodings_to_try = ["utf-8", "utf-8-sig", "latin-1"]
    last_error: Optional[Exception] = None

    for enc in encodings_to_try:
        try:
            df = pd.read_csv(file_path, encoding=enc)
            if df.empty:
                raise DataValidationError(f"File CSV không có dòng dữ liệu nào: {file_path}")
            return df
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except pd.errors.EmptyDataError as exc:
            raise DataValidationError(f"File CSV không có nội dung hợp lệ: {file_path}") from exc
        except pd.errors.ParserError as exc:
            raise DataValidationError(f"Lỗi cú pháp CSV khi đọc {file_path}: {exc}") from exc

    raise DataValidationError(
        f"Không thể giải mã file {file_path} với các encoding {encodings_to_try}. "
        f"Lỗi cuối: {last_error}"
    )


def validate_dataset_pair(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    submission_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Kiểm tra tính toàn vẹn schema giữa train_df và test_df:
    - Kiểm tra cột ID_COL và TARGET_COL.
    - Kiểm tra tính duy nhất và không trùng lặp ID giữa train và test.
    - Đối chiếu 79 cột features và phát hiện lệch kiểu dữ liệu giữa train/test.
    """
    if ID_COL not in train_df.columns:
        raise DataValidationError(f"Tập train thiếu cột định danh '{ID_COL}'.")
    if ID_COL not in test_df.columns:
        raise DataValidationError(f"Tập test thiếu cột định danh '{ID_COL}'.")
    if TARGET_COL not in train_df.columns:
        raise DataValidationError(f"Tập train thiếu biến mục tiêu '{TARGET_COL}'.")
    if TARGET_COL in test_df.columns:
        raise DataValidationError(f"Tập test không nên chứa biến mục tiêu '{TARGET_COL}'.")

    # Kiểm tra cột Id
    train_id_nulls = int(train_df[ID_COL].isna().sum())
    test_id_nulls = int(test_df[ID_COL].isna().sum())
    train_id_unique = bool(train_df[ID_COL].is_unique)
    test_id_unique = bool(test_df[ID_COL].is_unique)
    id_overlap = sorted(set(train_df[ID_COL].dropna()).intersection(set(test_df[ID_COL].dropna())))

    # Đối chiếu tập features
    train_features = [col for col in train_df.columns if col not in (ID_COL, TARGET_COL)]
    test_features = [col for col in test_df.columns if col != ID_COL]

    missing_in_test = [col for col in train_features if col not in test_features]
    extra_in_test = [col for col in test_features if col not in train_features]
    same_feature_order = train_features == test_features

    # Kiểm tra lệch dtype giữa train và test trên các features chung
    common_features = [col for col in train_features if col in test_features]
    dtype_mismatches = []
    for col in common_features:
        tr_dtype = str(train_df[col].dtype)
        te_dtype = str(test_df[col].dtype)
        if tr_dtype != te_dtype:
            dtype_mismatches.append(
                {"column": col, "train_dtype": tr_dtype, "test_dtype": te_dtype}
            )

    # Đối chiếu sample_submission nếu có
    submission_check: Dict[str, Any] = {"present": False}
    if submission_df is not None:
        sub_cols_ok = list(submission_df.columns) == [ID_COL, TARGET_COL]
        sub_len_ok = len(submission_df) == len(test_df)
        sub_id_match = (
            ID_COL in submission_df.columns
            and submission_df[ID_COL].equals(test_df[ID_COL])
        )
        submission_check = {
            "present": True,
            "shape": submission_df.shape,
            "columns_match": sub_cols_ok,
            "row_count_match_test": sub_len_ok,
            "id_exact_match_test": sub_id_match,
        }

    return {
        "train_feature_count": len(train_features),
        "test_feature_count": len(test_features),
        "train_id_nulls": train_id_nulls,
        "test_id_nulls": test_id_nulls,
        "train_id_unique": train_id_unique,
        "test_id_unique": test_id_unique,
        "id_overlap_count": len(id_overlap),
        "missing_in_test": missing_in_test,
        "extra_in_test": extra_in_test,
        "same_feature_order": same_feature_order,
        "dtype_mismatches": dtype_mismatches,
        "submission_check": submission_check,
    }


def load_ames_data(
    data_dir: Path = DATA_DIR,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """Nạp toàn bộ dữ liệu Ames Housing từ thư mục data/ và trả về kết quả kiểm tra."""
    if not data_dir.exists() or not data_dir.is_dir():
        raise FileNotFoundError(
            f"Không tìm thấy thư mục dữ liệu: {data_dir}. "
            "Hãy đảm bảo bạn đặt thư mục 'data/' đúng vị trí."
        )

    train_df = load_csv_safely(data_dir / TRAIN_FILENAME)
    test_df = load_csv_safely(data_dir / TEST_FILENAME)

    submission_path = data_dir / SUBMISSION_FILENAME
    submission_df: Optional[pd.DataFrame] = None
    if submission_path.exists():
        submission_df = load_csv_safely(submission_path)

    validation_summary = validate_dataset_pair(train_df, test_df, submission_df)
    return train_df, test_df, validation_summary