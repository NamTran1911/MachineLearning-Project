import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import COEF_EXPLOSION_THRESHOLD, ID_COL, TARGET_COL


class BaselineModelTrainer:
    """
    Quản lý huấn luyện, chẩn đoán ổn định, dự đoán và lưu/tải mô hình cơ sở (Linear Regression).
    """

    def __init__(self) -> None:
        self.model: LinearRegression = LinearRegression()
        self.is_trained_: bool = False
        self.n_features_in_: int = 0
        self.train_diagnostics_: Dict[str, Any] = {}

    @staticmethod
    def _validate_feature_matrix(X: np.ndarray, name: str = "X") -> np.ndarray:
        arr = np.asarray(X, dtype=np.float64)
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} phải là ma trận 2D khác rỗng, nhận được shape={arr.shape}.")
        if np.isnan(arr).any() or np.isinf(arr).any():
            raise ValueError(f"{name} chứa NaN hoặc Inf, không thể đưa vào mô hình.")
        return arr

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        feature_names: Optional[List[str]] = None,
        coef_explosion_threshold: float = COEF_EXPLOSION_THRESHOLD,
    ) -> Dict[str, Any]:
        """
        Huấn luyện LinearRegression trên (X_train, y_train) và tính bộ chỉ báo ổn định hệ số.
        """
        X_arr = self._validate_feature_matrix(X_train, "X_train")
        y_arr = np.asarray(y_train, dtype=np.float64)

        if y_arr.ndim != 1 or len(y_arr) != X_arr.shape[0]:
            raise ValueError(
                f"y_train phải là vector 1D có độ dài bằng X_train ({X_arr.shape[0]}), "
                f"nhận được shape={y_arr.shape}."
            )
        if np.isnan(y_arr).any() or np.isinf(y_arr).any():
            raise ValueError("y_train chứa NaN hoặc Inf.")

        if feature_names is not None and len(feature_names) != X_arr.shape[1]:
            raise ValueError(
                f"Số lượng feature_names ({len(feature_names)}) không khớp số cột X_train ({X_arr.shape[1]})."
            )

        names = feature_names if feature_names is not None else [f"f_{i}" for i in range(X_arr.shape[1])]

        start_time = time.perf_counter()
        self.model.fit(X_arr, y_arr)
        elapsed_sec = time.perf_counter() - start_time

        self.is_trained_ = True
        self.n_features_in_ = int(X_arr.shape[1])

        # Chẩn đoán độ ổn định ma trận thiết kế & hệ số hồi quy
        col_stds = np.std(X_arr, axis=0)
        zero_var_indices = np.where(col_stds == 0.0)[0]
        zero_var_cols = [names[i] for i in zero_var_indices]

        matrix_rank = int(np.linalg.matrix_rank(X_arr))
        rank_deficiency = int(X_arr.shape[1] - matrix_rank)

        try:
            singular_values = np.linalg.svd(X_arr, compute_uv=False)
            s_max = float(singular_values[0])
            s_min = float(singular_values[-1])
            cond_number = float(s_max / s_min) if s_min > 0 else float("inf")
        except np.linalg.LinAlgError:
            cond_number = float("nan")

        coefs = np.asarray(self.model.coef_, dtype=np.float64)
        abs_coefs = np.abs(coefs)
        large_mask = abs_coefs > coef_explosion_threshold
        large_indices = np.where(large_mask)[0]
        large_coef_details = sorted(
            [{"feature": names[i], "coef": float(coefs[i])} for i in large_indices],
            key=lambda item: abs(item["coef"]),
            reverse=True,
        )

        self.train_diagnostics_ = {
            "train_time_sec": elapsed_sec,
            "n_samples": int(X_arr.shape[0]),
            "n_features": int(X_arr.shape[1]),
            "matrix_rank": matrix_rank,
            "rank_deficiency": rank_deficiency,
            "condition_number": cond_number,
            "zero_var_count": len(zero_var_cols),
            "zero_var_cols": zero_var_cols,
            "intercept": float(self.model.intercept_),
            "coef_min": float(np.min(coefs)),
            "coef_max": float(np.max(coefs)),
            "coef_abs_max": float(np.max(abs_coefs)),
            "coef_l2_norm": float(np.linalg.norm(coefs)),
            "coef_explosion_threshold": float(coef_explosion_threshold),
            "large_coef_count": len(large_coef_details),
            "large_coef_details": large_coef_details,
        }
        return self.train_diagnostics_

    def predict(self, X: np.ndarray, clip_non_negative: bool = True) -> np.ndarray:
        """Dự đoán giá nhà (USD), mặc định kẹp ngưỡng không âm >= 0.0."""
        audit = self.predict_with_audit(X, clip_non_negative=clip_non_negative)
        return audit["predictions"]

    def predict_with_audit(
        self,
        X: np.ndarray,
        clip_non_negative: bool = True,
    ) -> Dict[str, Any]:
        """
        Dự đoán kèm thông tin kiểm toán (số lượng giá trị âm trước khi clip, min/median/mean/max).
        """
        if not self.is_trained_:
            raise RuntimeError("Mô hình chưa được huấn luyện. Hãy gọi train() hoặc load_bundle() trước.")

        X_arr = self._validate_feature_matrix(X, "X")
        if X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Số cột đầu vào ({X_arr.shape[1]}) không khớp lúc huấn luyện ({self.n_features_in_})."
            )

        raw_preds = np.asarray(self.model.predict(X_arr), dtype=np.float64)
        n_negative_raw = int((raw_preds < 0.0).sum())

        final_preds = (
            np.clip(raw_preds, a_min=0.0, a_max=None) if clip_non_negative else raw_preds
        )

        return {
            "predictions": final_preds,
            "n_samples": int(len(final_preds)),
            "n_negative_raw": n_negative_raw,
            "raw_min": float(np.min(raw_preds)),
            "raw_max": float(np.max(raw_preds)),
            "final_min": float(np.min(final_preds)),
            "final_median": float(np.median(final_preds)),
            "final_mean": float(np.mean(final_preds)),
            "final_max": float(np.max(final_preds)),
        }

    def get_top_coefficients(
        self,
        feature_names: List[str],
        top_n: int = 10,
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Trả về Top N hệ số dương lớn nhất và Top N hệ số âm lớn nhất."""
        if not self.is_trained_:
            raise RuntimeError("Mô hình chưa được huấn luyện.")

        coefs = np.asarray(self.model.coef_, dtype=np.float64)
        if len(feature_names) != len(coefs):
            raise ValueError("Độ dài feature_names không khớp số lượng hệ số của mô hình.")

        coef_df = pd.DataFrame({"feature": feature_names, "coef_usd": coefs})
        top_pos = coef_df.sort_values(by="coef_usd", ascending=False).head(top_n).reset_index(drop=True)
        top_neg = coef_df.sort_values(by="coef_usd", ascending=True).head(top_n).reset_index(drop=True)
        return top_pos, top_neg

    def save_bundle(
        self,
        save_path: Path,
        cleaner: Any,
        preprocessor: Any,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Lưu trọn bộ bundle suy luận (cleaner, preprocessor, model, metadata) bằng joblib.
        """
        if not self.is_trained_:
            raise RuntimeError("Không thể lưu khi mô hình chưa được huấn luyện.")

        save_path.parent.mkdir(parents=True, exist_ok=True)
        bundle = {
            "model": self.model,
            "cleaner": cleaner,
            "preprocessor": preprocessor,
            "metadata": metadata or {},
            "train_diagnostics": self.train_diagnostics_,
        }
        joblib.dump(bundle, save_path)
        return save_path

    @classmethod
    def load_bundle(cls, load_path: Path) -> Dict[str, Any]:
        """
        Tải trọn bộ bundle suy luận từ file .joblib và kiểm tra cấu trúc hợp lệ.
        """
        if not load_path.exists() or not load_path.is_file():
            raise FileNotFoundError(f"Không tìm thấy file model bundle tại: {load_path}")

        try:
            bundle = joblib.load(load_path)
        except Exception as exc:
            raise RuntimeError(f"Lỗi khi giải mã file bundle {load_path}: {exc}") from exc

        required_keys = {"model", "cleaner", "preprocessor"}
        if not isinstance(bundle, dict) or not required_keys.issubset(bundle.keys()):
            raise ValueError(
                f"File bundle không đúng cấu trúc. Cần có các khóa {required_keys}."
            )
        return bundle


def generate_submission(
    ids: pd.Series,
    predictions: np.ndarray,
    output_path: Path,
    expected_rows: Optional[int] = None,
) -> pd.DataFrame:
    """
    Xuất file dự đoán CSV theo định dạng chuẩn sample_submission.csv (Id,SalePrice)
    và đọc lại từ ổ đĩa để xác minh tính toàn vẹn.
    """
    preds_arr = np.asarray(predictions, dtype=np.float64)
    if ids.isna().any():
        raise ValueError(f"Cột '{ID_COL}' có giá trị NaN, không thể xuất submission.")
    if len(ids) != len(preds_arr):
        raise ValueError(
            f"Độ dài Id ({len(ids)}) không khớp số lượng dự đoán ({len(preds_arr)})."
        )
    if expected_rows is not None and len(preds_arr) != expected_rows:
        raise ValueError(
            f"Số dòng submission ({len(preds_arr)}) không khớp kỳ vọng ({expected_rows})."
        )
    if np.isnan(preds_arr).any() or np.isinf(preds_arr).any():
        raise ValueError("Dự đoán chứa NaN hoặc Inf, không thể xuất submission.")
    if (preds_arr < 0.0).any():
        raise ValueError("Dự đoán chứa giá trị âm (< 0), vi phạm ràng buộc giá bất động sản.")

    submission_df = pd.DataFrame(
        {
            ID_COL: ids.to_numpy(dtype=np.int64),
            TARGET_COL: preds_arr,
        }
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission_df.to_csv(output_path, index=False)

    # Đọc lại để xác minh thực tế trên đĩa
    verified_df = pd.read_csv(output_path)
    if list(verified_df.columns) != [ID_COL, TARGET_COL]:
        raise RuntimeError(f"Tên cột file submission không khớp: {list(verified_df.columns)}")
    if len(verified_df) != len(submission_df):
        raise RuntimeError("Số dòng đọc lại từ file submission bị sai lệch.")
    if verified_df.isna().any().any():
        raise RuntimeError("File submission vừa ghi chứa NaN.")

    return verified_df