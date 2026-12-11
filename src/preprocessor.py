from typing import List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ID_COL,
    NOMINAL_COLS,
    NUMERIC_AS_CATEGORICAL_COLS,
    NUMERIC_FEATURE_COLS,
    ORDINAL_CATEGORIES_MAP,
    ORDINAL_COLS,
    TARGET_COL,
)


def extract_features_and_target(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, Optional[np.ndarray], pd.Series]:
    """
    Tách DataFrame đã làm sạch thành:
    - X_features: DataFrame gồm đúng 79 features (loại Id và SalePrice nếu có)
    - y: mảng numpy float64 của SalePrice (hoặc None nếu là test.csv)
    - ids: Series chứa Id để đối chiếu kết quả dự đoán
    """
    if ID_COL not in df.columns:
        raise ValueError(f"DataFrame thiếu cột '{ID_COL}'.")

    ids = df[ID_COL].copy()
    y: Optional[np.ndarray] = None
    if TARGET_COL in df.columns:
        y = df[TARGET_COL].to_numpy(dtype=np.float64)

    drop_cols = [c for c in (ID_COL, TARGET_COL) if c in df.columns]
    X_features = df.drop(columns=drop_cols).copy()
    return X_features, y, ids


def _build_onehot_encoder() -> OneHotEncoder:
    """Khởi tạo OneHotEncoder tương thích với mọi phiên bản scikit-learn."""
    try:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
    except TypeError:
        return OneHotEncoder(
            handle_unknown="ignore",
            sparse=False,
            dtype=np.float64,
        )


class AmesPreprocessor:
    """
    Bộ tiền xử lý (Encoding & Scaling) cho 79 features của Ames Housing:
    - 35 biến số thuần: StandardScaler()
    - 19 biến thứ bậc (ORDINAL_COLS): OrdinalEncoder theo thang thực tế -> StandardScaler()
    - 25 biến danh định (24 NOMINAL_COLS + MSSubClass ép kiểu str):
      OneHotEncoder(handle_unknown="ignore") giữ nguyên giá trị nhị phân 0/1.
    """

    def __init__(self) -> None:
        self.numeric_cols_: List[str] = list(NUMERIC_FEATURE_COLS)
        self.ordinal_cols_: List[str] = list(ORDINAL_COLS)
        self.nominal_cols_: List[str] = list(NOMINAL_COLS) + list(NUMERIC_AS_CATEGORICAL_COLS)
        self.column_transformer_: Optional[ColumnTransformer] = None
        self.feature_names_out_: List[str] = []
        self.is_fitted_: bool = False

    def _validate_and_prepare_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Kiểm tra đủ 79 features, không còn NaN, và chuyển MSSubClass sang chuỗi ('str')
        trước khi đưa vào ColumnTransformer. Không làm biến đổi DataFrame gốc.
        """
        if df.empty:
            raise ValueError("DataFrame đầu vào rỗng, không thể tiền xử lý.")

        # Loại Id và SalePrice nếu người dùng truyền nguyên bảng đã làm sạch
        drop_cols = [c for c in (ID_COL, TARGET_COL) if c in df.columns]
        X = df.drop(columns=drop_cols).copy()

        expected_cols = self.numeric_cols_ + self.ordinal_cols_ + self.nominal_cols_
        if len(expected_cols) != len(set(expected_cols)):
            raise ValueError("Danh sách phân nhóm cột trong config bị trùng lặp.")

        missing_cols = set(expected_cols) - set(X.columns)
        extra_cols = set(X.columns) - set(expected_cols)
        if missing_cols or extra_cols:
            raise ValueError(
                f"Cấu trúc cột không khớp 79 features. Thiếu: {sorted(missing_cols)}, Dư: {sorted(extra_cols)}"
            )

        total_nulls = int(X[expected_cols].isna().sum().sum())
        if total_nulls > 0:
            null_cols = X[expected_cols].columns[X[expected_cols].isna().any()].tolist()
            raise ValueError(
                f"Dữ liệu đầu vào vẫn còn {total_nulls} giá trị NaN tại các cột {null_cols}. "
                "Hãy chạy làm sạch dữ liệu trước khi thực hiện tiền xử lý."
            )

        # Ép kiểu MSSubClass (số -> chuỗi) và đảm bảo các cột categorical là str
        for col in NUMERIC_AS_CATEGORICAL_COLS:
            if pd.api.types.is_numeric_dtype(X[col]):
                X[col] = X[col].astype(np.int64).astype(str)
            else:
                X[col] = X[col].astype(str)

        for col in self.ordinal_cols_ + self.nominal_cols_:
            X[col] = X[col].astype(str)

        for col in self.numeric_cols_:
            X[col] = X[col].astype(np.float64)

        return X[expected_cols]

    def fit(self, train_df: pd.DataFrame) -> "AmesPreprocessor":
        """Fit ColumnTransformer trên tập train đã làm sạch."""
        X_train = self._validate_and_prepare_features(train_df)

        ordinal_categories = [ORDINAL_CATEGORIES_MAP[col] for col in self.ordinal_cols_]

        numeric_pipeline = Pipeline(
            steps=[("scaler", StandardScaler())]
        )
        ordinal_pipeline = Pipeline(
            steps=[
                (
                    "encoder",
                    OrdinalEncoder(
                        categories=ordinal_categories,
                        handle_unknown="use_encoded_value",
                        unknown_value=-1,
                    ),
                ),
                ("scaler", StandardScaler()),
            ]
        )
        nominal_pipeline = Pipeline(
            steps=[("onehot", _build_onehot_encoder())]
        )

        self.column_transformer_ = ColumnTransformer(
            transformers=[
                ("num", numeric_pipeline, self.numeric_cols_),
                ("ord", ordinal_pipeline, self.ordinal_cols_),
                ("nom", nominal_pipeline, self.nominal_cols_),
            ],
            remainder="drop",
            verbose_feature_names_out=False,
        )

        self.column_transformer_.fit(X_train)
        self.feature_names_out_ = [
            str(name) for name in self.column_transformer_.get_feature_names_out()
        ]
        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Transform DataFrame (Train/Val/Test) thành ma trận numpy float64."""
        if not self.is_fitted_ or self.column_transformer_ is None:
            raise RuntimeError("AmesPreprocessor chưa được fit(). Hãy gọi fit(train_df) trước.")

        X = self._validate_and_prepare_features(df)
        transformed = self.column_transformer_.transform(X)
        return np.asarray(transformed, dtype=np.float64)

    def fit_transform(self, train_df: pd.DataFrame) -> np.ndarray:
        """Fit và transform trực tiếp trên tập train."""
        return self.fit(train_df).transform(train_df)

    def transform_to_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Trả về DataFrame kèm đầy đủ tên cột sau mã hóa để kiểm tra hoặc diễn giải mô hình."""
        arr = self.transform(df)
        return pd.DataFrame(arr, columns=self.feature_names_out_, index=df.index)

    def get_feature_names_out(self) -> List[str]:
        """Trả về danh sách tên toàn bộ cột đặc trưng sau Encoding & Scaling."""
        if not self.is_fitted_:
            raise RuntimeError("AmesPreprocessor chưa được fit().")
        return list(self.feature_names_out_)

    @property
    def n_scaled_features_(self) -> int:
        """Số lượng cột đã qua StandardScaler (35 biến số + 19 biến thứ bậc = 54)."""
        return len(self.numeric_cols_) + len(self.ordinal_cols_)