from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from src.config import (
    ENGINEERED_NUMERIC_COLS,
    ID_COL,
    NOMINAL_COLS,
    NUMERIC_AS_CATEGORICAL_COLS,
    NUMERIC_FEATURE_COLS,
    ORDINAL_CATEGORIES_MAP,
    ORDINAL_COLS,
    TARGET_COL,
)
from src.data_cleaner import AmesDataCleaner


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


class AmesDataCleanerTransformer(BaseEstimator, TransformerMixin):
    """
    Wrapper chuẩn Scikit-Learn cho AmesDataCleaner để đưa vào Pipeline/GridSearchCV,
    đảm bảo việc học median/mode chỉ diễn ra bên trong từng fold huấn luyện (chống data leakage).
    """

    def __init__(self) -> None:
        self.cleaner_: Optional[AmesDataCleaner] = None

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "AmesDataCleanerTransformer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AmesDataCleanerTransformer yêu cầu đầu vào là pandas.DataFrame.")
        self.cleaner_ = AmesDataCleaner()
        self.cleaner_.fit(X)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if self.cleaner_ is None:
            raise RuntimeError("AmesDataCleanerTransformer chưa được fit().")
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AmesDataCleanerTransformer yêu cầu đầu vào là pandas.DataFrame.")
        return self.cleaner_.transform(X)


class AmesFeatureEngineer(BaseEstimator, TransformerMixin):
    """
    Tạo các đặc trưng bất động sản tổng hợp (Feature Engineering) và chuẩn hóa kiểu dữ liệu
    trước khi đưa vào ColumnTransformer.
    """

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.feature_names_in_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "AmesFeatureEngineer":
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AmesFeatureEngineer yêu cầu đầu vào là pandas.DataFrame.")
        drop_cols = [c for c in (ID_COL, TARGET_COL) if c in X.columns]
        self.feature_names_in_ = [c for c in X.columns if c not in drop_cols]
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            raise TypeError("AmesFeatureEngineer yêu cầu đầu vào là pandas.DataFrame.")

        drop_cols = [c for c in (ID_COL, TARGET_COL) if c in X.columns]
        out = X.drop(columns=drop_cols).copy()

        numeric_cols = list(NUMERIC_FEATURE_COLS)
        if self.enabled:
            out["TotalSF"] = (
                out["TotalBsmtSF"].astype(float)
                + out["1stFlrSF"].astype(float)
                + out["2ndFlrSF"].astype(float)
            )
            out["TotalBath"] = (
                out["FullBath"].astype(float)
                + 0.5 * out["HalfBath"].astype(float)
                + out["BsmtFullBath"].astype(float)
                + 0.5 * out["BsmtHalfBath"].astype(float)
            )
            out["HouseAge"] = (out["YrSold"].astype(float) - out["YearBuilt"].astype(float)).clip(lower=0.0)
            out["RemodAge"] = (out["YrSold"].astype(float) - out["YearRemodAdd"].astype(float)).clip(lower=0.0)
            out["TotalPorchSF"] = (
                out["OpenPorchSF"].astype(float)
                + out["EnclosedPorch"].astype(float)
                + out["3SsnPorch"].astype(float)
                + out["ScreenPorch"].astype(float)
                + out["WoodDeckSF"].astype(float)
            )
            out["HasPool"] = (out["PoolArea"].astype(float) > 0).astype(np.float64)
            out["HasGarage"] = (out["GarageArea"].astype(float) > 0).astype(np.float64)
            out["HasBsmt"] = (out["TotalBsmtSF"].astype(float) > 0).astype(np.float64)
            out["HasFireplace"] = (out["Fireplaces"].astype(float) > 0).astype(np.float64)
            out["OverallQual_x_TotalSF"] = out["OverallQual"].astype(float) * out["TotalSF"].astype(float)
            numeric_cols = numeric_cols + list(ENGINEERED_NUMERIC_COLS)

        nominal_cols = list(NOMINAL_COLS) + list(NUMERIC_AS_CATEGORICAL_COLS)
        for col in NUMERIC_AS_CATEGORICAL_COLS:
            if pd.api.types.is_numeric_dtype(out[col]):
                out[col] = out[col].astype(np.int64).astype(str)
            else:
                out[col] = out[col].astype(str)

        for col in list(ORDINAL_COLS) + nominal_cols:
            out[col] = out[col].astype(str)

        for col in numeric_cols:
            out[col] = out[col].astype(np.float64)

        ordered_cols = numeric_cols + list(ORDINAL_COLS) + nominal_cols
        return out[ordered_cols]


def build_column_transformer(include_engineered: bool = True) -> ColumnTransformer:
    """Tạo ColumnTransformer cho biến số, biến thứ bậc và biến danh định."""
    numeric_cols = list(NUMERIC_FEATURE_COLS)
    if include_engineered:
        numeric_cols = numeric_cols + list(ENGINEERED_NUMERIC_COLS)

    ordinal_cols = list(ORDINAL_COLS)
    nominal_cols = list(NOMINAL_COLS) + list(NUMERIC_AS_CATEGORICAL_COLS)
    ordinal_categories = [ORDINAL_CATEGORIES_MAP[col] for col in ordinal_cols]

    numeric_pipeline = Pipeline(steps=[("scaler", StandardScaler())])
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
    nominal_pipeline = Pipeline(steps=[("onehot", _build_onehot_encoder())])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("ord", ordinal_pipeline, ordinal_cols),
            ("nom", nominal_pipeline, nominal_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_stage2_pipeline(
    estimator: BaseEstimator,
    use_log_target: bool = True,
    use_feature_engineering: bool = True,
) -> Pipeline:
    """
    Đóng gói toàn bộ quy trình làm sạch -> tạo đặc trưng -> encoding/scaling -> mô hình
    thành một Pipeline duy nhất nhận trực tiếp DataFrame thô.
    """
    regressor = (
        TransformedTargetRegressor(
            regressor=estimator,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        if use_log_target
        else estimator
    )

    return Pipeline(
        steps=[
            ("cleaner", AmesDataCleanerTransformer()),
            ("feature_eng", AmesFeatureEngineer(enabled=use_feature_engineering)),
            ("preprocessor", build_column_transformer(include_engineered=use_feature_engineering)),
            ("regressor", regressor),
        ]
    )
