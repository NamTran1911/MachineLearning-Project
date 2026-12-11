from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    BSMT_NUM_COLS,
    FLOAT_HARMONIZE_COLS,
    ID_COL,
    MAX_VALID_YEAR,
    MEANINGFUL_NA_COLS,
    OUTLIER_GRLIVAREA_MIN,
    OUTLIER_SALEPRICE_MAX,
    RANDOM_STATE,
    TARGET_COL,
    VAL_SIZE,
)


def split_train_validation(
    train_df: pd.DataFrame,
    val_size: float = VAL_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Chia tập train.csv thành Train và Validation."""
    if train_df.empty:
        raise ValueError("train_df rỗng, không thể chia Train/Validation.")

    train_split, val_split = train_test_split(
        train_df,
        test_size=val_size,
        random_state=random_state,
    )
    return train_split.reset_index(drop=True), val_split.reset_index(drop=True)


def filter_train_outliers(
    train_split_df: pd.DataFrame,
    gr_liv_area_min: int = OUTLIER_GRLIVAREA_MIN,
    sale_price_max: int = OUTLIER_SALEPRICE_MAX,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Lọc các điểm ngoại lệ cực đoan (GrLivArea > 4000 và SalePrice < 300000)."""
    required_cols = {"GrLivArea", TARGET_COL}
    missing_cols = required_cols - set(train_split_df.columns)
    if missing_cols:
        raise ValueError(f"Thiếu cột cần thiết để lọc outliers: {missing_cols}")

    outlier_mask = (
        (train_split_df["GrLivArea"] > gr_liv_area_min)
        & (train_split_df[TARGET_COL] < sale_price_max)
    )
    removed_df = train_split_df.loc[outlier_mask].copy()
    filtered_df = train_split_df.loc[~outlier_mask].reset_index(drop=True)
    return filtered_df, removed_df


class AmesDataCleaner:
    """Bộ làm sạch dữ liệu Ames Housing theo chuẩn transformer (fit / transform)."""

    def __init__(self) -> None:
        self.is_fitted_: bool = False
        self.lot_frontage_by_neighborhood_: Dict[str, float] = {}
        self.global_lot_frontage_median_: float = 0.0
        self.numeric_medians_: Dict[str, float] = {}
        self.categorical_modes_: Dict[str, str] = {}
        self.feature_columns_: List[str] = []

    @staticmethod
    def _apply_deterministic_fixes(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()

        # Sửa năm xây garage bất thường về YearBuilt
        if "GarageYrBlt" in out.columns and "YearBuilt" in out.columns:
            invalid_year_mask = out["GarageYrBlt"].notna() & (out["GarageYrBlt"] > MAX_VALID_YEAR)
            if invalid_year_mask.any():
                out.loc[invalid_year_mask, "GarageYrBlt"] = out.loc[invalid_year_mask, "YearBuilt"].astype(float)

        # Điền "None" cho các cột thiếu tiện ích
        for col in MEANINGFUL_NA_COLS:
            if col in out.columns:
                out[col] = out[col].fillna("None").astype(str)

        # Đồng bộ thông tin garage
        if "GarageType" in out.columns:
            no_garage_mask = out["GarageType"] == "None"
            if "GarageYrBlt" in out.columns and "YearBuilt" in out.columns:
                fill_gyr_mask = no_garage_mask & out["GarageYrBlt"].isna()
                out.loc[fill_gyr_mask, "GarageYrBlt"] = out.loc[fill_gyr_mask, "YearBuilt"].astype(float)
            if "GarageCars" in out.columns:
                out.loc[no_garage_mask & out["GarageCars"].isna(), "GarageCars"] = 0.0
            if "GarageArea" in out.columns:
                out.loc[no_garage_mask & out["GarageArea"].isna(), "GarageArea"] = 0.0

        # Đồng bộ diện tích đá ốp khi không có tiện ích
        if "MasVnrType" in out.columns and "MasVnrArea" in out.columns:
            no_mas_mask = (out["MasVnrType"] == "None") & out["MasVnrArea"].isna()
            out.loc[no_mas_mask, "MasVnrArea"] = 0.0

        # Đồng bộ số đo tầng hầm khi không có tiện ích
        if "BsmtQual" in out.columns and "BsmtFinType1" in out.columns:
            no_bsmt_mask = (out["BsmtQual"] == "None") & (out["BsmtFinType1"] == "None")
            for col in BSMT_NUM_COLS:
                if col in out.columns:
                    out.loc[no_bsmt_mask & out[col].isna(), col] = 0.0

        return out

    def fit(self, train_df: pd.DataFrame) -> "AmesDataCleaner":
        """Học các giá trị median và mode trên tập train."""
        if train_df.empty:
            raise ValueError("Không thể fit AmesDataCleaner trên DataFrame rỗng.")

        cleaned_train = self._apply_deterministic_fixes(train_df)
        self.feature_columns_ = [
            c for c in cleaned_train.columns if c not in (ID_COL, TARGET_COL)
        ]

        # Median LotFrontage theo Neighborhood
        if "LotFrontage" in cleaned_train.columns:
            global_lf = cleaned_train["LotFrontage"].median()
            self.global_lot_frontage_median_ = float(global_lf) if pd.notna(global_lf) else 0.0

            if "Neighborhood" in cleaned_train.columns:
                nb_medians = (
                    cleaned_train.groupby("Neighborhood")["LotFrontage"]
                    .median()
                    .dropna()
                    .to_dict()
                )
                self.lot_frontage_by_neighborhood_ = {
                    str(k): float(v) for k, v in nb_medians.items()
                }

        # Median cho các biến số
        num_cols = [
            c
            for c in cleaned_train[self.feature_columns_].select_dtypes(include=[np.number]).columns
        ]
        self.numeric_medians_ = {}
        for col in num_cols:
            med = cleaned_train[col].median()
            self.numeric_medians_[col] = float(med) if pd.notna(med) else 0.0

        # Mode cho các biến phân loại
        cat_cols = [
            c
            for c in cleaned_train[self.feature_columns_]
            .select_dtypes(include=["object", "string", "category"])
            .columns
        ]
        self.categorical_modes_ = {}
        for col in cat_cols:
            mode_series = cleaned_train[col].dropna().astype(str).mode()
            self.categorical_modes_[col] = str(mode_series.iloc[0]) if not mode_series.empty else "Missing"

        self.is_fitted_ = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Áp dụng làm sạch và impute các giá trị thiếu."""
        if not self.is_fitted_:
            raise RuntimeError("AmesDataCleaner chưa được fit(). Hãy gọi fit(train_df) trước.")

        missing_features = [c for c in self.feature_columns_ if c not in df.columns]
        if missing_features:
            raise ValueError(f"Dữ liệu đầu vào thiếu các cột features so với lúc fit: {missing_features}")

        out = self._apply_deterministic_fixes(df)

        # Impute LotFrontage theo Neighborhood
        if "LotFrontage" in out.columns:
            missing_lf_mask = out["LotFrontage"].isna()
            if missing_lf_mask.any():
                if "Neighborhood" in out.columns and self.lot_frontage_by_neighborhood_:
                    mapped_medians = (
                        out.loc[missing_lf_mask, "Neighborhood"]
                        .astype(str)
                        .map(self.lot_frontage_by_neighborhood_)
                        .fillna(self.global_lot_frontage_median_)
                    )
                    out.loc[missing_lf_mask, "LotFrontage"] = mapped_medians
                else:
                    out.loc[missing_lf_mask, "LotFrontage"] = self.global_lot_frontage_median_

        # Impute các biến số còn thiếu bằng Median
        for col, median_val in self.numeric_medians_.items():
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(median_val)

        # Impute các biến phân loại còn thiếu bằng Mode
        for col, mode_val in self.categorical_modes_.items():
            if col in out.columns and out[col].isna().any():
                out[col] = out[col].fillna(mode_val).astype(str)

        # Đồng bộ kiểu dữ liệu số
        for col in FLOAT_HARMONIZE_COLS:
            if col in out.columns:
                out[col] = out[col].astype("float64")

        return out

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        """Fit và transform trực tiếp trên tập Train."""
        return self.fit(train_df).transform(train_df)
