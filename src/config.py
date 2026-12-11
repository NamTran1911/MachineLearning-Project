from pathlib import Path
from typing import Dict, List

# Đường dẫn thư mục gốc dự án
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# Tên các file dữ liệu thực tế
TRAIN_FILENAME = "train.csv"
TEST_FILENAME = "test.csv"
SUBMISSION_FILENAME = "sample_submission.csv"

# Tên các file đầu ra cho mô hình baseline (Giai đoạn 1)
BASELINE_MODEL_FILENAME = "baseline_linear_regression.joblib"
BASELINE_SUBMISSION_FILENAME = "baseline_submission.csv"

# Tên các file đầu ra cho mô hình tối ưu (Giai đoạn 2)
FINAL_MODEL_FILENAME = "final_model_pipeline.pkl"
FINAL_SUBMISSION_FILENAME = "final_submission.csv"
CV_FOLDS = 5

# Các đặc trưng kỹ thuật mới (Feature Engineering - Giai đoạn 2)
ENGINEERED_NUMERIC_COLS = [
    "TotalSF",
    "TotalBath",
    "HouseAge",
    "RemodAge",
    "TotalPorchSF",
    "HasPool",
    "HasGarage",
    "HasBsmt",
    "HasFireplace",
    "OverallQual_x_TotalSF",
]

# Ngưỡng cảnh báo hệ số hồi quy lớn bất thường (USD)
COEF_EXPLOSION_THRESHOLD = 500000.0

# Các cột định danh và mục tiêu
ID_COL = "Id"
TARGET_COL = "SalePrice"

# Cấu hình train / validation split
RANDOM_STATE = 42
VAL_SIZE = 0.2

# Ngưỡng lọc ngoại lệ
MAX_VALID_YEAR = 2010
OUTLIER_GRLIVAREA_MIN = 4000
OUTLIER_SALEPRICE_MAX = 300000

# Biến số mang bản chất phân loại
NUMERIC_AS_CATEGORICAL_COLS = ["MSSubClass"]

# Biến số liên tục
NUMERIC_FEATURE_COLS = [
    "LotFrontage",
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "MasVnrArea",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "1stFlrSF",
    "2ndFlrSF",
    "LowQualFinSF",
    "GrLivArea",
    "BsmtFullBath",
    "BsmtHalfBath",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "KitchenAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageYrBlt",
    "GarageCars",
    "GarageArea",
    "WoodDeckSF",
    "OpenPorchSF",
    "EnclosedPorch",
    "3SsnPorch",
    "ScreenPorch",
    "PoolArea",
    "MiscVal",
    "MoSold",
    "YrSold",
]

# Nhóm biến thiếu mang ý nghĩa không có tiện ích
MEANINGFUL_NA_COLS = [
    "PoolQC",
    "MiscFeature",
    "Alley",
    "Fence",
    "MasVnrType",
    "FireplaceQu",
    "GarageType",
    "GarageFinish",
    "GarageQual",
    "GarageCond",
    "BsmtQual",
    "BsmtCond",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
]

# Các nhóm cột đồng bộ logic tiện ích (Garage & Tầng hầm)
GARAGE_CAT_COLS = ["GarageType", "GarageFinish", "GarageQual", "GarageCond"]
GARAGE_NUM_COLS = ["GarageYrBlt", "GarageCars", "GarageArea"]

BSMT_CAT_COLS = ["BsmtQual", "BsmtCond", "BsmtExposure", "BsmtFinType1", "BsmtFinType2"]
BSMT_NUM_COLS = [
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
]

# Các cột số cần đồng bộ về float64 giữa train / val / test
FLOAT_HARMONIZE_COLS = [
    "LotFrontage",
    "MasVnrArea",
    "GarageYrBlt",
    "BsmtFinSF1",
    "BsmtFinSF2",
    "BsmtUnfSF",
    "TotalBsmtSF",
    "BsmtFullBath",
    "BsmtHalfBath",
    "GarageCars",
    "GarageArea",
]

# Nhóm biến thứ bậc (19 cột Ordinal) theo cấu trúc dữ liệu thực tế
ORDINAL_COLS = [
    "ExterQual",
    "ExterCond",
    "BsmtQual",
    "BsmtCond",
    "HeatingQC",
    "KitchenQual",
    "FireplaceQu",
    "GarageQual",
    "GarageCond",
    "PoolQC",
    "BsmtExposure",
    "BsmtFinType1",
    "BsmtFinType2",
    "GarageFinish",
    "LotShape",
    "LandSlope",
    "Functional",
    "PavedDrive",
    "Fence",
]

# Thang đo thứ tự tăng dần (thấp -> cao) cho từng biến trong 19 cột Ordinal
_QUAL_5_WITH_NONE = ["None", "Po", "Fa", "TA", "Gd", "Ex"]

ORDINAL_CATEGORIES_MAP: Dict[str, List[str]] = {
    "ExterQual": _QUAL_5_WITH_NONE,
    "ExterCond": _QUAL_5_WITH_NONE,
    "BsmtQual": _QUAL_5_WITH_NONE,
    "BsmtCond": _QUAL_5_WITH_NONE,
    "HeatingQC": _QUAL_5_WITH_NONE,
    "KitchenQual": _QUAL_5_WITH_NONE,
    "FireplaceQu": _QUAL_5_WITH_NONE,
    "GarageQual": _QUAL_5_WITH_NONE,
    "GarageCond": _QUAL_5_WITH_NONE,
    "PoolQC": _QUAL_5_WITH_NONE,
    "BsmtExposure": ["None", "No", "Mn", "Av", "Gd"],
    "BsmtFinType1": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "BsmtFinType2": ["None", "Unf", "LwQ", "Rec", "BLQ", "ALQ", "GLQ"],
    "GarageFinish": ["None", "Unf", "RFn", "Fin"],
    "LotShape": ["IR3", "IR2", "IR1", "Reg"],
    "LandSlope": ["Sev", "Mod", "Gtl"],
    "Functional": ["Sal", "Sev", "Maj2", "Maj1", "Mod", "Min2", "Min1", "Typ"],
    "PavedDrive": ["N", "P", "Y"],
    "Fence": ["None", "MnWw", "GdWo", "MnPrv", "GdPrv"],
}

# Nhóm biến danh định (24 cột Nominal) theo cấu trúc dữ liệu thực tế
NOMINAL_COLS = [
    "MSZoning",
    "Street",
    "Alley",
    "LandContour",
    "Utilities",
    "LotConfig",
    "Neighborhood",
    "Condition1",
    "Condition2",
    "BldgType",
    "HouseStyle",
    "RoofStyle",
    "RoofMatl",
    "Exterior1st",
    "Exterior2nd",
    "MasVnrType",
    "Foundation",
    "Heating",
    "CentralAir",
    "Electrical",
    "GarageType",
    "MiscFeature",
    "SaleType",
    "SaleCondition",
]