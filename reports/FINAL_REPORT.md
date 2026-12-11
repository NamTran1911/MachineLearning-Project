# Báo cáo Tổng kết Dự án Machine Learning: Dự đoán Giá nhà Ames Housing

> **Môn học:** Học máy cơ bản (FPT Polytechnic)
>
> **Bài toán:** Hồi quy dự đoán giá bán bất động sản (`SalePrice`, đơn vị USD) dựa trên 79 đặc trưng đầu vào của bộ dữ liệu Ames Housing (`train.csv`: 1.460 mẫu, `test.csv`: 1.459 mẫu).

---

## 1. Tổng quan Quy trình Thực hiện

### Giai đoạn 1: Chuẩn bị dữ liệu & Mô hình Cơ sở (Baseline)

1. **Khám phá dữ liệu (`scripts/run_task1_eda.py`):** Phát hiện biến mục tiêu `SalePrice` lệch phải (Skewness = 1.88), các cột thiếu mang ý nghĩa "không có tiện ích" (như `PoolQC`, `Alley`, `Fence`, `Garage*`, `Bsmt*`), và 2 điểm ngoại lệ cực đoan (`GrLivArea > 4000` nhưng `SalePrice < 300,000`).
2. **Làm sạch dữ liệu (`src/data_cleaner.py`):** Chia tập Train (80% = 1.168 mẫu) / Validation (20% = 292 mẫu) với `RANDOM_STATE = 42`; lọc 2 outliers trên Train (còn 1.166 mẫu); điền `"None"` cho nhóm thiếu có nghĩa, impute `LotFrontage` theo median từng `Neighborhood`, và đồng bộ logic Garage/Basement.
3. **Tiền xử lý (`src/preprocessor.py`):** `StandardScaler` cho 35 biến số, `OrdinalEncoder` + `StandardScaler` cho 19 biến thứ bậc, `OneHotEncoder` cho 25 biến danh định (`24 nominal + MSSubClass`), tạo thành ma trận **237 đặc trưng**.
4. **Mô hình cơ sở (`src/model_trainer.py`):** Huấn luyện `LinearRegression` (OLS) trên giá gốc USD -> xuất `models/baseline_linear_regression.joblib` và `outputs/baseline_submission.csv`.
5. **Đánh giá ban đầu (`reports/task5_eval_report.txt`):**
   - **Train RMSE:** \$20,176.10 | **Val RMSE:** \$29,695.31
   - **Val MAE:** \$19,716.26 | **Val R²:** 0.8850 | **Val RMSLE:** 0.1960
   - Hạn chế: đa cộng tuyến (29 bậc suy biến), bùng nổ trọng số ở một số nhãn One-Hot hiếm, và chênh lệch Train/Val khá lớn.

---

## 2. Giai đoạn 2: Tối ưu hóa & Hoàn thiện Dự án

### 2.1. Kiến trúc Pipeline Chuyên nghiệp (`src/stage2_pipeline.py`)

Toàn bộ quy trình từ dữ liệu thô đến dự đoán được đóng gói trong một `sklearn.pipeline.Pipeline` thống nhất (`build_stage2_pipeline`), đảm bảo **không rò rỉ dữ liệu (zero data leakage)** khi chạy Cross-Validation:

1. **`AmesDataCleanerTransformer`**: Tự động làm sạch và học median/mode bên trong từng fold huấn luyện.
2. **`AmesFeatureEngineer`**: Tạo thêm **10 đặc trưng bất động sản tổng hợp** từ 79 cột gốc:
   - `TotalSF` = `TotalBsmtSF + 1stFlrSF + 2ndFlrSF`
   - `TotalBath` = `FullBath + 0.5*HalfBath + BsmtFullBath + 0.5*BsmtHalfBath`
   - `HouseAge` = `YrSold - YearBuilt`
   - `RemodAge` = `YrSold - YearRemodAdd`
   - `TotalPorchSF` = tổng diện tích các loại hiên/sân gỗ
   - Các cờ nhị phân tiện ích: `HasPool`, `HasGarage`, `HasBsmt`, `HasFireplace`
   - Biến tương tác: `OverallQual_x_TotalSF` = `OverallQual * TotalSF`
3. **`ColumnTransformer`**: `StandardScaler` cho 45 biến số (35 gốc + 10 mới), `OrdinalEncoder` + `StandardScaler` cho 19 biến thứ bậc, `OneHotEncoder(handle_unknown="ignore")` cho 25 biến danh định.
4. **`TransformedTargetRegressor`**: Biến đổi biến mục tiêu bằng `np.log1p(SalePrice)` khi huấn luyện và tự động nghịch đảo `np.expm1` khi dự đoán ra USD.

### 2.2. Thử nghiệm & Tối ưu Siêu tham số với `GridSearchCV` (5-Fold CV)

Script `scripts/run_stage2_optimize.py` thực hiện `GridSearchCV` (5-Fold, `scoring="neg_root_mean_squared_error"`) cho 5 thuật toán:

| Mô hình | CV RMSE (5-Fold) | Train RMSE | Val RMSE | Val MAE | Val MAPE (%) | Val R² | Val RMSLE | Bộ siêu tham số tối ưu |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Ridge (Tốt nhất)** | **\$19,671.60** | \$16,920.48 | **\$21,608.07** | **\$14,490.14** | 8.94% | **0.9391** | **0.1272** | `alpha=15.0` |
| **Gradient Boosting** | \$22,026.18 | \$7,432.28 | \$24,166.19 | \$14,888.80 | **8.86%** | 0.9239 | 0.1277 | `learning_rate=0.1, max_depth=3, n_estimators=300, subsample=0.8` |
| **Random Forest** | \$24,952.83 | \$9,472.51 | \$27,404.56 | \$16,254.88 | 9.71% | 0.9021 | 0.1420 | `n_estimators=300, max_depth=None, max_features=0.5, min_samples_leaf=1` |
| *Baseline (Linear Reg - GĐ1)* | *—* | *\$20,176.10* | *\$29,695.31* | *\$19,716.26* | *12.04%* | *0.8850* | *0.1960* | *OLS (Stage 1)* |
| **Decision Tree** | \$34,266.99 | \$25,194.34 | \$31,157.26 | \$22,094.19 | 13.48% | 0.8734 | 0.1774 | `max_depth=5, min_samples_leaf=3, min_samples_split=10` |
| **KNN** | \$31,741.12 | \$0.00 | \$33,656.89 | \$19,185.07 | 11.46% | 0.8523 | 0.1704 | `n_neighbors=5, p=1, weights='distance'` |

### 2.3. Phân tích Kết quả & So sánh với Baseline

- **Mô hình chiến thắng:** **Ridge Regression** (trên Pipeline + Feature Engineering + Log Target).
  - **Val RMSE** giảm từ **\$29,695.31** xuống **\$21,608.07** (**giảm 27.23%**).
  - **Val RMSLE** giảm từ **0.1960** xuống **0.1272** (**giảm 35.09%**).
  - **Val R²** tăng từ **0.8850** lên **0.9391**.
  - **Khả năng tổng quát hóa:** Tỷ lệ `Val RMSE / Train RMSE` của Ridge chỉ là **1.28x** (tốt hơn hẳn Baseline 1.47x, Random Forest 2.89x, và Gradient Boosting 3.25x), chứng tỏ L2 regularization (`alpha=15.0`) kết hợp `log1p(SalePrice)` đã kiểm soát hiệu quả hiện tượng đa cộng tuyến và overfitting.
- **Nhận xét các mô hình phi tuyến:** Random Forest (\$27,404.56) và Gradient Boosting (\$24,166.19) đều cải thiện vượt bậc so với Baseline, trong khi Decision Tree đơn lẻ và KNN bị hạn chế bởi số chiều lớn sau One-Hot Encoding (~247 cột).

### 2.4. Sai số theo Phân khúc Giá (Validation 20%)

| Phân khúc giá | Số mẫu | RMSE (USD) | MAE (USD) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: |
| 1. Thấp (< \$130k) | 83 | \$13,751.79 | \$9,820.70 | 12.08% |
| 2. Trung bình (\$130k - \$214k) | 141 | \$16,616.25 | \$11,993.35 | 7.45% |
| 3. Cao (> \$214k) | 68 | \$34,664.56 | \$25,366.78 | 8.19% |

---

## 3. Sản phẩm Bàn giao & Kiểm chứng

1. **Mô hình Pipeline đóng gói (`.pkl`):** `models/final_model_pipeline.pkl` (lưu bằng `joblib`, đã kiểm chứng nạp lại và dự đoán khớp 100% với sai số `< 1e-6`).
2. **Kết quả dự đoán tập Test:** `outputs/final_submission.csv` (1.459 dòng, đúng định dạng `Id,SalePrice`, không có giá trị thiếu hoặc âm, khớp hoàn toàn với `sample_submission.csv`).
3. **Biểu đồ trực quan hóa (`reports/figures/`):**
   - `05_stage2_model_comparison.png`: So sánh RMSE, MAE, R², RMSLE giữa các mô hình.
   - `06_best_model_actual_vs_predicted.png`: Đối chiếu Actual vs Predicted (Baseline vs Ridge).
   - `07_best_model_residuals.png`: Phân phối phần dư & Phần dư vs Giá dự đoán.
   - `08_best_model_feature_importance.png`: Top 20 đặc trưng có trọng số ảnh hưởng lớn nhất.
4. **Mã nguồn hoàn chỉnh:**
   - `src/stage2_pipeline.py`, `src/stage2_visualizer.py`, `src/config.py`
   - `scripts/run_stage2_optimize.py`
   - `reports/stage2_report.txt`, `reports/FINAL_REPORT.md`
