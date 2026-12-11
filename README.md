# Ames Housing - Dự đoán giá nhà

Đồ án học máy hồi quy dự đoán `SalePrice` cho các bất động sản tại thành phố Ames, Iowa. Mô hình sử dụng 79 đặc trưng mô tả diện tích, vị trí, chất lượng xây dựng, tiện nghi và thông tin giao dịch.

Dữ liệu dùng trong đồ án gồm tập huấn luyện và tập kiểm thử kiểu Ames Housing:

- `data/train.csv`: 1.460 dòng, 79 đặc trưng và biến mục tiêu `SalePrice`.
- `data/test.csv`: 1.459 dòng, 79 đặc trưng nhưng không có `SalePrice`.
- `data/sample_submission.csv`: mẫu định dạng file nộp kết quả.
- `data/data_description.txt`: mô tả ý nghĩa của từng đặc trưng.

Mục tiêu của dự án là hoàn thành quy trình tiền xử lý, huấn luyện mô hình cơ sở, thử nghiệm các mô hình nâng cao, tối ưu tham số, đánh giá kết quả và đóng gói mô hình cuối cùng.

## Kết quả nổi bật

Giai đoạn 2 sử dụng `Ridge Regression` kết hợp Pipeline, feature engineering và biến đổi `log1p(SalePrice)`.

| Mô hình | Validation RMSE | Validation MAE | Validation R² | Validation RMSLE |
| --- | ---: | ---: | ---: | ---: |
| Ridge | 21.608,07 USD | 14.490,14 USD | 0,9391 | 0,1272 |
| Gradient Boosting | 24.166,19 USD | 14.888,80 USD | 0,9239 | 0,1277 |
| Random Forest | 27.404,56 USD | 16.254,88 USD | 0,9021 | 0,1420 |
| Decision Tree | 31.157,26 USD | 22.094,19 USD | 0,8734 | 0,1774 |
| KNN | 33.656,89 USD | 19.185,07 USD | 0,8523 | 0,1704 |

So với mô hình Linear Regression giai đoạn 1:

- Validation RMSE giảm từ 29.695,31 USD xuống 21.608,07 USD, tương đương giảm khoảng 27,23%.
- Validation R² tăng từ 0,8850 lên 0,9391.
- Validation RMSLE giảm từ 0,1960 xuống 0,1272.

Kết quả chi tiết có tại `reports/FINAL_REPORT.md` và `reports/stage2_report.txt`.

## Cấu trúc thư mục

```text
.
|-- data/                  Dữ liệu đầu vào và dữ liệu mô tả
|-- docs/                  Mục tiêu, quy tắc và lộ trình dự án
|-- src/                   Các module xử lý dữ liệu và mô hình
|   |-- data_loader.py
|   |-- data_cleaner.py
|   |-- eda_profiler.py
|   |-- preprocessor.py
|   |-- model_trainer.py
|   |-- evaluator.py
|   |-- stage2_pipeline.py
|   `-- stage2_visualizer.py
|-- scripts/               Các script chạy từng giai đoạn
|-- models/                Mô hình baseline và mô hình cuối
|-- outputs/               File submission dự đoán trên test.csv
|-- reports/               Báo cáo và biểu đồ đánh giá
`-- README.md
```

## Phương pháp xử lý dữ liệu

### Làm sạch

- Chia dữ liệu theo `Train/Validation = 80/20` với `RANDOM_STATE = 42`.
- Loại các điểm ngoại lệ của tập Train dựa trên `GrLivArea > 4000` và `SalePrice < 300000`.
- Điền `None` cho các cột missing mang ý nghĩa “không có tiện ích”.
- Điền `LotFrontage` bằng median theo `Neighborhood`, có fallback median toàn cục.
- Đồng bộ các giá trị liên quan đến Garage, Basement và năm xây dựng.
- Học toàn bộ tham số imputation từ tập Train để tránh data leakage.

### Tiền xử lý

- Chuẩn hóa 35 biến số bằng `StandardScaler`.
- Mã hóa thứ tự 19 biến ordinal bằng `OrdinalEncoder`, sau đó chuẩn hóa.
- Mã hóa one-hot 25 biến danh định, trong đó có `MSSubClass`.
- Giai đoạn nâng cao tạo 10 đặc trưng mới như `TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `TotalPorchSF`, các cờ tiện nghi và `OverallQual_x_TotalSF`.
- Giai đoạn cuối sử dụng `np.log1p(SalePrice)` rồi nghịch đảo bằng `np.expm1` khi dự đoán.

### Mô hình

Giai đoạn 1 huấn luyện Linear Regression làm baseline.

Giai đoạn 2 thử nghiệm và tối ưu bằng 5-Fold `GridSearchCV`:

- Ridge
- Gradient Boosting
- Random Forest
- Decision Tree
- KNN

Mô hình tốt nhất là Ridge với `alpha = 15.0`.

## Cài đặt

Yêu cầu Python 3.10 hoặc mới hơn.

Từ thư mục gốc dự án trên Windows:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install --upgrade pip
py -m pip install numpy pandas matplotlib scikit-learn joblib
```

Nếu PowerShell chặn kích hoạt môi trường ảo, có thể sử dụng:

```powershell
.venv\Scripts\activate.bat
```

## Chạy dự án

Chạy tuần tự các script giai đoạn 1:

```powershell
py scripts/run_task1_eda.py
py scripts/run_task2_clean.py
py scripts/run_task3_preprocess.py
py scripts/run_task4_train.py
py scripts/run_task5_eval.py
```

Chạy thử nghiệm và tối ưu giai đoạn 2:

```powershell
py scripts/run_stage2_optimize.py
```

Script giai đoạn 2 sẽ:

1. Huấn luyện và so sánh các mô hình bằng 5-Fold CV.
2. Chọn mô hình Ridge có RMSE validation thấp nhất.
3. Lưu mô hình tại `models/final_model_pipeline.pkl`.
4. Xuất dự đoán test tại `outputs/final_submission.csv`.
5. Cập nhật `reports/stage2_report.txt`.
6. Tạo các biểu đồ so sánh trong `reports/figures/`.

## Sản phẩm đầu ra

- `models/baseline_linear_regression.joblib`: mô hình và bundle tiền xử lý giai đoạn 1.
- `models/final_model_pipeline.pkl`: Pipeline cuối gồm làm sạch, feature engineering, tiền xử lý và mô hình.
- `outputs/baseline_submission.csv`: dự đoán baseline cho tập Test.
- `outputs/final_submission.csv`: dự đoán cuối cùng cho tập Test.
- `reports/FINAL_REPORT.md`: báo cáo tổng kết toàn dự án.
- `reports/stage2_report.txt`: bảng so sánh mô hình, tham số tối ưu và kiểm chứng.
- `reports/figures/`: biểu đồ actual/predicted, residual, feature importance và so sánh mô hình.

## Nạp mô hình và dự đoán dữ liệu mới

```python
import pandas as pd
import joblib

test_df = pd.read_csv("data/test.csv")
pipeline = joblib.load("models/final_model_pipeline.pkl")

# Pipeline nhận dữ liệu thô và tự thực hiện làm sạch,
# tạo đặc trưng, tiền xử lý và dự đoán.
predictions = pipeline.predict(test_df.drop(columns=["Id"]))

submission = pd.DataFrame({
    "Id": test_df["Id"],
    "SalePrice": predictions.clip(min=0),
})
submission.to_csv("outputs/final_submission.csv", index=False)
```
