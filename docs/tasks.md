# Giai đoạn 1: Chuẩn bị dữ liệu và Xây dựng mô hình Cơ sở

**Mục tiêu:** Hoàn thành quy trình ML cơ bản từ dữ liệu thô đến mô hình dự đoán đầu tiên.

* **Nhiệm vụ:**

1. **Chọn và Khám phá dữ liệu:** Chọn một tập dữ liệu thực tế. Sử dụng Pandas để kiểm tra cấu trúc dữ liệu (Shape, Info, Describe).
2. **Làm sạch dữ liệu:** Xử lý các giá trị khuyết thiếu (NaN) và các giá trị ngoại lệ (Outliers).
3. **Tiền xử lý:** Chuẩn hóa dữ liệu (Scaling) và chia tập dữ liệu thành Train (80%) và Test (20%).
4. **Huấn luyện mô hình cơ sở:**
   * Nếu là bài toán Hồi quy: Áp dụng Linear Regression.
   * Nếu là bài toán Phân loại: Áp dụng Logistic Regression.
5. **Đánh giá ban đầu:** Sử dụng các chỉ số cơ bản (MSE, Accuracy, Confusion Matrix) và trực quan hóa kết quả.

---

# Giai đoạn 2: Tối ưu hóa và Hoàn thiện dự án

**Mục tiêu:** Nâng cao chất lượng mô hình bằng các kỹ thuật chuyên sâu và đóng gói sản phẩm.

* **Nhiệm vụ:**

6. **Thử nghiệm mô hình nâng cao:** Áp dụng KNN, Decision Tree, Random Forest (cùng Ridge, Gradient Boosting) để tìm kết quả tốt hơn.
7. **Xây dựng Pipeline:** Đóng gói toàn bộ quy trình làm sạch, tạo đặc trưng, tiền xử lý và mô hình vào một Pipeline chuyên nghiệp.
8. **Tối ưu hóa siêu tham số:** Sử dụng `GridSearchCV` và Cross-Validation để tìm ra bộ tham số tối ưu nhất.
9. **Đánh giá và So sánh:** So sánh các mô hình nâng cao với mô hình cơ sở ở Giai đoạn 1.
10. **Đóng gói:** Lưu mô hình cuối cùng ra file `.pkl` bằng thư viện `joblib`, xuất file dự đoán và báo cáo tổng kết.