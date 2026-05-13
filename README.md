# Dự đoán điểm cuối kỳ

File `du_doan_diem_cuoi_ky.py` xây dựng mô hình **hồi quy tuyến tính một biến** để dự đoán điểm cuối kỳ (`final`) dựa trên điểm giữa kỳ (`midterm`) từ file dữ liệu Excel `TRAIN2.xlsx`.

## Cài đặt thư viện

```bash
pip install pandas openpyxl numpy matplotlib
```

## Cách chạy

```bash
python du_doan_diem_cuoi_ky.py --excel TRAIN2.xlsx --predict 8.0
```

## Kết quả đầu ra

Chương trình sẽ in ra:

- Mô hình dự đoán dạng `final_hat = w * midterm + b`
- Các chỉ số đánh giá: MSE, RMSE, MAE, R2
- Điểm cuối kỳ dự đoán cho giá trị `midterm` nhập vào

Đồng thời lưu vào thư mục output:

- `linear_grade_model.json`: thông tin mô hình và chỉ số đánh giá
- `regression_fit.png`: biểu đồ hồi quy tuyến tính

## Phương pháp

Mô hình sử dụng công thức:

```text
final_hat = w * midterm + b
```

Tham số `w` và `b` được học bằng **Gradient Descent** dựa trên hàm mất mát MSE:

```text
MSE = mean((final_hat - final)^2)
```
