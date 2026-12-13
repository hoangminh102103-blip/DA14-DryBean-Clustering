# Ứng dụng Web minh họa 6 màn hình — DA-14: Tâm trung bình hay Medoid?

Ứng dụng web phục vụ nghiên cứu đồ án cuối kỳ học phần **Học máy** (tiêu chí **B5 — 20% điểm**), xây dựng bằng **FastAPI + HTML/CSS/JavaScript thuần + HTML5 Canvas**, **chạy 100% offline** (không phụ thuộc bất kỳ CDN nào).

---

## 1. Ba lệnh chạy trên máy sạch (kể cả khi ngắt mạng)

```powershell
pip install -r requirements.txt
python experiments/chay.py --tat-ca
uvicorn app.main:app --reload
```

> *Cách 1-click (tự nhận `.venv` / Python hệ thống & tự mở trình duyệt):* Chạy `python app/main.py` hoặc double-click `CHAY_WEB.bat` ở thư mục gốc.

Sau đó mở trình duyệt tại:
- **Ứng dụng 6 màn hình chính:** `http://127.0.0.1:8000`
- **Tài liệu API tự sinh (Swagger UI):** `http://127.0.0.1:8000/docs`

> *Lưu ý:* Nếu kho mã đã kèm sẵn `results/bang/` và `app/models/`, chỉ cần chạy lệnh 1 và lệnh 3 là mở được ứng dụng ngay trong 5 giây.

---

## 2. Kiến trúc & Nguyên tắc 07b đã tuân thủ

1. **Huấn luyện ngoại tuyến, ứng dụng chỉ suy luận:** Nạp trực tiếp 6 tệp mô hình đã huấn luyện và nén trong `app/models/` (`scaler.joblib`, `pca_svd.joblib`, `pam_k7.joblib` gồm `d=4, 7, 16`, `kmeans_k7.joblib`, `kmeans_raw_k7.joblib`, `rf_moc_tren.joblib`) qua `app/state.py` — tuyệt đối không huấn luyện lúc khởi động.
2. **Import trực tiếp từ mã gốc, không nhân bản:** Toàn bộ router trong `app/api/` và endpoint `POST /api/screen6/cluster` của Màn 6 đều import và gọi trực tiếp mã gốc từ `data/` và `models/`, tuyệt đối không viết lại thuật toán giả lập trên trình duyệt.
3. **100% Offline, không CDN:** Toàn bộ biểu đồ vẽ trực tiếp bằng HTML5 Canvas trong `app/static/js/charts.js`; font hệ thống và 1 file CSS duy nhất (`app/static/css/style.css`).
4. **3 trạng thái nhìn thấy được, cấm `alert()`:** Mọi lời gọi API hiển thị thanh trạng thái Đang tải / Thành công / Lỗi trong trang; nếu tắt máy chủ giữa chừng, giao diện lập tức hiện cảnh báo đỏ kèm nút *Thử kết nối lại*.
5. **Tương phản WCAG AA (≥ 4,5:1) & Đáp ứng 1920px – 768px:**
   - Chữ chính `#0F172A` trên nền `#FFFFFF`: **17,8:1** (AAA).
   - Chữ phụ `#475569` trên nền `#FFFFFF`: **7,6:1** (AAA).
   - Nút PAM `#FFFFFF` trên `#0F766E`: **5,4:1** (AA).
   - Nút K-Means `#FFFFFF` trên `#1D4ED8`: **6,7:1** (AA+).
   - Nút Cảnh báo `#FFFFFF` trên `#B91C1C`: **6,5:1** (AA+).
   - Không chỉ dùng màu sắc để phân biệt: luôn đi kèm ký hiệu (`+` cho K-Means, `◉` cho Medoid, nhãn chữ trên biểu đồ).

---

## 3. Đặc tả 6 màn hình & API tương ứng

| # | Màn hình | API phục vụ | Chức năng chính |
|---|---|---|---|
| 1 | **Tổng quan & Dữ liệu** | `GET /api/thong_ke`, `GET /api/mau` | Kiểm kê động 13.611 × 16, biểu đồ phân bố 7 giống, sơ đồ quy trình, từ điển học không giám sát 30 giây, bảng 7 mẫu hạt thật đủ 16 đặc trưng & nhãn đúng |
| 2 | **Thử mô hình trực tiếp** | `POST /api/du_doan` | Chọn hạt từ tập test hoặc sửa 16 số đo (kèm đơn vị) → so sánh cạnh nhau 6 mô hình (Baseline thô, PAM 16D, K-Means 16D, **PCA d=7 + PAM tối ưu**, PCA d=4 + PAM cắt mạnh, Random Forest), tách rõ độ thuần cụm & độ gần tâm, cảnh báo ngoại lai OOD, hạt Medoid thật |
| 3 | **Huấn luyện & Đánh giá** | `POST /api/train`, `GET /api/train/status`, `POST /api/train/stop` | Chạy nền PAM/K-Means trên mẫu con (≤ 3.000 hạt, < 30 giây), thanh tiến độ, nút Dừng, nhật ký chạy, bảng chéo cụm × giống, bảng Precision/Recall/F1 (Hungarian 1-1 khi k=7) |
| 4 | **Giảm chiều PCA (CLO1)** | `GET /api/phuong_sai`, `GET /api/pca?k=…` | Thanh trượt số chiều `d = 2..16` cập nhật đồng thời: phổ phương sai tích lũy (vạch `d`), đường hiệu năng ARI sạch/nhiễu theo `d`, scatter 2D PC1–PC2 (đủ 7 giống), bảng trọng số 16 đặc trưng & lỗi dựng ngược MSE |
| 5 | **So sánh & Kết quả** | `GET /api/results`, `GET /api/results/csv` | Đọc `results/bang/*.csv` đã chạy sẵn: bảng sắp xếp được, biểu đồ cột có thanh sai số `± SD`, đường cong có dải sai số `± SD`, tải CSV, bảng Wilcoxon & Hướng B Ward (k=2..15) |
| 6 | **Tâm (+) hay Medoid (◉)** | `GET /api/screen6_data`, `POST /api/screen6/cluster` | Màn hình đặc thù DA-14: 2 bản đồ đồng bộ zoom/pan (trái K-Means `+`, phải PAM `◉`), gọi trực tiếp thuật toán NumPy gốc ở backend khi kéo `k`/`d` (mặc định `d=16`), bật/tắt chuẩn hóa, bấm **Tiêm ngoại lai 1%**, bấm điểm `◉` soi đủ 16 số đo hạt thật, lọc giống, đồ thị 3 đường |

---

## 4. Ảnh chụp 6 màn hình ứng dụng *(chụp & đặt vào `app/screenshots/` trước khi nén nộp)*

- `screenshots/man_1_tong_quan.png` — Màn hình 1: Tổng quan & Kiểm kê dữ liệu động
- `screenshots/man_2_thu_mo_hinh.png` — Màn hình 2: Thử mô hình trực tiếp (6 mô hình + cảnh báo OOD)
- `screenshots/man_3_huan_luyen.png` — Màn hình 3: Huấn luyện chạy nền & Bảng chéo
- `screenshots/man_4_giam_chieu_pca.png` — Màn hình 4: Phân tích giảm chiều PCA (CLO1)
- `screenshots/man_5_so_sanh_ket_qua.png` — Màn hình 5: So sánh & Kết quả (Mean ± SD + Wilcoxon)
- `screenshots/man_6_tam_hay_medoid.png` — Màn hình 6: Tâm (+) hay Medoid (◉) khi tiêm 1% ngoại lai

---

## 5. Kịch bản demo 3 phút khi bảo vệ

1. **0:00 – 0:30 (Màn 1 & `/docs`):** Mở `http://127.0.0.1:8000`, chỉ số liệu kiểm kê động (13.611 × 16, 21 cặp `|r| > 0,9`, 7 mẫu hạt thật) và tab `/docs` tự sinh.
2. **0:30 – 1:15 (Màn 6 — Điểm nhấn chính):** Chuyển sang Màn 6, bấm **⚡ Tiêm ngoại lai 1%** → chỉ rõ dấu `+` (K-Means) bị kéo lệch và ARI tụt, trong khi hạt thật `◉` (PAM) đứng yên; bấm vào `M1` xem đủ 16 số đo thật; thử tắt Z-score để thấy cụm sụp theo `Area`.
3. **1:15 – 1:55 (Màn 4 — Trọng tâm CLO1):** Kéo thanh trượt `k` từ `2 → 4 → 7 → 16`, giải thích ngưỡng 95% (`k=4`) vs đỉnh ARI của PAM (`k=7`, 99,6%) và tại sao K-Means bị ngoại lai đánh sập từ `k ≥ 5`.
4. **1:55 – 2:30 (Màn 2 & Màn 5):** Thử suy luận 1 hạt trên Màn 2 (thấy Baseline thô sai, PAM khớp giống thật và chỉ ra hạt Medoid thật); chuyển Màn 5 chỉ biểu đồ có thanh sai số `± SD`, bảng Wilcoxon (`p = 0,00195`) và tải CSV.
5. **2:30 – 3:00 (Màn 3 & Kiểm tra lỗi):** Bấm chạy nhanh Màn 3 (`n = 600`) xem thanh tiến độ cập nhật thực; (nếu giảng viên yêu cầu) tắt server chứng minh banner cảnh báo mất kết nối hiển thị rõ ràng, không treo trang.
