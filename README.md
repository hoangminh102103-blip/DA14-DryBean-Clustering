# DA-14: Bảy giống đậu khô nhìn từ bóng của chúng — Tâm trung bình hay Medoid?

Đồ án kết thúc học phần **Học máy** · Lớp **15DHTH07** · Nhóm **03** · Học kỳ 1, năm học 2026–2027.

> **Tóm tắt dễ hiểu:** Cho **13.611 hạt đậu khô** thuộc **7 giống** (chỉ biết 16 số đo hình học từ ảnh bóng 2D, **không biết nhãn**). Ta so sánh hai cách máy tự gom nhóm không giám sát: **K-Means** (lấy tâm trung bình *"hạt ảo"*) và **K-Medoids / PAM** (chọn đúng một *"hạt thật"* nằm giữa cụm), đồng thời kiểm tra vai trò của **giảm chiều PCA (qua SVD)** khi dữ liệu có 21 cặp đặc trưng tương quan `|r| > 0,9` và khi tiêm **1% ngoại lai nhân tạo**.

---

## 1. Ba lệnh tái tạo TOÀN BỘ kết quả và hình vẽ trong báo cáo

Trên máy sạch (đã cài Python ≥ 3.10), chỉ cần chạy đúng **3 lệnh**:

```powershell
pip install -r requirements.txt
python experiments/chay.py --tat-ca
python analysis/ve_hinh.py
```

- Lệnh 1: Cài đầy đủ các thư viện đã ghim phiên bản trong `requirements.txt`.
- Lệnh 2: Tự động tải bộ dữ liệu **UCI Dry Bean (ID 602)** nếu máy chưa có, chạy toàn bộ thí nghiệm 10 seeds (`20262027..20262036`), đo bộ nhớ, tiêm ngoại lai công bằng, kiểm định Wilcoxon, khảo sát nhóm đặc trưng, mở rộng Mahalanobis, mốc trên Random Forest và lưu toàn bộ số liệu CSV/JSON vào `results/bang/` + mô hình nén vào `app/models/`. *(Gợi ý: có thể thêm `--workers 4` để chạy nhanh hơn, hoặc `--nhanh` để chạy kiểm tra nhanh trong ~15 giây).*
- Lệnh 3: Sinh toàn bộ **14 hình vẽ** cho báo cáo vào `results/hinh/` từ dữ liệu và kết quả trong `results/` (chạy lại không cần huấn luyện lại).

### Chạy kiểm thử tự động (kiểm chứng bản tự viết khớp `scikit-learn` & `kmedoids`)

```powershell
python -m pytest -v
```

### Khởi chạy ứng dụng web minh họa 6 màn hình (FastAPI, chạy 100% offline)

```powershell
uvicorn app.main:app --reload
```

Sau đó mở trình duyệt tại:
- Ứng dụng 6 màn hình: `http://127.0.0.1:8000`
- Tài liệu API tự sinh (Swagger UI): `http://127.0.0.1:8000/docs`

*(Chi tiết kiến trúc 6 màn hình và hướng dẫn chạy offline xem tại [`app/README_APP.md`](app/README_APP.md)).*

---

## 2. Cấu trúc thư mục chuẩn (theo tài liệu 07b)

```text
do_an_DA14/ (thư mục làm việc cục bộ: Do_an_cuoiky/)
├── README.md                      # 3 lệnh tái tạo toàn bộ kết quả & hướng dẫn chạy
├── requirements.txt               # Ghim phiên bản thư viện (numpy==, pandas==, ...)
├── .gitignore                     # Chặn .venv, __pycache__, data/raw/*; giữ results/ & app/models/
├── data/
│   ├── nap.py                     # Tải & kiểm kê dữ liệu gốc UCI Dry Bean (13.611 × 16)
│   ├── tien_xu_ly.py              # Chia phân tầng, chuẩn hóa chống rò rỉ, tiêm ngoại lai
│   └── raw/                       # Dữ liệu gốc cục bộ (KHÔNG đưa lên kho mã nộp)
├── models/
│   ├── khoang_cach.py             # Khoảng cách Euclid theo khối, Silhouette tự viết, đo RAM
│   ├── pam.py                     # K-Medoids (PAM: BUILD + SWAP vector hóa) & CLARA tự viết
│   ├── kmeans.py                  # K-Means + khởi tạo K-Means++ tự viết bằng NumPy
│   ├── pca.py                     # PCA qua SVD tự viết (trừ trung bình, chiếu, dựng ngược)
│   ├── mahalanobis.py             # Hướng mở rộng A: Mahalanobis, nghịch đảo giả SVD, cond(Cov)
│   └── doi_chieu.py               # Bản đối chiếu scikit-learn/kmedoids (CHỈ dùng kiểm chứng)
├── experiments/
│   ├── cau_hinh.py                # Toàn bộ hạt giống (HAT_GIONG=20262027) & siêu tham số
│   └── chay.py                    # Pipeline thực nghiệm đầy đủ, ghi CSV/JSON vào results/
├── analysis/
│   ├── kham_pha.py                # 6 biểu đồ EDA (hinh_01..hinh_06) & bảng 21 cặp |r| > 0,9
│   └── ve_hinh.py                 # Sinh toàn bộ hình thực nghiệm (hinh_07..hinh_14) từ results/
├── tests/
│   ├── test_tien_xu_ly.py         # Kiểm chứng chia phân tầng, chống rò rỉ, tiêm ngoại lai
│   ├── test_khoang_cach.py        # Kiểm chứng Euclid & Silhouette khớp scipy/sklearn
│   ├── test_pam.py                # Kiểm chứng ví dụ tay 6 hạt, SWAP giảm đơn điệu, CLARA, khớp kmedoids
│   ├── test_pca_kmeans.py         # Kiểm chứng PCA, K-Means, ARI, NMI khớp scikit-learn
│   ├── test_mahalanobis.py        # Kiểm chứng Mahalanobis khớp scipy & số điều kiện
│   ├── test_chay.py               # Kiểm chứng tiêm ngoại lai công bằng & mốc trên RF
│   └── test_app_api.py            # Kiểm chứng toàn bộ API & Màn 6 của ứng dụng FastAPI 6 màn hình
├── results/
│   ├── bang/                      # Toàn bộ bảng CSV/JSON thực nghiệm (10 seeds, Mean ± SD)
│   └── hinh/                      # 14 biểu đồ độ phân giải 300 DPI cho báo cáo
├── app/
│   ├── main.py                    # Máy chủ FastAPI nạp mô hình & phục vụ 6 màn hình offline
│   ├── state.py                   # Nạp mô hình từ app/models/ (không huấn luyện lúc khởi động)
│   ├── models/                    # 6 tệp mô hình đã huấn luyện & nén (scaler, pca, pam, kmeans, raw, rf)
│   ├── api/                       # Các router: du_lieu, du_doan, huan_luyen, giam_chieu, ket_qua
│   ├── screenshots/               # Ảnh chụp 6 màn hình ứng dụng (nhúng vào README_APP.md)
│   ├── static/                    # Giao diện HTML/CSS/JS thuần (100% offline, không CDN)
│   └── README_APP.md              # Tài liệu ứng dụng web & 3 lệnh chạy offline
└── bao_cao/
    ├── Bao_Cao_Cuoi_Ky_DA14_Nhom03.md         # Báo cáo đồ án cuối kỳ đầy đủ (15–25 trang)
    ├── Bao_Cao_DA14_DryBean_Buoc1.md          # Kiểm kê dữ liệu Bước 1 (tự sinh từ data/nap.py)
    └── Bao_Cao_DA14_DryBean_Buoc2.md          # Nhận xét 6 hình EDA (tự sinh từ analysis/kham_pha.py)
```

---

## 3. Kết quả chính (10 seeds `20262027..20262036`, `n = 3.000/seed`, `k = 7`)

| Cấu hình | ARI K-Medoids (PAM) | ARI K-Means | Wilcoxon `p` | Nhận xét ngắn |
|---|---:|---:|---:|---|
| Baseline 1 cụm (sàn) | `0.000 ± 0.000` | `0.000 ± 0.000` | — | Điểm neo sàn bắt buộc |
| K-Means chưa chuẩn hóa | — | `0.379 ± 0.011` | — | Thất bại do `Area` lớn gấp ~250.000× `Solidity` |
| Chuẩn hóa 16D — **Dữ liệu sạch** | **`0.695 ± 0.015`** | `0.665 ± 0.007` | **`0.00195`** | PAM cao hơn có ý nghĩa thống kê |
| Chuẩn hóa 16D — **Tiêm 1% ngoại lai** | **`0.689 ± 0.016`** (`Δ=-0.006`) | `0.598 ± 0.064` (`Δ=-0.067`) | **`0.00195`** | **K-Means tụt gấp 11× PAM!** |
| PCA `d = 7` (99,6% PS) — Sạch | **`0.695 ± 0.011`** | `0.666 ± 0.007` | — | Đỉnh ARI của PAM (gọn hơn 16D) |
| PCA `d = 4` (95,0% PS) — Sạch | `0.626 ± 0.029` | `0.659 ± 0.007` | `0.00586` | Cắt PC5–PC7 làm mất thông tin tách giống |
| Mở rộng A: Mahalanobis SVD (`pinv`) | `0.489 ± 0.047` | — | — | Làm trắng khuếch đại nhiễu trục nhỏ |
| Mốc trên có giám sát (Random Forest 16D) | — | Test Acc `92.03%`, `ARI = 0.810` | — | Mốc trần khi biết trước nhãn |

---

## 4. Cài đặt môi trường ảo cho thành viên mới

1. Chạy `.\setup.bat` tại thư mục gốc để tạo `.venv` và cài toàn bộ gói trong `requirements.txt`.
2. Trong VS Code, chọn interpreter `.\.venv\Scripts\python.exe`.
3. Kiểm tra bằng `python -m pytest -v`.
