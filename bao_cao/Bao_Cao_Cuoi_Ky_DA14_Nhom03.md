# BÁO CÁO ĐỒ ÁN KẾT THÚC HỌC PHẦN HỌC MÁY

**ĐỀ TÀI DA-14: BẢY GIỐNG ĐẬU KHÔ NHÌN TỪ BÓNG CỦA CHÚNG: TÂM TRUNG BÌNH HAY MEDOID?**

| Thông tin | Chi tiết |
|---|---|
| **Trường** | Trường Đại học Công Thương TP. HCM (HUIT) — Khoa Công nghệ Thông tin |
| **Học phần** | Học máy (Mã LHP: `010110103612`) — Học kỳ 1, năm học 2026–2027 |
| **Lớp / Nhóm** | Lớp `15DHTH07` · Nhóm `03` |
| **Nhóm trưởng** | Đào Trọng Nguyên Vũ |
| **Bộ dữ liệu** | UCI Dry Bean Dataset (ID 602) — `13.611` mẫu × `16` đặc trưng × `7` giống đậu |
| **Thuật toán lõi tự viết** | K-Medoids (**PAM**: BUILD + SWAP), **CLARA**, **K-Means++**, **PCA qua SVD**, **Ward phân cấp + Dendrogram**, **ARI / NMI / Silhouette** (100% NumPy) |
| **Hướng mở rộng đã chọn** | **Hướng B:** Gom cụm phân cấp Ward & biểu đồ cây Dendrogram (trực quan hóa quan hệ giữa các giống đậu) |

---

## MỤC LỤC

1. [Chương 1. Đặt vấn đề, Ý tưởng thuật toán cơ bản và Giao thức thực nghiệm](#chương-1-đặt-vấn-đề-ý-tưởng-thuật-toán-cơ-bản-và-giao-thức-thực-nghiệm)
2. [Chương 2. Nạp dữ liệu, Kiểm kê trung thực và Khám phá dữ liệu (EDA)](#chương-2-nạp-dữ-liệu-kiểm-kê-trung-thực-và-khám-phá-dữ-liệu-eda)
3. [Chương 3. Thuật toán tự viết, Xử lý bộ nhớ và Ví dụ tính tay 6 hạt](#chương-3-thuật-toán-tự-viết-xử-lý-bộ-nhớ-và-ví-dụ-tính-tay-6-hạt)
4. [Chương 4. Kết quả thực nghiệm chính, Vai trò PCA và Độ bền ngoại lai](#chương-4-kết-quả-thực-nghiệm-chính-vai-trò-pca-và-độ-bền-ngoại-lai)
5. [Chương 5. Phân tích nâng cao (Mức Xuất sắc) và Hướng mở rộng B: Gom cụm phân cấp Ward](#chương-5-phân-tích-nâng-cao-mức-xuất-sắc-và-hướng-mở-rộng-b-gom-cụm-phân-cấp-ward)
6. [Chương 6. Báo cáo trung thực các cấu hình thất bại và Bài học rút ra](#chương-6-báo-cáo-trung-thực-các-cấu-hình-thất-bại-và-bài-học-rút-ra)
7. [Chương 7. Ứng dụng Web minh họa 6 màn hình và Thử nghiệm người dùng](#chương-7-ứng-dụng-web-minh-họa-6-màn-hình-và-thử-nghiệm-người-dùng)
8. [Chương 8. Kết luận, Khai báo AI, Phân công nhóm và Tài liệu tham khảo](#chương-8-kết-luận-khai-báo-ai-phân-công-nhóm-và-tài-liệu-tham-khảo)
9. [Phụ lục C. Danh mục tự kiểm tra trước khi nộp (theo 07b)](#phụ-lục-c-danh-muc-tu-kiem-tra-truoc-khi-nop-theo-07b)

---

## CHƯƠNG 1. ĐẶT VẤN ĐỀ, Ý TƯỞNG THUẬT TOÁN CƠ BẢN VÀ GIAO THỨC THỰC NGHIỆM

### 1.1. Câu chuyện bài toán và ý tưởng các thuật toán (giải thích đơn giản)

Bộ dữ liệu **UCI Dry Bean** ghi lại hình ảnh "cái bóng" của **13.611 hạt đậu khô** thuộc **7 giống đậu** (`DERMASON`, `SIRA`, `SEKER`, `HOROZ`, `CALI`, `BARBUNYA`, `BOMBAY`) thông qua **16 con số đo hình dạng** (diện tích, chu vi, trục dài, trục ngắn, độ tròn, độ đặc và 4 hệ số hình dạng).

Bài toán chính là **học không giám sát — gom cụm (clustering)**: máy chỉ được nhìn 16 đặc trưng hình học để tự chia các hạt giống nhau về cùng một nhóm mà **không biết trước nhãn giống đậu**. Sau khi máy chia nhóm xong, nhóm mới đối chiếu với 7 nhãn giống thật để chấm điểm xem phân hoạch tự động khớp tới mức nào. Song song đó, mô hình có giám sát **Random Forest** đóng vai trò **mốc trên** cho biết mức trần nếu được học từ nhãn thật.

Trong đề tài này, nhóm cài đặt và so sánh các thuật toán cơ bản theo trực giác dễ hiểu:

- **K-Means (tâm trung bình — Centroid):** Giống như chọn "điểm đại diện" bằng cách lấy **trung bình cộng** mọi thành viên trong nhóm. Điểm trung bình này là một **tọa độ ảo**, không phải một hạt đậu có thật. Khi có dù chỉ 1% hạt bị phóng đại bất thường (ngoại lai), trung bình cộng dễ bị kéo lệch mạnh.
- **K-Medoids — thuật toán PAM (tâm hạt thật — Medoid):** Thay vì lấy trung bình cộng, PAM bắt buộc chọn **một hạt đậu có thật nằm ở chính giữa nhất** của mỗi nhóm làm đại diện. Nhờ đó đại diện luôn là hạt thật đo được trên bàn và rất khó bị 1% hạt ngoại lai ở rìa kéo đi. PAM chạy gồm 2 pha rõ ràng:
  1. **Pha BUILD (xây dựng ban đầu):** Chọn lần lượt `k` hạt làm tâm sao cho tổng khoảng cách tới các hạt khác giảm nhiều nhất.
  2. **Pha SWAP (hoán đổi cải thiện):** Thử đổi từng hạt tâm hiện tại với một hạt thường ngoài nhóm; nếu tổng khoảng cách giảm xuống thì chấp nhận đổi, lặp lại cho tới khi không còn cặp đổi nào giúp tốt hơn nữa.
- **Giảm chiều PCA (Phân tích thành phần chính):** Vì nhiều đặc trưng cùng đo kích thước nên trùng lặp thông tin. PCA giúp gộp các cột tương quan mạnh thành ít trục mới hơn mà vẫn giữ lại phần lớn thông tin gốc.
- **Gom cụm phân cấp Ward & Dendrogram (Hướng B):** Bắt đầu xem mỗi điểm là một nhóm nhỏ, rồi ở mỗi bước lại **gộp hai nhóm gần nhau nhất** (theo tiêu chuẩn làm tổng độ phân tán bên trong tăng ít nhất) cho tới khi gộp chung thành một **cây gia phả (Dendrogram)**. Nhìn vào cây này ta biết ngay hai giống đậu nào giống nhau nhất (gộp sớm ở nhánh thấp) và giống nào khác biệt hẳn (nhập muộn ở nhánh cao nhất).

### 1.2. Câu hỏi nghiên cứu chính thức

1. Trên không gian chuẩn hóa đủ 16 chiều, **K-Medoids (PAM)** hay **K-Means++** bám sát 7 giống đậu thật tốt hơn (đo bằng chỉ số ARI), và chênh lệch có ý nghĩa thống kê qua kiểm định Wilcoxon ghép cặp (`10` hạt giống) không?
2. Khi tiêm thêm **1% ngoại lai** vào cột `Area` (nhân lên `8–12` lần), PAM giữ ổn định hơn K-Means ở mức nào?
3. Việc dùng **PCA giảm chiều (`d = 2..16`)** làm kết quả tăng hay giảm ở từng thuật toán, và điểm cắt `d` hợp lý là bao nhiêu?
4. *(Hướng mở rộng B)* **Cây phân cấp Ward** cắt tại `k = 2..15` có đạt đỉnh tại `k = 7` không, và cặp giống bị gộp sớm nhất trên cây có trùng với cặp bị Random Forest nhầm lẫn nhiều nhất không?

### 1.3. Chốt trước 4 nguyên tắc thực nghiệm (theo chuẩn tài liệu 07b)

| Nguyên tắc | Quy ước chốt của Nhóm 03 (DA-14) | Lý do |
|---|---|---|
| **1. Chia dữ liệu thế nào?** | Chia phân tầng **80% Train (`10.888` hạt) / 20% Test (`2.723` hạt)** cố định bằng `seed = 20262027` **trước** mọi bước chuẩn hóa hay PCA. | Chống tuyệt đối rò rỉ dữ liệu từ tập kiểm tra. |
| **2. Lặp bao nhiêu lần?** | Chạy **10 hạt giống độc lập** (`20262027` → `20262036`), báo cáo **Trung bình ± Độ lệch chuẩn (Mean ± SD)**. Random Forest kiểm chứng thêm 5-fold CV. | Tránh kết luận ăn may theo một lần khởi tạo ngẫu nhiên. |
| **3. Độ đo chính là gì?** | Độ đo chính là **ARI** (*Adjusted Rand Index*, `0` ứng với đoán ngẫu nhiên/1 cụm, `1` là trùng khớp hoàn toàn). Độ đo phụ là **NMI** và **Silhouette** (đo độ tách cụm không nhìn nhãn). | Phù hợp khi các lớp mất cân bằng (`DERMASON` đông gấp `6,79` lần `BOMBAY`). |
| **4. Cấu hình thất bại?** | Ghi nhận trung thực mọi cấu hình kém (K-Means chưa chuẩn hóa, PCA `d=4` làm tụt PAM, K-Means dính ngoại lai, ảo giác Silhouette chiều thấp). | Phản ánh đúng bản chất dữ liệu thay vì giấu lỗi. |

---

## CHƯƠNG 2. NẠP DỮ LIỆU, KIỂM KÊ TRUNG THỰC VÀ KHÁM PHÁ DỮ LIỆU (EDA)

### 2.1. Kiểm kê dữ liệu và đối chiếu với đề tài (`data/nap.py`)

Chạy `python data/nap.py` tải bộ **UCI Dry Bean Dataset (ID 602)** và xác nhận khớp hoàn toàn thông số đề tài:

| Hạng mục kiểm kê | Đề tài nêu | Kết quả thực tế | Sai lệch |
|---|---|---|---|
| Kích thước bảng | `13.611` dòng × `17` cột | `13.611` dòng × `17` cột | `0` |
| Số đặc trưng số / cột nhãn cuối | `16` số + cột `Class` | `16` `float64` + cột `Class` | `0` |
| Số ô khuyết (`NaN`) | `0` | `0` | `0` |
| Giá trị nhỏ nhất / lớn nhất | `0,000564` / `263.261` | `0,000564` (`ShapeFactor2`) / `263.261` (`ConvexArea`) | `0` |
| Khoảng `Area` (diện tích) | `20.420 – 254.616` | `20.420 – 254.616` | `0` |
| Tỷ lệ lớp đông nhất (`DERMASON`) | `26,05%` | `26,05%` (`3.546` hạt) | `0` |
| Tỷ lệ lớp ít nhất (`BOMBAY`) | — | `3,84%` (`522` hạt — ít hơn `6,79` lần) | — |
| Số cặp tương quan mạnh (`|r| > 0,9`) | `21 / 120` | `21 / 120` cặp | `0` |
| Số chiều PCA giữ `80% / 90% / 95% / 99%` | `2, 4, 4, 7` | `2, 4, 4, 7` (trên Train: `81,93%`, `95,03%`, `95,03%`, `99,61%`) | `0` |

*Ghi chú minh bạch:* Tập dữ liệu có **68 bản ghi trùng lặp (0,50%)** từ file UCI gốc, được giữ nguyên để khớp đúng `13.611` dòng theo đề bài (tập Test bị ảnh hưởng < 0,8%). Lưu ý sự chênh lệch thang đo rất lớn: `Area` lên tới hơn `250.000` trong khi `ShapeFactor2` chỉ quanh `0,001` — nếu không chuẩn hóa `StandardScaler` trước khi đo khoảng cách, cột `Area` sẽ lấn át hoàn toàn 15 đặc trưng còn lại.

### 2.2. Trực quan hóa dữ liệu ban đầu (`analysis/kham_pha.py`)

Từ [kham_pha.py](../analysis/kham_pha.py) và bảng tương quan [bang_21_cap_tuong_quan_tren_09.csv](../results/bang/bang_21_cap_tuong_quan_tren_09.csv), nhóm sinh đủ **6 biểu đồ EDA bắt buộc**:

1. **Bản đồ nhiệt tương quan** ([Hình 1](../results/hinh/hinh_01_heatmap_tuong_quan.png)): Cho thấy 21/120 cặp tương quan rất cao, đứng đầu là `Area – ConvexArea` (`0,9999`), `Compactness – ShapeFactor3` (`0,9987`), `Perimeter – EquivDiameter` (`0,9914`) và `Area – EquivDiameter` (`0,9850`), chứng tỏ nhiều cột cùng diễn tả kích cỡ hạt.
2. **So sánh độ lệch thang đo trước và sau chuẩn hóa** ([Hình 2](../results/hinh/hinh_02_boxplot_kich_thuoc.png)): Khẳng định sự cần thiết của `StandardScaler` để đưa mọi đặc trưng về cùng mặt bằng so sánh (trung bình `0`, độ lệch chuẩn `1`).
3. **Quan hệ giữa Diện tích và Chu vi theo từng giống** ([Hình 3](../results/hinh/hinh_03_scatter_area_perimeter.png)): `BOMBAY` tách hẳn lên vùng hạt khổng lồ (`Area > 110.000`), còn `BARBUNYA` và `CALI` chồng lên nhau rất mạnh.
4. **Đường phương sai tích lũy PCA** ([Hình 4](../results/hinh/hinh_04_phuong_sai_tich_luy_pca.png)): Chỉ với `4` trục chính đã giữ `95,02%` thông tin (trên toàn tập) và `7` trục giữ tới `99,60%`.
5. **Phân bố số lượng 7 giống đậu** ([Hình 5](../results/hinh/hinh_05_bar_so_luong_giong_dau.png)): Xác nhận dữ liệu lệch lớp rõ rệt (`DERMASON 3.546` vs `BOMBAY 522`), nên cần dùng ARI và Macro-F1 để đánh giá công bằng.
6. **Phân bố tỷ lệ khung hình theo giống** ([Hình 6](../results/hinh/hinh_06_kde_ty_le_khung_hinh.png)): `HOROZ` thuôn dài nhất, `SEKER` tròn nhất, còn `DERMASON` và `SIRA` giao nhau khá nhiều về độ thuôn.

---

## CHƯƠNG 3. THUẬT TOÁN TỰ VIẾT, XỬ LÝ BỘ NHỚ VÀ VÍ DỤ TÍNH TAY 6 HẠT

### 3.1. Bộ mô-đun tự viết và kiểm chứng tự động (`tests/`)

Toàn bộ thuật toán lõi trong đồ án đều do nhóm tự viết bằng NumPy, không gọi hàm có sẵn của `scikit-learn` hay `scipy` để chạy thực nghiệm chính:

| Mô-đun tự viết | Chức năng cốt lõi | Đối chiếu kiểm thử (`tests/test_thuat_toan.py`) | Kết quả |
|---|---|---|---|
| [data/tien_xu_ly.py](../data/tien_xu_ly.py) | Chia 80/20 phân tầng, `StandardScaler` chống rò rỉ, tiêm 1% ngoại lai công bằng | Thay đổi tập Test lên `1.000×` nhưng tâm chuẩn hóa Train không đổi | **PASS** |
| [models/khoang_cach.py](../models/khoang_cach.py) | Khoảng cách Euclid chia khối nhỏ, chỉ số Silhouette, đo RAM | Khớp `scipy.cdist` (`< 1e-8`) & `sklearn.silhouette_score` (`< 1e-9`) | **PASS** |
| [models/pam.py](../models/pam.py) | PAM pha `BUILD` + pha `SWAP` (chia khối gọn) + biến thể `CLARA` | Khớp hàm `swap_tho`, vét cạn `C(12,3)` và thư viện `kmedoids` (`>= 95%`) | **PASS** |
| [models/kmeans.py](../models/kmeans.py) | K-Means++ chọn tâm xa nhau kết hợp vòng lặp Lloyd | Khớp phân phối xác suất `D²` và `sklearn.KMeans` cùng điểm đầu (`>= 99%`) | **PASS** |
| [models/giam_chieu.py](../models/giam_chieu.py) | PCA qua SVD, hàm chiếu & dựng ngược dữ liệu | Khớp `sklearn.PCA` (`< 1e-7`), các trục vuông góc | **PASS** |
| [models/phan_cap.py](../models/phan_cap.py) | **Hướng B:** Gom cụm phân cấp Ward (chuỗi láng giềng gần nhất), cắt cây `cat_cay`, Cophenetic & vẽ cây Dendrogram | Khớp `scipy.cluster.hierarchy` tới `2,84 × 10⁻¹⁴` và `ARI = 1,000` | **PASS** |

Tổng cộng toàn bộ bộ kiểm thử `tests/test_thuat_toan.py` và `tests/test_app_api.py` đạt **`34 / 34 PASSED`**.

### 3.2. Giải quyết bài toán tràn RAM khi dựng ma trận khoảng cách

Thuật toán PAM cần lưu bảng khoảng cách giữa mọi cặp hạt trong mẫu. Nếu tính thẳng cho `13.611` hạt thì kích thước bảng là `13.611 × 13.611 × 8 byte ≈ 1,48 GB` (chỉ tính phần lưu trữ, chưa kể bộ nhớ trung gian khi chạy vòng lặp SWAP). Kết quả đo RAM thực tế từ [bo_nho_ma_tran.csv](../results/bang/bo_nho_ma_tran.csv):

| Cỡ mẫu `n` | Bộ nhớ lý thuyết | RAM đo thực tế tăng thêm | RAM trống còn lại |
|---|---|---|---|
| `1.000` | `7,63 MB` | `8,59 MB` | `4,52 GB` |
| `2.000` | `30,52 MB` | `30,52 MB` | `4,51 GB` |
| **`3.000` (Đã chọn)** | **`68,66 MB`** | **`69,36 MB`** | **`4,47 GB`** |
| `5.000` | `190,73 MB` | `190,95 MB` | `4,35 GB` |

**Quyết định công bằng:** Ở mỗi seed, cả **PAM** và **K-Means** đều được huấn luyện trên **cùng một tập mẫu con phân tầng `n = 3.000` hạt** (~115 hạt `BOMBAY`, chỉ tốn ~69 MB RAM), sau đó đem `k` tâm tìm được gán toàn bộ `10.888` hạt của tập Train để đánh giá ARI, NMI và Silhouette. Riêng thuật toán **Ward (Hướng B)** tự cài tối ưu theo chuỗi láng giềng gần nhất không phải lưu cả ma trận `n × n`, nên chạy trực tiếp trên **toàn bộ `10.888` hạt Train** mà không cần lấy mẫu.

### 3.3. Ví dụ tính tay thu nhỏ (6 hạt × 3 đặc trưng, `k = 2`)

Xét 6 hạt giả lập chia làm 2 cụm rõ ràng (hàm `test_vi_du_tay_6_hat_k2` trong [test_thuat_toan.py](../tests/test_thuat_toan.py)):
- **Nhóm nhỏ:** `x0 = (-3,2; -0,1; 0,1)`, `x1 = (-3,0; 0,0; 0,0)`, `x2 = (-2,8; 0,1; -0,1)`
- **Nhóm lớn:** `x3 = (2,8; -0,1; -0,1)`, `x4 = (3,0; 0,0; 0,0)`, `x5 = (3,2; 0,3; 0,1)`

1. **Bước 1 — PAM (BUILD + SWAP):** Trong nhóm nhỏ, `x1` nằm đúng giữa (`x0` và `x2` cách `x1` đều là `0,245`); trong nhóm lớn, `x4` gần giữa nhất (`x3` cách `0,245`, `x5` cách `0,374`). PAM chọn 2 medoid là **`x1` và `x4`** với tổng chi phí `0,245 + 0,245 + 0,245 + 0,374 ≈ 1,109`. Khi thử đổi `x1` sang `x0`, tổng khoảng cách tăng lên nên pha SWAP dừng ngay.
2. **Bước 2 — K-Means++:** Cho hai tâm trung bình `μ_nhỏ = (-3,0; 0,0; 0,0)` (trùng `x1`) và `μ_lớn = (3,0; 0,067; 0,0)`.
3. **Bước 3 — Thử tiêm 1 hạt ngoại lai:** Phóng đại tọa độ thứ hai của `x5` lên 10 lần (từ `0,3` thành `3,0`). Lúc này:
   - **K-Means** cộng trung bình cả điểm mới nên tâm nhóm lớn bị kéo vọt lên `(3,0; 0,967; 0,0)` — **bị lệch hơn `0,9` đơn vị** ra khỏi lõi nhóm!
   - **PAM** vẫn giữ nguyên **`x1` và `x4`** vì hai hạt giữa giữ chi phí cho phần còn lại thấp hơn mọi lựa chọn khác (**độ lệch tâm = `0`**).

---

## CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM CHÍNH, VAI TRÒ PCA VÀ ĐỘ BỀN NGOẠI LAI

### 4.1. Chứng minh pha SWAP của PAM hội tụ giảm đều (`results/hinh/hinh_07_hoi_tu_swap_pam.png`)

![Hình 7: Quá trình giảm chi phí qua từng bước hoán đổi SWAP của PAM](../results/hinh/hinh_07_hoi_tu_swap_pam.png)

Đồ thị ở trên ghi lại lịch sử tổng khoảng cách của `pam(k=7)` trên không gian `16D` và `PCA d=4`: ở cả hai trường hợp, pha SWAP luôn **giảm ngặt sau mỗi lần đổi medoid** (ở 16D đi từ `~7.060` xuống ổn định tại `6.578`; ở PCA d=4 đi từ `~5.442` xuống `5.041`) rồi dừng hẳn do hữu hạn điểm ứng viên.

### 4.2. Bảng kết quả không gian chuẩn hóa 16 chiều & Đối chiếu Baseline (10 seeds)

#### Bảng 4.1: So sánh PAM và K-Means trên không gian 16D (`k = 2..16`, `Mean ± SD`)

| Số cụm `k` | PAM Sạch (ARI) | K-Means Sạch (ARI) | PAM 1% Nhiễu (ARI) | K-Means 1% Nhiễu (ARI) | Mức tụt K-Means / PAM (`ΔARI`) | Silhouette PAM (Sạch) |
|---|---|---|---|---|---|---|
| `2` | `0,274 ± 0,004` | `0,281 ± 0,001` | `0,272 ± 0,004` | `0,279 ± 0,001` | `-0,003` / `-0,002` | `0,387 ± 0,004` |
| `3` | `0,397 ± 0,003` | `0,299 ± 0,001` | `0,395 ± 0,003` | `0,296 ± 0,001` | `-0,003` / `-0,002` | `0,297 ± 0,003` |
| `4` | `0,437 ± 0,005` | `0,442 ± 0,001` | `0,468 ± 0,038` | `0,435 ± 0,018` | `-0,008` / `+0,032` | `0,339 ± 0,003` |
| `5` | `0,543 ± 0,009` | `0,556 ± 0,002` | `0,539 ± 0,013` | `0,553 ± 0,002` | `-0,003` / `-0,004` | `0,287 ± 0,045` |
| `6` | `0,660 ± 0,019` | `0,568 ± 0,055` | `0,654 ± 0,018` | `0,554 ± 0,041` | `-0,015` / `-0,006` | `0,297 ± 0,002` |
| **`7` (Số giống thật)** | **`0,695 ± 0,015`** | **`0,665 ± 0,007`** | **`0,689 ± 0,016`** | **`0,598 ± 0,063`** | **`-0,068` / `-0,006`** | `0,292 ± 0,002` |
| `8` | `0,677 ± 0,016` | `0,679 ± 0,031` | `0,662 ± 0,023` | `0,659 ± 0,007` | `-0,020` / `-0,015` | `0,297 ± 0,003` |
| `9` | `0,628 ± 0,038` | `0,636 ± 0,047` | `0,622 ± 0,038` | `0,662 ± 0,024` | `+0,026` / `-0,007` | `0,282 ± 0,019` |
| `10` | `0,569 ± 0,016` | `0,599 ± 0,048` | `0,570 ± 0,043` | `0,629 ± 0,048` | `+0,030` / `+0,002` | `0,267 ± 0,018` |
| `12` | `0,495 ± 0,032` | `0,511 ± 0,030` | `0,506 ± 0,030` | `0,556 ± 0,039` | `+0,045` / `+0,011` | `0,237 ± 0,008` |
| `16` | `0,375 ± 0,011` | `0,418 ± 0,027` | `0,390 ± 0,009` | `0,445 ± 0,024` | `+0,027` / `+0,015` | `0,213 ± 0,009` |

#### Bảng 4.2: Đối chiếu đầy đủ Baseline bắt buộc & Mốc trên Random Forest ([phan_lop_moc_tren.csv](../results/bang/phan_lop_moc_tren.csv))

| Cấu hình | Không gian | ARI | NMI | Thông số phân lớp (Test / 5-fold CV) | Vai trò đối chiếu |
|---|---|---|---|---|---|
| **Baseline 1 cụm** | 16D | `0,000` | `0,000` | — | Mốc sàn không gom cụm |
| **K-Means THÔ (chưa chuẩn hóa)** | 16D gốc | `0,379 ± 0,011` | `0,515` | `Sil = 0,533` (ảo giác) | Chứng minh bắt buộc phải chuẩn hóa |
| **Dummy Classifier (lớp đông nhất)** | 16D | `0,000` | `0,000` | Test Acc `26,04%`, Macro-F1 `0,059` | Mốc sàn phân lớp |
| **K-Means++ (`k=7`)** | 16D chuẩn hóa | `0,665 ± 0,007` | `0,712` | — | Thuật toán đối thủ dùng tâm ảo |
| **K-Medoids PAM (`k=7`)** | 16D chuẩn hóa | **`0,695 ± 0,015`** | **`0,737`** | — | **Thuật toán chính vượt K-Means** |
| **Random Forest 16D (Mốc trên)** | 16D | `0,810` | `0,813` | Test Acc **`92,03%`**, Macro-F1 **`93,07%`** | Giới hạn tham chiếu khi có nhãn |
| **Random Forest PCA-7 (Mốc trên)** | PCA `d=7` | **`0,828`** | **`0,833`** | Test Acc **`92,88%`**, Macro-F1 **`93,88%`** | Chứng minh `d=7` giữ trọn thông tin |

### 4.3. Đồ thị trung tâm & Mâu thuẫn giữa ARI và Silhouette

![Hình 8: Ba đường ARI K-Medoids, ARI K-Means và Silhouette theo k (10 seeds)](../results/hinh/hinh_08_ba_duong_ari_sil_theo_k.png)

Trên [Hình 8](../results/hinh/hinh_08_ba_duong_ari_sil_theo_k.png), có hai quy luật rất rõ ràng:
- **PAM khớp đúng `k = 7` giống thật:** Trên không gian `16D`, ARI của PAM đạt đỉnh đúng `k = 7` (`0,695` khi sạch và `0,689` khi dính 1% ngoại lai). Khi bị 1% ngoại lai vào cột `Area`, K-Means ở `16D, k=7` tụt tới **`-0,068`** (chỉ còn `0,598 ± 0,063`), tức **mức tụt gấp `11,4` lần PAM (`-0,006`)**!
- **Vì sao ARI chọn `k=7` còn Silhouette lại chọn `k=2..3`?** Trong tập đậu, ranh giới giữa nhóm "hạt khổng lồ/to" (`BOMBAY, BARBUNYA, CALI, HOROZ`) và nhóm "hạt vừa/nhỏ" (`DERMASON, SIRA, SEKER`) là khoảng trống lớn nhất. Đường Silhouette không nhìn nhãn nên chỉ thích chia đôi làm 2–3 tảng lớn (`k=2: 0,387–0,396`; `k=3: 0,405`), dù lúc đó nhiều giống bị dồn chung khiến ARI rất thấp (`~0,28–0,30`).

### 4.4. Ảnh hưởng của giảm chiều PCA (`d = 2..16`) và Kiểm định Wilcoxon

![Hình 9: Ảnh hưởng của số chiều PCA d = 2..16 lên hiệu năng và độ bền ngoại lai](../results/hinh/hinh_09_quet_chieu_pca_va_ngoai_lai.png)

| Số chiều PCA `d` | Phương sai giữ lại (Train) | PAM Sạch (ARI) | K-Means Sạch (ARI) | `p-value` Wilcoxon (Sạch) | PAM 1% Nhiễu (ARI) | K-Means 1% Nhiễu (ARI) | `p-value` Wilcoxon (Nhiễu) | Kết luận thống kê |
|---|---|---|---|---|---|---|---|---|
| `2` | `81,93%` | `0,660 ± 0,048` | `0,689 ± 0,005` | `0,1055` | `0,651 ± 0,049` | `0,679 ± 0,006` | `0,3223` | Chưa khác biệt rõ rệt |
| `4` *(mốc 95%)* | `95,03%` | `0,626 ± 0,029` | `0,659 ± 0,007` | `0,0059` | `0,616 ± 0,026` | `0,652 ± 0,007` | `0,0039` | K-Means nhỉnh hơn; **PAM bị tụt** |
| **`7`** *(mốc 99%)* | **`99,61%`** | **`0,695 ± 0,011`** | `0,666 ± 0,007` | — | `0,683 ± 0,027` | `0,574 ± 0,057` | — | **PAM khôi phục đỉnh**, K-Means tụt mạnh khi có nhiễu |
| **`16`** *(đủ chiều)* | **`100,00%`** | **`0,695 ± 0,015`** | `0,665 ± 0,007` | **`0,00195`** | **`0,689 ± 0,016`** | `0,598 ± 0,063` | **`0,00195`** | **PAM thắng chắc chắn cả khi sạch lẫn khi có nhiễu (`p < 0,01`)** |

**Trả lời dứt khoát 3 câu hỏi đầu:** (1) Trên không gian 16D đầy đủ, **PAM thắng K-Means có ý nghĩa thống kê (`p = 0,00195`)** ở cả dữ liệu sạch lẫn khi có nhiễu; (2) K-Means chỉ mạnh hơn ở không gian rất ít chiều (`d = 2..4`), nơi các hạt ngoại lai ở cột `Area` phần nào bị "làm mờ"; nhưng từ `d >= 5` trở đi, chỉ cần 1% ngoại lai là K-Means sụt sâu (`-0,068` đến `-0,092`), còn PAM hầu như không bị lung lay (`-0,006`).

### 4.5. Bảng đếm chéo cụm × giống và Trực quan hóa 2D

![Hình 11: Bảng đếm chéo cụm × giống tại k = 7 và k = 2](../results/hinh/hinh_11_bang_cheo_cum_giong.png)

![Hình 12: Chiếu 2D PCA đặt cạnh nhau 7 giống thật với 7 cụm PAM kèm hạt Medoid thật](../results/hinh/hinh_12_scatter_pca2d_that_va_pam.png)

Quan sát [Hình 11](../results/hinh/hinh_11_bang_cheo_cum_giong.png) và [Hình 12](../results/hinh/hinh_12_scatter_pca2d_that_va_pam.png):
- **`BOMBAY` sạch 100% (`418 / 418` hạt tập Train)** nằm riêng trọn vẹn trong một cụm (`Cum_3`) nhờ kích thước vượt trội.
- **`BARBUNYA` và `CALI` trộn vào nhau mạnh nhất** (`785` hạt `BARBUNYA` + `886` hạt `CALI` rơi chung vào `Cum_1` ở `PCA d=4`), tiếp theo là **`DERMASON` và `SIRA`** đan xen vùng ranh giới.

---

## CHƯƠNG 5. PHÂN TÍCH NÂNG CAO (MỨC XUẤT SẮC) VÀ HƯỚNG MỞ RỘNG B: GOM CỤM PHÂN CẤP WARD

### 5.1. Giải đáp 3 yêu cầu mức Xuất sắc của đề tài DA-14

#### (1) Vì sao Silhouette đo ở chiều thấp không so trực tiếp được với 16 chiều?

![Hình 10: Silhouette đo trên không gian nén vs quy chiếu chung về 16D](../results/hinh/hinh_10_so_sanh_silhouette_khong_gian.png)

Khi chiếu xuống chỉ còn `2` chiều (`PCA d=2`), điểm bị ép lại gần nhau dọc theo 2 trục lớn nhất nên cảm giác các cụm tách gọn hơn (`Sil_d = 0,429` trông cao hơn hẳn mức `0,292` ở `16D`). Tuy nhiên đây chỉ là **"ảo giác không gian nhỏ"**: khi lấy chính các nhãn cụm tìm được ở `d = 2..15` đưa chung về thước đo cố định 16D (`sil_goc16` trong [bang_chinh_sach.csv](../results/bang/bang_chinh_sach.csv)), phân hoạch từ `d = 2` chỉ đạt **`0,265`** (thấp nhất!), tăng lên `0,288` ở `d = 4`, và ổn định quanh **`0,292–0,293`** từ `d = 6..16` — khớp hoàn toàn với kết quả ARI.

#### (2) Ngưỡng PCA mà PAM bắt đầu tụt và lý do

Nhìn lại Bảng mục 4.4: giảm xuống `d = 4` (vốn giữ `95,03%` phương sai) làm PAM **tụt từ `0,695` xuống còn `0,626`**, đồng thời Random Forest cũng tụt từ `92,88%` xuống `89,31%`. Nguyên nhân là `4` trục đầu mới chủ yếu phản ánh kích thước to/nhỏ và độ thuôn chung; các đặc trưng tinh tế như **độ gồ ghề vỏ, độ tròn (`roundness`) và `ShapeFactor4`** (giúp tách `BARBUNYA` khỏi `CALI`) nằm trong `PC5–PC7`. Do đó **`d = 7` (`99,61%` phương sai)** mới là điểm cắt hợp lý giữ nguyên hiệu năng cao nhất.

#### (3) Khảo sát 12 cột đo thẳng vs 4 hệ số `ShapeFactor` vs cả 16 cột

![Hình 13: Thang đo tổng thể và So sánh nhóm đặc trưng](../results/hinh/hinh_13_so_sanh_baseline_nhom_dac_trung_rf.png)

| Nhóm đặc trưng (`k = 7`, 10 seeds) | Số cột | PAM Sạch | PAM (1% Nhiễu) | K-Means Sạch | K-Means (1% Nhiễu) |
|---|---|---|---|---|---|
| **12 cột hình học đo thẳng** | `12` | `0,619 ± 0,024` | `0,583 ± 0,031` | `0,635 ± 0,011` | `0,542 ± 0,041` |
| **4 hệ số dẫn xuất (`ShapeFactor1..4`)** | `4` | `0,630 ± 0,008` | `0,630 ± 0,008` | `0,613 ± 0,011` | `0,613 ± 0,011` |
| **Cả 16 cột kết hợp** | **`16`** | **`0,695 ± 0,015`** | **`0,689 ± 0,016`** | **`0,665 ± 0,007`** | `0,598 ± 0,063` |

*Nhận xét:* Chỉ riêng **4 cột `ShapeFactor`** đã vượt `12` cột đo thẳng khi chạy PAM (`0,630` vs `0,619`, độ lệch chuẩn nhỏ hơn nhiều) vì 4 hệ số này tóm gọn hình dáng mà không bị trùng lặp 6 lần theo kích thước. *(Lưu ý: dòng `4 ShapeFactor` không đổi khi tiêm ngoại lai vì kịch bản chỉ nhân cột `Area`, không tác động trực tiếp tới 4 cột này).* Khi gộp đủ **16 cột**, PAM đạt đỉnh **`0,695`**.

---

### 5.2. Hướng mở rộng B: Gom cụm phân cấp Ward và Biểu đồ cây Dendrogram (`models/phan_cap.py`)

Khác với PAM và K-Means phải ấn định trước số cụm `k` ngay từ đầu, phương pháp **gom cụm phân cấp Ward** xây dựng trọn vẹn một **cây phả hệ** từ dưới lên (`10.888` lá gộp thành `1` gốc) bằng thuật toán tự viết trong [models/phan_cap.py](../models/phan_cap.py) (đối chiếu khớp SciPy `ward` với sai số tối đa chỉ `2,84 × 10⁻¹⁴`).

![Hình 14: Dendrogram 7 tâm giống, Quét mức cắt k=2..15 và Bảng đếm chéo Ward](../results/hinh/hinh_14_mo_rong_ward.png)

#### (a) Cây Dendrogram trên 7 tâm giống đậu và mức độ trung thực (`Cophenetic`)

Bảng lịch sử 6 bước gộp từ dưới lên của 7 tâm giống đậu ([mo_rong_ward_7giong.csv](../results/bang/mo_rong_ward_7giong.csv)):

| Bước gộp | Nhánh 1 | Nhánh 2 | Chiều cao gộp Ward | Số giống trong nhánh mới | Ý nghĩa sinh học & hình dạng |
|---|---|---|---|---|---|
| **Bước 1** | **`DERMASON`** | **`SIRA`** | **`2,020`** | `2` | **Gần nhau nhất:** hai giống đậu nhỏ/trung bình, thuôn gần tương đương |
| **Bước 2** | **`BARBUNYA`** | **`CALI`** | **`2,277`** | `2` | **Gần thứ nhì:** hai giống hạt cỡ lớn tương đồng về diện tích & trục |
| **Bước 3** | `SEKER` | `(DERMASON + SIRA)` | `4,077` | `3` | Nhập vào họ hạt nhỏ/tròn (`SEKER` tròn hơn nên ghép sau) |
| **Bước 4** | `HOROZ` | `(BARBUNYA + CALI)` | `4,183` | `3` | Nhập vào họ hạt lớn (`HOROZ` thon dài nên ghép sau) |
| **Bước 5** | Nhánh hạt nhỏ (`3` giống) | Nhánh hạt lớn (`3` giống) | `8,177` | `6` | Ranh giới giữa họ hạt lớn và họ hạt nhỏ |
| **Bước 6** | **`BOMBAY`** | Toàn bộ `6` giống kia | **`12,577`** | `7` | **`BOMBAY` tách biệt xa nhất** (khổng lồ gấp nhiều lần) |

- **Hệ số tương quan Cophenetic** (đo mức độ cây giữ lại nguyên vẹn khoảng cách thực ban đầu): đạt **`0,864`** trên cây 7 tâm giống (rất cao) và **`0,607`** trên mẫu `3.000` hạt (`mo_rong_ward_kiem_chung.json`). Nếu dùng đường cắt ngang màu đỏ ở chiều cao **`4,83`** trên Hình 14(a), cây tách tự nhiên thành đúng **3 đại gia đình**: *(1) `BOMBAY`*, *(2) Nhóm hạt nhỏ `SEKER – DERMASON – SIRA`*, *(3) Nhóm hạt lớn `HOROZ – BARBUNYA – CALI`*.

#### (b) Kết quả cắt cây toàn bộ 10.888 hạt Train tại `k = 2..15` ([mo_rong_ward_quet_k.csv](../results/bang/mo_rong_ward_quet_k.csv))

| Số nhóm cắt `k` | `ARI (Ward)` | `Silhouette` | Chiều cao cắt | Giải thích biến động khi cắt cây |
|---|---|---|---|---|
| `2` | `0,297` | `0,392` | `231,33` | Tách đôi hạt nhỏ vs hạt lớn (nên Silhouette cao) |
| `3` | `0,325` | **`0,403`** | `171,81` | **Đỉnh Silhouette** (`BOMBAY`, nhóm lớn, nhóm nhỏ) |
| `5` | `0,506` | `0,337` | `103,10` | Bắt đầu tách riêng `SEKER` và `HOROZ` |
| **`7` (Số giống thật)** | **`0,571`** | `0,269` | `77,60` | Còn gộp chung `BARBUNYA + CALI` và dính `DERMASON + SIRA` |
| `8` | `0,608` | `0,264` | `71,59` | Tách được một nửa ranh giới hạt nhỏ |
| **`9` (Đỉnh ARI Ward)** | **`0,642`** | `0,238` | `67,01` | **Đỉnh cao nhất:** tách gọn `BARBUNYA (931)`, `CALI (1.077)` và `DERMASON (2.271)` |
| `12` | `0,494` | `0,219` | `45,89` | Bắt đầu xé nhỏ các giống đã sạch thành cụm thừa |

Nhìn vào bảng đối chiếu ở trên và Hình 14(b–c): **cắt cây Ward đúng `k = 7` chỉ đạt `ARI = 0,571`** (kém hơn PAM `0,695` và K-Means `0,665`), phải cắt xuống tới **`k = 9`** mới đạt đỉnh **`ARI = 0,642`**. Lý do dễ hiểu qua bảng đếm chéo: vì có nhiều hạt trung gian ở các giống lớn (`DERMASON`, `SIRA`), Ward ở mức `k = 7` bị buộc phải tách nhánh phụ cho vùng lai tạp nên gom nhầm `BARBUNYA` (`993` hạt) chung một cụm với `CALI` (`1.129` hạt). Phải tới mức cắt `k = 9` thì cụm riêng của `BARBUNYA` (`931` hạt) và `CALI` (`1.077` hạt) mới tách khỏi nhau.

#### (c) Kiểm chứng chéo với ma trận nhầm lẫn của Random Forest (`ma_tran_nham_lan_rf.csv`)

Khi đối chiếu lịch sử gộp nhánh của cây Ward không giám sát với bảng lỗi trên tập Test (`2.723` hạt) của Random Forest có giám sát ([mo_rong_ward_kiem_chung.json](../results/bang/mo_rong_ward_kiem_chung.json)):

- **Cặp gộp sớm nhất trên cây Ward:** `DERMASON & SIRA` (chiều cao `2,020`) — **chính là cặp bị Random Forest nhầm lẫn nhiều nhất (#1 / 21 cặp) với `87` hạt đoán chéo sang nhau** (`DERMASON` đoán nhầm sang `SIRA` là `33` hạt; `SIRA` nhầm sang `DERMASON` là `54` hạt)!
- **Cặp gộp thứ nhì trên cây Ward:** `BARBUNYA & CALI` (chiều cao `2,277`) — cũng **đứng hạng #2 / 21 cặp bị Random Forest nhầm nhiều nhất (`29` hạt)**!
- Kết luận trực quan: Hai thuật toán hoàn toàn khác bản chất (một bên không nhìn nhãn gộp theo hình thái, một bên có nhãn học cây quyết định) **cùng chỉ mặt đúng hai cặp giống chồng lấn nhất ngoài đời thực** là `DERMASON–SIRA` và `BARBUNYA–CALI`.

---

## CHƯƠNG 6. BÁO CÁO TRUNG THỰC CÁC CẤU HÌNH THẤT BẠI VÀ BÀI HỌC RÚT RA

| Cấu hình thử nghiệm kém | Kết quả cụ thể | Lý do định lượng & Bài học thực tế |
|---|---|---|
| **1. K-Means trên dữ liệu thô (`không chuẩn hóa`)** | `ARI = 0,379 ± 0,011`, dù `Sil = 0,533` | Cột `Area` (`20k–254k`) lớn gấp hàng trăm triệu lần `ShapeFactor2` (`~0,001`), nên K-Means thực chất chỉ chia lát cắt theo `Area` mà bỏ quên hình dáng. Không bao giờ tin Silhouette trên dữ liệu chưa chuẩn hóa! |
| **2. Chọn số cụm theo đỉnh Silhouette (`k = 2` hoặc `3`)** | `ARI` chỉ còn `0,27–0,40` dù `Sil` cao nhất (`0,40`) | Silhouette ưu tiên 2–3 khối lớn tách biệt (hạt nhỏ vs hạt to), bỏ qua ranh giới 7 giống đậu. Khi mục tiêu là nhận diện từng giống, cần ưu tiên ARI và kiến thức bài toán. |
| **3. Dùng K-Means 16D khi có 1% ngoại lai** | `ARI` tụt `-0,068` (về `0,598 ± 0,063`), nặng nhất ở `d=7` (`-0,092`) | Phép tính trung bình cộng bị kéo lệch chỉ vì vài phần trăm hạt có diện tích bất thường (`×8–12`). PAM giải quyết gọn nhược điểm này. |
| **4. Giảm chiều mạnh xuống `PCA d = 4` cho PAM** | PAM tụt từ `0,695` xuống `0,626` | Mốc `95%` phương sai tưởng an toàn nhưng lại bỏ đi `PC5–PC7` chứa thông tin độ tròn/vỏ hạt giúp phân biệt `BARBUNYA` và `CALI`. Phải kiểm tra hiệu năng thực tế theo từng `d` (`d = 7` mới tối ưu). |
| **5. Cắt cây Ward cứng ở `k = 7`** | `ARI = 0,571` (thua PAM `0,695`) | Vì phân cấp cắt từ trên xuống nhạy với vùng mật độ hạt rải đều (`DERMASON–SIRA`), phải cắt tới `k = 9` mới tách được `BARBUNYA` khỏi `CALI` (`ARI = 0,642`). |

---

## CHƯƠNG 7. ỨNG DỤNG WEB MINH HỌA 6 MÀN HÌNH VÀ THỬ NGHIỆM NGƯỜI DÙNG

### 7.1. Kiến trúc và 6 màn hình theo chuẩn `07b` (`app/`)

Ứng dụng web FastAPI ([app/main.py](../app/main.py)) cài đặt **100% offline** (không dùng CDN ngoài, tự vẽ biểu đồ bằng HTML5 Canvas, tải sẵn 6 tệp mô hình trong `app/models/` và kiểm thử tự động trong [test_app_api.py](../tests/test_app_api.py)):

1. **Màn 1 (Tổng quan & Kiến trúc):** Hiển thị thống kê bộ dữ liệu thật `13.611` hạt, 21 cặp tương quan và chọn mẫu thật kiểm tra.
2. **Màn 2 (Thử nghiệm & Dự đoán):** Nhập/chọn 1 hạt bất kỳ để so sánh **6 mô hình cạnh nhau** (`PAM 16D`, `K-Means 16D`, `PAM PCA-7`, `PAM PCA-4`, `K-Means THÔ`, `Random Forest`) kèm cảnh báo hạt ngoại lai (vượt ngưỡng phân vị thứ 99 hoặc sai ràng buộc hình học).
3. **Màn 3 (Huấn luyện trực tiếp):** Chạy PAM/K-Means theo `k`, `d`, bật/tắt chuẩn hóa, bật/tắt 1% ngoại lai ngay trên nền web có log tiến độ và bảng precision/recall từng giống.
4. **Màn 4 (Phân tích giảm chiều PCA — CLO1):** Trình bày phổ 16 trục PCA, 4 mốc `80/90/95/99%`, bản đồ phân bố 2D và so sánh hiệu năng `d = 2..16`.
5. **Màn 5 (So sánh & Kết quả 10 seeds):** Bảng số liệu toàn phần kèm thanh sai số `± SD`, bảng kiểm định Wilcoxon, bảng **Hướng B Ward (`k = 2..15` & lịch sử cây 7 giống)** và nút tải trực tiếp các bảng CSV.
6. **Màn 6 (Bản đồ Tâm trung bình vs Medoid):** Cho phép tiêm thử 1% ngoại lai trực tiếp để thấy tâm trung bình K-Means (`+`) bị kéo trượt, còn Medoid thật (`◉`) vẫn đứng vững trên một hạt đậu thật có thể bấm xem chi tiết 16 thông số.

### 7.2. Kiểm tra 7 tiêu chí giao diện (UI/UX theo `07b`) và Thử nghiệm người dùng

Ứng dụng đáp ứng đầy đủ 7 tiêu chí UI/UX (phân biệt rõ input thật vs dự đoán, bảng căn thẳng số liệu, hiện đầy đủ `± SD`, xử lý nền không treo trình duyệt, cảnh báo ngoại lai/rò rỉ rõ ràng, nút tải dữ liệu và chạy không cần mạng).

| Người thử ngoài nhóm | Nhiệm vụ giao | Vấn đề UX gặp phải | Cách nhóm đã chỉnh sửa |
|---|---|---|---|
| Người thử 1 *(Điền họ tên & MSSV)* | Tìm mốc `d` mà ARI PAM tụt ở Màn 4 | Chưa quen thuật ngữ ARI, Medoid, Silhouette khi mới mở | Thêm hộp giải thích nhanh trên Màn 1 và thanh tóm tắt bên trái |
| Người thử 2 *(Điền họ tên & MSSV)* | Tiêm 1% nhiễu ở Màn 6 & bấm xem Medoid M1 | Vòng tròn Medoid nhỏ khó bấm giữa 3.000 hạt | Phóng lớn vòng sáng Medoid và thêm hàng nút chọn nhanh `M1..Mk` |
| Người thử 3 *(Điền họ tên & MSSV)* | Đối chiếu hàng `k = 7` và tải bảng ở Màn 5 | Bảng dài khó nhìn nhanh dòng `k=7` | Tô sáng cố định dòng `k=7` và thêm nút tải từng CSV |

---

## CHƯƠNG 8. KẾT LUẬN, KHAI BÁO AI, PHÂN CÔNG NHÓM VÀ TÀI LIỆU THAM KHẢO

### 8.1. Kết luận tổng thể

Đồ án đã hoàn thành toàn bộ chuỗi nghiên cứu từ kiểm kê dữ liệu gốc UCI Dry Bean, tự cài đặt bằng NumPy các thuật toán lõi (**PAM, CLARA, K-Means++, PCA-SVD, Ward + Dendrogram, ARI/NMI/Silhouette**) khớp thư viện chuẩn (`34/34` test PASS), thực nghiệm lặp 10 hạt giống và kiểm định Wilcoxon, tới ứng dụng web 6 màn hình chạy offline:

1. **Hạt mẫu thật (PAM) tốt và bền hơn tâm trung bình (K-Means) trên không gian 16 chiều:** Thắng có ý nghĩa thống kê cả lúc sạch (`0,695` vs `0,665`, `p = 0,00195`) lẫn lúc có 1% ngoại lai (`0,689` vs `0,598`, `p = 0,00195` — K-Means tụt mạnh gấp `11,4×`), đồng thời trả về 7 hạt đậu thật để kiểm tra.
2. **Chọn chiều PCA phải kiểm chứng chứ không chỉ lấy 95%:** Cắt ở `d = 4` (`95%`) làm PAM mất thông tin vỏ/độ tròn ở `PC5–PC7` và tụt về `0,626`. Mốc **`d = 7` (`99,61%`)** vừa giảm hơn một nửa số chiều vừa giữ trọn đỉnh hiệu năng (`PAM = 0,695`, `RF = 92,88%`).
3. **Gom cụm phân cấp Ward & Dendrogram (Hướng B)** giải thích trực quan mối quan hệ họ hàng của 7 giống đậu (`Cophenetic = 0,864` trên 7 tâm giống): `BOMBAY` tách biệt xa nhất (`12,577`), còn hai cặp gộp sớm nhất là **`DERMASON + SIRA`** (`2,020`) và **`BARBUNYA + CALI`** (`2,277`) — khớp đúng **hạng #1 (`87` hạt) và #2 (`29` hạt)** bị Random Forest nhầm lẫn nhiều nhất!

### 8.2. Khai báo minh bạch việc sử dụng công cụ AI (theo Mục I.3 tài liệu 07b)

Nhóm có sử dụng trợ lý AI để hỗ trợ gợi ý cách tối ưu tốc độ hàm SWAP (`models/pam.py`), cài đặt thuật toán chuỗi láng giềng gần nhất cho Ward (`models/phan_cap.py`), thiết kế giao diện web offline (`app/`) và biên tập lời văn báo cáo cho ngắn gọn, dễ hiểu. Toàn bộ thành viên nhóm đều kiểm tra, chạy lại toàn bộ mã lệnh trên bộ dữ liệu Dry Bean, đối chiếu với hàm chuẩn (`scikit-learn`, `scipy`, `kmedoids`) và nắm vững nguyên lý hoạt động của từng mô-đun để bảo vệ đồ án.

### 8.3. Bảng phân công nhóm *(cập nhật tên & chữ ký các thành viên trước khi nộp)*

| Thành viên | Phần việc phụ trách | Tự thuật ngắn (3–5 dòng) |
|---|---|---|
| **Đào Trọng Nguyên Vũ** *(Nhóm trưởng)* | Điều phối tiến độ, tiền xử lý chống rò rỉ (`data/`), tổng hợp thực nghiệm 10 seeds (`experiments/chay.py`) và biên tập báo cáo | *(Thành viên điền tự thuật đóng góp & bài học)* |
| **Phạm Hoàng Minh** *(2001240275)* | Tự cài đặt thuật toán lõi (`models/pam.py`, `models/kmeans.py`, `models/giam_chieu.py`, `models/phan_cap.py`), hoàn thiện kiểm thử (`tests/`) và đơn giản hóa mã nguồn dễ hiểu | *(Thành viên điền tự thuật về tự cài PAM, Ward & đối chiếu thư viện)* |
| **Thành viên 3** *(Điền họ tên & MSSV)* | Khám phá EDA & 14 biểu đồ (`analysis/`), ứng dụng web 6 màn hình (`app/`) và ghi nhận thử nghiệm 3 người dùng | *(Thành viên điền tự thuật xây dựng web offline & UX)* |

### 8.4. Tài liệu tham khảo (`>= 3` tài liệu tiếng Anh đã trực tiếp vận dụng)

1. **Kaufman, L., & Rousseeuw, P. J. (1990).** *Finding Groups in Data: An Introduction to Cluster Analysis*. John Wiley & Sons. *(Tài liệu gốc về PAM với hai pha BUILD/SWAP, CLARA và chỉ số Silhouette được cài đặt trong `models/pam.py` và `models/khoang_cach.py`).*
2. **Koklu, M., & Ozkan, I. A. (2020).** *Multiclass classification of dry beans using computer vision and machine learning techniques*. Computers and Electronics in Agriculture, 174, 105507. *(Bài báo gốc công bố bộ dữ liệu UCI Dry Bean ID 602 cùng 16 đặc trưng hình thái và 4 hệ số ShapeFactor).*
3. **James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021).** *An Introduction to Statistical Learning (2nd ed.)*. Springer (`statlearning.com`). *(Chương 12: PCA, gom cụm phân cấp Hierarchical Clustering/Ward và biểu đồ Dendrogram).*
4. **Vũ Hữu Tiệp (2020).** *Machine Learning cơ bản* — Bài 4 (K-Means Clustering) & Bài 27 (PCA), kết hợp bài giảng Học máy lớp 15DHTH07.
5. **scikit-learn & SciPy Developers.** *User Guide: Clustering & Hierarchical linkage* (`scikit-learn.org`, `docs.scipy.org`).

---

## PHỤ LỤC C. DANH MỤC TỰ KIỂM TRA TRƯỚC KHI NỘP (THEO 07b)

- [x] Đã kiểm kê dữ liệu và đối chiếu đầy đủ kích thước với đề tài (`data/nap.py`, khớp 100%).
- [x] Chia 80/20 phân tầng TRƯỚC mọi bước chuẩn hóa/PCA, có test chứng minh không rò rỉ dữ liệu (`tests/test_thuat_toan.py`).
- [x] Thuật toán lõi (**PAM, K-Means++, PCA-SVD, Ward & Cophenetic, ARI/NMI/Silhouette**) tự viết bằng NumPy trong `models/`.
- [x] Có bộ kiểm thử tự động đối chiếu bản tự viết khớp thư viện `scikit-learn` / `scipy` / `kmedoids` (`34/34` PASS).
- [x] Đủ Baseline sàn (1 cụm = `0,000`, K-Means thô = `0,379`, Dummy = `26,04%`) và Mốc trên Random Forest (`92,03%` 16D, `92,88%` PCA-7).
- [x] Chốt trước độ đo chính ARI phù hợp dữ liệu lệch lớp và lặp thực nghiệm 10 seeds (`Mean ± SD`) kèm kiểm định Wilcoxon (`p = 0,00195`).
- [x] Khảo sát chiều PCA (`d = 2..16`), giải thích rõ 3 yêu cầu mức Xuất sắc và hoàn thành **Hướng mở rộng B: Ward + Dendrogram**.
- [x] Có `>= 3` tài liệu tham khảo tiếng Anh đã vận dụng trực tiếp và mục báo cáo cấu hình thất bại (Chương 6).
- [x] Mã tái tạo sạch qua 3 lệnh trong `README.md`, `requirements.txt` đã ghim phiên bản, app 6 màn hình chạy 100% offline.
- [x] Đã khai báo minh bạch phần sử dụng công cụ AI.
- [ ] Nhóm điền đầy đủ họ tên/MSSV thành viên 3, 2 biên bản họp nhóm trước khi nén `HocMay_DoAn_Nhom03_15DHTH07.zip`.
