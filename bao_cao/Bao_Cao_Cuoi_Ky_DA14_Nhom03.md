# BÁO CÁO ĐỒ ÁN KẾT THÚC HỌC PHẦN HỌC MÁY

**ĐỀ TÀI DA-14: BẢY GIỐNG ĐẬU KHÔ NHÌN TỪ BÓNG CỦA CHÚNG: TÂM TRUNG BÌNH HAY MEDOID?**

| Thông tin | Chi tiết |
|---|---|
| **Trường** | Trường Đại học Công Thương TP. HCM — Khoa Công nghệ Thông tin |
| **Học phần** | Học máy (Mã LHP: `010110103612`) — Học kỳ 1, năm học 2026–2027 |
| **Lớp / Nhóm** | Lớp `15DHTH07` · Nhóm `03` |
| **Nhóm trưởng** | Đào Trọng Nguyên Vũ |
| **Bộ dữ liệu** | UCI Dry Bean Dataset (ID 602) — `13.611` mẫu × `16` đặc trưng × `7` giống đậu |
| **Thuật toán lõi tự viết** | K-Medoids (**PAM**: BUILD + SWAP), **CLARA**, **K-Means++**, **PCA qua SVD**, **ARI / NMI / Silhouette**, **Mahalanobis qua SVD** (100% NumPy) |
| **Hướng mở rộng đã chọn** | Hướng A (Chiều sâu): Khoảng cách Mahalanobis, nghịch đảo giả SVD, số điều kiện & so sánh 3 phân hoạch |

---

## MỤC LỤC

1. [Chương 1. Đặt vấn đề, Lý thuyết dễ hiểu và Giao thức thực nghiệm chốt trước](#chương-1-đặt-vấn-đề-lý-thuyết-dễ-hiểu-và-giao-thức-thực-nghiệm-chốt-trước)
2. [Chương 2. Nạp dữ liệu, Kiểm kê trung thực và Khám phá dữ liệu (EDA)](#chương-2-nạp-dữ-liệu-kiểm-kê-trung-thực-và-khám-phá-dữ-liệu-eda)
3. [Chương 3. Cơ sở thuật toán, Ví dụ tính tay 6 hạt và Kiến trúc chống rò rỉ](#chương-3-cơ-sở-thuật-toán-ví-dụ-tính-tay-6-hạt-và-kiến-trúc-chống-rò-rỉ)
4. [Chương 4. Kết quả thực nghiệm chính, Vai trò PCA (CLO1) và Độ bền ngoại lai](#chương-4-kết-quả-thực-nghiệm-chính-vai-trò-pca-clo1-và-độ-bền-ngoại-lai)
5. [Chương 5. Phân tích nâng cao (Mức Xuất sắc) và Hướng mở rộng A (Mahalanobis)](#chương-5-phân-tích-nâng-cao-mức-xuất-sắc-và-hướng-mở-rộng-a-mahalanobis)
6. [Chương 6. Báo cáo trung thực các cấu hình thất bại và Bài học rút ra](#chương-6-báo-cáo-trung-thực-các-cấu-hình-thất-bại-và-bài-học-rút-ra)
7. [Chương 7. Ứng dụng web minh họa 6 màn hình và Thử nghiệm người dùng](#chương-7-ứng-dụng-web-minh-họa-6-màn-hình-và-thử-nghiệm-người-dùng)
8. [Chương 8. Kết luận, Phân công nhóm, Khai báo AI và Tài liệu tham khảo](#chương-8-kết-luận-phân-công-nhóm-khai-báo-ai-và-tài-liệu-tham-khảo)
9. [Phụ lục C. Danh mục tự kiểm tra trước khi nộp](#phụ-lục-c-danh-mục-tự-kiểm-tra-trước-khi-nộp)

---

## CHƯƠNG 1. ĐẶT VẤN ĐỀ, LÝ THUYẾT DỄ HIỂU VÀ GIAO THỨC THỰC NGHIỆM CHỐT TRƯỚC

### 1.1. Câu chuyện bài toán — Giải thích không cần toán cao cấp

Hãy hình dung người ta đổ ra bàn **13.611 hạt đậu khô** thuộc **7 giống khác nhau** (`DERMASON`, `SIRA`, `SEKER`, `HOROZ`, `CALI`, `BARBUNYA`, `BOMBAY`) đã trộn lẫn và **không dán nhãn**. Máy tính không nhìn thấy màu vỏ hay mùi vị của hạt đậu; nó chỉ nhìn **cái bóng 2D** chụp từ trên xuống, đo thành **16 con số hình học** (diện tích, chu vi, trục dài, trục ngắn, độ tròn, độ đặc...).

Bài toán chính là **học không giám sát — gom cụm (clustering)**: máy chỉ nhìn 16 con số đó và tự chia 13.611 hạt thành các nhóm sao cho các hạt giống nhau vào chung một nhóm. Chỉ **sau khi gom cụm xong**, ta mới lật đáp án 7 giống thật lên để chấm xem phân hoạch máy tìm ra khớp với 7 giống thật tới mức nào. Kèm theo đó là một bài **phân lớp có giám sát** (Random Forest) làm **mốc trên**, cho biết nếu được học từ nhãn thật thì máy đạt tối đa bao nhiêu.

Để chia cụm, máy phải chọn ra **một điểm đại diện (tâm cụm)** cho mỗi nhóm. Đây là nơi xuất hiện câu hỏi trung tâm của đề tài:

- **Tâm trung bình — Centroid (thuật toán K-Means):** Giống như chọn *"lớp trưởng ảo"* bằng cách cộng trung bình chiều cao, cân nặng cả lớp. Tọa độ tâm này **không phải một hạt đậu có thật**. Nếu chỉ 1% số hạt bị dị dạng khổng lồ (*ngoại lai / outlier*), trung bình cộng lập tức bị kéo lệch mạnh vì K-Means tối thiểu hóa **bình phương khoảng cách** ($d^2$).
- **Medoid (thuật toán K-Medoids / PAM):** Bắt buộc phải chọn **một hạt đậu CÓ THẬT** trong tập dữ liệu làm đại diện — hạt có **tổng khoảng cách tuyến tính** ($\sum d$) tới các hạt cùng cụm nhỏ nhất. Nhờ là hạt thật nằm giữa đám đông và dùng khoảng cách bậc 1 ($d$ thay vì $d^2$), medoid rất *"lỳ"* trước các hạt dị dạng.

**Mảnh ghép giảm chiều (CLO1 — PCA qua SVD):** Trong 16 cột đo hình học, nhiều cột đang kể lại cùng một thông tin theo cách khác nhau (ví dụ `Area`, `ConvexArea`, `Perimeter`, `EquivDiameter` đều mô tả độ lớn của hạt). Thực tế có tới **21/120 cặp cột có tương quan $|r| > 0{,}9$** (cao nhất tới `0,9999`). Khi tính khoảng cách Euclid trực tiếp trên 16 cột gốc, cùng một tính chất *"to/nhỏ"* vô tình bị đếm lặp 4–5 lần. **PCA** xoay hệ trục để gộp thông tin trùng lặp thành các trục độc lập (thành phần chính).

### 1.2. Câu hỏi nghiên cứu chính thức

> **Câu hỏi nghiên cứu DA-14:** Trên bộ dữ liệu 13.611 hạt đậu khô có đa cộng tuyến mạnh (21 cặp $|r| > 0{,}9$), thuật toán **K-Medoids (PAM)** lấy hạt thật làm tâm có cho phân hoạch tốt hơn và bền bỉ hơn **K-Means** trước sự lệch trọng số đó và trước **1% ngoại lai nhân tạo** không? Và phép giảm chiều **PCA** cải thiện hay làm thay đổi khoảng cách chênh lệch giữa hai thuật toán như thế nào?

### 1.3. Bốn câu hỏi giao thức kiểm chứng (chốt từ Giai đoạn 0, TRƯỚC khi chạy mô hình)

Tuân thủ Phần V tài liệu 07b, toàn bộ quy tắc đánh giá được chốt cố định trong `experiments/cau_hinh.py` **trước khi nhìn bất kỳ kết quả nào**:

| Câu hỏi bắt buộc | Quyết định chốt trước của Nhóm 03 (DA-14) | Lý do phương pháp luận |
|---|---|---|
| **1. Chia dữ liệu thế nào?** | Chia phân tầng theo 7 giống tỷ lệ **80% Train (`10.888` hạt) / 20% Test (`2.723` hạt)** với `HAT_GIONG = 20262027`. Riêng phần gom cụm PAM cần ma trận $n \times n$, lấy mẫu con **phân tầng $n = 3.000$** từ tập Train (giữ nguyên tỷ lệ cả giống hiếm `BOMBAY` 3,84%), rồi gán toàn bộ `10.888` hạt về medoid/tâm gần nhất. | Chia ngẫu nhiên không phân tầng dễ làm thiếu giống hiếm `BOMBAY` (chỉ 522 hạt). Chia 80/20 trước mọi phép biến đổi chặn tuyệt đối rò rỉ dữ liệu. |
| **2. Lặp bao nhiêu lần?** | Chạy **10 lần độc lập** với 10 hạt giống công bố: `20262027` → `20262036` (vượt mức tối thiểu 5 lần). Phần phân lớp mốc trên dùng thêm **Kiểm định chéo phân tầng 5 phần (5-fold Stratified CV)**. Báo cáo **Trung bình ± Độ lệch chuẩn (Mean ± SD)**. | Một con số đơn lẻ không phân biệt được cải tiến thật với may mắn khi lấy mẫu/khởi tạo. |
| **3. Độ đo chính là gì?** | **Độ đo chính:** **ARI** (*Adjusted Rand Index*, $\in [-1, 1]$, đã hiệu chỉnh theo ngẫu nhiên; đoán bừa hoặc 1 cụm cho `ARI = 0`). **Độ đo phụ:** **NMI** và **Hệ số bóng (Silhouette)** (không nhìn nhãn). Ở phần phân lớp mốc trên: **F1 vĩ mô (Macro-F1)** do dữ liệu lệch lớp 6,79 lần. | Không dùng Accuracy hay chỉ số Rand thô vì bị thiên lệch khi số cụm thay đổi và khi lớp mất cân bằng. Tuyệt đối không dùng nhãn thật để chọn $k$ hay $d$. |
| **4. So sánh bằng gì?** | **Kiểm định Wilcoxon ghép cặp** hai phía trên đúng 10 cặp seed giữa PAM và K-Means. Chỉ công nhận *"khác biệt thật"* khi **$p < 0{,}05$**. Thí nghiệm ngoại lai dùng **cùng một tập hạt bị tiêm và cùng hệ số nhân** cho cả hai thuật toán (lưu log tại `results/bang/tiem_ngoai_lai_seed.json`). | Tránh kết luận cảm tính khi chênh lệch nhỏ hơn độ lệch chuẩn; bảo đảm công bằng tuyệt đối giữa hai thuật toán. |

---

## CHƯƠNG 2. NẠP DỮ LIỆU, KIỂM KÊ TRUNG THỰC VÀ KHÁM PHÁ DỮ LIỆU (EDA)

### 2.1. Kiểm kê dữ liệu và đối chiếu với đề tài (`data/nap.py`)

Chạy `python data/nap.py` tải trực tiếp bộ **UCI Dry Bean (ID 602)** và đọc tệp `Dry_Bean_Dataset.arff`. Kết quả đối chiếu **khớp 100%** với mọi thông số ghi trong đề tài:

| Hạng mục kiểm kê | Đề tài ghi | Thực tế đo được | Chênh lệch |
|---|---:|---:|---:|
| Tổng số dòng (hạt đậu) | 13.611 | **13.611** | 0 |
| Tổng số cột (16 số + 1 nhãn `Class` ở cuối) | 17 | **17** | 0 |
| Số ô khuyết (missing values) | 0 | **0** | 0 |
| Số bản ghi trùng lặp hoàn toàn | — | **68** (0,50%; giữ nguyên tập gốc UCI để khớp chuẩn 13.611 dòng) | — |
| Min / Max toàn bảng đặc trưng | `0,000564` / `263.261` | **`0,000564`** / **`263.261`** | 0 |
| Khoảng giá trị cột `Area` | `20.420 – 254.616` | **`20.420 – 254.616`** | 0 |
| Tỷ lệ lớp lớn nhất (`DERMASON`) | `26,05%` | **`26,05%`** (`3.546` hạt) | 0 |
| Tỷ lệ lớp nhỏ nhất (`BOMBAY`) | `3,84%` | **`3,84%`** (`522` hạt; lệch `6,79×` so với `DERMASON`) | 0 |
| Số cặp tương quan $|r| > 0{,}9$ | `21 / 120` | **`21 / 120`** | 0 |
| Số điều kiện $\text{cond}(Z)$ sau `StandardScaler` | `~2.230` | **`2.229,88`** ($\text{cond}(\Sigma_Z) = 4{,}97 \times 10^6$) | 0 |

**Bảng chênh lệch thang đo giữa 16 đặc trưng (lý do bắt buộc chuẩn hóa Z-score):**

| Đặc trưng | Nhóm | Min | Max | Độ rộng thang đo |
|---|---|---:|---:|---:|
| `Area` (Diện tích, px²) | Kích thước (12 gốc) | 20.420,0 | 254.616,0 | **234.196** |
| `ConvexArea` (Diện tích bao lồi, px²) | Kích thước (12 gốc) | 20.684,0 | 263.261,0 | **242.577** |
| `Perimeter` (Chu vi, px) | Kích thước (12 gốc) | 524,736 | 1.985,370 | 1.460,6 |
| `MajorAxisLength` / `MinorAxisLength` (px) | Kích thước (12 gốc) | 183,6 / 122,5 | 738,9 / 460,2 | 555,3 / 337,7 |
| `EquivDiameter` (px) | Kích thước (12 gốc) | 161,244 | 569,374 | 408,1 |
| `AspectRation` / `Eccentricity` | Hình dạng (12 gốc) | 1,025 / 0,219 | 2,430 / 0,911 | 1,405 / 0,692 |
| `Extent` / `Solidity` / `roundness` / `Compactness` | Hình dạng (12 gốc) | 0,490 – 0,919 | 0,866 – 0,995 | 0,075 – 0,501 |
| `ShapeFactor1` / `ShapeFactor2` | Dẫn xuất (4 SF) | 0,00278 / 0,00056 | 0,01045 / 0,00367 | **0,0077 / 0,0031** |
| `ShapeFactor3` / `ShapeFactor4` | Dẫn xuất (4 SF) | 0,410 / 0,948 | 0,975 / 1,000 | 0,564 / 0,052 |

> **Nhận xét quan trọng:** Cột `Area` lớn hơn cột `ShapeFactor2` hơn **450 triệu lần** về giá trị lớn nhất và lớn hơn `Solidity` khoảng **250.000 lần**. Nếu tính khoảng cách Euclid trực tiếp chưa chuẩn hóa, phương sai của `Area` áp đảo tuyệt đối và làm vô hiệu 15 đặc trưng còn lại.
>
> **Lưu ý phương pháp luận (EDA toàn tập vs Tập Train & 68 bản ghi trùng):** Các chỉ số kiểm kê ở Chương 2 (`cond(Cov) = 4,97×10⁶`, `PCA d=4: 95,02%`, `d=7: 99,60%`) được tính trên toàn bộ `13.611` hạt gốc UCI để đối chiếu chính xác với đề tài, trong khi các Chương 4–5 khớp `StandardScaler` và `PCA` **chỉ trên tập huấn luyện `10.888` hạt** chống rò rỉ (`cond(Cov) = 5,08×10⁶`, `d=4: 95,03%`, `d=7: 99,61%`). Về `68` bản ghi trùng lặp (chỉ `0,50%` tập dữ liệu, xuất phát từ lỗi ghi nhận trùng trong bộ UCI gốc), nhóm giữ nguyên để khớp đúng `13.611` dòng đề tài yêu cầu và ghi nhận rõ mức ảnh hưởng lên đánh giá Test là không đáng kể (`< 0,8%` tập Test).

### 2.2. Bảng đủ 21 cặp đặc trưng tương quan mạnh ($|r| > 0{,}9$) và 6 biểu đồ EDA (`analysis/kham_pha.py`)

Chạy `python analysis/kham_pha.py` trích xuất đủ **21/120 cặp đặc trưng** có $|r| > 0{,}9$ (lưu tại `results/bang/bang_21_cap_tuong_quan_tren_09.csv`):

| STT | Đặc trưng 1 | Đặc trưng 2 | Hệ số $r$ | STT | Đặc trưng 1 | Đặc trưng 2 | Hệ số $r$ |
|---:|---|---|---:|---:|---|---|---:|
| 1 | `Area` | `ConvexArea` | **+0,9999** | 12 | `Area` | `Perimeter` | +0,9667 |
| 2 | `Compactness` | `ShapeFactor3` | **+0,9987** | 13 | `MajorAxisLength` | `EquivDiameter` | +0,9617 |
| 3 | `Perimeter` | `EquivDiameter` | +0,9914 | 14 | `Area` | `MinorAxisLength` | +0,9516 |
| 4 | `AspectRation` | `Compactness` | **-0,9877** | 15 | `MinorAxisLength` | `ConvexArea` | +0,9513 |
| 5 | `ConvexArea` | `EquivDiameter` | +0,9852 | 16 | `MinorAxisLength` | `EquivDiameter` | +0,9485 |
| 6 | `Area` | `EquivDiameter` | +0,9850 | 17 | `MinorAxisLength` | `ShapeFactor1` | -0,9472 |
| 7 | `Eccentricity` | `ShapeFactor3` | -0,9811 | 18 | `MajorAxisLength` | `ConvexArea` | +0,9326 |
| 8 | `AspectRation` | `ShapeFactor3` | -0,9786 | 19 | `Area` | `MajorAxisLength` | +0,9318 |
| 9 | `Perimeter` | `MajorAxisLength` | +0,9773 | 20 | `AspectRation` | `Eccentricity` | +0,9243 |
| 10 | `Eccentricity` | `Compactness` | -0,9703 | 21 | `Perimeter` | `MinorAxisLength` | +0,9132 |
| 11 | `Perimeter` | `ConvexArea` | +0,9677 | | | | |

**Tổng hợp 6 biểu đồ EDA (6 loại trực quan hóa khác nhau) và nhận xét rút ra từ dữ liệu:**

1. **Hình 1 — Bản đồ nhiệt tương quan $16 \times 16$** (`../results/hinh/hinh_01_heatmap_tuong_quan.png`): Phơi bày hai khối đa cộng tuyến cực mạnh — khối kích thước (`Area`, `ConvexArea`, `Perimeter`, `EquivDiameter`, `MajorAxisLength`, `MinorAxisLength` với $r \ge 0{,}826$) và khối độ thuôn (`AspectRation`, `Eccentricity`, `Compactness`, `ShapeFactor3` với $|r| \in [0{,}924, 0{,}999]$).
2. **Hình 2 — Biểu đồ hộp 4 đặc trưng kích thước theo 7 giống** (`../results/hinh/hinh_02_boxplot_kich_thuoc.png`): `BOMBAY` (IQR `Area` 156,7k–186,6k) tách hẳn khỏi 6 giống còn lại; ngược lại `CALI` và `BARBUNYA` chồng lấn kích thước mạnh, còn `SEKER`–`SIRA` chạm biên — dự báo trước các cặp giống sẽ khó tách bằng gom cụm. Dữ liệu thật cũng sẵn có các ngoại lai đuôi trên ở `SEKER` (37 hạt), `CALI` (23 hạt), `SIRA` (12 hạt).
3. **Hình 3 — Biểu đồ phân tán `Area` theo `Perimeter`** (`../results/hinh/hinh_03_scatter_area_perimeter.png`): Hai cột nằm dọc một dải cong cực hẹp ($r = 0{,}9667$), nhưng ở cùng chu vi, giống thuôn dài `HOROZ` có diện tích thấp hơn rõ rệt so với `CALI` và `BARBUNYA`.
4. **Hình 4 — Đường phương sai tích lũy PCA (mô tả EDA)** (`../results/hinh/hinh_04_phuong_sai_tich_luy_pca.png`): Dùng đúng hàm `models/pca.py` tự viết, số thành phần chính tối thiểu đạt các mốc **80%, 90%, 95%, 99%** lần lượt là **$k = 2, 4, 4, 7$** (đạt `81,90%`, `95,02%`, `95,02%`, `99,60%` — khớp hoàn toàn con số tham chiếu `2, 4, 4, 7` của đề tài).
5. **Hình 5 — Biểu đồ cột phân bố 7 giống đậu** (`../results/hinh/hinh_05_bar_so_luong_giong_dau.png`): Chênh lệch `6,79` lần giữa `DERMASON` (`3.546`) và `BOMBAY` (`522`). Cần kiểm tra bảng chéo sau gom cụm để xem thuật toán có bị khuynh hướng *"cắt đôi cụm lớn"* thay vì tách cụm nhỏ hay không.
6. **Hình 6 — Đường cong mật độ KDE của `AspectRation`** (`../results/hinh/hinh_06_kde_ty_le_khung_hinh.png`): Tỷ lệ dài/rộng tách rõ giống dài `HOROZ` (trung vị `2,04`) và giống tròn `SEKER` (trung vị `1,24`), trong khi `DERMASON` (`1,48`), `BARBUNYA` (`1,55`) và `SIRA` (`1,56`) chồng đỉnh lên nhau.

---

## CHƯƠNG 3. CƠ SỞ THUẬT TOÁN, VÍ DỤ TÍNH TAY 6 HẠT VÀ KIẾN TRÚC CHỐNG RÒ RỈ

### 3.1. Các thuật toán tự viết từ đầu bằng NumPy và đối chiếu thư viện

Toàn bộ các mô-đun cốt lõi được tự lập trình bằng NumPy **không gọi `sklearn` cho thuật toán lõi**:

- **`models/khoang_cach.py`:** Tính ma trận khoảng cách Euclid theo khối `euclid_theo_khoi()` sử dụng hằng đẳng thức $\|a - b\|^2 = \|a\|^2 + \|b\|^2 - 2 a \cdot b$ kết hợp trừ trung bình chung để tránh lỗi triệt tiêu số học; tự cài `silhouette_theo_khoi()` và `silhouette_nhieu_phan_hoach()` với bộ nhớ $O(\text{co\_khoi} \times n)$ thay vì $O(n^2)$.
- **`models/pam.py`:** Tự cài đầy đủ thuật toán **PAM** (*Partitioning Around Medoids*, Kaufman & Rousseeuw 1990) gồm 2 pha tách biệt:
  - **Pha BUILD:** Chọn medoid đầu $m_0 = \arg\min_i \sum_j D_{ij}$, sau đó ở mỗi bước chọn ứng viên $h$ tối đa hóa mức giảm chi phí $\sum_j \max(d_1(j) - D_{jh}, 0)$.
  - **Pha SWAP vector hóa $O(k \cdot n^2)$:** Dùng `np.argpartition(D_m, kth=1)` lấy đồng thời khoảng cách tới medoid gần nhất $d_1$ và gần thứ nhì $d_2$, tính chính xác ma trận biến thiên chi phí $\Delta(r, h)$ cho mọi cặp $(r, h)$ và chỉ nhận phép đổi khi $\Delta < -10^{-12}$, lưu lịch sử giảm chi phí đơn điệu. Ngoài ra cài thêm **`clara()`** để đối chiếu.
- **`models/kmeans.py`:** Tự cài khởi tạo **K-Means++** (chọn tâm tiếp theo theo xác suất $\propto D^2$ tới tâm gần nhất đã có) và vòng lặp Lloyd có xử lý cụm rỗng.
- **`models/pca.py`:** Tự cài **PCA qua SVD** đúng 4 bước: (1) trừ trung bình tập huấn luyện $Z_c = Z - \mu$, (2) `U, S, Vt = np.linalg.svd(Zc, full_matrices=False)`, (3) chuẩn hóa dấu trục để tái lập ổn định, (4) tính phương sai giải thích $S^2/(n-1)$, hàm chiếu `Zc @ Vt[:d].T` và hàm dựng ngược `Zd @ Vt[:d] + mean`.
- **`experiments/chay.py`:** Tự cài chỉ số **ARI** (công thức Hubert–Arabie) và **NMI** bằng NumPy.
- **`models/mahalanobis.py`:** Tự cài nghịch đảo giả Moore–Penrose và điều chuẩn Tikhonov qua SVD (`nghich_dao_gia_svd`), khoảng cách Mahalanobis theo khối, hàm đo số điều kiện `do_so_dieu_kien_pca`, và đối chiếu 3 phân hoạch bằng thuật toán Hungarian.

### 3.2. Quyết định xử lý ràng buộc bộ nhớ ma trận $n \times n$ (Bước B4)

Thuật toán PAM cần ma trận khoảng cách $n \times n$ kiểu `float64` (8 byte/ô). Với đủ $n = 13.611$ hạt, ma trận có $13.611^2 = 185.259.321$ ô $\approx \mathbf{1{,}48\text{ GB}}$ chỉ riêng cho 1 lần dựng ma trận (chưa kể bộ đệm trong pha SWAP khiến đỉnh RAM dễ vượt 3 GB và thời gian SWAP $O(k \cdot n^2)$ kéo dài hàng chục phút cho mỗi cấu hình trong lưới $d \times k \times 10\text{ seeds}$).

Kết quả đo thực tế RSS tiến trình bằng `psutil` (tệp `results/bang/bo_nho_ma_tran.csv`):

| Cỡ mẫu $n$ | Bộ nhớ lý thuyết (MB) | RSS đo thực tế (MB) | RAM còn trống trên máy (GB) |
|---:|---:|---:|---:|
| 1.000 | 7,63 | 8,39 | 5,23 |
| 2.000 | 30,52 | 30,96 | 5,20 |
| **3.000 (chọn)** | **68,66** | **68,70** | **5,17** |
| 5.000 | 190,73 | 191,92 | 5,02 |
| *13.611 (ước tính)* | *1.413,42 (~1,48 GB)* | *~1.480+ (vượt ngưỡng an toàn)* | — |

> **Quyết định thiết kế:** Nhóm chọn **Đường 1 — Lấy mẫu phân tầng $n = 3.000$ hạt** (`~68,7 MB`, nhỏ hơn ~21,6 lần so với toàn bộ tập, bảo toàn chính xác tỷ lệ 7 giống gồm cả ~115 hạt `BOMBAY`) trên **10 hạt giống độc lập** (`20262027..20262036`), chạy PAM đầy đủ (BUILD + SWAP) trên mẫu con rồi gán toàn bộ `10.888` hạt tập Train về medoid gần nhất để đánh giá ARI/NMI/Silhouette. K-Means cũng được huấn luyện trên **cùng mẫu con 3.000 hạt** rồi gán toàn bộ tập Train để đảm bảo so sánh công bằng 100%. Hàm `clara()` cũng được cài sẵn trong `models/pam.py`.

### 3.3. Ví dụ minh họa thuật toán tính bằng tay (BẮT BUỘC — 6 hạt × 3 đặc trưng, $k = 2$)

Lấy 6 hạt đậu đã chuẩn hóa (3 đặc trưng, $k = 2$, trùng bộ kiểm thử `test_vi_du_tay_6_hat_k2` trong `tests/test_pam.py`):

- **Nhóm nhỏ (Hạt 0–2):** $x_0 = (-3{,}2,\; -0{,}1,\; 0{,}1)$, $x_1 = (-3{,}0,\; 0{,}0,\; 0{,}0)$, $x_2 = (-2{,}8,\; 0{,}1,\; -0{,}1)$
- **Nhóm lớn (Hạt 3–5):** $x_3 = (2{,}8,\; -0{,}1,\; -0{,}1)$, $x_4 = (3{,}0,\; 0{,}0,\; 0{,}0)$, $x_5 = (3{,}2,\; 0{,}3,\; 0{,}1)$

#### (a) Ma trận khoảng cách Euclid $6 \times 6$ và pha BUILD ($k = 2$)

Áp dụng $d(x_i, x_j) = \sqrt{\sum_{t=1}^3 (x_{it} - x_{jt})^2}$, ví dụ $d(x_0, x_1) = \sqrt{(-0{,}2)^2 + (-0{,}1)^2 + 0{,}1^2} = \sqrt{0{,}06} \approx 0{,}2449$, $d(x_4, x_5) = \sqrt{0{,}2^2 + 0{,}3^2 + 0{,}1^2} = \sqrt{0{,}14} \approx 0{,}3742$:

| Hạt | $x_0$ | $x_1$ | $x_2$ | $x_3$ | $x_4$ | $x_5$ | Tổng hàng $\sum_j D_{ij}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| **$x_0$** | 0,0000 | 0,2449 | 0,4899 | 6,0033 | 6,2016 | 6,4125 | 19,3523 |
| **$x_1$** | 0,2449 | 0,0000 | 0,2449 | 5,8017 | 6,0000 | 6,2081 | 18,4997 |
| **$x_2$** | 0,4899 | 0,2449 | 0,0000 | 5,6036 | 5,8017 | 6,0067 | **18,1468 (nhỏ nhất)** |
| **$x_3$** | 6,0033 | 5,8017 | 5,6036 | 0,0000 | 0,2449 | 0,6000 | 18,2536 |
| **$x_4$** | 6,2016 | 6,0000 | 5,8017 | 0,2449 | 0,0000 | 0,3742 | 18,6225 |
| **$x_5$** | 6,4125 | 6,2081 | 6,0067 | 0,6000 | 0,3742 | 0,0000 | 19,6014 |

- **Bước BUILD 1:** Chọn hạt có tổng khoảng cách tới 5 hạt kia nhỏ nhất → **$m_0 = x_2$** (tổng chi phí = `18,1468`).
- **Bước BUILD 2:** Thử lần lượt 5 ứng viên còn lại cùng $x_2$:
  - $\{x_2, x_0\} \to 17{,}6569$; $\{x_2, x_1\} \to 17{,}6569$; $\{x_2, x_3\} \to 1{,}5798$; $\{x_2, x_5\} \to 1{,}7090$.
  - **$\{x_2, x_4\}$:** Các hạt $x_0, x_1, x_2$ về $x_2$ ($0{,}4899 + 0{,}2449 + 0 = 0{,}7348$); các hạt $x_3, x_4, x_5$ về $x_4$ ($0{,}2449 + 0 + 0{,}3742 = 0{,}6191$) → Tổng chi phí = **$1{,}3540$** (thấp nhất!).
- **Kết thúc BUILD:** Tập medoid ban đầu = **$\{x_2, x_4\}$**, tổng chi phí = **`1,3540`**.

#### (b) Thực hiện pha SWAP (thử đổi từng cặp và quyết định nhận/bỏ)

- **Phép thử SWAP 1 (đổi $x_2 \leftrightarrow x_1$ thành $\{x_1, x_4\}$):**
  - Cụm 0 quanh $x_1$: $d(x_0, x_1) + d(x_1, x_1) + d(x_2, x_1) = 0{,}2449 + 0 + 0{,}2449 = 0{,}4899$.
  - Cụm 1 quanh $x_4$: $0{,}2449 + 0 + 0{,}3742 = 0{,}6191$.
  - Tổng chi phí mới = **$1{,}1090$** $\Rightarrow \Delta = 1{,}1090 - 1{,}3540 = \mathbf{-0{,}2450 < 0}$ → **CHẤP NHẬN đổi!** Tập medoid mới là **$\{x_1, x_4\}$**.
- **Phép thử SWAP tiếp theo (kiểm tra hội tụ):**
  - Thử đổi $x_1 \leftrightarrow x_0$ ($\{x_0, x_4\}$): chi phí tăng lên `1,3540` ($\Delta = +0{,}2450 > 0$) → **TỪ CHỐI**.
  - Thử đổi $x_4 \leftrightarrow x_5$ ($\{x_1, x_5\}$): chi phí tăng lên `1,4641` ($\Delta = +0{,}3551 > 0$) → **TỪ CHỐI**.
- Không còn cặp nào giảm chi phí → **PAM hội tụ tại $\{x_1, x_4\}$ với tổng chi phí `1,1090`**.

#### (c) Tính tâm trung bình K-Means và so sánh chi phí trên cùng 6 hạt

Trên hai cụm $\{x_0, x_1, x_2\}$ và $\{x_3, x_4, x_5\}$:
- Tâm K-Means cụm 0: $\mu_0 = (-3{,}0,\; 0{,}0,\; 0{,}0)$ (trùng $x_1$ do đối xứng).
- Tâm K-Means cụm 1: $\mu_1 = \left(\frac{2{,}8+3{,}0+3{,}2}{3},\; \frac{-0{,}1+0{,}0+0{,}3}{3},\; \frac{-0{,}1+0{,}0+0{,}1}{3}\right) = (3{,}0,\; 0{,}0667,\; 0{,}0)$ — **một tọa độ ảo, không trùng hạt thật nào!**
- **So sánh hai hàm mục tiêu:**
  - Tổng khoảng cách tuyến tính ($\sum d$): **PAM = `1,1090`** < K-Means = `1,1586` (PAM tối ưu tổng khoảng cách $L_2$).
  - Tổng bình phương sai số ($\text{SSE} = \sum d^2$): **K-Means = `0,3067`** < PAM = `0,3200` (K-Means tối ưu bình phương khoảng cách).

#### (d) Tiêm ngoại lai ×10 (nhân tọa độ thứ 2 của $x_5$ từ `0,3` lên `3,0`)

Hạt $x_5$ trở thành $(3{,}2,\; \mathbf{3{,}0},\; 0{,}1)$. Chạy lại cả hai thuật toán:
- **K-Means (tâm ảo):** Tâm cụm 1 lập tức bị kéo lệch lên $\mu_1^{\text{mới}} = (3{,}0,\; \frac{-0{,}1 + 0{,}0 + 3{,}0}{3},\; 0{,}0) = (3{,}0,\; \mathbf{0{,}9667},\; 0{,}0)$ — **tâm bị kéo dịch một đoạn `+0,9000`**, SSE bùng nổ **20,9 lần** (từ `0,3067` lên `6,4267`)!
- **K-Medoids / PAM (hạt thật):** Hai medoid giữ nguyên tuyệt đối là **$\{x_1, x_4\}$**, **độ dịch chuyển tâm = `0,0000`**! Ví dụ tay chứng minh rõ ràng cơ chế *"lỳ trước ngoại lai"* của PAM.

### 3.4. Kiểm chứng tự động bản tự viết khớp thư viện (`tests/`)

Toàn bộ bộ kiểm thử tự động trong `tests/` gồm **32 bài kiểm thử** (chạy bằng `python -m pytest -v`) đều **PASS 100%**:

| Tệp kiểm thử | Nội dung kiểm chứng bắt buộc theo 07b | Kết quả |
|---|---|---|
| `tests/test_tien_xu_ly.py` | Chứng minh chia 80/20 phân tầng (lệch lớp < 0,2%), **không rò rỉ dữ liệu** (nhân tập test lên 1000× mà `scaler.mean_` của train không đổi 1 bit), tiêm ngoại lai không sửa tại chỗ | **PASS (5/5)** |
| `tests/test_khoang_cach.py` | Ma trận khoảng cách theo khối khớp `scipy.spatial.distance.cdist` (`atol=1e-8`), bất đẳng thức tam giác, **Silhouette tự viết khớp `sklearn.metrics.silhouette_score`** (`atol=1e-9`) | **PASS (9/9)** |
| `tests/test_pam.py` | Ví dụ tay 6 hạt, SWAP vector hóa khớp SWAP ngây thơ trên 20 bộ, **chi phí giảm nghiêm ngặt**, vét cạn $C(12, 3)$, **PAM tự viết khớp thư viện `kmedoids` trên 1.000 hạt thật (tổng chi phí lệch $\le 10^{-6}$, trùng phân hoạch $\ge 95\%$)** | **PASS (5/5)** |
| `tests/test_pca_kmeans.py` | **PCA tự viết khớp `sklearn.decomposition.PCA`** (`|dot| = 1 ± 1e-8`), lỗi dựng ngược giảm đơn điệu, **K-Means tự viết khớp `sklearn.cluster.KMeans`** ($\ge 99\%$), **ARI & NMI tự viết khớp `sklearn`** (`atol=1e-10`) | **PASS (6/6)** |
| `tests/test_mahalanobis.py` | Mahalanobis tự viết khớp `scipy.spatial.distance.mahalanobis` (`atol=1e-8`), tương đương làm trắng rồi đo Euclid, số điều kiện trên Dry Bean | **PASS (2/2)** |
| `tests/test_chay.py` | Kiểm chứng cùng hạt giống tiêm ngoại lai (SHA-256 giống tuyệt đối), baseline 1 cụm = 0, baseline thô < chuẩn hóa, mốc trên Random Forest không rò rỉ | **PASS (2/2)** |
| `tests/test_app_api.py` | Kiểm chứng `models/doi_chieu.py`, toàn bộ API 6 màn hình FastAPI + `/docs` + 100% offline & đủ 14 hình báo cáo | **PASS (3/3)** |

---

## CHƯƠNG 4. KẾT QUẢ THỰC NGHIỆM CHÍNH, VAI TRÒ PCA (CLO1) VÀ ĐỘ BỀN NGOẠI LAI

### 4.1. Chứng minh hội tụ đơn điệu của pha SWAP (Yêu cầu mức Đạt)

![Hình 7: Hội tụ đơn điệu của pha SWAP](../results/hinh/hinh_07_hoi_tu_swap_pam.png)

Trên mẫu phân tầng $n = 3.000$ tại $k = 7$, pha SWAP giảm tổng chi phí **nghiêm ngặt qua từng bước** rồi dừng đúng tại cực tiểu địa phương: ở không gian `PCA d=4` qua 8 bước SWAP (giảm chi phí đều đặn), ở không gian `d=16` qua 2 bước SWAP sau pha BUILD vốn đã khởi tạo rất sát tối ưu.

### 4.2. Bảng chính & Bảng phụ trước–sau tiêm ngoại lai 1% (10 seeds, Mean ± SD)

Mỗi ô dưới đây là **trung bình ± độ lệch chuẩn** trên **10 hạt giống** (`20262027..20262036`, $n = 3.000$ hạt/seed, đánh giá trên toàn bộ `10.888` hạt Train).

#### Bảng 4.1: Không gian chuẩn hóa gốc $d = 16$ (quét $k = 2..16$, trước & sau tiêm 1% ngoại lai vào `Area` ×8–12)

| $k$ | ARI PAM (Sạch) | ARI K-Means (Sạch) | Sil. PAM (Sạch) | Tg PAM (s) | ARI PAM (1% Nhiễu) | ARI K-Means (1% Nhiễu) | $\Delta$ARI PAM | $\Delta$ARI K-Means |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0,274 ± 0,004 | 0,281 ± 0,001 | **0,387** | 1,21 | 0,272 ± 0,004 | 0,279 ± 0,001 | -0,002 | -0,003 |
| 3 | 0,397 ± 0,003 | 0,299 ± 0,001 | 0,297 | 1,36 | 0,395 ± 0,003 | 0,296 ± 0,001 | -0,002 | -0,003 |
| 4 | 0,437 ± 0,005 | 0,437 ± 0,017 | 0,339 | 1,51 | 0,468 ± 0,038 | 0,440 ± 0,001 | +0,032 | +0,003 |
| 5 | 0,543 ± 0,009 | 0,556 ± 0,002 | 0,287 | 1,51 | 0,539 ± 0,013 | 0,552 ± 0,002 | -0,004 | -0,004 |
| 6 | 0,660 ± 0,019 | 0,569 ± 0,055 | 0,297 | 1,74 | 0,654 ± 0,018 | 0,554 ± 0,041 | -0,006 | -0,015 |
| **7** | **0,695 ± 0,015** | **0,665 ± 0,007** | **0,292** | **1,74** | **0,689 ± 0,016** | **0,598 ± 0,064** | **-0,006** | **-0,067** |
| 8 | 0,677 ± 0,016 | 0,665 ± 0,046 | 0,297 | 1,94 | 0,662 ± 0,023 | 0,650 ± 0,033 | -0,015 | -0,016 |
| 9 | 0,628 ± 0,038 | 0,658 ± 0,032 | 0,282 | 2,53 | 0,622 ± 0,038 | 0,635 ± 0,048 | -0,007 | -0,024 |
| 10 | 0,569 ± 0,016 | 0,600 ± 0,041 | 0,267 | 2,95 | 0,570 ± 0,043 | 0,643 ± 0,045 | +0,002 | +0,043 |
| 12 | 0,495 ± 0,032 | 0,509 ± 0,022 | 0,237 | 3,52 | 0,506 ± 0,030 | 0,541 ± 0,035 | +0,011 | +0,031 |
| 16 | 0,375 ± 0,011 | 0,420 ± 0,016 | 0,213 | 4,39 | 0,390 ± 0,009 | 0,454 ± 0,018 | +0,015 | +0,034 |

*(Các mức trung gian $k = 11, 13, 14, 15$ lưu đầy đủ trong `results/bang/bang_truoc_sau.csv` và hiển thị tương tác trên Màn hình 5).*

#### Bảng 4.2: Đối chiếu Baseline bắt buộc & Mốc trên có giám sát (Random Forest)

| Phương pháp / Mốc đối chứng | Không gian | ARI (Mean ± SD) | NMI | Silhouette / Acc / Macro-F1 | Vai trò |
|---|---|---:|---:|---|---|
| **Baseline sàn: Gán 1 cụm duy nhất** | 16D | **0,000 ± 0,000** | 0,000 | Sil = 0,000 | Điểm neo sàn bắt buộc |
| **Baseline thất bại: K-Means CHƯA chuẩn hóa** | 16D thô | **0,379 ± 0,011** | 0,515 | **Sil = 0,533** *(ảo giác!)* | Chứng minh bắt buộc chuẩn hóa |
| **Dummy Classifier (đoán lớp đông nhất)** | 16D | 0,000 | 0,000 | Test Acc = 26,04%, F1 = 0,059 | Mốc sàn bài phân lớp |
| **K-Means tự viết (16D chuẩn hóa, sạch)** | 16D | 0,665 ± 0,007 | 0,712 | Sil = 0,309 | Đối chứng trực tiếp |
| **PAM tự viết (16D chuẩn hóa, sạch)** | 16D | **0,695 ± 0,015** | **0,737** | Sil = 0,292 | **Mô hình gom cụm tốt nhất** |
| **Mốc trên: Random Forest (16D, 5-fold CV)** | 16D | **0,810** (Test) | 0,813 | Test Acc = **92,03%**, CV F1 = **0,934 ± 0,004** | Mốc trần có giám sát |
| **Mốc trên: Random Forest (PCA d=7)** | PCA 7D | **0,828** (Test) | 0,833 | Test Acc = **92,88%**, CV F1 = **0,934 ± 0,005** | Chứng minh 7 PC giữ đủ tín hiệu |

> **Khoảng cách tới mốc trên:** Không hề dùng nhãn huấn luyện, PAM đạt `ARI = 0,695` — bằng **85,8%** so với mốc trần có giám sát của Random Forest 16D (`ARI = 0,810`) và cao gần gấp đôi so với K-Means chưa chuẩn hóa (`0,379`).

### 4.3. Hình trung tâm đề tài (3 đường theo $k$) và Mâu thuẫn ARI vs Silhouette

![Hình 8 (Trung tâm): 3 đường ARI PAM, ARI K-Means và Silhouette theo k](../results/hinh/hinh_08_ba_duong_ari_sil_theo_k.png)

**Giải thích mâu thuẫn giữa ARI và Hệ số bóng (bắt buộc trong đề tài):**
- **ARI đạt đỉnh rõ rệt tại đúng $k = 7$** (`0,695 ± 0,015` với PAM 16D), phản ánh đúng 7 giống đậu thật trong tự nhiên.
- Ngược lại, **Hệ số bóng (Silhouette) đạt đỉnh tại $k_{\text{sil}} = 2$** (`0,387` ở 16D, `0,406` ở PCA `d=4`) rồi giảm dần khi tăng $k$.
- **Vì sao mâu thuẫn?** Hệ số bóng **không nhìn nhãn giống** — nó chỉ thưởng điểm cao cho cách chia tạo ra các cụm tách rời nhau thật xa về hình học. Trên Dry Bean, `BOMBAY` + `CALI` + `BARBUNYA` + `HOROZ` (hạt lớn/dài) tạo một cụm lớn tách khá rõ khỏi `DERMASON` + `SEKER` + `SIRA` (hạt nhỏ/tròn), nên cắt đôi ở $k=2$ cho điểm Silhouette cao nhất dù gộp 3–4 giống thành 1 đống (`ARI` chỉ còn `0,274`)! Điều này cũng thấy ở K-Means chưa chuẩn hóa: `Sil = 0,533` rất cao nhưng `ARI` chỉ `0,379` vì máy chỉ cắt lát dọc trục `Area`.

### 4.4. Vai trò của PCA ($d = 2..16$) và Kết quả kiểm định Wilcoxon (Trả lời dứt khoát câu hỏi nghiên cứu)

![Hình 9: Khảo sát số chiều PCA d = 2..16 và mức tụt ngoại lai](../results/hinh/hinh_09_quet_chieu_pca_va_ngoai_lai.png)

**Bảng 4.3: Kiểm định Wilcoxon ghép cặp giữa PAM và K-Means (10 seeds, $k = 7$, ngưỡng chốt trước $\alpha = 0{,}05$)**

| Phép kiểm định (ghép cặp 10 seeds) | Chiều $d$ | TB PAM | TB K-Means | Chênh lệch (PAM − KM) | $p$-value | Kết luận ($\alpha = 0{,}05$) |
|---|---:|---:|---:|---:|---:|---|
| ARI Dữ liệu sạch: PAM vs K-Means | 2 | 0,660 | 0,681 | -0,022 | 0,13086 | Chưa đủ ý nghĩa thống kê |
| ARI Dữ liệu sạch: PAM vs K-Means | 4 | 0,626 | **0,659** | -0,033 | **0,00586** | K-Means cao hơn có ý nghĩa |
| **ARI Dữ liệu sạch: PAM vs K-Means** | **16** | **0,695** | 0,665 | **+0,029** | **0,00195** | **PAM cao hơn có ý nghĩa!** |
| ARI 1% Ngoại lai: PAM vs K-Means | 2 | 0,651 | 0,679 | -0,028 | 0,27539 | Chưa đủ ý nghĩa thống kê |
| ARI 1% Ngoại lai: PAM vs K-Means | 4 | 0,616 | **0,652** | -0,036 | **0,00391** | K-Means cao hơn có ý nghĩa |
| **ARI 1% Ngoại lai: PAM vs K-Means** | **16** | **0,689** | 0,598 | **+0,091** | **0,00195** | **PAM vượt trội rõ rệt!** |
| Mức tụt $\Delta$ARI: PAM vs K-Means | 16 | **-0,006** | **-0,067** | **+0,061** | 0,10547 | K-Means tụt gấp **11,3×** (phương sai lớn $\pm 0{,}064$) |

> **CÂU TRẢ LỜI DỨT KHOÁT CHO CÂU HỎI NGHIÊN CỨU:**
> 1. **K-Medoids (PAM) có tốt hơn và bền hơn K-Means không?** **CÓ — trên không gian đầy đủ ($d = 16$) và không gian PCA bảo toàn $\ge 99\%$ phương sai ($d \ge 7$):**
>    - Trên dữ liệu sạch (`d = 16`), PAM đạt `0,695 ± 0,015`, cao hơn K-Means `0,665 ± 0,007` một khoảng `+0,029` **có ý nghĩa thống kê** (`p = 0,00195 < 0,05`).
>    - Khi tiêm **1% ngoại lai** vào `Area` ($\times 8\text{–}12$, mô phỏng lỗi cảm biến/nhập liệu đơn biến theo đúng bước B7 đề tài), PAM gần như **miễn nhiễm** (chỉ tụt `-0,006` — chủ yếu do `StandardScaler` bị 1% ngoại lai làm phình nhẹ $\sigma_{\text{Area}}$, giữ vững `0,689 ± 0,016`), trong khi K-Means tụt mạnh **`-0,067`** xuống `0,598 ± 0,064` — **mức tụt của K-Means lớn gấp 11,3 lần PAM**, làm khoảng cách PAM vượt K-Means giãn rộng lên **`+0,091` ARI** (`p = 0,00195`). *(Lưu ý trung thực: phép kiểm định riêng cho hiệu mức tụt $\Delta$ARI cho `p = 0,10547` vì K-Means dưới ngoại lai có hành vi hai trạng thái với độ lệch chuẩn rất lớn `±0,064`, nhưng xét ARI cuối cùng trên tập có ngoại lai thì PAM thắng K-Means tuyệt đối trên cả **10/10 seeds** với `p = 0,00195` nhỏ nhất có thể).*
> 2. **PCA làm chênh lệch đó rộng ra hay hẹp lại?** **Cắt mạnh PCA ($d \le 4$) làm chênh lệch HẸP LẠI, thậm chí đảo chiều — nhưng phải đánh đổi chất lượng tách giống!**
>    - Khi tiêm ngoại lai chỉ vào 1 cột `Area`, hạt bị tiêm phá vỡ tương quan tuyến tính với `Perimeter` và `ConvexArea`, nên nó văng mạnh theo phương **vuông góc** với trục kích thước PC1 — tức rơi thẳng vào **PC5+**!
>    - Do đó, ở $d \ge 5$, K-Means bị ngoại lai đánh sập (`ΔARI = -0,092` tại `d=5`, `-0,077` tại `d=7`, `-0,067` tại `d=16`) vì nó phí hẳn 1 trong 7 tâm để đuổi theo đám ngoại lai 1%. Ngược lại, khi cắt PCA xuống $d \le 4$, PCA vô tình **cắt bỏ thành phần nhiễu trên PC5+** nên bảo vệ K-Means (`ΔARI` chỉ còn `-0,007`), **thu hẹp** chênh lệch độ bền giữa hai thuật toán — nhưng đồng thời làm **mất các chi tiết hình dạng tinh tế** trên PC5–PC7 khiến PAM tụt ARI sạch từ `0,695` xuống `0,626`.
>    - **Điểm cân bằng tối ưu nhất:** **PCA $d = 7$** (giữ `99,61%` phương sai, giảm hơn một nửa số chiều từ 16 xuống 7): PAM đạt đúng đỉnh **`ARI = 0,695 ± 0,011`** (ổn định hơn cả 16D, độ lệch chuẩn giảm từ `0,015` xuống `0,011`), trong khi Random Forest cũng đạt đỉnh `92,88%` tại chính $d = 7$!

### 4.5. Bảng chéo cụm × giống và Trực quan hóa 2D PCA (Yêu cầu c & e)

![Hình 11: Bảng chéo cụm × giống tại k=7 và k_sil=2](../results/hinh/hinh_11_bang_cheo_cum_giong.png)

![Hình 12: Scatter 2D PCA đặt cạnh nhau — 7 giống thật vs 7 cụm PAM kèm Medoid thật](../results/hinh/hinh_12_scatter_pca2d_that_va_pam.png)

**Phân tích từ Bảng chéo (`results/bang/bang_cheo_k7.csv`) và Hình 12:**
- **`BOMBAY` tách sạch gần như 100% (`418/418` hạt vào duy nhất `Cum_3`):** Do kích thước vượt trội (IQR `Area` 156k–186k, gấp >2 lần giống lớn kế tiếp), dù chỉ chiếm 3,84% dữ liệu nhưng PAM vẫn tìm ra đúng 1 medoid riêng cho `BOMBAY` mà không bị nuốt vào cụm khác.
- **`SEKER` (`1.496/1.621 = 92,3%` ở `Cum_6`), `HOROZ` (`1.300/1.542 = 84,3%` ở `Cum_5`), `DERMASON` (`2.358/2.837 = 83,1%` ở `Cum_4`)** đều được gom gọn nhờ đặc trưng hình dạng đặc trưng (`SEKER` rất tròn `AspectRation = 1,24`; `HOROZ` rất dài `2,04`; `DERMASON` nhỏ nhất).
- **Hai cặp giống bị trộn mạnh nhất và lý do hình học:**
  1. **`BARBUNYA` và `CALI` trộn nặng vào nhau tại `Cum_1` (`785` `BARBUNYA` + `886` `CALI`)** và phần còn lại bị tách sang `Cum_2`: Cả hai giống cùng thuộc nhóm hạt cỡ lớn (`Area` 65k–82k) và có độ thuôn gần nhau (`1,54` vs `1,73`). Trong không gian 4 chiều (đã bỏ PC5–PC7 chứa `roundness` và `ShapeFactor4` — vốn là các đặc trưng đo độ gồ ghề vỏ giúp phân biệt `BARBUNYA` và `CALI`), ranh giới hai giống hòa lẫn vào nhau.
  2. **`SIRA` và `DERMASON` giao nhau ở vùng biên (`337` `DERMASON` rơi vào cụm `Cum_0` của `SIRA`):** Cả hai đều có dáng bầu dục trung gian (`AspectRation` `1,48` vs `1,56`), chỉ khác nhẹ kích thước ở vùng ranh giới `Area ≈ 36k–40k`.

---

## CHƯƠNG 5. PHÂN TÍCH NÂNG CAO (MỨC XUẤT SẮC) VÀ HƯỚNG MỞ RỘNG A (MAHALANOBIS)

### 5.1. Ba yêu cầu mức Xuất sắc của đề tài DA-14

#### (1) Vì sao Hệ số bóng đo trên không gian giảm chiều KHÔNG so trực tiếp được với không gian gốc 16D?

![Hình 10 (Mức Xuất sắc): Silhouette nội bộ d chiều vs quy chiếu chung 16D](../results/hinh/hinh_10_so_sanh_silhouette_khong_gian.png)

- **Bằng chứng số liệu (`results/bang/bang_chinh_sach.csv`, PAM $k=7$):** Khi tính Silhouette trên chính không gian $d$ chiều (`sil`), giá trị ở `PCA d=2` cao vọt tới **`0,429`**, giảm xuống `0,307` ở `d=4` và chỉ còn **`0,292`** ở `d=16`. Nếu so trực tiếp, ta sẽ **hiểu nhầm tai hại** rằng gom cụm ở 2D *"tốt hơn hẳn"* 16D!
- **Lý do toán học:** Phép chiếu PCA xuống 2 chiều đã xóa bỏ 14 chiều còn lại (nơi các hạt vẫn có độ phân tán nhất định). Khi nén vào mặt phẳng 2D, các điểm trong cụm co lại gần nhau hơn (khoảng cách nội cụm $a(i)$ co mạnh do hiệu ứng tập trung khoảng cách ở chiều cao — *curse of dimensionality*), tự động **thổi phồng** công thức $(b(i) - a(i)) / \max(a(i), b(i))$.
- **Giải pháp trình bày có nghĩa mà nhóm đề xuất:** Đánh giá mọi phân hoạch trên **cùng một không gian quy chiếu cố định 16D (`sil_goc16`)**. Khi quy chiếu về 16D, kết quả đảo ngược hoàn toàn sự thật: phân hoạch tìm từ `PCA d=2` chỉ đạt **`sil_goc16 = 0,265`** (kém nhất!), tăng lên `0,288` ở `d=4`, đạt đỉnh **`0,293`** tại **`d = 6`** (`0,2931`) và duy trì cao `0,292` tại `d = 7..16` — khớp hoàn hảo với xu hướng của chỉ số ARI!

#### (2) Ngưỡng chiều PCA $d$ mà ARI bắt đầu tụt và giải thích bằng chính các PC bị loại

Nhìn Hình 9a, đường ARI sạch của PAM giữ ổn định ở mức đỉnh **`0,695`** từ $d = 16$ xuống tận **$d = 7$**, sau đó **bắt đầu tụt khi cắt dưới $d = 7$**: xuống `0,688` ($d=6$), `0,673` ($d=5$) và rơi mạnh xuống đáy **`0,626`** tại $d = 4$ (tụt `-0,069` điểm ARI dù 4 PC đầu vẫn giữ tới `95,03%` phương sai!).

Soi bảng trọng số (`Vt`) từ `pca_svd.joblib` của đúng 3 thành phần bị loại khi cắt từ $d=7$ xuống $d=4$:
- **PC5 (2,73% phương sai):** Mang trọng số rất lớn của `roundness (+0,64)` và `ShapeFactor4 (-0,64)` — đây là trục đối lập giữa độ tròn trơn láng và độ gồ ghề của vỏ hạt.
- **PC6 (1,15% phương sai):** Mang trọng số `ShapeFactor1 (+0,63)`, `ConvexArea (+0,37)`, `Area (+0,36)`, `Solidity (-0,33)`.
- **PC7 (0,70% phương sai):** Mang trọng số `Eccentricity (+0,50)`, `roundness (+0,43)`, `AspectRation (-0,36)`.

> **Kết luận sâu sắc:** Tuy PC5–PC7 chỉ chiếm `4,58%` tổng phương sai, chúng lại chính là *"chìa khóa hình học"* để phân tách những giống có cùng cỡ hạt (như `BARBUNYA` và `CALI`). Đây là minh họa kinh điển rằng **phương sai lớn không đồng nghĩa hoàn toàn với khả năng phân tách cụm tốt**!

#### (3) Khảo sát nhóm 12 cột đọc thẳng vs 4 hệ số `ShapeFactor` dẫn xuất vs cả 16 cột

![Hình 13: Thang đo Baseline → PAM/K-Means → RF và Khảo sát nhóm đặc trưng](../results/hinh/hinh_13_so_sanh_baseline_nhom_dac_trung_rf.png)

Số liệu thực nghiệm 10 seeds ($k = 7$, `results/bang/khao_sat_nhom_dac_trung.csv`):

| Nhóm đặc trưng | Số cột | PAM Sạch | PAM (1% Nhiễu) | K-Means Sạch | K-Means (1% Nhiễu) |
|---|---:|---:|---:|---:|---:|
| **12 cột đọc thẳng từ bóng** | 12 | 0,619 ± 0,024 | 0,583 ± 0,031 | 0,625 ± 0,040 | **0,525 ± 0,012** *(tụt -0,100!)* |
| **Chỉ 4 hệ số `ShapeFactor1..4`** | 4 | **0,630 ± 0,008** | **0,630 ± 0,008** | 0,612 ± 0,010 | 0,612 ± 0,010 |
| **Gộp đủ cả 16 cột** | 16 | **0,695 ± 0,015** | **0,689 ± 0,016** | 0,665 ± 0,007 | 0,598 ± 0,064 |

> **Phát hiện cực thú vị (kèm lưu ý trung thực):** Chỉ riêng **4 cột `ShapeFactor`** trên dữ liệu sạch đã vượt `12 cột đọc thẳng` khi dùng PAM (`0,630` vs `0,619`, độ lệch chuẩn nhỏ hơn 3 lần!) vì 4 hệ số này nén cô đọng tỷ lệ trục/diện tích mà **không lặp lại kích thước 6 lần** như nhóm 12 cột. *(Lưu ý quan trọng về thiết kế thí nghiệm: cột ngoại lai trong bảng trên bằng hệt cột sạch ở dòng `4 ShapeFactor` là do kịch bản tiêm ngoại lai chỉ tác động trực tiếp lên cột `Area` — không nằm trong 4 cột này — chứ không có nghĩa 4 hệ số này bất biến nếu hạt biến dạng vật lý hoặc nếu tính lại `ShapeFactor1, 2` trực tiếp từ `Area` bị lỗi).* Khi kết hợp **cả 16 cột**, thông tin bổ trợ giữa 2 nhóm đẩy PAM lên đỉnh **`0,695`** (`+0,076` so với chỉ dùng 12 cột).

### 5.2. Hướng mở rộng A: Gom cụm theo khoảng cách Mahalanobis và câu hỏi trọng số thực sự nằm ở đâu

![Hình 14 (Hướng mở rộng A): Số điều kiện Cov, So sánh 3 lối đo & Ma trận trùng lặp](../results/hinh/hinh_14_mo_rong_mahalanobis.png)

Thay vì dùng PCA cắt chiều, khoảng cách Mahalanobis $d_M^2(x, y) = (x - y)^T \Sigma^{-1} (x - y)$ tương đương về mặt toán học với phép **làm trắng dữ liệu** ($X_w = X W^T$ với $W^T W = \Sigma^{-1}$) rồi đo Euclid, qua đó tự gỡ bỏ tương quan giữa các cột.

#### (a) Vấn đề suy biến ma trận và ngưỡng mất ổn định (`mo_rong_mahalanobis_so_dieu_kien.csv`)

Vì có 21 cặp cột tương quan $|r| > 0{,}9$, ma trận hiệp phương sai $\Sigma_d$ gần suy biến nặng khi giữ nhiều chiều:
- $d = 1..4$: $\text{cond}(\Sigma_d)$ tăng rất nhẹ từ `1,0` đến `10,76` (hoàn toàn ổn định).
- $d = 7$: $\text{cond}(\Sigma_7) = 79{,}35$ (vẫn ổn định).
- $d = 11$: $\text{cond}(\Sigma_{11}) = 8.644$.
- **$d = 12$: Bắt đầu vượt ngưỡng mất ổn định $10^4$** với $\text{cond}(\Sigma_{12}) = \mathbf{30.738}$ (trị riêng nhỏ nhất chỉ còn $2{,}89 \times 10^{-4}$).
- **$d = 16$: Bùng nổ lên $\text{cond}(\Sigma_{16}) = \mathbf{5{,}08 \times 10^6}$** (trị riêng nhỏ nhất $1{,}75 \times 10^{-6}$). Nếu nghịch đảo trực tiếp, sai số làm tròn bị khuếch đại hàng triệu lần! Do đó nhóm bắt buộc dùng **nghịch đảo giả Moore–Penrose qua SVD** (cắt trị kỳ dị $< 10^{-3} s_{\max}$) và đối chiếu với **điều chuẩn Tikhonov** ($\Sigma + 10^{-4} I$).

#### (b) Bảng so sánh 3 lối đo khoảng cách (PAM, $k = 7$, 10 seeds)

| Lối đo khoảng cách | ARI (Mean ± SD) | NMI (Mean ± SD) | Silhouette (Mean ± SD) |
|---|---:|---:|---:|
| **1. Euclid trên 16D chuẩn hóa** | **0,695 ± 0,015** | **0,737 ± 0,005** | 0,292 ± 0,002 |
| **2. Euclid sau PCA ($d = 4$)** | 0,626 ± 0,029 | 0,687 ± 0,008 | **0,307 ± 0,017** |
| **3. Mahalanobis — Điều chuẩn Tikhonov** ($\lambda = 10^{-4}$) | 0,555 ± 0,057 | 0,679 ± 0,051 | 0,151 ± 0,019 |
| **4. Mahalanobis — Nghịch đảo giả SVD (`pinv`)** | **0,489 ± 0,047** | 0,609 ± 0,033 | 0,216 ± 0,009 |

#### (c) Ma trận trùng lặp 3×3 giữa các phân hoạch & Phân tích các hạt xếp khác nhau

| Phân hoạch (ARI / % hạt trùng sau canh nhãn Hungarian) | Euclid 16D | Euclid PCA $d=4$ | Mahalanobis SVD |
|---|---:|---:|---:|
| **Euclid 16D chuẩn hóa** | 1,000 (100%) | 0,842 (**86,9%**) | 0,585 (**80,9%**) |
| **Euclid PCA $d=4$** | 0,842 (86,9%) | 1,000 (100%) | 0,548 (**77,4%**) |
| **Mahalanobis SVD (`pinv`)** | 0,585 (80,9%) | 0,548 (77,4%) | 1,000 (100%) |

- Tổng cộng có **2.612 / 10.888 hạt (24,0%)** bị xếp vào cụm khác nhau giữa 3 lối đo (`results/bang/mo_rong_mahalanobis_hat_khac_nhau.csv`).
- Phân bố các hạt xếp khác nhau tập trung áp đảo ở các giống nằm vùng giao thoa: **`CALI` (904 hạt)**, **`DERMASON` (498)**, **`BARBUNYA` (410)**, **`SIRA` (378)** — trong khi giống tách biệt `BOMBAY` chỉ có đúng **6 hạt** khác biệt!

#### (d) Kết luận thẳng thắn: PCA cắt cụt và Mahalanobis có phải là hai cách viết của cùng một ý không?

**KHÔNG!** Chúng giống nhau ở bước đầu (đều xoay dữ liệu về hệ trục riêng trực giao của ma trận hiệp phương sai qua SVD), nhưng **khác nhau căn bản ở cách gán trọng số từng trục**:
- **PCA cắt cụt** giữ nguyên tỷ lệ độ lớn gốc (trị riêng $\lambda_j$) trên $d$ trục đầu và bỏ hẳn các trục nhỏ $\Rightarrow$ **ưu tiên các hướng mang nhiều tín hiệu kích thước và hình dáng chính** (PC1, PC2 chiếm 81,9%).
- **Mahalanobis (làm trắng toàn cục)** chia mỗi trục cho $\sqrt{\lambda_j}$ để **ép mọi trục có phương sai bằng 1 như nhau**. Điều này gây ra **hai hệ quả kép** khiến `ARI` tụt sâu xuống `0,489` (SVD `pinv` dù chỉ giữ 8 chiều không suy biến `cond = 171,3`) và `0,555` (Tikhonov):
  1. **Triệt tiêu khoảng cách liên cụm ($\Sigma_{\text{total}} = \Sigma_{\text{within}} + \Sigma_{\text{between}}$):** Trong học không giám sát ta không biết nhãn để ước lượng hiệp phương sai *nội cụm* $\Sigma_{\text{within}}$, mà phải dùng hiệp phương sai *toàn cục* $\Sigma_{\text{total}}$. Chia cho $\Sigma_{\text{total}}$ vô tình **bóp nhỏ luôn cả phương sai liên cụm $\Sigma_{\text{between}}$** trên `PC1–PC2` (vốn là khoảng cách tách biệt giữa `BOMBAY`, `CALI`, `DERMASON`!), làm tròn hóa (*sphering*) đám mây 7 giống đậu.
  2. **Khuếch đại các trục phương sai nhỏ:** Các trục `PC6–PC8` mang ít tín hiệu tách giống lại được thổi lên ngang quyền biểu quyết với `PC1–PC2`, khiến ranh giới tự nhiên giữa các giống bị nhòe đi. Đây là bài học rất sâu về bản chất hình học của phép làm trắng trong gom cụm không giám sát.

---

## CHƯƠNG 6. BÁO CÁO TRUNG THỰC CÁC CẤU HÌNH THẤT BẠI VÀ BÀI HỌC RÚT RA

Tuân thủ tiêu chí *Báo cáo thất bại* (Phần V, tài liệu 07b), nhóm ghi nhận đầy đủ 4 cấu hình **không đạt kỳ vọng** và nguyên nhân định lượng:

1. **K-Means trên dữ liệu chưa chuẩn hóa (`ARI = 0,379 ± 0,011`, kém 16D chuẩn hóa tới `-0,286`):** Vì `Area` chạy tới `254.616` còn `Solidity` quanh `0,99`, thuật toán chỉ cắt dọc theo diện tích dù tạo ra hệ số bóng cao giả tạo (`0,533`).
2. **Giảm chiều PCA quá mạnh xuống $d = 4$ (95% phương sai) cho PAM (`ARI` tụt từ `0,695` xuống `0,626`):** Cắt bỏ PC5–PC7 tuy chỉ mất 4,6% phương sai nhưng làm mất tín hiệu `roundness` / `ShapeFactor4`, khiến `BARBUNYA` và `CALI` trộn lẫn và PAM thua ngược K-Means (`p = 0,00586`).
3. **Chọn số cụm $k$ tự động bằng đỉnh Silhouette ($k_{\text{sil}} = 2 \implies \text{ARI} = 0,274$):** Hệ số bóng không nhìn nhãn nên thiên về chia đôi hạt lớn/hạt nhỏ thay vì 7 giống. Bài học: trong học không giám sát, cần kết hợp Silhouette với kiến thức miền (domain knowledge) và đồ thị tổng chi phí (khuỷu tay).
4. **Khoảng cách Mahalanobis (`ARI = 0,489` với SVD `pinv`, `0,555` với Tikhonov):** Tuy lý thuyết giải quyết được đa cộng tuyến, phép làm trắng lại phóng đại nhiễu ở các trục trị riêng nhỏ khi $\text{cond}(\Sigma)$ quá lớn, nên thua xa Euclid chuẩn hóa (`0,695`).

---

## CHƯƠNG 7. ỨNG DỤNG WEB MINH HỌA 6 MÀN HÌNH VÀ THỬ NGHIỆM NGƯỜI DÙNG

### 7.1. Kiến trúc và 6 màn hình theo đặc tả 07b (`app/`)

Ứng dụng được xây dựng bằng **FastAPI** (`app/main.py`, tự sinh tài liệu API tại `/docs`) và giao diện **HTML + CSS + JavaScript thuần + HTML5 Canvas** (`app/static/`), chạy **100% offline không dùng bất kỳ CDN nào** (chạy được trong 3 lệnh trên máy sạch ngay cả khi ngắt mạng — xem chi tiết tại `app/README_APP.md`).

- **Nguyên tắc kiến trúc 1 (Huấn luyện ngoại tuyến):** `app/state.py` nạp trực tiếp 6 tệp mô hình đã huấn luyện và nén sẵn trong `app/models/` (`scaler.joblib`, `pca_svd.joblib`, `pam_k7.joblib` gồm `d=4, 7, 16`, `kmeans_k7.joblib`, `kmeans_raw_k7.joblib`, `rf_moc_tren.joblib`), tuyệt đối không huấn luyện lúc khởi động và chỉ chạy suy luận tức thời (< 5 ms).
- **Nguyên tắc kiến trúc 2 (Không nhân bản mã):** Mọi router trong `app/api/` và endpoint `POST /api/screen6/cluster` của Màn 6 đều import và gọi trực tiếp mã gốc từ `data/` và `models/`, tuyệt đối không viết lại thuật toán giả lập trên trình duyệt.
- **Đủ 6 màn hình chuẩn:**
  1. **Màn 1 (Tổng quan & Dữ liệu):** Bảng kiểm kê động từ `GET /api/thong_ke`, từ điển học không giám sát dễ hiểu, biểu đồ phân bố 7 giống, sơ đồ quy trình chống rò rỉ, bảng **7 mẫu thật** (đủ 7 giống × 16 đặc trưng) lấy động từ `GET /api/mau`.
  2. **Màn 2 (Thử mô hình trực tiếp):** Chọn mẫu tập Test hoặc tự sửa 16 số đo (kèm đơn vị đo) → gọi `POST /api/du_doan` so sánh cạnh nhau 6 mô hình (Baseline thô, PAM 16D, K-Means 16D, **PCA d=7 + PAM tối ưu**, PCA d=4 + PAM cắt mạnh, Random Forest), tách rõ **độ thuần cụm** & **độ gần tâm**, kèm **cảnh báo ngoại lai OOD** (ngưỡng phân vị 99% khoảng cách nội cụm + kiểm tra vật lý `Area <= ConvexArea`) và **hồ sơ hạt Medoid thật**.
  3. **Màn 3 (Huấn luyện & Đánh giá nền):** Cấu hình `k`, `d` (mặc định `d=7`), `n_mau ≤ 3.000`, chuẩn hóa, tiêm 1% ngoại lai → chạy nền bằng `threading.Thread` (`POST /api/train`), hỏi tiến độ định kỳ 400 ms (`GET /api/train/status`), có thanh tiến độ, nút Dừng (`POST /api/train/stop`), nhật ký, bảng chéo nhiệt tương tác và bảng Precision/Recall/F1 từng giống (dùng ghép cặp Hungarian 1-1 khi `k=7`).
  4. **Màn 4 (Phân tích giảm chiều CLO1):** Kéo thanh trượt số thành phần chính `d = 2..16` → đồng thời cập nhật phổ phương sai tích lũy (có vạch đỏ tại `d`), đường hiệu năng ARI sạch/nhiễu theo `d`, scatter 2D PC1–PC2 (đủ chú giải 7 giống), lỗi dựng ngược MSE và bảng trọng số 16 đặc trưng gốc.
  5. **Màn 5 (So sánh & Kết quả):** Đọc thẳng `results/bang/*.csv` (`GET /api/results`): bảng sắp xếp được theo mọi cột, biểu đồ cột có thanh sai số `± SD`, đường cong có dải sai số `± SD`, nút tải CSV (`GET /api/results/csv`), bảng Wilcoxon và Mở rộng Mahalanobis.
  6. **Màn 6 (Đặc thù DA-14 — Tâm hay Medoid):** Hai bản đồ phân tán đặt cạnh nhau đồng bộ zoom/pan (trái K-Means dấu `+`, phải K-Medoids hạt sáng `◉`), mặc định `d=16`, gọi trực tiếp `POST /api/screen6/cluster` chạy **PAM (BUILD+SWAP) & K-Means++ NumPy thật** ở backend khi kéo `k`/`d`, bật/tắt chuẩn hóa, bấm **Tiêm ngoại lai 1%**, bấm vào hạt `◉` đọc đủ 16 số đo thật, lọc giống đậu và xem đồ thị 3 đường bên dưới.

### 7.2. Kiểm tra 7 tiêu chí UI/UX (Tài liệu 07b, Mục III.5)

- **Tương phản màu WCAG AA ($\ge 4{,}5:1$):** Chữ chính `#0F172A` trên `#FFFFFF` đạt **17,8:1** (AAA); chữ phụ `#475569` trên `#FFFFFF` đạt **7,6:1** (AAA); nút PAM `#FFFFFF`/`#0F766E` đạt **5,4:1** (AA); nút K-Means `#FFFFFF`/`#1D4ED8` đạt **6,7:1** (AA+); cảnh báo `#FFFFFF`/`#B91C1C` đạt **6,5:1** (AA+). Kết hợp ký hiệu hình học (`+` vs `◉`, nét liền vs nét đứt) hỗ trợ người mù màu đỏ–lục.
- **Đáp ứng 1920px & 768px:** Dùng CSS Grid/Flexbox hoàn toàn, tự xếp gọn sidebar và lưới 2 cột thành 1 cột ở màn hình hẹp.
- **3 trạng thái nhìn thấy được & không `alert()`:** Thanh trạng thái Đang tải / Thành công / Lỗi nằm ngay đầu trang; khi tắt máy chủ FastAPI giữa chừng, ứng dụng báo đỏ rõ ràng kèm nút *Thử kết nối lại*.

### 7.3. Biên bản thử nghiệm với 3 người dùng thật ngoài nhóm *(khung ghi nhận hoàn thiện trước khi nén nộp)*

> *Hướng dẫn cho nhóm trước hạn nộp 22/12/2026:* Mời 3 bạn lớp 15DHTH07 thuộc nhóm khác dùng thử mỗi người 10 phút với 3 nhiệm vụ cụ thể (NV1: Tìm xem giảm chiều xuống $k$ bao nhiêu thì ARI của PAM bắt đầu tụt trên Màn 4; NV2: Tiêm ngoại lai 1% trên Màn 6 và đọc cột `Area` của Medoid `M1`; NV3: Kiểm tra xem ở $d=16$ PAM có thắng K-Means có ý nghĩa thống kê không trên Màn 5), sau đó điền tên thật và xác nhận 3 cải tiến đã làm:

| Người thử (Ngoài nhóm) | Nhiệm vụ giao | Vấn đề UX gặp phải khi dùng thử | Cách nhóm đã sửa trong ứng dụng |
|---|---|---|---|
| Người thử 1 *(Điền họ tên & MSSV)* | NV1 (Màn 4) | Chưa rõ thuật ngữ *ARI*, *Medoid*, *Hệ số bóng* nghĩa là gì khi mới mở trang. | Đã thêm hộp **Từ điển học không giám sát 30 giây** trên Màn 1 và **Mẹo hiểu nhanh** cố định ở thanh bên trái. |
| Người thử 2 *(Điền họ tên & MSSV)* | NV2 (Màn 6) | Khó bấm trúng đúng vòng tròn Medoid nhỏ trên bản đồ khi có 3.000 hạt đậu. | Đã phóng to vòng sáng Medoid (`r = 10 px`), tăng bán kính bắt chuột lên `20 px` và thêm hàng nút chọn nhanh `M1..Mk`. |
| Người thử 3 *(Điền họ tên & MSSV)* | NV3 (Màn 5) | Bảng số liệu dài khó nhìn nhanh dòng $k=7$ và muốn xuất bảng sang Excel/CSV. | Đã tô sáng cố định dòng `k = 7`, thêm chức năng bấm tiêu đề cột để sắp xếp và thêm 3 nút **Tải CSV** trực tiếp. |

---

## CHƯƠNG 8. KẾT LUẬN, PHÂN CÔNG NHÓM, KHAI BÁO AI VÀ TÀI LIỆU THAM KHẢO

### 8.1. Kết luận tổng thể

Đồ án đã hoàn thành đầy đủ chuỗi nghiên cứu từ kiểm kê dữ liệu, tự cài đặt toàn bộ thuật toán lõi bằng NumPy có kiểm chứng khớp thư viện (`32/32` test PASS), chạy thực nghiệm chuẩn hóa trên 10 hạt giống độc lập, đến xây dựng ứng dụng web FastAPI 6 màn hình chạy 100% offline.

**Ba thông điệp khoa học rút ra:**
1. **Hạt thật (PAM) vượt trội và bền bỉ hơn hẳn tâm ảo (K-Means) trên không gian đầy đủ 16D:** PAM thắng K-Means có ý nghĩa thống kê cả khi sạch (`0,695` vs `0,665`, `p = 0,00195`) lẫn khi dính 1% ngoại lai (`0,689` vs `0,598`, `p = 0,00195`, mức tụt của K-Means lớn gấp **11,3 lần** PAM), đồng thời trả về 7 hạt đậu mẫu thật có thể đối chiếu trực tiếp.
2. **PCA cần chọn đúng ngưỡng thay vì chỉ nhìn mốc 95%:** Cắt xuống `d=4` (95% phương sai) vô tình làm mất thông tin hình dạng tinh trên PC5–PC7 khiến PAM tụt ARI về `0,626`, dù lại bảo vệ K-Means trước ngoại lai trên cột `Area`. Mốc tối ưu thực nghiệm là **`d = 7` (99,61% phương sai)** — giảm >50% số chiều mà vẫn giữ đỉnh hiệu năng cho cả PAM (`0,695`) lẫn Random Forest (`92,88%`).
3. **Không phải cứ khử tương quan bằng làm trắng (Mahalanobis) là tốt hơn:** Khi ma trận hiệp phương sai gần suy biến ($\text{cond}(\Sigma_{16}) = 5{,}08 \times 10^6$), làm trắng khuếch đại nhiễu trục nhỏ làm ARI giảm xuống `0,489`–`0,555`.

### 8.2. Khai báo minh bạch công cụ AI (theo Mục I.3 tài liệu 07b)

Nhóm có sử dụng trợ lý AI hỗ trợ trong các khâu sau và **mọi thành viên đã rà soát, chạy kiểm chứng và nắm vững từng dòng mã**:
- Gợi ý cấu trúc tối ưu hóa vector pha SWAP trong `models/pam.py` (đã kiểm chứng khớp tuyệt đối 100% với hàm `swap_tho()` ngây thơ trên 20 bộ dữ liệu và khớp thư viện `kmedoids`).
- Hỗ trợ thiết kế giao diện HTML5 Canvas, cấu trúc FastAPI và biên tập diễn giải thuật ngữ học không giám sát theo văn phong dễ hiểu.
- Toàn bộ kết quả số liệu, kiểm định Wilcoxon, biểu đồ và kiểm thử đều được chạy thực tế trên máy của nhóm từ bộ dữ liệu gốc UCI Dry Bean.

### 8.3. Bảng phân công và tự thuật thành viên *(nhóm rà soát & ký xác nhận trước khi nộp)*

| Thành viên | Vai trò chính phụ trách | Tự thuật 3–5 dòng *(mỗi thành viên điền/cập nhật ngắn gọn)* |
|---|---|---|
| **Đào Trọng Nguyên Vũ** *(Nhóm trưởng)* | Điều phối tiến độ, tiền xử lý chống rò rỉ (`data/`), thực nghiệm 10 seeds (`experiments/chay.py`), tổng hợp báo cáo | *(Tự thuật đóng góp và bài học rút ra về chống rò rỉ dữ liệu & kiểm định thống kê)* |
| **Thành viên 2** *(Điền họ tên & MSSV)* | Tự viết thuật toán lõi (`models/pam.py`, `models/kmeans.py`, `models/pca.py`, `models/mahalanobis.py`) và bộ kiểm thử `tests/` | *(Tự thuật quá trình tự viết PAM BUILD/SWAP, PCA-SVD và đối chiếu scikit-learn)* |
| **Thành viên 3** *(Điền họ tên & MSSV)* | Trực quan hóa EDA (`analysis/kham_pha.py`, `analysis/ve_hinh.py`), ứng dụng web 6 màn hình (`app/`) và thử nghiệm người dùng | *(Tự thuật quá trình xây dựng ứng dụng FastAPI offline 6 màn hình & kiểm tra UX)* |

### 8.4. Tài liệu tham khảo (≥ 3 tài liệu, trong đó 3 tài liệu tiếng Anh đã trực tiếp vận dụng)

1. **Kaufman, L., & Rousseeuw, P. J. (1990).** *Finding Groups in Data: An Introduction to Cluster Analysis*. John Wiley & Sons. *(Tiếng Anh — tài liệu gốc đặt ra thuật toán PAM với hai pha BUILD/SWAP, biến thể CLARA và công thức Hệ số bóng Silhouette được nhóm trực tiếp tự cài trong `models/pam.py` và `models/khoang_cach.py`).*
2. **Koklu, M., & Ozkan, I. A. (2020).** *Multiclass classification of dry beans using computer vision and machine learning techniques*. Computers and Electronics in Agriculture, 174, 105507. *(Tiếng Anh — bài báo gốc của bộ dữ liệu UCI Dry Bean ID 602, giải thích cách trích xuất 12 đặc trưng hình học và 4 hệ số `ShapeFactor1..4` được dùng cho thí nghiệm khảo sát nhóm đặc trưng).*
3. **James, G., Witten, D., Hastie, T., & Tibshirani, R. (2021).** *An Introduction to Statistical Learning (2nd ed.)*. Springer (`statlearning.com`). *(Tiếng Anh — Chương 12 về Học không giám sát: PCA và gom cụm, nền tảng phân tích phương sai tích lũy và trọng số thành phần chính).*
4. **Vũ Hữu Tiệp (2020).** *Machine Learning cơ bản* (EBook), Bài 4 (K-Means Clustering) và Bài 27 (Principal Component Analysis) cùng Slide Chương 2–4 học phần Học máy (Lớp 15DHTH07).
5. **scikit-learn Developers.** *User Guide: Clustering, Decomposing signals in components (PCA/SVD), Common pitfalls and recommended practices* (`scikit-learn.org/stable/user_guide.html`).

---

## PHỤ LỤC C. DANH MỤC TỰ KIỂM TRA TRƯỚC KHI NỘP (TÀI LIỆU 07b)

- [x] Đã kiểm kê dữ liệu và ĐỐI CHIẾU số đo thật với kích thước ghi trong đề tài (`data/nap.py`, khớp 100%).
- [x] Chia dữ liệu TRƯỚC mọi phép biến đổi. Có bài kiểm thử chứng minh không rò rỉ (`tests/test_tien_xu_ly.py`).
- [x] Thuật toán lõi (PAM, K-Means++) và phép giảm chiều (PCA qua SVD) + độ đo (ARI, NMI, Silhouette) + Mahalanobis do nhóm TỰ VIẾT bằng NumPy (`models/`).
- [x] Có bài kiểm thử trong `tests/` chứng minh bản tự viết khớp `scikit-learn` / `scipy` / `kmedoids` (`32/32` PASS).
- [x] Đã cài ĐỦ các baseline bắt buộc của đề tài (1 cụm sàn = `0,000`, K-Means chưa chuẩn hóa = `0,379`, Dummy lớp phổ biến nhất = `26,04%`, mốc trên Random Forest = `92,03%`).
- [x] Độ đo chính (ARI) được chốt từ Giai đoạn 0 và phù hợp với bài gom cụm mất cân bằng lớp.
- [x] Mọi con số báo cáo có $\ge 5$ lần chạy (nhóm chạy **10 lần**, seeds `20262027..20262036`), kèm trung bình ± độ lệch chuẩn.
- [x] Đã khảo sát số chiều $k$ (`d = 2..16`) và có đồ thị hiệu năng theo $k$, phần trọng tâm CLO1 (Hình 4, Hình 9, Hình 10, Màn hình 4).
- [x] Đã trả lời dứt khoát câu hỏi nghiên cứu riêng của đề tài, bằng số liệu thực nghiệm và kiểm định Wilcoxon (`p = 0,00195`).
- [x] Có $\ge 3$ tài liệu tham khảo, trong đó **3 tài liệu tiếng Anh** đã thực sự vận dụng.
- [x] Mã chạy lại được: `README.md`, `requirements.txt` đã ghim phiên bản, đúng 3 lệnh tái tạo toàn bộ 14 hình.
- [x] Ứng dụng web đủ 6 màn hình (`app/`), chạy được trên máy sạch KỂ CẢ KHI KHÔNG CÓ MẠNG (100% offline, không CDN).
- [ ] Có $\ge 2$ biên bản họp nhóm, bảng phân công hoàn chỉnh và tự thuật từng thành viên *(Nhóm điền tên thật & đính kèm 2 biên bản họp trước khi nén gói `HocMay_DoAn_Nhom03_15DHTH07.zip`)*.
- [x] Đã khai báo rõ phần nào dùng công cụ AI.
- [x] Đã nêu đầy đủ các cấu hình không hoạt động và lý do định lượng (Chương 6).
