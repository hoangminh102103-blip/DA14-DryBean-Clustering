# BÁO CÁO BƯỚC 2: KHÁM PHÁ VÀ TRỰC QUAN HÓA DỮ LIỆU (EDA)

Toàn bộ 6 biểu đồ thuộc 6 loại trực quan hóa khác nhau đã được xuất và lưu tại thư mục `results/hinh/`.

---

## 1. Phân tích tương quan và đa cộng tuyến (`hinh_01_heatmap_tuong_quan.png`)
- **Tệp hình:** `results/hinh/hinh_01_heatmap_tuong_quan.png` (Loại: Bản đồ nhiệt - Heatmap 16 × 16).
- **Nhận xét:** Đa cộng tuyến tập trung mạnh ở nhóm 6 biến kích thước ($r \ge 0.8261$), nhóm biến hình dạng (`AspectRation`–`Compactness` đạt $r = -0.9877$) và `ShapeFactor1` tương quan nghịch với nhóm kích thước ($r = -0.9472$ với `MinorAxisLength`, trong khi gần độc lập với `AspectRation` ở $r = 0.0246$), tạo thành đúng 21 cặp có $|r| \in [0.9132, 0.9999]$.

### Bảng liệt kê đầy đủ 21 cặp đặc trưng có tương quan tuyệt đối |r| > 0.9

~~~text
         Dac_trung_1      Dac_trung_2  He_so_r  Tri_tuyet_doi_r
STT                                                            
1               Area       ConvexArea   0.9999           0.9999
2        Compactness     ShapeFactor3   0.9987           0.9987
3          Perimeter    EquivDiameter   0.9914           0.9914
4       AspectRation      Compactness  -0.9877           0.9877
5         ConvexArea    EquivDiameter   0.9852           0.9852
6               Area    EquivDiameter   0.9850           0.9850
7       Eccentricity     ShapeFactor3  -0.9811           0.9811
8       AspectRation     ShapeFactor3  -0.9786           0.9786
9          Perimeter  MajorAxisLength   0.9773           0.9773
10      Eccentricity      Compactness  -0.9703           0.9703
11         Perimeter       ConvexArea   0.9677           0.9677
12              Area        Perimeter   0.9667           0.9667
13   MajorAxisLength    EquivDiameter   0.9617           0.9617
14              Area  MinorAxisLength   0.9516           0.9516
15   MinorAxisLength       ConvexArea   0.9513           0.9513
16   MinorAxisLength    EquivDiameter   0.9485           0.9485
17   MinorAxisLength     ShapeFactor1  -0.9472           0.9472
18   MajorAxisLength       ConvexArea   0.9326           0.9326
19              Area  MajorAxisLength   0.9318           0.9318
20      AspectRation     Eccentricity   0.9243           0.9243
21         Perimeter  MinorAxisLength   0.9132           0.9132
~~~

---

## 2. Phân bố 4 đặc trưng kích thước theo 7 giống (`hinh_02_boxplot_kich_thuoc.png`)
- **Tệp hình:** `results/hinh/hinh_02_boxplot_kich_thuoc.png` (Loại: Biểu đồ hộp - Boxplot ghép 4 khung).
- **Nhận xét:** Trên `Area`, giống `BOMBAY` (IQR 156.7k–186.6k) tách biệt hoàn toàn khỏi 6 giống còn lại, `DERMASON` (28.5k–35.6k) không giao với `SEKER` (36.4k–42.7k) mà chỉ `SEKER`–`SIRA` (41.6k–47.8k) chạm nhẹ, đồng thời xuất hiện nhiều ngoại lai đuôi trên ở `SEKER` (37 điểm), `CALI` (23 điểm), `SIRA` (12 điểm) và `BARBUNYA` (9 điểm).

---

## 3. Quan hệ giữa Diện tích và Chu vi (`hinh_03_scatter_area_perimeter.png`)
- **Tệp hình:** `results/hinh/hinh_03_scatter_area_perimeter.png` (Loại: Biểu đồ phân tán - Scatter Plot).
- **Nhận xét:** `Area` và `Perimeter` thể hiện quan hệ đồng biến gần tuyến tính rất chặt ($r = 0.9667$) dọc theo một dải hẹp, trong đó giống thuôn dài `HOROZ` nằm thấp hơn về diện tích so với `CALI` và `BARBUNYA` ở cùng mức chu vi.

---

## 4. Phương sai tích lũy sau chuẩn hóa (`hinh_04_phuong_sai_tich_luy_pca.png`)
- **Tệp hình:** `results/hinh/hinh_04_phuong_sai_tich_luy_pca.png` (Loại: Biểu đồ đường - Line Plot).
- **Nhận xét:** Số thành phần chính tối thiểu đạt các ngưỡng phương sai 80%, 90%, 95% và 99% lần lượt là **k = 2, 4, 4, 7** (4 PC đạt 95.02%, 5 PC đạt 97.76%, 7 PC đạt 99.60% — lưu ý kết quả fit trên toàn bộ tập dữ liệu này chỉ phục vụ EDA mô tả, không dùng để chọn tham số $k$ cho thực nghiệm).

### Bảng số thành phần chính tối thiểu theo 4 ngưỡng phương sai (tính bằng `np.searchsorted`)

~~~text
Nguong_phuong_sai  So_PC_toi_thieu_k Phuong_sai_tich_luy
           >= 80%                  2              81.90%
           >= 90%                  4              95.02%
           >= 95%                  4              95.02%
           >= 99%                  7              99.60%
~~~

---

## 5. Phân bố số lượng hạt theo từng giống (`hinh_05_bar_so_luong_giong_dau.png`)
- **Tệp hình:** `results/hinh/hinh_05_bar_so_luong_giong_dau.png` (Loại: Biểu đồ cột - Bar Chart).
- **Nhận xét:** Tập dữ liệu mất cân bằng lớp rõ rệt với tỷ lệ chênh lệch giữa lớp lớn nhất (`DERMASON`: 3,546 hạt, 26.05%) và lớp nhỏ nhất (`BOMBAY`: 522 hạt, 3.84%) lên tới **6.79 lần**.

---

## 6. Phân bố mật độ đặc trưng hình dạng AspectRation (`hinh_06_kde_ty_le_khung_hinh.png`)
- **Tệp hình:** `results/hinh/hinh_06_kde_ty_le_khung_hinh.png` (Loại: Biểu đồ đường cong mật độ xác suất - KDE Plot).
- **Nhận xét:** Đặc trưng hình dạng `AspectRation` tách biệt rõ giống hạt dài `HOROZ` (trung vị 2.04) và hạt tròn `SEKER` (trung vị 1.24) khỏi nhóm trung gian `DERMASON` (1.48), `BARBUNYA` (1.55) và `SIRA` (1.56).