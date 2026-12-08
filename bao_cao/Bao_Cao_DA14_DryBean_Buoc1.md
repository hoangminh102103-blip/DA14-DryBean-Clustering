# BÁO CÁO ĐỒ ÁN DA-14: BẢY GIỐNG ĐẬU KHÔ NHÌN TỪ BÓNG CỦA CHÚNG

## Bước 1: Nạp dữ liệu và kiểm kê trung thực

### 1.1. Kích thước, kiểu dữ liệu và số ô khuyết
- **Số dòng:** 13611
- **Số cột:** 17 (gồm 16 cột đặc trưng số và cột nhãn `Class` ở cuối)
- **Số bản ghi trùng lặp hoàn toàn:** 68 (giữ nguyên để bảo toàn tập gốc UCI)

```text
                Kieu_du_lieu  So_o_khuyet
Area                 float64            0
Perimeter            float64            0
MajorAxisLength      float64            0
MinorAxisLength      float64            0
AspectRation         float64            0
Eccentricity         float64            0
ConvexArea           float64            0
EquivDiameter        float64            0
Extent               float64            0
Solidity             float64            0
roundness            float64            0
Compactness          float64            0
ShapeFactor1         float64            0
ShapeFactor2         float64            0
ShapeFactor3         float64            0
ShapeFactor4         float64            0
Class                    str            0
```

### 1.2. Bảng giá trị Min và Max của 16 đặc trưng
```text
                          Min            Max
Area             20420.000000  254616.000000
Perimeter          524.736000    1985.370000
MajorAxisLength    183.601165     738.860153
MinorAxisLength    122.512653     460.198497
AspectRation         1.024868       2.430306
Eccentricity         0.218951       0.911423
ConvexArea       20684.000000  263261.000000
EquivDiameter      161.243764     569.374358
Extent               0.555315       0.866195
Solidity             0.919246       0.994677
roundness            0.489618       0.990685
Compactness          0.640577       0.987303
ShapeFactor1         0.002778       0.010451
ShapeFactor2         0.000564       0.003665
ShapeFactor3         0.410339       0.974767
ShapeFactor4         0.947687       0.999733
```

### 1.3. Đối chiếu số liệu với đề tài
```text
                    De_tai  Thuc_te  Chenh_lech
Số dòng              13611    13611           0
Số cột                  17       17           0
Số cột đặc trưng        16       16           0
Số giống đậu (lớp)       7        7           0
```

```text
          De_tai  Thuc_te  Chenh_lech
DERMASON    3546     3546           0
SIRA        2636     2636           0
SEKER       2027     2027           0
HOROZ       1928     1928           0
CALI        1630     1630           0
BARBUNYA    1322     1322           0
BOMBAY       522      522           0
```

```text
                                                           De_tai         Thuc_te
Chi_so                                                                           
Min toàn bảng đặc trưng                                  0.000564        0.000564
Max toàn bảng đặc trưng                                    263261          263261
Khoảng giá trị Area                                20420 – 254616  20420 – 254616
Tỷ lệ lớp lớn nhất (DERMASON)                              26.05%          26.05%
Số cặp tương quan |r| > 0.9                              21 / 120        21 / 120
Số điều kiện cond(Z) sau StandardScaler                     ~2230         2229.88
Số điều kiện ma trận hiệp phương sai cond(Cov)  ~4.97e+06 (2230²)        4.97e+06
```

- **Kết luận đối chiếu:** Số liệu thực tế **khớp hoàn toàn 100%** với toàn bộ thông số ghi trong đề tài.
- **Lưu ý đa cộng tuyến & Mahalanobis:** Số điều kiện của ma trận chuẩn hóa $Z$ là $\text{cond}(Z) = 2229.88$ ($\sigma_{\max}/\sigma_{\min}$), dẫn tới số điều kiện của ma trận hiệp phương sai $\Sigma_Z$ đạt $\text{cond}(\Sigma_Z) = 4.97e+06$ — cần cộng điều chuẩn Tikonov ($\Sigma + \lambda I$) khi nghịch đảo cho khoảng cách Mahalanobis.
