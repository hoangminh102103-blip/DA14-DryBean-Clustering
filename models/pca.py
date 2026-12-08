"""PCA (Phân tích thành phần chính) tự viết từ đầu qua phân rã SVD bằng NumPy.

=============================================================================
HIỂU NHANH PCA TRONG 30 GIÂY (DÀNH CHO NGƯỜI MỚI BẮT ĐẦU)
=============================================================================
1. Vấn đề gặp phải ở bộ dữ liệu hạt đậu khô (Dry Bean):
   Mỗi hạt đậu có 16 con số đo hình học, nhưng nhiều cột đang kể lại CÙNG MỘT
   THÔNG TIN (ví dụ: Area, ConvexArea, Perimeter, EquivDiameter đều đo độ TO/NHỎ
   của hạt, tương quan tới 0,9999!). Khi đo khoảng cách Euclid trên 16 cột gốc,
   tính chất "to/nhỏ" vô tình bị ĐẾM LẶP 4–5 lần!

2. PCA làm gì?
   Hãy tưởng tượng đám mây 13.611 hạt đậu trong không gian 16 chiều giống như
   một quả dưa chuột dài. PCA chỉ làm 2 việc:
   - Bước A: Dịch tâm quả dưa chuột về đúng gốc tọa độ 0 (trừ trung bình).
   - Bước B: XOAY hệ trục tọa độ mới sao cho:
       + Trục mới 1 (PC1) chạy dọc theo chiều dài nhất (giữ nhiều thông tin / phương sai nhất).
       + Trục mới 2 (PC2) vuông góc với PC1 và giữ nhiều thông tin thứ hai.
       + ... cứ thế tới PC16, mọi trục mới đều ĐỘC LẬP (vuông góc, không còn trùng lặp).
   Sau khi xoay xong, ta chỉ cần giữ lại `d` trục đầu tiên (ví dụ d=7 giữ 99,6%
   thông tin) và bỏ các trục cuối gần như chỉ toàn nhiễu!

3. Tại sao lại dùng hàm `np.linalg.svd` (phân rã giá trị kỳ dị)?
   SVD phân tách ma trận dữ liệu đã trừ trung bình `Zc` (cỡ n × p) thành 3 mảnh:
       Zc = U @ diag(S) @ Vt
   Trong đó:
   - `Vt` (cỡ p × p): MỖI HÀNG là 1 trục thành phần chính mới (vector đơn vị dài = 1).
     Hàng 0 là PC1, hàng 1 là PC2, ..., hàng p-1 là PCp.
   - `S` (cỡ p): Các giá trị kỳ dị (xếp giảm dần). Phương sai dọc theo trục thứ i
     bằng đúng công thức:  phuong_sai[i] = S[i]**2 / (n - 1)
   - Nhớ kỹ khi bảo vệ:
     + Quên trừ trung bình -> trục PC1 bị lệch về phía gốc tọa độ thay vì tâm đám mây!
     + Chiếu xuống `d` chiều -> lấy `d` HÀNG đầu của `Vt`, chuyển vị `.T` thành ma trận
       (p × d), rồi nhân `(X - mean) @ Vt[:d].T` ra tọa độ mới cỡ `(n × d)`.
=============================================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _chuan_hoa_dau_svd(U: np.ndarray, Vt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Cố định dấu (+/-) cho từng trục thành phần chính để kết quả khớp scikit-learn.

    Giải thích cho người mới:
    - Một trục tọa độ hướng sang phải (+v) hay sang trái (-v) đều là CÙNG MỘT ĐƯỜNG THẲNG,
      nên khoảng cách giữa các hạt đậu và kết quả gom cụm KHÔNG BAO GIỜ ĐỔI khi lật dấu.
    - Tuy nhiên các phiên bản NumPy/LAPACK khác nhau có thể trả dấu ngược nhau.
    - Quy ước chuẩn (giống scikit-learn): trên mỗi hàng của `Vt`, tìm phần tử có trị tuyệt đối
      lớn nhất và ép nó mang dấu DƯƠNG (+). Nếu lật dấu hàng `Vt` thì lật cùng dấu cột `U`
      để tích `U @ diag(S) @ Vt` giữ nguyên không đổi.
    """
    # Tìm vị trí cột có giá trị tuyệt đối lớn nhất trên từng hàng (mỗi hàng = 1 trục PC)
    vi_tri_lon_nhat = np.argmax(np.abs(Vt), axis=1)

    # Lấy dấu (+1 hoặc -1) của phần tử lớn nhất trên từng hàng
    dau = np.sign(Vt[np.arange(len(Vt)), vi_tri_lon_nhat])
    dau[dau == 0.0] = 1.0  # Phòng trường hợp đặc biệt phần tử bằng 0

    # Nhân dấu vào từng hàng của Vt và từng cột tương ứng của U
    Vt_moi = Vt * dau[:, None]
    U_moi = U * dau[None, :]
    return U_moi, Vt_moi


def khop_pca(Z_tr: np.ndarray) -> dict[str, Any]:
    """Học (khớp) mô hình PCA qua SVD CHỈ trên tập huấn luyện đã chuẩn hóa `Z_tr`.

    Tham số:
        Z_tr: Mảng 2D cỡ (n_mau, n_dac_trung), đã chuẩn hóa Z-score trên tập Train.

    Trả về dict chứa:
        - `mean`: Vector trung bình từng cột của tập Train (cỡ p).
        - `Vt`: Ma trận các trục thành phần chính (cỡ p × p), MỖI HÀNG là 1 trục PC.
        - `S`: Vector các giá trị kỳ dị (cỡ p, giảm dần).
        - `phuong_sai`: Phương sai giải thích của từng trục PC = S² / (n - 1).
        - `ty_le`: Tỷ lệ % phương sai từng trục (tổng = 1.0).
    """
    Z = np.asarray(Z_tr, dtype=np.float64)
    n, p = Z.shape
    if n < 2:
        raise ValueError("Cần ít nhất 2 mẫu để khớp PCA (vì mẫu số phương sai là n - 1).")

    # -------------------------------------------------------------------------
    # BƯỚC 1: Trừ trung bình của tập huấn luyện (Centering)
    # Dịch tâm đám mây dữ liệu về đúng gốc tọa độ (0, 0, ..., 0).
    # Lưu lại `mean` để lát nữa chiếu tập Test cũng trừ ĐÚNG `mean` của Train!
    # -------------------------------------------------------------------------
    mean = Z.mean(axis=0)
    Zc = Z - mean

    # -------------------------------------------------------------------------
    # BƯỚC 2: Phân rã giá trị kỳ dị (SVD) trên ma trận đã trừ trung bình
    # full_matrices=False giúp tiết kiệm bộ nhớ: U cỡ (n, p), S cỡ (p,), Vt cỡ (p, p)
    # -------------------------------------------------------------------------
    U, S, Vt = np.linalg.svd(Zc, full_matrices=False)

    # -------------------------------------------------------------------------
    # BƯỚC 3: Cố định dấu trục để tái lập ổn định và khớp 100% với scikit-learn
    # -------------------------------------------------------------------------
    _, Vt = _chuan_hoa_dau_svd(U, Vt)

    # -------------------------------------------------------------------------
    # BƯỚC 4: Tính phương sai giải thích của từng trục PC
    # Vì ma trận hiệp phương sai Cov = (Zc^T @ Zc) / (n - 1) có trị riêng = S^2 / (n - 1)
    # -------------------------------------------------------------------------
    phuong_sai = (S ** 2) / (n - 1)
    tong_ps = float(np.sum(phuong_sai))
    ty_le = phuong_sai / tong_ps if tong_ps > 0.0 else np.zeros_like(phuong_sai)

    return {
        "mean": mean,
        "Vt": Vt,
        "S": S,
        "phuong_sai": phuong_sai,
        "ty_le": ty_le,
        "n_mau": int(n),
        "n_dac_trung": int(p),
    }


def chieu(mo_hinh: dict[str, Any], X: np.ndarray, d: int) -> np.ndarray:
    """Chiếu dữ liệu `X` (cỡ m × 16) xuống `d` thành phần chính đầu tiên (cỡ m × d).

    Công thức toán:  Z_d = (X - mean_train) @ Vt[:d].T
    - Trừ đúng `mean` đã học từ tập Train (chống rò rỉ dữ liệu).
    - `Vt[:d]` lấy d HÀNG đầu tiên (cỡ d × 16), chuyển vị `.T` thành (16 × d).
    - Phép nhân ma trận `@` tính tích vô hướng của mỗi hạt đậu với từng trục PC1..PCd.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"Số chiều d={d} phải nằm trong [1, {len(Vt)}].")
    return (X_arr - mo_hinh["mean"]) @ Vt[:d].T


def dung_nguoc(mo_hinh: dict[str, Any], Zd: np.ndarray, d: int) -> np.ndarray:
    """Dựng ngược (tái tạo xấp xỉ) dữ liệu từ không gian `d` chiều về lại 16 chiều gốc.

    Công thức toán:  X_hat = Z_d @ Vt[:d] + mean_train
    - Vì `Vt` là ma trận trực giao (`Vt @ Vt.T = I`), phép nghịch đảo của phép chiếu
      chính là nhân lại với `Vt[:d]` rồi cộng trả `mean_train`!
    - Độ chênh giữa `X` gốc và `X_hat` (MSE dựng ngược) cho biết ta đã đánh rơi bao nhiêu
      thông tin khi nén từ 16 chiều xuống `d` chiều (hiển thị trên Màn hình 4).
    """
    Zd_arr = np.asarray(Zd, dtype=np.float64)
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"Số chiều d={d} phải nằm trong [1, {len(Vt)}].")
    return Zd_arr @ Vt[:d] + mo_hinh["mean"]


def phuong_sai_tich_luy(mo_hinh: dict[str, Any]) -> np.ndarray:
    """Tính đường phương sai giải thích tích lũy (cộng dồn từ PC1 tới PC16, trong [0, 1]).

    Ví dụ trên Dry Bean:
    - PC1 giữ ~55,5%
    - PC1+PC2 giữ ~81,9% (>= 80% tại d=2)
    - PC1..PC4 giữ ~95,0% (>= 95% tại d=4)
    - PC1..PC7 giữ ~99,6% (>= 99% tại d=7)
    """
    return np.cumsum(mo_hinh["ty_le"])


def k_giu(mo_hinh: dict[str, Any], nguong: float) -> int:
    """Tìm số thành phần chính tối thiểu `d` để giữ lại ít nhất `nguong` phương sai.

    Ví dụ: `k_giu(pca_mh, 0.95)` -> 4 (giữ >= 95% phương sai),
           `k_giu(pca_mh, 0.99)` -> 7 (giữ >= 99% phương sai).
    """
    # Cho phép truyền cả 0.95 lẫn 95 đều hiểu đúng
    thr = float(nguong) / 100.0 if float(nguong) > 1.0 else float(nguong)
    if thr <= 0.0:
        return 1
    if thr > 1.0:
        thr = 1.0
    tich_luy = phuong_sai_tich_luy(mo_hinh)
    # `searchsorted(..., side='left')` tìm chỉ số đầu tiên có tich_luy[idx] >= thr
    idx = int(np.searchsorted(tich_luy, thr, side="left"))
    return min(idx + 1, len(tich_luy))
