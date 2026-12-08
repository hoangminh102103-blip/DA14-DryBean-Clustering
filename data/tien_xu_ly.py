"""Tiền xử lý dữ liệu chống rò rỉ (Bước B3): Chia phân tầng, Chuẩn hóa Z-score & Tiêm ngoại lai công bằng.

=============================================================================
3 QUY TẮC VÀNG TRONG FILE NÀY (QUY ƯỚC BẮT BUỘC PHẦN II.2 TÀI LIỆU 07b)
=============================================================================
1. CHIA DỮ LIỆU TRƯỚC, CHUẨN HÓA SAU (Chống rò rỉ dữ liệu — Data Leakage):
   - ĐÚNG: Chia 80% Train / 20% Test TRƯỚC -> chỉ học trung bình (`mean`) và độ lệch chuẩn
     (`std`) trên tập Train (`StandardScaler().fit(X_tr)`) -> rồi dùng ĐÚNG hai con số đó
     để biến đổi tập Test (`scaler.transform(X_te)`).
   - SAI: Chuẩn hóa cả 13.611 dòng rồi mới chia -> thông tin của tập Test đã bị lọt vào
     bước tính `mean/std`! (Có bài test chứng minh chống rò rỉ trong `tests/test_tien_xu_ly.py`).

2. TẠI SAO BẮT BUỘC PHẢI CHUẨN HÓA Z-SCORE `z = (x - mean) / std`?
   - Cột `Area` (diện tích) chạy từ 20.420 tới 254.616, trong khi cột `Solidity` chỉ quanh 0,99
     và `ShapeFactor2` chỉ quanh 0,001!
   - Nếu không chuẩn hóa, riêng cột `Area` lớn gấp ~250.000 lần `Solidity`, nên công thức
     khoảng cách Euclid chỉ còn nhìn thấy mỗi `Area` (ARI sụp xuống 0,379!).
   - Sau chuẩn hóa Z-score, mọi cột đều có trung bình = 0 và độ lệch chuẩn = 1 -> đóng góp công bằng.

3. TIÊM NGOẠI LAI CÔNG BẰNG (`tiem_ngoai_lai`):
   - Cố định hạt giống `seed` để chọn ĐÚNG cùng 1% hạt đậu (109 hạt trên tập Train) và ĐÚNG
     cùng hệ số nhân (×8 đến ×12 trên cột `Area`) cho CẢ PAM lẫn K-Means!
   - Luôn tạo bản sao `.copy()` trước khi tiêm để không làm hỏng dữ liệu sạch ban đầu.
=============================================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.cau_hinh import HAT_GIONG as SEED_MAC_DINH

TEN_COT_MAC_DINH = (
    "Area",
    "Perimeter",
    "MajorAxisLength",
    "MinorAxisLength",
    "AspectRation",
    "Eccentricity",
    "ConvexArea",
    "EquivDiameter",
    "Extent",
    "Solidity",
    "roundness",
    "Compactness",
    "ShapeFactor1",
    "ShapeFactor2",
    "ShapeFactor3",
    "ShapeFactor4",
)


def chia_phan_tang(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    ty_le_test: float = 0.2,
    seed: int = SEED_MAC_DINH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chia dữ liệu 80% Train / 20% Test PHÂN TẦNG theo 7 giống đậu TRƯỚC mọi phép biến đổi.

    `stratify=y_arr` đảm bảo tỷ lệ từng giống (đặc biệt giống hiếm `BOMBAY` chỉ chiếm 3,84%)
    được giữ y hệt nhau ở cả tập Train (`10.888` hạt) lẫn tập Test (`2.723` hạt).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    n = len(y_arr)
    if len(X_arr) != n:
        raise ValueError(f"Số dòng của X ({len(X_arr)}) không khớp y ({n}).")

    idx_all = np.arange(n, dtype=np.int64)
    idx_tr, idx_te = train_test_split(
        idx_all,
        test_size=ty_le_test,
        stratify=y_arr,
        random_state=int(seed),
    )
    return (
        X_arr[idx_tr],
        X_arr[idx_te],
        y_arr[idx_tr],
        y_arr[idx_te],
        idx_tr,
        idx_te,
    )


def khop_chuan_hoa(X_tr: pd.DataFrame | np.ndarray) -> StandardScaler:
    """Học trung bình (`mean_`) và độ lệch chuẩn (`scale_`) CHỈ trên tập huấn luyện `X_tr`."""
    X_arr = np.asarray(X_tr, dtype=np.float64)
    return StandardScaler().fit(X_arr)


def ap_chuan_hoa(scaler: StandardScaler, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Áp dụng bộ chuẩn hóa Z-score đã học từ Train lên tập `X` bất kỳ (Train hoặc Test)."""
    X_arr = np.asarray(X, dtype=np.float64)
    return scaler.transform(X_arr)


def chuan_bi(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    seed: int = SEED_MAC_DINH,
    chuan_hoa: bool = True,
    ty_le_test: float = 0.2,
) -> dict[str, Any]:
    """Hàm gộp chuẩn Bước B3: Chia phân tầng 80/20 TRƯỚC, sau đó mới chuẩn hóa Z-score (nếu bật)."""
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = chia_phan_tang(
        X, y, ty_le_test=ty_le_test, seed=seed
    )
    if chuan_hoa:
        scaler = khop_chuan_hoa(X_tr)  # CHỈ nhìn X_tr!
        Z_tr = ap_chuan_hoa(scaler, X_tr)
        Z_te = ap_chuan_hoa(scaler, X_te)
    else:
        scaler = None
        Z_tr = X_tr.copy()
        Z_te = X_te.copy()

    return {
        "X_tr": X_tr,
        "X_te": X_te,
        "y_tr": y_tr,
        "y_te": y_te,
        "scaler": scaler,
        "Z_tr": Z_tr,
        "Z_te": Z_te,
        "idx_tr": idx_tr,
        "idx_te": idx_te,
    }


def lay_mau_con(
    y_tr: pd.Series | np.ndarray,
    n_mau: int = 3000,
    seed: int = SEED_MAC_DINH,
) -> np.ndarray:
    """Lấy mẫu con phân tầng `n_mau` hạt (mặc định 3.000) từ tập Train cho PAM (theo yêu cầu đề DA-14).

    Lý do: PAM cần ma trận khoảng cách n×n; với 13.611 hạt tốn 1,48 GB RAM, còn với n=3.000 chỉ tốn ~69 MB.
    """
    y_arr = np.asarray(y_tr)
    n = len(y_arr)
    if n_mau <= 0:
        raise ValueError("n_mau phải lớn hơn 0.")
    if n_mau >= n:
        return np.arange(n, dtype=np.int64)

    idx_mau, _ = train_test_split(
        np.arange(n, dtype=np.int64),
        train_size=int(n_mau),
        stratify=y_arr,
        random_state=int(seed),
    )
    return idx_mau


def _giai_ma_chi_so_cot(X_tr: pd.DataFrame | np.ndarray, cot: str | int) -> int:
    """Chuyển tên cột (ví dụ `'Area'`) hoặc chỉ số nguyên sang vị trí cột trong mảng NumPy."""
    if isinstance(cot, (int, np.integer)):
        col_idx = int(cot)
        n_cols = X_tr.shape[1]
        if col_idx < 0 or col_idx >= n_cols:
            raise IndexError(f"Chỉ số cột {col_idx} nằm ngoài [0, {n_cols - 1}].")
        return col_idx
    if isinstance(X_tr, pd.DataFrame):
        if cot not in X_tr.columns:
            raise KeyError(f"Không tìm thấy cột '{cot}' trong DataFrame.")
        return int(X_tr.columns.get_loc(cot))
    if cot in TEN_COT_MAC_DINH:
        return TEN_COT_MAC_DINH.index(cot)
    raise KeyError(f"Không biết ánh xạ cột '{cot}' sang chỉ số mảng NumPy.")


def tiem_ngoai_lai(
    X_tr: pd.DataFrame | np.ndarray,
    ty_le: float = 0.01,
    he_so: tuple[float, float] | float = (8.0, 12.0),
    cot: str | int = "Area",
    seed: int = SEED_MAC_DINH,
) -> tuple[pd.DataFrame | np.ndarray, dict[str, Any]]:
    """Tiêm ngoại lai nhân tạo công bằng trên BẢN SAO dữ liệu thô (KHÔNG sửa đè `X_tr`).

    Mặc định theo đề DA-14 bước B7:
    - Chọn ngẫu nhiên cố định theo `seed` đúng `1%` số hạt đậu.
    - Nhân cột kích thước `Area` lên hệ số ngẫu nhiên đều trong `[8.0, 12.0]`.
    - Trả về `(X_moi, info)` ghi rõ danh sách chỉ số `idx`, `he_so` và `seed` để chứng minh
      PAM và K-Means cùng chịu ĐÚNG một đợt tiêm ngoại lai.
    """
    n = len(X_tr)
    so_luong = int(round(ty_le * n))
    if so_luong < 0 or so_luong > n:
        raise ValueError(f"Số lượng điểm tiêm ({so_luong}) không hợp lệ với n={n}.")

    col_idx = _giai_ma_chi_so_cot(X_tr, cot)
    rng = np.random.default_rng(int(seed))
    idx = np.sort(rng.choice(n, size=so_luong, replace=False)).astype(np.int64)

    if isinstance(he_so, (tuple, list, np.ndarray)):
        if len(he_so) != 2:
            raise ValueError("he_so dạng khoảng phải có đúng 2 phần tử (min, max).")
        cac_he_so = rng.uniform(float(he_so[0]), float(he_so[1]), size=so_luong)
    else:
        cac_he_so = np.full(so_luong, float(he_so), dtype=np.float64)

    if isinstance(X_tr, pd.DataFrame):
        X_moi = X_tr.copy(deep=True)
        col_name = X_moi.columns[col_idx]
        X_moi.iloc[idx, col_idx] = X_moi.iloc[idx, col_idx].to_numpy(dtype=np.float64) * cac_he_so
        cot_ten = str(col_name)
    else:
        X_moi = np.array(X_tr, dtype=np.float64, copy=True)
        X_moi[idx, col_idx] = X_moi[idx, col_idx] * cac_he_so
        cot_ten = str(cot)

    info = {
        "idx": idx,
        "he_so": cac_he_so,
        "cot": cot_ten,
        "col_idx": col_idx,
        "seed": int(seed),
    }
    return X_moi, info


def ma_hoa_nhan(y: pd.Series | np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Mã hóa nhãn chuỗi (7 tên giống đậu) sang số nguyên `0..6` theo thứ tự chữ cái."""
    y_arr = np.asarray(y).astype(str)
    ten_lop, y_int = np.unique(y_arr, return_inverse=True)
    return y_int.astype(np.int64), ten_lop.tolist()
