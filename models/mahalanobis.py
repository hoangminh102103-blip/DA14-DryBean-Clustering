"""Hướng mở rộng A (Chiều sâu): Khoảng cách Mahalanobis, Nghịch đảo giả SVD & Số điều kiện.

=============================================================================
HIỂU NHANH KHOẢNG CÁCH MAHALANOBIS TRONG 45 GIÂY
=============================================================================
1. Khoảng cách Mahalanobis là gì?
   Công thức:  d_M(x, y)² = (x - y)ᵀ @ S⁻¹ @ (x - y)
   Trong đó `S` là ma trận hiệp phương sai (covariance) cỡ 16 × 16.
   - Nếu viết phân rã `S⁻¹ = Wᵀ @ W` thì:
         d_M(x, y)² = || W @ (x - y) ||²  =  khoảng cách EUCLID sau khi biến đổi X -> X @ Wᵀ!
   - Phép biến đổi `X_w = X @ Wᵀ` gọi là LÀM TRẮNG (whitening): xoay về các trục riêng của PCA
     RỒI CHIA MỖI TRỤC CHO CĂN BẬC HAI PHƯƠNG SAI (`sqrt(lambda_j)`) để mọi hướng đều có phương sai = 1.

2. Tại sao KHÔNG ĐƯỢC dùng thẳng `np.linalg.inv(S)` trên Dry Bean?
   - Vì có tới 21 cặp cột tương quan > 0,9, ma trận `S` gần như suy biến (số điều kiện
     `cond(S) ≈ 5 × 10⁶`, trị riêng nhỏ nhất chỉ còn `1,75 × 10⁻⁶`).
   - Nghịch đảo trực tiếp sẽ chia cho số gần bằng 0 -> sai số làm tròn bị phóng đại hàng triệu lần!
   - Do đó ta bắt buộc tính **Nghịch đảo giả Moore–Penrose qua SVD** (cắt bỏ các trị kỳ dị nhỏ
     hơn ngưỡng `nguong_cat * s_max`) hoặc **Điều chuẩn Tikhonov** (`S + lambda * I`).

3. Bẫy học thuật cực hay khi bảo vệ: Tại sao Mahalanobis lại TỤT ARI xuống 0,489?
   - PCA cắt cụt GIỮ NGUYÊN độ lớn trị riêng trên các trục chính đầu (PC1, PC2 mang nhiều thông tin
     tách giống nhất).
   - Mahalanobis toàn cục lại dùng `S_total⁻¹ = (S_within + S_between)⁻¹`: chia cho `S_total`
     vô tình BÓP NHỎ khoảng cách liên cụm (`S_between`) trên PC1–PC2 và THỔI PHỒNG các trục phụ
     (PC6–PC8) lên ngang quyền biểu quyết -> làm tròn hóa đám mây dữ liệu và xóa nhòa ranh giới 7 giống!
=============================================================================
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from models.khoang_cach import euclid_theo_khoi
from models.pca import chieu, khop_pca


def nghich_dao_gia_svd(
    S: np.ndarray,
    nguong_cat: float = 1e-6,
    tikonov: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Tính nghịch đảo giả Moore–Penrose (hoặc điều chuẩn Tikhonov) của ma trận hiệp phương sai qua SVD.

    Trả về `(S_inv, W_lam_trang, thong_tin)` thỏa mãn `S_inv = W_lam_trang.T @ W_lam_trang`,
    nhờ đó khoảng cách Mahalanobis chính là khoảng cách Euclid trên không gian đã làm trắng `X @ W.T`.
    """
    S_arr = np.asarray(S, dtype=np.float64)
    # Ép đối xứng hoàn hảo để triệt tiêu sai số số học trước khi SVD
    S_sym = 0.5 * (S_arr + S_arr.T)
    U, s, Vt = np.linalg.svd(S_sym, full_matrices=False)

    s_max = float(s[0]) if len(s) > 0 else 0.0
    nguong_thuc = float(nguong_cat) * s_max if s_max > 0.0 else float(nguong_cat)

    s_inv = np.zeros_like(s)
    if tikonov > 0.0:
        # Chế độ Tikhonov (Ridge): thay 1/s bằng 1/(s + lambda) -> không bao giờ chia cho 0
        giu_mask = s > 0.0
        s_inv[giu_mask] = 1.0 / (s[giu_mask] + float(tikonov))
    else:
        # Chế độ Moore-Penrose cắt cụt: chỉ nghịch đảo các trị kỳ dị lớn hơn ngưỡng cắt
        giu_mask = s > nguong_thuc
        s_inv[giu_mask] = 1.0 / s[giu_mask]

    # S_inv = V @ diag(s_inv) @ U^T
    S_inv = (Vt.T * s_inv[None, :]) @ U.T
    S_inv = 0.5 * (S_inv + S_inv.T)

    # Ma trận làm trắng W = diag(sqrt(s_inv)) @ Vt  =>  W.T @ W = S_inv
    W_lam_trang = np.sqrt(s_inv)[:, None] * Vt  # (p, p)

    info = {
        "tri_ky_di": s,
        "so_chieu_giu": int(np.sum(giu_mask)),
        "so_chieu_cat": int(len(s) - np.sum(giu_mask)),
        "nguong_thuc": nguong_thuc,
        "tikonov": float(tikonov),
        "cond_S": float(np.linalg.cond(S_sym)),
    }
    return S_inv, W_lam_trang, info


def phan_ra_mahalanobis(
    X_tr: np.ndarray,
    nguong_cat: float = 1e-3,
    tikonov: float = 0.0,
) -> dict[str, Any]:
    """Ước lượng ma trận hiệp phương sai CHỈ trên tập huấn luyện `X_tr` và phân rã sang ma trận làm trắng `W`."""
    X_arr = np.asarray(X_tr, dtype=np.float64)
    cov = np.cov(X_arr, rowvar=False)
    S_inv, W, info = nghich_dao_gia_svd(cov, nguong_cat=nguong_cat, tikonov=tikonov)
    return {
        "cov": cov,
        "S_inv": S_inv,
        "W": W,
        **info,
    }


def mahalanobis_theo_khoi(
    A: np.ndarray,
    B: np.ndarray | None,
    W_hoac_S_inv: np.ndarray,
    co_khoi: int = 1024,
    la_ma_tran_nghich_dao: bool = False,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Tính khoảng cách Mahalanobis theo khối bằng cách làm trắng `A @ W.T` rồi gọi `euclid_theo_khoi()`."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = A_arr if B is None else np.asarray(B, dtype=np.float64)
    M = np.asarray(W_hoac_S_inv, dtype=np.float64)

    if la_ma_tran_nghich_dao:
        # Nếu người gọi truyền vào S_inv (thay vì W đã phân rã), tự tách S_inv = W^T W bằng eigh
        eigvals, eigvecs = np.linalg.eigh(0.5 * (M + M.T))
        eigvals = np.maximum(eigvals, 0.0)
        W = np.sqrt(eigvals)[:, None] * eigvecs.T
    else:
        W = M

    # Biến đổi dữ liệu sang không gian làm trắng -> đo khoảng cách Euclid!
    Aw = A_arr @ W.T
    Bw = None if B is None else (B_arr @ W.T)
    yield from euclid_theo_khoi(Aw, Bw, co_khoi=co_khoi, binh_phuong=False)


def ma_tran_mahalanobis(
    X: np.ndarray,
    W_hoac_S_inv: np.ndarray,
    co_khoi: int = 1024,
    la_ma_tran_nghich_dao: bool = False,
) -> np.ndarray:
    """Dựng ma trận khoảng cách Mahalanobis `n × n` từ ma trận làm trắng `W` hoặc nghịch đảo `S_inv`."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    D = np.empty((n, n), dtype=np.float64)
    for i0, i1, khoi in mahalanobis_theo_khoi(
        X_arr,
        None,
        W_hoac_S_inv,
        co_khoi=co_khoi,
        la_ma_tran_nghich_dao=la_ma_tran_nghich_dao,
    ):
        D[i0:i1] = khoi
    np.fill_diagonal(D, 0.0)
    D = 0.5 * (D + D.T)
    np.fill_diagonal(D, 0.0)
    return D


def do_so_dieu_kien_pca(Z_tr: np.ndarray) -> pd.DataFrame:
    """Đo số điều kiện `cond(Cov_d)` theo số chiều PCA giữ lại `d = 1..16`.

    Số điều kiện `cond(Cov_d) = lambda_max / lambda_min`:
    - Nhỏ (< 100): ma trận rất ổn định để nghịch đảo (ví dụ d = 1..7).
    - Vượt ngưỡng `10⁴` (từ d = 12 trở lên trên Dry Bean): nghịch đảo trực tiếp bắt đầu mất ổn định số học!
    """
    Z_arr = np.asarray(Z_tr, dtype=np.float64)
    pca_mh = khop_pca(Z_arr)
    p = Z_arr.shape[1]
    dong = []
    for d in range(1, p + 1):
        Zd = chieu(pca_mh, Z_arr, d)
        cov_d = np.cov(Zd, rowvar=False) if d > 1 else np.array([[float(np.var(Zd, ddof=1))]])
        cond_cov = float(np.linalg.cond(cov_d))
        cond_z = float(np.linalg.cond(Zd))
        s_min = float(pca_mh["phuong_sai"][d - 1])
        s_max = float(pca_mh["phuong_sai"][0])
        dong.append(
            {
                "so_chieu_pca_d": d,
                "phuong_sai_tich_luy": float(np.sum(pca_mh["ty_le"][:d])),
                "phuong_sai_pc_cuoi": s_min,
                "cond_Z_d": cond_z,
                "cond_Cov_d": cond_cov,
                "ty_so_tri_rieng": s_max / max(s_min, 1e-18),
                "bat_on_dinh_tren_1e4": bool(cond_cov > 1e4),
            }
        )
    return pd.DataFrame(dong)


def can_chinh_nhan_hungarian(y_ref: np.ndarray, y_target: np.ndarray) -> np.ndarray:
    """Ánh xạ lại số hiệu cụm 1-1 của `y_target` cho khớp tối đa với `y_ref` bằng thuật toán Hungarian.

    Giải thích: Vì gom cụm đánh số cụm ngẫu nhiên (cụm 0 của phân hoạch A có thể ứng với cụm 4
    của phân hoạch B), ta cần ghép cặp 1-1 tối ưu trước khi đếm % hạt bị xếp khác nhau!
    """
    ua, ia = np.unique(y_ref, return_inverse=True)
    ub, ib = np.unique(y_target, return_inverse=True)
    m = max(len(ua), len(ub))
    bang = np.zeros((m, m), dtype=np.int64)
    np.add.at(bang, (ia, ib), 1)
    # linear_sum_assignment tìm cực tiểu -> truyền `-bang` để tìm tổng trùng khớp CỰC ĐẠI
    r_ind, c_ind = linear_sum_assignment(-bang)
    map_b_to_a = {int(c): int(r) for r, c in zip(r_ind, c_ind)}
    return np.array([map_b_to_a[int(v)] for v in ib], dtype=np.int64)


def so_sanh_ba_phan_hoach(
    nhan_dict: dict[str, np.ndarray],
    ari_fn,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sinh ma trận trùng lặp 3×3 (ARI và % hạt trùng sau canh nhãn Hungarian) giữa 3 lối đo khoảng cách."""
    ten_list = list(nhan_dict.keys())
    m = len(ten_list)
    mat_ari = np.ones((m, m), dtype=np.float64)
    mat_pct = np.ones((m, m), dtype=np.float64)

    for i in range(m):
        for j in range(m):
            if i == j:
                continue
            ni = nhan_dict[ten_list[i]]
            nj = nhan_dict[ten_list[j]]
            mat_ari[i, j] = float(ari_fn(ni, nj))
            nj_aligned = can_chinh_nhan_hungarian(ni, nj)
            mat_pct[i, j] = float(np.mean(ni == nj_aligned))

    df_ari = pd.DataFrame(mat_ari, index=ten_list, columns=ten_list)
    df_pct = pd.DataFrame(mat_pct, index=ten_list, columns=ten_list)
    return df_ari, df_pct
