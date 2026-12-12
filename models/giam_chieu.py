"""PCA tự viết từ đầu qua SVD bằng NumPy (đúng cấu trúc models/giam_chieu.py theo 07b)."""

from __future__ import annotations

from typing import Any

import numpy as np


def _chuan_hoa_dau(Vt: np.ndarray) -> np.ndarray:
    """Cố định dấu trục thành phần chính sao cho phần tử lớn nhất mỗi hàng mang dấu dương."""
    idx_max = np.argmax(np.abs(Vt), axis=1)
    dau = np.sign(Vt[np.arange(len(Vt)), idx_max])
    dau[dau == 0.0] = 1.0
    return Vt * dau[:, None]


def khop_pca(Z_tr: np.ndarray) -> dict[str, Any]:
    """Khớp PCA qua 4 bước: trừ trung bình -> SVD -> chuẩn hóa dấu -> tính phương sai."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    n, p = Z.shape
    mean = Z.mean(axis=0)
    Zc = Z - mean
    _, S, Vt = np.linalg.svd(Zc, full_matrices=False)
    Vt = _chuan_hoa_dau(Vt)

    phuong_sai = (S ** 2) / (n - 1)
    tong_ps = float(np.sum(phuong_sai))
    ty_le = phuong_sai / tong_ps if tong_ps > 0 else np.zeros_like(phuong_sai)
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
    """Chiếu dữ liệu `X` xuống `d` thành phần chính đầu tiên."""
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"d={d} phải nằm trong [1, {len(Vt)}].")
    return (np.asarray(X, dtype=np.float64) - mo_hinh["mean"]) @ Vt[:d].T


def dung_nguoc(mo_hinh: dict[str, Any], Zd: np.ndarray, d: int) -> np.ndarray:
    """Dựng ngược dữ liệu từ `d` chiều về lại không gian ban đầu."""
    Vt = mo_hinh["Vt"]
    if d < 1 or d > len(Vt):
        raise ValueError(f"d={d} phải nằm trong [1, {len(Vt)}].")
    return np.asarray(Zd, dtype=np.float64) @ Vt[:d] + mo_hinh["mean"]


def phuong_sai_tich_luy(mo_hinh: dict[str, Any]) -> np.ndarray:
    """Tính phương sai giải thích cộng dồn từ PC1 đến PC cuối."""
    return np.cumsum(mo_hinh["ty_le"])


def k_giu(mo_hinh: dict[str, Any], nguong: float) -> int:
    """Tìm số thành phần chính ít nhất cần giữ để đạt ngưỡng phương sai (ví dụ 0.95)."""
    thr = float(nguong) / 100.0 if float(nguong) > 1.0 else float(nguong)
    tich_luy = phuong_sai_tich_luy(mo_hinh)
    idx = int(np.searchsorted(tich_luy, min(max(thr, 0.0), 1.0), side="left"))
    return min(idx + 1, len(tich_luy))


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    Z_mau = rng.normal(size=(40, 6))
    Z_mau[:, 1] = Z_mau[:, 0] * 0.98 + rng.normal(scale=0.05, size=40)
    mh = khop_pca(Z_mau)
    k95 = k_giu(mh, 0.95)
    Z_rec = dung_nguoc(mh, chieu(mh, Z_mau, k95), k95)
    print(f"[OK] models/giam_chieu.py: giữ 95% phương sai cần d={k95}/6, MSE={np.mean((Z_mau-Z_rec)**2):.5f}")
