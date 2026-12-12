"""Khoảng cách Euclid theo khối (tiết kiệm RAM), Hệ số bóng Silhouette tự viết & Đo bộ nhớ."""

from __future__ import annotations

import gc
import os
from pathlib import Path
from typing import Iterator, Sequence

import numpy as np
import pandas as pd
import psutil

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MEMORY_CSV = ROOT_DIR / "results" / "bang" / "bo_nho_ma_tran.csv"


def euclid_theo_khoi(
    A: np.ndarray,
    B: np.ndarray | None = None,
    co_khoi: int = 1024,
    binh_phuong: bool = False,
) -> Iterator[tuple[int, int, np.ndarray]]:
    """Tính khoảng cách Euclid theo từng khối dòng để tránh ngốn RAM cùng lúc."""
    A_arr = np.asarray(A, dtype=np.float64)
    B_arr = A_arr if B is None else np.asarray(B, dtype=np.float64)
    if len(B_arr) > 2000:
        # Khối lớn: dùng nhân ma trận (a^2 + b^2 - 2a.b) dịch về tâm để nhanh và nhẹ RAM
        mu = B_arr.mean(axis=0)
        Ac = A_arr - mu
        Bc = B_arr - mu
        a2 = np.sum(Ac * Ac, axis=1)
        b2 = a2 if B is None else np.sum(Bc * Bc, axis=1)
        buoc = max(64, int(co_khoi))
        for i0 in range(0, len(Ac), buoc):
            i1 = min(i0 + buoc, len(Ac))
            d2 = np.maximum(a2[i0:i1, None] + b2[None, :] - 2.0 * (Ac[i0:i1] @ Bc.T), 0.0)
            yield i0, i1, (d2 if binh_phuong else np.sqrt(d2))
        return

    buoc = max(16, min(int(co_khoi), 2_000_000 // max(len(B_arr) * max(A_arr.shape[1], 1), 1)))
    for i0 in range(0, len(A_arr), buoc):
        i1 = min(i0 + buoc, len(A_arr))
        diff = A_arr[i0:i1, None, :] - B_arr[None, :, :]
        d2 = np.sum(diff * diff, axis=2)
        yield i0, i1, (d2 if binh_phuong else np.sqrt(d2))


def ma_tran_khoang_cach(
    X: np.ndarray,
    co_khoi: int = 1024,
    max_n: int | None = 6000,
) -> np.ndarray:
    """Dựng ma trận khoảng cách n x n (có chặn ngưỡng RAM an toàn `max_n`)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    if max_n is not None and n > max_n:
        raise MemoryError(f"Ma trận {n}x{n} tốn ~{n*n*8/1e9:.2f} GB, vượt giới hạn max_n={max_n}.")

    D = np.empty((n, n), dtype=np.float64)
    # Chia khối theo chiều đủ nhỏ sao cho mảng 3D (m, n, p) vẫn nhẹ RAM
    buoc = max(64, min(int(co_khoi), max(1, 4_000_000 // max(n * X_arr.shape[1], 1))))
    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=buoc):
        D[i0:i1] = khoi
    np.fill_diagonal(D, 0.0)
    return 0.5 * (D + D.T)


def gan_gan_nhat(
    X: np.ndarray,
    tam: np.ndarray,
    co_khoi: int = 2048,
) -> tuple[np.ndarray, np.ndarray]:
    """Gán mỗi điểm trong `X` vào tâm gần nhất trong `tam`."""
    X_arr = np.asarray(X, dtype=np.float64)
    tam_arr = np.asarray(tam, dtype=np.float64)
    n = len(X_arr)
    nhan = np.empty(n, dtype=np.int64)
    d_min = np.empty(n, dtype=np.float64)

    for i0, i1, khoi_d2 in euclid_theo_khoi(X_arr, tam_arr, co_khoi=co_khoi, binh_phuong=True):
        chi_so = np.argmin(khoi_d2, axis=1)
        nhan[i0:i1] = chi_so
        d_min[i0:i1] = np.sqrt(np.maximum(khoi_d2[np.arange(i1 - i0), chi_so], 0.0))
    return nhan, d_min


def _chuan_bi_sil(nh: np.ndarray):
    """Chuẩn bị chỉ số cụm và ma trận one-hot phục vụ tính Silhouette."""
    _, inv = np.unique(np.asarray(nh), return_inverse=True)
    k = int(inv.max()) + 1 if len(inv) > 0 else 0
    counts = np.bincount(inv, minlength=max(k, 1)).astype(np.float64)
    one_hot = np.eye(k, dtype=np.float64)[inv] if k >= 2 else None
    return inv, k, counts, one_hot, np.zeros(len(inv), dtype=np.float64)


def _cap_nhat_sil_khoi(khoi: np.ndarray, meta_item, i0: int, i1: int, hang: np.ndarray) -> None:
    """Cộng dồn giá trị Silhouette cho một khối dòng từ ma trận khoảng cách `khoi`."""
    inv, k, counts, one_hot, s_i = meta_item
    if k < 2 or one_hot is None:
        return
    m = i1 - i0
    tong_cum = khoi @ one_hot
    g = inv[i0:i1]
    so_cung = counts[g]
    a = np.zeros(m, dtype=np.float64)
    nhieu_1 = so_cung > 1.0
    a[nhieu_1] = tong_cum[hang[nhieu_1], g[nhieu_1]] / (so_cung[nhieu_1] - 1.0)

    tb_khac = tong_cum / counts[None, :]
    tb_khac[hang, g] = np.inf
    b = np.min(tb_khac, axis=1)

    mau = np.maximum(a, b)
    hop_le = nhieu_1 & (mau > 0.0)
    s_i[i0:i1][hop_le] = (b[hop_le] - a[hop_le]) / mau[hop_le]


def silhouette_theo_khoi(
    X: np.ndarray,
    nhan: np.ndarray,
    co_khoi: int = 256,
) -> tuple[np.ndarray, float]:
    """Hệ số bóng (Silhouette) tự viết bằng NumPy trên đúng không gian `X`."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    item = _chuan_bi_sil(nhan)
    if item[1] < 2 or n < 2:
        return item[4], 0.0

    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=co_khoi):
        _cap_nhat_sil_khoi(khoi, item, i0, i1, np.arange(i1 - i0))
    return item[4], float(np.mean(item[4]))


def silhouette_nhieu_phan_hoach(
    X: np.ndarray,
    ds_nhan: Sequence[np.ndarray],
    co_khoi: int = 256,
) -> list[float]:
    """Tính Silhouette cho nhiều cách chia cụm trên cùng `X` chỉ trong 1 lượt quét khoảng cách."""
    X_arr = np.asarray(X, dtype=np.float64)
    ds_arr = [np.asarray(nh) for nh in ds_nhan]
    if len(X_arr) < 2 or not ds_arr:
        return [0.0] * len(ds_arr)

    meta = [_chuan_bi_sil(nh) for nh in ds_arr]
    for i0, i1, khoi in euclid_theo_khoi(X_arr, None, co_khoi=co_khoi):
        hang = np.arange(i1 - i0)
        for item in meta:
            _cap_nhat_sil_khoi(khoi, item, i0, i1, hang)
    return [float(np.mean(item[4])) if item[1] >= 2 else 0.0 for item in meta]


def do_bo_nho(
    cac_n: Sequence[int] = (1000, 2000, 3000, 5000),
    d: int = 16,
    duong_dan_luu: Path | str | None = DEFAULT_MEMORY_CSV,
) -> pd.DataFrame:
    """Đo RAM RSS thực tế khi dựng ma trận khoảng cách n x n (căn cứ chọn n=3.000)."""
    from experiments.cau_hinh import HAT_GIONG

    proc = psutil.Process(os.getpid())
    rng = np.random.default_rng(HAT_GIONG)
    ket_qua = []

    for n in cac_n:
        n_int = int(n)
        X_tmp = rng.normal(size=(n_int, d))
        gc.collect()
        rss_truoc = proc.memory_info().rss
        D = ma_tran_khoang_cach(X_tmp, max_n=None)
        _ = float(D[0, 0] + D[-1, -1])
        rss_sau = proc.memory_info().rss
        ram_trong = psutil.virtual_memory().available
        byte_lt = n_int * n_int * 8

        ket_qua.append({
            "n": n_int,
            "byte_ly_thuyet": byte_lt,
            "mb_ly_thuyet": round(byte_lt / (1024 ** 2), 2),
            "rss_do_duoc": max(rss_sau - rss_truoc, 0),
            "mb_rss_do_duoc": round(max(rss_sau - rss_truoc, 0) / (1024 ** 2), 2),
            "rss_tong_tien_trinh": rss_sau,
            "ram_con_trong": ram_trong,
            "gb_ram_con_trong": round(ram_trong / (1024 ** 3), 2),
        })
        del D, X_tmp
        gc.collect()

    df = pd.DataFrame(ket_qua)
    if duong_dan_luu is not None:
        out_path = Path(duong_dan_luu)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return df


if __name__ == "__main__":
    X_mau = np.vstack([np.zeros((6, 4)), np.full((6, 4), 5.0)])
    D_mau = ma_tran_khoang_cach(X_mau)
    _, sil = silhouette_theo_khoi(X_mau, np.array([0] * 6 + [1] * 6))
    print(f"[OK] models/khoang_cach.py: D={D_mau.shape}, Silhouette mẫu={sil:.4f}")
