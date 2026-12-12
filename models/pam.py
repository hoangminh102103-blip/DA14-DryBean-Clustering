"""Thuật toán gom cụm K-Medoids (PAM: pha BUILD + pha SWAP) tự viết bằng NumPy."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import numpy as np

from data.tien_xu_ly import lay_mau_con
from models.khoang_cach import gan_gan_nhat, ma_tran_khoang_cach


def chi_phi(D: np.ndarray, medoid: list[int] | np.ndarray) -> float:
    """Tổng khoảng cách từ mọi hạt đậu tới medoid gần nhất."""
    return float(D[:, medoid].min(axis=1).sum())


def build(D: np.ndarray, k: int) -> list[int]:
    """PHA 1 (BUILD): Chọn dần `k` hạt làm medoid sao cho mỗi bước giảm tổng chi phí nhiều nhất."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = len(D_arr)
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    # Medoid đầu tiên: hạt nằm chính giữa nhất (tổng khoảng cách tới mọi hạt kia nhỏ nhất)
    m0 = int(np.argmin(D_arr.sum(axis=1)))
    medoids = [m0]
    d_gan_nhat = D_arr[:, m0].copy()

    for _ in range(1, k):
        # Lợi ích nếu thêm từng hạt ứng viên vào tập medoid (chia khối 512 cột để nhẹ RAM & khớp cache L3)
        do_loi = np.empty(n, dtype=np.float64)
        for h0 in range(0, n, 512):
            h1 = min(h0 + 512, n)
            do_loi[h0:h1] = np.maximum(d_gan_nhat[:, None] - D_arr[:, h0:h1], 0.0).sum(axis=0)
        do_loi[medoids] = -np.inf
        chon = int(np.argmax(do_loi))
        medoids.append(chon)
        d_gan_nhat = np.minimum(d_gan_nhat, D_arr[:, chon])

    return medoids


def swap_tho(
    D: np.ndarray,
    medoid: list[int] | np.ndarray,
    max_iter: int = 500,
) -> tuple[list[int], float, list[float]]:
    """PHA 2 (SWAP) bản đơn giản nhất: thử đổi từng cặp (medoid, điểm thường), nhận khi chi phí giảm."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = len(D_arr)
    hien_tai = list(map(int, medoid))
    chi_phi_ht = chi_phi(D_arr, hien_tai)
    lich_su = [chi_phi_ht]

    for _ in range(int(max_iter)):
        medoid_set = set(hien_tai)
        best_cost = chi_phi_ht - 1e-12
        best_swap: tuple[int, int] | None = None

        for r in range(len(hien_tai)):
            for h in range(n):
                if h in medoid_set:
                    continue
                thu = list(hien_tai)
                thu[r] = h
                c_moi = chi_phi(D_arr, thu)
                if c_moi < best_cost:
                    best_cost = c_moi
                    best_swap = (r, h)

        if best_swap is None:
            break
        r_chon, h_chon = best_swap
        hien_tai[r_chon] = h_chon
        chi_phi_ht = best_cost
        lich_su.append(chi_phi_ht)

    return hien_tai, chi_phi_ht, lich_su


def swap(
    D: np.ndarray,
    medoid: list[int] | np.ndarray,
    max_iter: int = 500,
) -> tuple[list[int], float, list[float]]:
    """PHA 2 (SWAP): Thử đổi từng medoid `r` với hạt thường `h` (cách tính gọn khớp `swap_tho`)."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = len(D_arr)
    hien_tai = list(map(int, medoid))
    k = len(hien_tai)
    chi_phi_ht = chi_phi(D_arr, hien_tai)
    lich_su = [chi_phi_ht]

    if k == 1:
        tong_cot = D_arr.sum(axis=0).copy()
        tong_cot[hien_tai[0]] = np.inf
        h_chon = int(np.argmin(tong_cot))
        if tong_cot[h_chon] < chi_phi_ht - 1e-12:
            hien_tai = [h_chon]
            chi_phi_ht = float(tong_cot[h_chon])
            lich_su.append(chi_phi_ht)
        return hien_tai, chi_phi_ht, lich_su

    for _ in range(int(max_iter)):
        # Lưu medoid gần nhất (c1, d1) và gần thứ nhì (d2) cho mỗi điểm
        D_m = D_arr[:, hien_tai]
        thu_tu = np.argsort(D_m, axis=1)
        c1 = thu_tu[:, 0]
        d1 = D_m[np.arange(n), c1]
        d2 = D_m[np.arange(n), thu_tu[:, 1]]

        best_cost = chi_phi_ht - 1e-12
        best_swap: tuple[int, int] | None = None

        # Tính lợi ích thêm h vào d1 một lần duy nhất cho cả vòng lặp (chia khối 512 cột để nhẹ RAM)
        gain_all = np.empty(n, dtype=np.float64)
        for h0 in range(0, n, 512):
            h1 = min(h0 + 512, n)
            gain_all[h0:h1] = np.maximum(d1[:, None] - D_arr[:, h0:h1], 0.0).sum(axis=0)

        # Khi tạm bỏ medoid r, chỉ cần tính lại trên nhóm điểm I_r từng thuộc cụm r
        for r in range(k):
            I_r = np.flatnonzero(c1 == r)
            tong_cot = np.empty(n, dtype=np.float64)
            d1_Ir_sum = float(d1[I_r].sum())
            d1_Ir = d1[I_r, None]
            d2_Ir = d2[I_r, None]
            for h0 in range(0, n, 512):
                h1 = min(h0 + 512, n)
                D_block = D_arr[I_r, h0:h1]
                gain_Ir = np.maximum(d1_Ir - D_block, 0.0).sum(axis=0)
                loss_Ir = np.minimum(d2_Ir, D_block).sum(axis=0)
                tong_cot[h0:h1] = chi_phi_ht - d1_Ir_sum - (gain_all[h0:h1] - gain_Ir) + loss_Ir
            tong_cot[hien_tai] = np.inf

            h_min = int(np.argmin(tong_cot))
            if tong_cot[h_min] < best_cost:
                best_cost = float(tong_cot[h_min])
                best_swap = (r, h_min)

        if best_swap is None:
            break
        r_chon, h_chon = best_swap
        medoid_cu = hien_tai[r_chon]
        hien_tai[r_chon] = h_chon
        chi_phi_moi = chi_phi(D_arr, hien_tai)
        if chi_phi_moi >= chi_phi_ht - 1e-12:
            hien_tai[r_chon] = medoid_cu
            break
        chi_phi_ht = chi_phi_moi
        lich_su.append(chi_phi_ht)

    return hien_tai, chi_phi_ht, lich_su


def pam(
    D: np.ndarray,
    k: int,
    init: list[int] | np.ndarray | None = None,
    max_iter: int = 500,
) -> dict[str, Any]:
    """Chạy đầy đủ PAM: BUILD khởi tạo -> SWAP tinh chỉnh -> gán cụm."""
    D_arr = np.asarray(D, dtype=np.float64)
    medoids_0 = build(D_arr, k) if init is None else list(map(int, init))
    medoids, chi_phi_cuoi, lich_su = swap(D_arr, medoids_0, max_iter=max_iter)
    nhan = np.argmin(D_arr[:, medoids], axis=1).astype(np.int64)
    return {
        "medoid": medoids,
        "nhan": nhan,
        "chi_phi": float(chi_phi_cuoi),
        "lich_su_chi_phi": lich_su,
        "n_swap": len(lich_su) - 1,
    }


def gan_medoid(X: np.ndarray, X_medoid: np.ndarray, co_khoi: int = 2048) -> np.ndarray:
    """Gán các hạt bên ngoài mẫu con về medoid gần nhất."""
    nhan, _ = gan_gan_nhat(X, X_medoid, co_khoi=co_khoi)
    return nhan


def clara(
    X: np.ndarray,
    k: int,
    n_mau: int = 3000,
    so_lan: int = 5,
    seed: int = 0,
    y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Biến thể CLARA: chạy PAM trên nhiều mẫu con rồi giữ bộ medoid tốt nhất trên toàn tập."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    rng = np.random.default_rng(int(seed))
    best: dict[str, Any] | None = None

    for lan in range(int(so_lan)):
        if y is not None:
            idx_sub = lay_mau_con(y, n_mau=min(n_mau, n), seed=int(seed) + lan)
        else:
            idx_sub = np.sort(rng.choice(n, size=min(n_mau, n), replace=False)).astype(np.int64)

        res_sub = pam(ma_tran_khoang_cach(X_arr[idx_sub]), k)
        med_goc = idx_sub[res_sub["medoid"]].tolist()
        nhan_all, d_all = gan_gan_nhat(X_arr, X_arr[med_goc])
        chi_phi_all = float(np.sum(d_all))
        if best is None or chi_phi_all < best["chi_phi"]:
            best = {
                "medoid": med_goc,
                "nhan": nhan_all,
                "chi_phi": chi_phi_all,
                "lich_su_chi_phi": res_sub["lich_su_chi_phi"],
                "n_swap": res_sub["n_swap"],
            }

    assert best is not None
    return best


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_mau = np.vstack([rng.normal(0.0, 0.4, (10, 3)), rng.normal(5.0, 0.4, (10, 3))])
    kq = pam(ma_tran_khoang_cach(X_mau), k=2)
    print(f"[OK] models/pam.py: medoids={kq['medoid']}, chi phí={kq['chi_phi']:.4f}, SWAP={kq['n_swap']} bước")
