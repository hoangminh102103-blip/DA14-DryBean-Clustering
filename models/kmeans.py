"""Thuật toán gom cụm K-Means với khởi tạo K-Means++ tự viết từ đầu bằng NumPy."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import numpy as np

from models.khoang_cach import gan_gan_nhat


def kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Khởi tạo `k` tâm ban đầu theo xác suất tỷ lệ với bình phương khoảng cách D²."""
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    tam = np.empty((k, d), dtype=np.float64)

    # Tâm đầu tiên chọn ngẫu nhiên
    tam[0] = X_arr[int(rng.integers(0, n))]
    d2_min = np.sum((X_arr - tam[0]) ** 2, axis=1)

    # Các tâm tiếp theo chọn ngẫu nhiên nhưng ưu tiên điểm nằm xa các tâm cũ
    for c in range(1, k):
        tong = float(np.sum(d2_min))
        if tong <= 0.0:
            idx = int(rng.integers(0, n))
        else:
            xac_suat = d2_min / tong
            idx = int(rng.choice(n, p=xac_suat))
        tam[c] = X_arr[idx]
        d2_min = np.minimum(d2_min, np.sum((X_arr - tam[c]) ** 2, axis=1))
    return tam


def _cap_nhat_tam(
    X: np.ndarray, nhan: np.ndarray, k: int, tam_cu: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """Tính tâm mới của mỗi cụm bằng trung bình cộng; nếu cụm rỗng thì chọn điểm xa nhất."""
    counts = np.bincount(nhan, minlength=k)
    tam_moi = np.zeros((k, X.shape[1]), dtype=np.float64)
    np.add.at(tam_moi, nhan, X)
    hop_le = counts > 0
    tam_moi[hop_le] /= counts[hop_le, None]
    cum_rong = np.flatnonzero(~hop_le)

    if len(cum_rong) > 0:
        xa_nhat = np.argsort(np.sum((X - tam_cu[nhan]) ** 2, axis=1))[::-1]
        for j, c in enumerate(cum_rong):
            idx = int(xa_nhat[j]) if j < len(xa_nhat) else int(rng.integers(0, len(X)))
            tam_moi[c] = X[idx]
    return tam_moi


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 0,
    init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Chạy K-Means++ (Lloyd) tự viết `n_init` lần và giữ kết quả có tổng SSE nhỏ nhất."""
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    rng = np.random.default_rng(int(seed))
    tol_eff = float(tol) * max(float(np.mean(np.var(X_arr, axis=0))), 1e-12)
    mu = X_arr.mean(axis=0)
    Xc = X_arr - mu
    x2 = np.sum(Xc * Xc, axis=1)[:, None]
    so_lan = 1 if init is not None else max(1, int(n_init))
    best: dict[str, Any] | None = None

    for lan in range(so_lan):
        tam = np.array(init, dtype=np.float64, copy=True) if (init is not None and lan == 0) else kmeanspp(X_arr, k, rng)
        nhan_cu = None
        lich_su_sse: list[float] = []
        n_iter = 0

        for it in range(1, int(max_iter) + 1):
            tam_c = tam - mu
            d2 = np.maximum(x2 + np.sum(tam_c * tam_c, axis=1)[None, :] - 2.0 * (Xc @ tam_c.T), 0.0)
            nhan = np.argmin(d2, axis=1)
            lich_su_sse.append(float(np.sum(d2[np.arange(n), nhan])))
            n_iter = it
            if nhan_cu is not None and np.array_equal(nhan, nhan_cu):
                break
            tam_moi = _cap_nhat_tam(X_arr, nhan, k, tam, rng)
            dich = float(np.sum((tam_moi - tam) ** 2))
            tam, nhan_cu = tam_moi, nhan
            if dich <= tol_eff:
                break

        nhan_cuoi, d_cuoi = gan_gan_nhat(X_arr, tam)
        sse_cuoi = float(np.sum(d_cuoi ** 2))
        if best is None or sse_cuoi < best["sse"]:
            best = {"tam": tam, "nhan": nhan_cuoi, "sse": sse_cuoi, "n_iter": n_iter, "lich_su_sse": lich_su_sse}

    assert best is not None
    return best


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_mau = np.vstack([rng.normal(0.0, 0.4, (20, 3)), rng.normal(5.0, 0.4, (20, 3))])
    kq = kmeans(X_mau, k=2, n_init=3, seed=0)
    print(f"[OK] models/kmeans.py: 2 cụm sau {kq['n_iter']} vòng, SSE={kq['sse']:.4f}")
