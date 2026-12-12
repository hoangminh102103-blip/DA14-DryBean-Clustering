"""Hướng mở rộng B: Gom cụm phân cấp Ward, cắt cây, Cophenetic & vẽ cây Dendrogram bằng NumPy."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import matplotlib.pyplot as plt
import numpy as np

from models.khoang_cach import silhouette_theo_khoi


def ward(X: np.ndarray) -> np.ndarray:
    """Thuật toán gom cụm phân cấp Ward tự viết bằng NumPy (thuật toán chuỗi láng giềng gần nhất).

    Ý tưởng dễ hiểu:
    - Ban đầu mỗi điểm là 1 cụm riêng cỡ 1.
    - Khoảng cách Ward giữa hai cụm A và B đo mức tăng tổng bình phương sai số nếu gộp chung A và B:
          d_Ward(A, B) = sqrt( 2 * n_A * n_B / (n_A + n_B) ) * || tam_A - tam_B ||
    - Dùng chuỗi láng giềng gần nhất: đi theo bạn gần nhất cho tới khi gặp 2 cụm "tương hỗ gần nhất"
      thì gộp thành cụm cha mới, lặp đúng n - 1 bước cho tới khi chỉ còn 1 cây chung.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n, p = X_arr.shape
    if n < 2:
        return np.empty((0, 4), dtype=np.float64)

    # Lưu tâm cụm và số điểm cho cả n lá ban đầu lẫn n - 1 nút gộp
    mu = np.zeros((2 * n - 1, p), dtype=np.float64)
    mu[:n] = X_arr
    cnt = np.zeros(2 * n - 1, dtype=np.int64)
    cnt[:n] = 1

    alive = np.zeros(2 * n - 1, dtype=bool)
    alive[:n] = True
    merges: list[tuple[int, int, float, int]] = []
    chain: list[int] = [0]

    for step in range(n - 1):
        new_id = n + step
        while True:
            if not chain:
                chain.append(int(np.flatnonzero(alive)[0]))
            u = chain[-1]
            prev = chain[-2] if len(chain) >= 2 else -1

            # Tính khoảng cách Ward từ cụm u tới mọi cụm đang hoạt động còn lại
            alive[u] = False
            others = np.flatnonzero(alive)
            alive[u] = True
            n_u = float(cnt[u])
            n_o = cnt[others].astype(np.float64)
            d2 = np.sum((mu[others] - mu[u]) ** 2, axis=1)
            d_ward = np.sqrt((2.0 * n_u * n_o / (n_u + n_o)) * d2)

            j_min = int(np.argmin(d_ward))
            min_d = float(d_ward[j_min])
            v = int(others[j_min])

            # Nếu nút trước đó trong chuỗi cũng bằng khoảng cách nhỏ nhất -> hợp nhất cặp tương hỗ (u, prev)
            if prev != -1:
                idx_prev = np.where(others == prev)[0]
                if len(idx_prev) > 0 and d_ward[idx_prev[0]] <= min_d + 1e-12:
                    v = prev
                    min_d = float(d_ward[idx_prev[0]])

            if v == prev:
                chain.pop()
                chain.pop()
                a, b = (u, v) if u < v else (v, u)
                sz = int(cnt[a] + cnt[b])
                cnt[new_id] = sz
                mu[new_id] = (cnt[a] * mu[a] + cnt[b] * mu[b]) / float(sz)
                alive[a] = False
                alive[b] = False
                alive[new_id] = True
                merges.append((a, b, min_d, sz))
                break
            else:
                chain.append(v)

    # Sắp xếp lại thứ tự gộp theo chiều cao tăng dần và cập nhật ID nút cha (giữ đúng chuẩn SciPy)
    thu_tu = sorted(range(n - 1), key=lambda idx: (round(merges[idx][2], 12), idx))
    map_id = {i: i for i in range(n)}
    for moi, cu in enumerate(thu_tu):
        map_id[n + cu] = n + moi

    Z = np.empty((n - 1, 4), dtype=np.float64)
    for moi, cu in enumerate(thu_tu):
        c1, c2, h, sz = merges[cu]
        mc1, mc2 = map_id[c1], map_id[c2]
        Z[moi] = [min(mc1, mc2), max(mc1, mc2), h, sz]
    return Z


def cat_cay(Z: np.ndarray, k: int) -> np.ndarray:
    """Cắt cây phân cấp `Z` thành đúng `k` cụm (nhãn 0 .. k-1)."""
    n = len(Z) + 1
    if k < 1 or k > n:
        raise ValueError(f"k={k} phải nằm trong [1, {n}].")

    cum: dict[int, list[int]] = {i: [i] for i in range(n)}
    for step in range(n - int(k)):
        c1, c2 = int(Z[step, 0]), int(Z[step, 1])
        cum[n + step] = cum.pop(c1) + cum.pop(c2)

    nhan = np.empty(n, dtype=np.int64)
    for id_cum, thanh_vien in enumerate(cum.values()):
        nhan[thanh_vien] = id_cum
    return nhan


def cophenetic(X: np.ndarray, Z: np.ndarray) -> float:
    """Tính hệ số tương quan cophenetic tự viết (mức độ cây giữ nguyên khoảng cách gốc)."""
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    if n < 3:
        return 1.0

    # Khoảng cách Euclid từng cặp (n <= 3000) và chiều cao hợp nhất tương ứng trên cây Z
    d_goc = []
    d_cay = []

    D_coph = np.zeros((n, n), dtype=np.float64)
    cum: dict[int, np.ndarray] = {i: np.array([i], dtype=np.int64) for i in range(n)}
    for step, row in enumerate(Z):
        m1 = cum.pop(int(row[0]))
        m2 = cum.pop(int(row[1]))
        h = float(row[2])
        D_coph[np.ix_(m1, m2)] = h
        D_coph[np.ix_(m2, m1)] = h
        cum[n + step] = np.concatenate([m1, m2])

    for i in range(n - 1):
        diff = X_arr[i + 1:] - X_arr[i]
        d_goc.append(np.sqrt(np.sum(diff * diff, axis=1)))
        d_cay.append(D_coph[i, i + 1:])

    v_goc = np.concatenate(d_goc)
    v_cay = np.concatenate(d_cay)
    if np.std(v_goc) < 1e-12 or np.std(v_cay) < 1e-12:
        return 0.0
    return float(np.corrcoef(v_goc, v_cay)[0, 1])


def _thu_tu_la(Z: np.ndarray, nut: int, n: int) -> list[int]:
    """Lấy thứ tự các lá từ trái sang phải để vẽ nhánh cây không cắt chéo nhau."""
    if nut < n:
        return [nut]
    dong = Z[nut - n]
    return _thu_tu_la(Z, int(dong[0]), n) + _thu_tu_la(Z, int(dong[1]), n)


def ve_cay_ward(
    Z: np.ndarray,
    nhan_la: list[str] | None = None,
    nguong_cat: float | None = None,
    ax: plt.Axes | None = None,
    tieu_de: str = "Cây phân cấp Ward (Dendrogram)",
) -> plt.Axes:
    """Vẽ biểu đồ cây phân cấp tự viết từ ma trận `Z`, hỗ trợ vạch cắt ở chiều cao bất kỳ."""
    n = len(Z) + 1
    if ax is None:
        _, ax = plt.subplots(figsize=(8.0, 4.8))

    thu_tu = _thu_tu_la(Z, 2 * n - 2, n)
    pos_x = {la: float(i) for i, la in enumerate(thu_tu)}
    pos_y = {la: 0.0 for la in range(n)}

    for step, row in enumerate(Z):
        c1, c2, h = int(row[0]), int(row[1]), float(row[2])
        x1, x2 = pos_x[c1], pos_x[c2]
        y1, y2 = pos_y[c1], pos_y[c2]
        mau = "#0F766E" if (nguong_cat is not None and h <= nguong_cat) else "#1E3A8A"
        ax.plot([x1, x1, x2, x2], [y1, h, h, y2], color=mau, lw=2.0)
        new_id = n + step
        pos_x[new_id] = 0.5 * (x1 + x2)
        pos_y[new_id] = h
        ax.text(pos_x[new_id], h + float(Z[-1, 2]) * 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8, color="#334155")

    if nguong_cat is not None:
        ax.axhline(nguong_cat, color="#DC2626", ls="--", lw=1.6, label=f"Mức cắt chiều cao = {nguong_cat:.2f}")
        ax.legend(loc="upper right", fontsize=8.5)

    nhan_hien = [nhan_la[i] if nhan_la else str(i) for i in thu_tu]
    ax.set_xticks(range(n))
    ax.set_xticklabels(nhan_hien, rotation=25, ha="right", fontsize=9)
    ax.set_ylabel("Chiều cao hợp nhất Ward (khoảng cách)", fontsize=9.5)
    ax.set_xlabel("Giống đậu (tâm giống)", fontsize=9.5)
    ax.set_title(tieu_de, fontsize=10.8, fontweight="bold")
    ax.set_ylim(0, float(Z[-1, 2]) * 1.28)
    ax.grid(True, axis="y", ls=":", alpha=0.4)
    return ax


def quet_ward(
    X: np.ndarray,
    y_true: np.ndarray,
    Z: np.ndarray | None = None,
    k_list: list[int] | tuple[int, ...] = tuple(range(2, 16)),
    ham_ari: Any = None,
) -> list[dict[str, float]]:
    """Cắt cây Ward từ k = 2..15, trả về ARI và Hệ số bóng ở từng mức k."""
    from sklearn.metrics import adjusted_rand_score

    X_arr = np.asarray(X, dtype=np.float64)
    Z_use = ward(X_arr) if Z is None else Z
    kq = []
    for k in k_list:
        nhan = cat_cay(Z_use, int(k))
        ari_val = float(ham_ari(y_true, nhan)) if ham_ari is not None else float(adjusted_rand_score(y_true, nhan))
        _, sil_val = silhouette_theo_khoi(X_arr, nhan)
        kq.append({
            "k": int(k),
            "ari": ari_val,
            "silhouette": sil_val,
            "chieu_cao_cat": float(Z_use[len(Z_use) - int(k), 2]) if int(k) < len(Z_use) + 1 else 0.0,
        })
    return kq


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    X_mau = np.vstack([rng.normal(0.0, 0.3, (12, 3)), rng.normal(4.0, 0.3, (12, 3)), rng.normal(8.0, 0.3, (12, 3))])
    y_mau = np.array([0] * 12 + [1] * 12 + [2] * 12)
    Z_mau = ward(X_mau)
    coph = cophenetic(X_mau, Z_mau)
    bang = quet_ward(X_mau, y_mau, Z=Z_mau, k_list=[2, 3, 4])
    print(f"[OK] models/phan_cap.py: Z={Z_mau.shape}, cophenetic={coph:.4f}, ARI(k=3)={bang[1]['ari']:.4f}")
