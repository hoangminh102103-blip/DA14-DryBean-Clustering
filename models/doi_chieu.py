"""Bản đối chiếu bằng thư viện chuẩn (scikit-learn & kmedoids).

LƯU Ý QUY ƯỚC 07b:
- Module này CHỈ dùng để ĐỐI CHIẾU và KIỂM CHỨNG các thuật toán tự viết bằng NumPy
  trong `models/pam.py`, `models/kmeans.py`, `models/pca.py`, `models/khoang_cach.py`.
- Xóa toàn bộ module này thì `experiments/chay.py` và các thuật toán lõi tự viết
  vẫn chạy hoàn chỉnh bình thường.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    silhouette_score,
)


def pca_sklearn(Z_tr: np.ndarray, n_components: int | None = None) -> dict[str, Any]:
    """Khớp PCA bằng scikit-learn để kiểm chứng đối chiếu với `models/pca.py`."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    sk = SklearnPCA(n_components=n_components).fit(Z)
    return {
        "model": sk,
        "mean": sk.mean_,
        "Vt": sk.components_,
        "phuong_sai": sk.explained_variance_,
        "ty_le": sk.explained_variance_ratio_,
        "Z_proj": sk.transform(Z),
    }


def kmeans_sklearn(
    X: np.ndarray,
    k: int,
    init: np.ndarray | str = "k-means++",
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 0,
) -> dict[str, Any]:
    """Chạy KMeans của scikit-learn để đối chiếu với `models/kmeans.py`."""
    X_arr = np.asarray(X, dtype=np.float64)
    n_init_eff = 1 if isinstance(init, np.ndarray) else int(n_init)
    sk = SklearnKMeans(
        n_clusters=int(k),
        init=init,
        n_init=n_init_eff,
        max_iter=int(max_iter),
        tol=float(tol),
        algorithm="lloyd",
        random_state=int(seed),
    ).fit(X_arr)
    return {
        "tam": sk.cluster_centers_,
        "nhan": sk.labels_.astype(np.int64),
        "sse": float(sk.inertia_),
        "n_iter": int(sk.n_iter_),
    }


def pam_thu_vien(D: np.ndarray, k: int, max_iter: int = 500) -> dict[str, Any]:
    """Chạy PAM của gói `kmedoids` để kiểm chứng đối chiếu với `models/pam.py`."""
    import kmedoids

    D_arr = np.asarray(D, dtype=np.float64)
    res = kmedoids.pam(D_arr, int(k), max_iter=int(max_iter), init="build")
    return {
        "medoid": [int(m) for m in res.medoids],
        "nhan": np.asarray(res.labels, dtype=np.int64),
        "chi_phi": float(res.loss),
    }


def chi_so_sklearn(X: np.ndarray, y_true: np.ndarray, nhan: np.ndarray) -> dict[str, float]:
    """Tính ARI, NMI và Silhouette bằng scikit-learn để kiểm chứng độ đo tự viết."""
    ari_val = float(adjusted_rand_score(y_true, nhan))
    nmi_val = float(normalized_mutual_info_score(y_true, nhan, average_method="arithmetic"))
    n_cum = len(np.unique(nhan))
    sil_val = float(silhouette_score(X, nhan, metric="euclidean")) if n_cum >= 2 else 0.0
    return {"ari": ari_val, "nmi": nmi_val, "sil": sil_val}
