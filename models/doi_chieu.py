"""Bản đối chiếu bằng thư viện (scikit-learn, kmedoids, scipy) để kiểm chứng bản tự viết."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.cluster.hierarchy import cophenet as scipy_cophenet, fcluster, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans as SklearnKMeans
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score, silhouette_score


def pca_sklearn(Z_tr: np.ndarray, n_components: int | None = None) -> dict[str, Any]:
    """Khớp PCA bằng scikit-learn để đối chiếu với `models/giam_chieu.py`."""
    Z = np.asarray(Z_tr, dtype=np.float64)
    sk = SklearnPCA(n_components=n_components).fit(Z)
    return {
        "mean": sk.mean_,
        "Vt": sk.components_,
        "phuong_sai": sk.explained_variance_,
        "ty_le": sk.explained_variance_ratio_,
        "Z_proj": sk.transform(Z),
    }


def kmeans_sklearn(
    X: np.ndarray, k: int, init: np.ndarray | str = "k-means++",
    n_init: int = 10, max_iter: int = 300, tol: float = 1e-4, seed: int = 0,
) -> dict[str, Any]:
    """Chạy KMeans của scikit-learn để đối chiếu với `models/kmeans.py`."""
    n_init_eff = 1 if isinstance(init, np.ndarray) else int(n_init)
    sk = SklearnKMeans(
        n_clusters=int(k), init=init, n_init=n_init_eff,
        max_iter=int(max_iter), tol=float(tol), algorithm="lloyd", random_state=int(seed),
    ).fit(np.asarray(X, dtype=np.float64))
    return {"tam": sk.cluster_centers_, "nhan": sk.labels_.astype(np.int64), "sse": float(sk.inertia_)}


def pam_thu_vien(D: np.ndarray, k: int, max_iter: int = 500) -> dict[str, Any]:
    """Chạy PAM của thư viện `kmedoids` để đối chiếu với `models/pam.py`."""
    import kmedoids
    res = kmedoids.pam(np.asarray(D, dtype=np.float64), int(k), max_iter=int(max_iter), init="build")
    return {"medoid": [int(m) for m in res.medoids], "nhan": np.asarray(res.labels, dtype=np.int64), "chi_phi": float(res.loss)}


def ward_scipy(X: np.ndarray, k: int) -> dict[str, Any]:
    """Chạy Ward linkage của SciPy để đối chiếu với `models/phan_cap.py`."""
    X_arr = np.asarray(X, dtype=np.float64)
    Z = linkage(X_arr, method="ward")
    nhan = fcluster(Z, t=int(k), criterion="maxclust") - 1
    coph, _ = scipy_cophenet(Z, pdist(X_arr))
    return {"Z": Z, "nhan": nhan.astype(np.int64), "cophenetic": float(coph)}


def chi_so_sklearn(X: np.ndarray, y_true: np.ndarray, nhan: np.ndarray) -> dict[str, float]:
    """Tính ARI, NMI và Silhouette bằng scikit-learn để kiểm chứng độ đo tự viết."""
    sil_val = float(silhouette_score(X, nhan, metric="euclidean")) if len(np.unique(nhan)) >= 2 else 0.0
    return {
        "ari": float(adjusted_rand_score(y_true, nhan)),
        "nmi": float(normalized_mutual_info_score(y_true, nhan, average_method="arithmetic")),
        "sil": sil_val,
    }
