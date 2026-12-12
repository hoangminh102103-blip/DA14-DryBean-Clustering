"""Tiền xử lý dữ liệu chống rò rỉ (Bước B3): Chia phân tầng, Chuẩn hóa & Tiêm ngoại lai."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from experiments.cau_hinh import HAT_GIONG as SEED_MAC_DINH

TEN_COT_MAC_DINH = (
    "Area", "Perimeter", "MajorAxisLength", "MinorAxisLength",
    "AspectRation", "Eccentricity", "ConvexArea", "EquivDiameter",
    "Extent", "Solidity", "roundness", "Compactness",
    "ShapeFactor1", "ShapeFactor2", "ShapeFactor3", "ShapeFactor4",
)


def chia_phan_tang(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    ty_le_test: float = 0.2,
    seed: int = SEED_MAC_DINH,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Chia 80% Train / 20% Test phân tầng theo 7 giống đậu TRƯỚC mọi phép biến đổi."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y)
    idx_all = np.arange(len(y_arr), dtype=np.int64)
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=ty_le_test, stratify=y_arr, random_state=int(seed)
    )
    return X_arr[idx_tr], X_arr[idx_te], y_arr[idx_tr], y_arr[idx_te], idx_tr, idx_te


def khop_chuan_hoa(X_tr: pd.DataFrame | np.ndarray) -> StandardScaler:
    """Học trung bình và độ lệch chuẩn CHỈ trên tập huấn luyện Train."""
    return StandardScaler().fit(np.asarray(X_tr, dtype=np.float64))


def ap_chuan_hoa(scaler: StandardScaler, X: pd.DataFrame | np.ndarray) -> np.ndarray:
    """Dùng thước đo đã học trên Train để chuẩn hóa tập dữ liệu `X`."""
    return scaler.transform(np.asarray(X, dtype=np.float64))


def chuan_bi(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    seed: int = SEED_MAC_DINH,
    chuan_hoa: bool = True,
    ty_le_test: float = 0.2,
) -> dict[str, Any]:
    """Chia phân tầng 80/20 trước, rồi mới chuẩn hóa từ tập Train để chống rò rỉ."""
    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = chia_phan_tang(
        X, y, ty_le_test=ty_le_test, seed=seed
    )
    scaler = khop_chuan_hoa(X_tr) if chuan_hoa else None
    Z_tr = ap_chuan_hoa(scaler, X_tr) if scaler is not None else X_tr.copy()
    Z_te = ap_chuan_hoa(scaler, X_te) if scaler is not None else X_te.copy()
    return {
        "X_tr": X_tr, "X_te": X_te,
        "y_tr": y_tr, "y_te": y_te,
        "idx_tr": idx_tr, "idx_te": idx_te,
        "scaler": scaler, "Z_tr": Z_tr, "Z_te": Z_te,
    }


def lay_mau_con(
    y: pd.Series | np.ndarray,
    n_mau: int = 3000,
    seed: int = SEED_MAC_DINH,
) -> np.ndarray:
    """Lấy mẫu con phân tầng `n_mau` hạt (giữ nguyên tỷ lệ 7 giống) cho thuật toán PAM."""
    y_arr = np.asarray(y)
    n = len(y_arr)
    if n_mau >= n:
        return np.arange(n, dtype=np.int64)
    idx_sub, _ = train_test_split(
        np.arange(n, dtype=np.int64),
        train_size=int(n_mau),
        stratify=y_arr,
        random_state=int(seed),
    )
    return np.sort(idx_sub).astype(np.int64)


def tiem_ngoai_lai(
    X: pd.DataFrame | np.ndarray,
    ty_le: float = 0.01,
    he_so: tuple[float, float] = (8.0, 12.0),
    cot: str | int = 0,
    seed: int = SEED_MAC_DINH,
    ten_cot: list[str] | tuple[str, ...] | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Tạo bản sao rồi nhân cột `cot` lên `he_so` lần cho cùng `ty_le` mẫu ngẫu nhiên."""
    X_moi = np.array(X, dtype=np.float64, copy=True)
    if isinstance(cot, str):
        ds_cot = list(X.columns) if isinstance(X, pd.DataFrame) else list(ten_cot or TEN_COT_MAC_DINH)
        cot_idx = ds_cot.index(cot)
        ten_cot_dung = cot
    else:
        cot_idx = int(cot)
        ten_cot_dung = f"col_{cot_idx}"

    rng = np.random.default_rng(int(seed))
    so_tiem = max(1, int(round(len(X_moi) * float(ty_le))))
    chi_so = np.sort(rng.choice(len(X_moi), size=so_tiem, replace=False)).astype(np.int64)
    he_so_nhan = rng.uniform(float(he_so[0]), float(he_so[1]), size=so_tiem)
    X_moi[chi_so, cot_idx] *= he_so_nhan

    return X_moi, {
        "seed": int(seed),
        "cot_idx": cot_idx,
        "ten_cot": ten_cot_dung,
        "so_luong": so_tiem,
        "idx": chi_so.tolist(),
        "chi_so": chi_so.tolist(),
        "he_so": he_so_nhan.tolist(),
    }


def ma_hoa_nhan(y: pd.Series | np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Đổi tên giống đậu thành số nguyên 0..6 theo thứ tự chữ cái."""
    y_str = np.asarray(y, dtype=str)
    ten_lop = sorted(np.unique(y_str).tolist())
    bang = {ten: i for i, ten in enumerate(ten_lop)}
    return np.array([bang[v] for v in y_str], dtype=np.int64), ten_lop


if __name__ == "__main__":
    from data.nap import doc_va_kiem_ke

    _, X, y = doc_va_kiem_ke()
    kq = chuan_bi(X, y)
    sub = lay_mau_con(kq["y_tr"], n_mau=3000)
    print(f"[OK] data/tien_xu_ly.py: Train={kq['Z_tr'].shape}, Test={kq['Z_te'].shape}, Mau PAM={len(sub)}")
