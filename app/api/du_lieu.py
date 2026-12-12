"""Router Màn hình 1: Tổng quan dữ liệu động (`GET /api/thong_ke`, `GET /api/mau`)."""

from __future__ import annotations

import sys
from pathlib import Path

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

from fastapi import APIRouter, Query
import numpy as np

from app.state import ctx

router = APIRouter(prefix="/api", tags=["Màn 1 - Dữ liệu"])


@router.get("/thong_ke")
def lay_thong_ke():
    """Trả về bảng kiểm kê dữ liệu động (không viết cứng trong HTML)."""
    ctx.nap_neu_can()
    return ctx.thong_ke_cache


@router.get("/mau")
def lay_mau_that(
    n: int = Query(default=10, ge=5, le=50, description="Số mẫu thật cần lấy (tối thiểu 5)"),
    split: str = Query(default="train", pattern="^(train|test)$", description="Lấy từ tập train hay test"),
):
    """Lấy các mẫu hạt đậu thật đủ 16 đặc trưng và nhãn đúng từ tập huấn luyện hoặc kiểm tra."""
    ctx.nap_neu_can()
    X_src = ctx.X_tr if split == "train" else ctx.X_te
    y_src = ctx.y_tr if split == "train" else ctx.y_te
    assert X_src is not None and y_src is not None

    # Chọn mẫu phủ đều các giống đậu (để người xem thấy đủ 7 giống)
    indices: list[int] = []
    lop_unique = sorted(np.unique(y_src).tolist())
    for lop in lop_unique:
        idx_lop = np.where(y_src == lop)[0]
        if len(idx_lop) > 0:
            indices.append(int(idx_lop[0]))
    step = max(1, len(X_src) // max(1, n))
    for i in range(0, len(X_src), step):
        if len(indices) >= n:
            break
        if i not in indices:
            indices.append(int(i))
    indices = indices[:n]

    rows = []
    for idx in indices:
        feats = {col: round(float(X_src[idx, j]), 6) for j, col in enumerate(ctx.ten_cot)}
        rows.append(
            {
                "index": idx,
                "split": split,
                "label": str(y_src[idx]),
                "features": feats,
            }
        )

    return {
        "split": split,
        "tong_so_dong": int(len(X_src)),
        "ten_cot": ctx.ten_cot,
        "mau": rows,
    }


if __name__ == "__main__":
    tk = lay_thong_ke()
    mau = lay_mau_that(n=5, split="train")
    print(f"[OK] app/api/du_lieu.py: tổng={tk['so_mau']}, số cột={tk['so_dac_trung']}, lấy thử {len(mau['mau'])} mẫu train.")

