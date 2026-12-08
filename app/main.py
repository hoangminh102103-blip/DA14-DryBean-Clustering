"""Máy chủ FastAPI chính cho ứng dụng web minh họa 6 màn hình DA-14.

Khởi chạy cục bộ (chạy 100% offline, không cần internet):
    uvicorn app.main:app --reload

Tài liệu OpenAPI tự sinh: http://127.0.0.1:8000/docs
Giao diện 6 màn hình:     http://127.0.0.1:8000/

Nguyên tắc kiến trúc 07b:
1. Huấn luyện ngoại tuyến: nạp mô hình đã lưu tại `app/models/`, chỉ suy luận.
2. Import trực tiếp từ `data/` và `models/` gốc, tuyệt đối không nhân bản thuật toán sang JS.
"""

from __future__ import annotations

import json
import sys
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import numpy as np

from app.api import du_doan, du_lieu, giam_chieu, huan_luyen, ket_qua
from app.state import THU_MUC_BANG, ctx
from data.tien_xu_ly import ap_chuan_hoa, khop_chuan_hoa, lay_mau_con, tiem_ngoai_lai
from experiments.cau_hinh import (
    COT_NGOAI_LAI,
    HAT_GIONG,
    HE_SO_NGOAI_LAI,
    N_INIT_KMEANS,
    TY_LE_NGOAI_LAI,
)
from experiments.chay import ari
from models.khoang_cach import gan_gan_nhat, ma_tran_khoang_cach, silhouette_theo_khoi
from models.kmeans import kmeans
from models.pam import pam
from models.pca import chieu, khop_pca

STATIC_DIR = Path(__file__).resolve().parent / "static"

# Bộ nhớ đệm kết quả Màn hình 6 theo khóa (k, d, chuan_hoa, co_ngoai_lai, n_sample)
_m6_cache_lock = threading.Lock()
_m6_cluster_cache: dict[tuple[int, int, bool, bool, int], dict[str, Any]] = {}


class Screen6ClusterRequest(BaseModel):
    k: int = Field(default=7, ge=2, le=12, description="Số cụm k")
    d: int = Field(default=16, ge=2, le=16, description="Số chiều PCA d (16 = đủ không gian gốc)")
    chuan_hoa: bool = Field(default=True, description="Bật/tắt chuẩn hóa Z-score")
    co_ngoai_lai: bool = Field(default=False, description="Bật/tắt tiêm 1% ngoại lai vào cột Area")
    n_sample: int = Field(default=2400, ge=500, le=3000, description="Số hạt hiển thị trên canvas (< 5.000)")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ctx.nap_neu_can()
    yield


app = FastAPI(
    title="DA-14 · Bảy giống đậu khô — Tâm trung bình hay Medoid?",
    description=(
        "Ứng dụng minh họa nghiên cứu học không giám sát (K-Medoids PAM vs K-Means + PCA-SVD) "
        "trên bộ dữ liệu 13.611 hạt đậu khô (UCI Dry Bean). Tự sinh tài liệu tại /docs."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(du_lieu.router)
app.include_router(du_doan.router)
app.include_router(huan_luyen.router)
app.include_router(giam_chieu.router)
app.include_router(ket_qua.router)


@app.get("/api/health", tags=["Hệ thống"])
def kiem_tra_suc_khoe():
    """Endpoint kiểm tra trạng thái máy chủ (phục vụ phát hiện mất kết nối trên UI)."""
    ctx.nap_neu_can()
    return {
        "status": "ok",
        "da_nap_mo_hinh": ctx.da_nap,
        "so_mau": int(len(ctx.X_all)) if ctx.X_all is not None else 0,
    }


@app.get("/api/screen6_data", tags=["Màn 6 - Đặc thù DA-14"])
def lay_du_lieu_man_6(n_sample: int = Query(default=2400, ge=500, le=3000)):
    """Trả mẫu phân tầng từ TẬP HUẤN LUYỆN (không rò rỉ tập Test, < 5.000 điểm) cho Màn hình 6."""
    ctx.nap_neu_can()
    assert ctx.X_tr is not None and ctx.y_tr is not None and ctx.Z_tr is not None and ctx.P_tr is not None

    idx = lay_mau_con(ctx.y_tr, n_mau=min(int(n_sample), len(ctx.y_tr)), seed=HAT_GIONG)
    X_sub = ctx.X_tr[idx]
    y_sub = ctx.y_tr[idx]
    P_sub = ctx.P_tr[idx]

    beans = [
        {
            "id": int(idx[i]),
            "variety": str(y_sub[i]),
            "varietyLabel": str(y_sub[i]).capitalize(),
            "features": {col: round(float(X_sub[i, j]), 6) for j, col in enumerate(ctx.ten_cot)},
            "pc": [round(float(P_sub[i, 0]), 4), round(float(P_sub[i, 1]), 4)],
        }
        for i in range(len(idx))
    ]

    bench_path = THU_MUC_BANG / "benchmark_results.json"
    bench = json.loads(bench_path.read_text(encoding="utf-8")) if bench_path.exists() else {}

    return {
        "tong_goc": int(len(ctx.X_all)) if ctx.X_all is not None else 0,
        "tong_train": int(len(ctx.X_tr)),
        "so_diem_hien_thi": len(beans),
        "beans": beans,
        "benchmarkTable": bench,
    }


def _chay_gom_cum_man_6(req: Screen6ClusterRequest) -> dict[str, Any]:
    """Chạy TRỰC TIẾP K-Means++ và K-Medoids PAM (BUILD+SWAP) bằng NumPy gốc cho Màn hình 6."""
    ctx.nap_neu_can()
    assert ctx.X_tr is not None and ctx.y_tr is not None and ctx.P_tr is not None

    cache_key = (int(req.k), int(req.d), bool(req.chuan_hoa), bool(req.co_ngoai_lai), int(req.n_sample))
    with _m6_cache_lock:
        if cache_key in _m6_cluster_cache:
            return _m6_cluster_cache[cache_key]

    # 1. Lấy đúng tập con phân tầng từ tập Train (đồng nhất với /api/screen6_data)
    idx_disp = lay_mau_con(ctx.y_tr, n_mau=min(int(req.n_sample), len(ctx.y_tr)), seed=HAT_GIONG)
    X_nguon = ctx.X_tr.copy()
    is_outlier_disp = np.zeros(len(idx_disp), dtype=bool)

    if req.co_ngoai_lai:
        X_nguon, info_out = tiem_ngoai_lai(
            X_nguon,
            ty_le=TY_LE_NGOAI_LAI,
            he_so=HE_SO_NGOAI_LAI,
            cot=COT_NGOAI_LAI,
            seed=HAT_GIONG,
        )
        out_set = set(int(i) for i in info_out["idx"])
        is_outlier_disp = np.array([int(i) in out_set for i in idx_disp], dtype=bool)

    # 2. Chuẩn hóa & PCA thật bằng models/pca.py (không giả lập, không bịa cột!)
    if req.chuan_hoa:
        sc = khop_chuan_hoa(X_nguon)
        Z_nguon = ap_chuan_hoa(sc, X_nguon)
        if req.d < 16:
            pca_m = khop_pca(Z_nguon)
            space_all = chieu(pca_m, Z_nguon, req.d)
        else:
            space_all = Z_nguon
    else:
        # Chạy trên đủ 16 cột thô thật (để thấy cụm sụp do Area lớn gấp 250.000x Solidity)
        space_all = X_nguon

    space_disp = space_all[idx_disp]
    y_disp = ctx.y_tr[idx_disp]

    # Tọa độ vẽ 2D (PC1, PC2 cố định trên mặt phẳng sạch của Train để dễ nhìn tâm nhảy lệch)
    coords_2d = ctx.P_tr[idx_disp, :2]

    # 3. Chạy K-Means++ tự viết (NumPy) trên mẫu hiển thị
    res_km = kmeans(space_disp, k=req.k, n_init=N_INIT_KMEANS, seed=HAT_GIONG)
    km_assign = res_km["nhan"]

    # Tọa độ 2D hiển thị của k tâm K-Means (trung bình tọa độ PC1-PC2 của các hạt trong mỗi cụm)
    km_centroids_2d = []
    for c in range(req.k):
        mask = km_assign == c
        if np.any(mask):
            km_centroids_2d.append(
                {
                    "x": round(float(np.mean(coords_2d[mask, 0])), 4),
                    "y": round(float(np.mean(coords_2d[mask, 1])), 4),
                }
            )
        else:
            km_centroids_2d.append({"x": 0.0, "y": 0.0})

    # 4. Chạy K-Medoids PAM thật (BUILD + SWAP vector hóa) trên mẫu con phân tầng n_pam=800
    # rồi gán toàn bộ `space_disp` về medoid gần nhất (tốc độ ~0,3–0,8 giây, đúng 100% thuật toán PAM!)
    n_pam = min(800, len(space_disp))
    idx_pam_local = lay_mau_con(y_disp, n_mau=n_pam, seed=HAT_GIONG)
    D_pam = ma_tran_khoang_cach(space_disp[idx_pam_local], co_khoi=512)
    res_pam = pam(D_pam, k=req.k)
    med_local_in_disp = [int(idx_pam_local[m]) for m in res_pam["medoid"]]
    med_assign, _ = gan_gan_nhat(space_disp, space_disp[med_local_in_disp])

    # 5. Tính ARI & Silhouette thật trên đúng không gian đang gom cụm (tự viết NumPy)
    ari_km = float(ari(y_disp, km_assign))
    ari_med = float(ari(y_disp, med_assign))
    _, sil_km = silhouette_theo_khoi(space_disp, km_assign, co_khoi=512)
    _, sil_med = silhouette_theo_khoi(space_disp, med_assign, co_khoi=512)

    payload = {
        "k": int(req.k),
        "d": int(req.d),
        "chuan_hoa": bool(req.chuan_hoa),
        "co_ngoai_lai": bool(req.co_ngoai_lai),
        "n_diem": int(len(idx_disp)),
        "n_pam_fit": int(n_pam),
        "n_swap_pam": int(res_pam["n_swap"]),
        "is_outlier": [bool(v) for v in is_outlier_disp],
        "km_assign": [int(v) for v in km_assign],
        "km_centroids_2d": km_centroids_2d,
        "med_assign": [int(v) for v in med_assign],
        "med_indices": med_local_in_disp,
        "ari_km": round(ari_km, 4),
        "ari_med": round(ari_med, 4),
        "sil_km": round(float(sil_km), 4),
        "sil_med": round(float(sil_med), 4),
    }

    with _m6_cache_lock:
        if len(_m6_cluster_cache) > 64:
            _m6_cluster_cache.clear()
        _m6_cluster_cache[cache_key] = payload
    return payload


@app.post("/api/screen6/cluster", tags=["Màn 6 - Đặc thù DA-14"])
def chay_man_6_that(req: Screen6ClusterRequest):
    """Chạy song song K-Means++ và K-Medoids PAM tự viết bằng NumPy ở backend cho Màn hình 6."""
    return _chay_gom_cum_man_6(req)


if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
def trang_chu():
    return FileResponse(str(STATIC_DIR / "index.html"))


if __name__ == "__main__":
    import uvicorn

    print("Đang khởi chạy ứng dụng web DA-14 tại: http://127.0.0.1:8000")
    print("Tài liệu API (Swagger UI):             http://127.0.0.1:8000/docs")
    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
