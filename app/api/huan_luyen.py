"""Router Màn hình 3: Huấn luyện và đánh giá chạy nền (`POST /api/train`, `GET /api/train/status`, `POST /api/train/stop`).

Tuân thủ đặc tả 07b:
- Chạy trên cấu hình nhỏ (mẫu con tối đa 5.000 dòng, chạy dưới 30 giây).
- Chạy trong luồng nền `threading.Thread`, không chặn request HTTP.
- Import trực tiếp các hằng số siêu tham số từ `experiments/cau_hinh.py` và thuật toán tự viết từ `models/`.
- Có thanh tiến độ, nút dừng, nhật ký chạy, bảng chéo cụm × giống, cảnh báo mất giống và bảng Precision/Recall/F1.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__":
    _root = str(Path(__file__).resolve().parent.parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)

import numpy as np
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.state import ctx
from data.tien_xu_ly import ap_chuan_hoa, khop_chuan_hoa, lay_mau_con, tiem_ngoai_lai
from experiments.cau_hinh import (
    COT_NGOAI_LAI,
    HAT_GIONG,
    HE_SO_NGOAI_LAI,
    N_INIT_KMEANS,
    TY_LE_NGOAI_LAI,
)
from experiments.chay import ari, bang_cheo, nmi
from scipy.optimize import linear_sum_assignment
from models.khoang_cach import ma_tran_khoang_cach, silhouette_theo_khoi
from models.kmeans import kmeans
from models.pam import pam
from models.giam_chieu import chieu, khop_pca


def _canh_nhan_hungarian(y_true_int: np.ndarray, nhan_cum: np.ndarray) -> np.ndarray:
    """Ánh xạ nhãn cụm về lớp thật khớp nhất bằng ghép cặp tối ưu Hungarian."""
    n_cum = int(np.max(nhan_cum)) + 1
    n_lop = int(np.max(y_true_int)) + 1
    dem = np.zeros((n_cum, n_lop), dtype=np.int64)
    np.add.at(dem, (nhan_cum, y_true_int), 1)
    r_ind, c_ind = linear_sum_assignment(-dem)
    anh_xa = np.argmax(dem, axis=1)
    anh_xa[r_ind] = c_ind
    return anh_xa[nhan_cum]

router = APIRouter(prefix="/api", tags=["Màn 3 - Huấn luyện nền"])


class TrainRequest(BaseModel):
    thuat_toan: str = Field(default="pam", pattern="^(pam|kmeans)$")
    k: int = Field(default=7, ge=2, le=15)
    d: int = Field(default=7, ge=2, le=16)
    n_mau: int = Field(default=1000, ge=200, le=5000)
    chuan_hoa: bool = Field(default=True)
    co_ngoai_lai: bool = Field(default=False)
    seed: int = Field(default=HAT_GIONG)


_state_lock = threading.Lock()
_stop_event = threading.Event()
_train_state: dict[str, Any] = {
    "status": "idle",  # idle | running | completed | stopped | error
    "progress": 0,
    "message": "Sẵn sàng huấn luyện trên cấu hình nhỏ.",
    "logs": [],
    "elapsed_s": 0.0,
    "config": None,
    "result": None,
}


def _log(msg: str, progress: int | None = None) -> None:
    with _state_lock:
        _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] {msg}")
        _train_state["message"] = msg
        if progress is not None:
            _train_state["progress"] = int(progress)


def _tinh_prf_theo_lop(
    y_true: np.ndarray,
    nhan_cum: np.ndarray,
    ten_lop: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Ánh xạ cụm về giống (dùng Hungarian 1-1 khi k == số giống, hoặc đa số khi k != số giống)
    và tính Precision / Recall / F1 từng giống kèm danh sách giống không có cụm đại diện (nếu có).
    """
    unique_cum = np.unique(nhan_cum)
    if len(unique_cum) == len(ten_lop):
        # Khi số cụm đúng bằng 7 giống: ghép cặp 1-1 tối ưu bằng Hungarian để không bị 2 cụm đè 1 giống
        lop_to_int = {lop: i for i, lop in enumerate(ten_lop)}
        y_int = np.array([lop_to_int[str(v)] for v in y_true], dtype=np.int64)
        pred_int = _canh_nhan_hungarian(y_int, nhan_cum)
        y_pred = np.array([ten_lop[int(i)] for i in pred_int], dtype=object)
        giong_mat_cum: list[str] = []
    else:
        y_pred = np.empty(len(y_true), dtype=object)
        giong_co: set[str] = set()
        for c in unique_cum:
            mask = nhan_cum == c
            vals, cnts = np.unique(y_true[mask], return_counts=True)
            giong_da_so = str(vals[int(np.argmax(cnts))])
            y_pred[mask] = giong_da_so
            giong_co.add(giong_da_so)
        giong_mat_cum = [lop for lop in ten_lop if lop not in giong_co]

    bang = []
    for lop in ten_lop:
        tp = int(np.sum((y_true == lop) & (y_pred == lop)))
        fp = int(np.sum((y_true != lop) & (y_pred == lop)))
        fn = int(np.sum((y_true == lop) & (y_pred != lop)))
        sup = int(np.sum(y_true == lop))
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        bang.append(
            {
                "lop": lop,
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1": round(float(f1), 4),
                "support": sup,
            }
        )
    return bang, giong_mat_cum


def _chay_nen(req: TrainRequest) -> None:
    t0 = time.perf_counter()
    try:
        ctx.nap_neu_can()
        assert ctx.X_tr is not None and ctx.y_tr is not None

        _log(
            f"Bắt đầu: {req.thuat_toan.upper()} | k={req.k}, PCA d={req.d}, n_mau={req.n_mau}, chuẩn hóa={req.chuan_hoa}, ngoại lai={req.co_ngoai_lai}",
            10,
        )
        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        X_nguon = ctx.X_tr
        if req.co_ngoai_lai:
            X_nguon, info_out = tiem_ngoai_lai(
                X_nguon,
                ty_le=TY_LE_NGOAI_LAI,
                he_so=HE_SO_NGOAI_LAI,
                cot=COT_NGOAI_LAI,
                seed=req.seed,
            )
            _log(
                f"Đã tiêm ngoại lai {TY_LE_NGOAI_LAI * 100:.0f}% ({len(info_out['idx'])} hạt, nhân cột {COT_NGOAI_LAI} ×{HE_SO_NGOAI_LAI[0]:.0f}–{HE_SO_NGOAI_LAI[1]:.0f}, seed={req.seed}).",
                22,
            )

        idx_sub = lay_mau_con(ctx.y_tr, n_mau=min(req.n_mau, len(ctx.y_tr)), seed=req.seed)
        y_sub = ctx.y_tr[idx_sub]
        _log(f"Đã lấy mẫu phân tầng {len(idx_sub)} hạt từ tập huấn luyện.", 32)
        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        if req.chuan_hoa:
            # Khớp StandardScaler và PCA trên cùng toàn bộ tập Train (đồng bộ quy trình experiments/chay.py)
            sc = khop_chuan_hoa(X_nguon)
            Z_nguon = ap_chuan_hoa(sc, X_nguon)
            Z_sub = Z_nguon[idx_sub]
            if req.d < 16:
                pca_m = khop_pca(Z_nguon)
                space_sub = chieu(pca_m, Z_sub, req.d)
                ps_giu = float(np.sum(pca_m["ty_le"][: req.d]) * 100.0)
                _log(f"Đã khớp StandardScaler + PCA tự viết (d={req.d}, giữ {ps_giu:.2f}% phương sai).", 48)
            else:
                space_sub = Z_sub
                _log("Đã khớp StandardScaler trên 16 chiều gốc.", 48)
        else:
            space_sub = X_nguon[idx_sub]
            _log("Cảnh báo: Chạy trên dữ liệu THÔ (chưa chuẩn hóa Z-score).", 48)

        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        if req.thuat_toan == "pam":
            _log(f"Đang dựng ma trận khoảng cách {len(space_sub)}×{len(space_sub)} theo khối...", 60)
            D_sub = ma_tran_khoang_cach(space_sub, co_khoi=512)
            if _stop_event.is_set():
                raise InterruptedError("Người dùng đã bấm Dừng.")
            _log("Đang chạy PAM tự viết (pha BUILD + pha SWAP)...", 72)
            res = pam(D_sub, k=req.k)
            nhan = res["nhan"]
            lich_su = [round(float(v), 2) for v in res["lich_su_chi_phi"]]
            _log(f"PAM hội tụ sau {res['n_swap']} bước SWAP (chi phí cuối = {res['chi_phi']:.2f}).", 84)
        else:
            _log(f"Đang chạy K-Means++ tự viết (n_init={N_INIT_KMEANS})...", 70)
            res = kmeans(space_sub, k=req.k, n_init=N_INIT_KMEANS, seed=req.seed)
            nhan = res["nhan"]
            lich_su = [round(float(v), 2) for v in res["lich_su_sse"]]
            _log(f"K-Means hội tụ sau {res['n_iter']} vòng lặp (SSE = {res['sse']:.2f}).", 84)

        if _stop_event.is_set():
            raise InterruptedError("Người dùng đã bấm Dừng.")

        _log("Đang tính ARI, NMI, Hệ số bóng Silhouette & bảng chéo...", 92)
        ari_val = ari(y_sub, nhan)
        nmi_val = nmi(y_sub, nhan)
        _, sil_val = silhouette_theo_khoi(space_sub, nhan, co_khoi=512)
        bc = bang_cheo(y_sub, nhan, ten_lop=ctx.ten_lop)
        prf, giong_mat_cum = _tinh_prf_theo_lop(y_sub, nhan, ctx.ten_lop)

        elapsed = time.perf_counter() - t0
        with _state_lock:
            _train_state["status"] = "completed"
            _train_state["progress"] = 100
            _train_state["elapsed_s"] = round(elapsed, 2)
            _train_state["message"] = f"Hoàn tất trong {elapsed:.2f}s — ARI = {ari_val:.4f}, Silhouette = {sil_val:.4f}."
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] Hoàn tất trong {elapsed:.2f}s!")
            _train_state["result"] = {
                "ari": round(float(ari_val), 4),
                "nmi": round(float(nmi_val), 4),
                "silhouette": round(float(sil_val), 4),
                "lich_su_chi_phi": lich_su,
                "giong_mat_cum": giong_mat_cum,
                "bang_cheo": {
                    "rows": bc.index.tolist(),
                    "cols": bc.columns.tolist(),
                    "values": bc.values.tolist(),
                },
                "bang_lop": prf,
            }
    except InterruptedError as exc:
        with _state_lock:
            _train_state["status"] = "stopped"
            _train_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
            _train_state["message"] = str(exc)
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] Đã dừng theo yêu cầu.")
    except Exception as exc:
        with _state_lock:
            _train_state["status"] = "error"
            _train_state["elapsed_s"] = round(time.perf_counter() - t0, 2)
            _train_state["message"] = f"Lỗi huấn luyện: {exc}"
            _train_state["logs"].append(f"[{time.strftime('%H:%M:%S')}] LỖI: {exc}")


@router.post("/train")
def bat_dau_huan_luyen(req: TrainRequest):
    """Khởi chạy tác vụ huấn luyện nền không chặn request."""
    with _state_lock:
        if _train_state["status"] == "running":
            raise HTTPException(status_code=409, detail="Đang có phiên huấn luyện chạy nền. Vui lòng đợi hoặc bấm Dừng.")
        _stop_event.clear()
        _train_state.update(
            {
                "status": "running",
                "progress": 5,
                "message": "Đã nhận yêu cầu, đang khởi tạo luồng nền...",
                "logs": [f"[{time.strftime('%H:%M:%S')}] Khởi chạy phiên huấn luyện mới."],
                "elapsed_s": 0.0,
                "config": req.model_dump(),
                "result": None,
            }
        )

    th = threading.Thread(target=_chay_nen, args=(req,), daemon=True)
    th.start()
    return {"accepted": True, "status": "running"}


@router.get("/train/status")
def trang_thai_huan_luyen():
    """Trả về tiến độ, nhật ký và kết quả mới nhất của phiên huấn luyện nền."""
    with _state_lock:
        return dict(_train_state)


@router.post("/train/stop")
def dung_huan_luyen():
    """Gửi tín hiệu dừng tác vụ huấn luyện nền hiện tại."""
    _stop_event.set()
    return {"stopping": True}


if __name__ == "__main__":
    routes = [r.path for r in router.routes]
    print(f"[OK] app/api/huan_luyen.py: trạng thái='{trang_thai_huan_luyen()['status']}', routes={routes}.")

