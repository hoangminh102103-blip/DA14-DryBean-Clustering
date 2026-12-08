"""Router Màn hình 5: Đọc bảng kết quả đã chạy từ `results/bang/` (`GET /api/results`, `GET /api/results/csv`)."""

from __future__ import annotations

import pandas as pd
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from app.state import THU_MUC_BANG

router = APIRouter(prefix="/api", tags=["Màn 5 - Kết quả & So sánh"])

BANG_HOP_LE = {
    "bang_truoc_sau": "bang_truoc_sau.csv",
    "bang_chinh_sach": "bang_chinh_sach.csv",
    "bang_phu_ngoai_lai": "bang_phu_ngoai_lai.csv",
    "kiem_dinh_wilcoxon": "kiem_dinh_wilcoxon.csv",
    "phan_lop_moc_tren": "phan_lop_moc_tren.csv",
    "khao_sat_nhom_dac_trung": "khao_sat_nhom_dac_trung.csv",
    "mo_rong_mahalanobis_bang3loi": "mo_rong_mahalanobis_bang3loi.csv",
    "mo_rong_mahalanobis_so_dieu_kien": "mo_rong_mahalanobis_so_dieu_kien.csv",
    "bo_nho_ma_tran": "bo_nho_ma_tran.csv",
}


def _doc_csv_records(filename: str) -> list[dict]:
    p = THU_MUC_BANG / filename
    if not p.exists():
        return []
    df = pd.read_csv(p)
    return df.where(pd.notnull(df), None).to_dict(orient="records")


@router.get("/results")
def lay_toan_bo_ket_qua():
    """Đọc toàn bộ bảng kết quả từ `results/bang/` đã chạy sẵn (không tính lại)."""
    p_bc = THU_MUC_BANG / "bang_cheo_k7.csv"
    if not p_bc.exists():
        raise HTTPException(
            status_code=503,
            detail="Chưa có bảng kết quả trong results/bang/. Hãy chạy: python experiments/chay.py --tat-ca",
        )
    bc_k7 = pd.read_csv(p_bc, index_col=0)
    return {
        "bang_truoc_sau": _doc_csv_records("bang_truoc_sau.csv"),
        "kiem_dinh_wilcoxon": _doc_csv_records("kiem_dinh_wilcoxon.csv"),
        "phan_lop_moc_tren": _doc_csv_records("phan_lop_moc_tren.csv"),
        "khao_sat_nhom_dac_trung": _doc_csv_records("khao_sat_nhom_dac_trung.csv"),
        "mahalanobis_3loi": _doc_csv_records("mo_rong_mahalanobis_bang3loi.csv"),
        "mahalanobis_so_dieu_kien": _doc_csv_records("mo_rong_mahalanobis_so_dieu_kien.csv"),
        "bo_nho_ma_tran": _doc_csv_records("bo_nho_ma_tran.csv"),
        "bang_cheo_k7": {
            "rows": bc_k7.index.tolist(),
            "cols": bc_k7.columns.tolist(),
            "values": bc_k7.values.tolist(),
        },
    }


@router.get("/results/csv")
def tai_ve_csv(table: str = Query(default="bang_truoc_sau", description="Tên bảng CSV cần tải về")):
    """Cho phép người dùng tải trực tiếp tệp CSV gốc từ `results/bang/`."""
    if table not in BANG_HOP_LE:
        raise HTTPException(status_code=400, detail=f"Bảng không hợp lệ. Chọn một trong: {list(BANG_HOP_LE.keys())}")
    path = THU_MUC_BANG / BANG_HOP_LE[table]
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Chưa tìm thấy tệp {path.name}. Hãy chạy experiments/chay.py.")
    return FileResponse(path=str(path), media_type="text/csv", filename=path.name)
