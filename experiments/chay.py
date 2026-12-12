"""Chạy thực nghiệm DA-14: K-Medoids (PAM), K-Means, PCA, kiểm định & Hướng B Ward."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
import shutil
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Iterable

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.cau_hinh import (
    COT_NGOAI_LAI,
    HAT_GIONG,
    HE_SO_NGOAI_LAI,
    LUOI_D_TNA,
    LUOI_D_TNB,
    LUOI_KC_TNB,
    LUOI_KC_WARD,
    N_INIT_KMEANS,
    N_MAU_DAY_DU,
    N_MAU_NHANH,
    SEEDS_DAY_DU,
    SEEDS_NHANH,
    TY_LE_KIEM_TRA,
    TY_LE_NGOAI_LAI,
)

import joblib
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.decomposition import PCA as SklearnPCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import (
    TEN_COT_MAC_DINH,
    ap_chuan_hoa,
    chia_phan_tang,
    khop_chuan_hoa,
    lay_mau_con,
    ma_hoa_nhan,
    tiem_ngoai_lai,
)
from models.doi_chieu import ward_scipy
from models.giam_chieu import chieu, khop_pca
from models.khoang_cach import (
    do_bo_nho,
    gan_gan_nhat,
    ma_tran_khoang_cach,
    silhouette_nhieu_phan_hoach,
    silhouette_theo_khoi,
)
from models.kmeans import kmeans
from models.pam import gan_medoid, pam
from models.phan_cap import cat_cay, cophenetic, quet_ward, ward

THU_MUC_BANG = ROOT_DIR / "results" / "bang"
THU_MUC_MO_HINH = ROOT_DIR / "app" / "models"


def _comb2(x: np.ndarray | float) -> np.ndarray | float:
    """Tính tổ hợp chập 2: C(x, 2) = x * (x - 1) / 2."""
    return x * (x - 1.0) / 2.0


def bang_cheo(
    y: np.ndarray | pd.Series,
    nhan: np.ndarray | pd.Series,
    ten_lop: list[str] | tuple[str, ...] | None = None,
    ten_cot_prefix: str = "Cum_",
) -> pd.DataFrame:
    """Bảng đếm chéo giữa nhãn lớp thật (hàng) và nhãn cụm (cột)."""
    df_tmp = pd.DataFrame({"Class": np.asarray(y, dtype=str), "Cum": np.asarray(nhan)})
    df_bc = pd.crosstab(df_tmp["Class"], df_tmp["Cum"])
    hang_chuan = list(ten_lop) if ten_lop is not None else sorted(df_bc.index)
    df_bc = df_bc.reindex(hang_chuan, axis=0, fill_value=0).reindex(sorted(df_bc.columns), axis=1, fill_value=0)
    df_bc.columns = [f"{ten_cot_prefix}{c}" for c in df_bc.columns]
    df_bc.index.name = None
    return df_bc


def ari(y: np.ndarray | pd.Series, nhan: np.ndarray | pd.Series) -> float:
    """Chỉ số Adjusted Rand Index (ARI) tự viết từ bảng đếm chéo."""
    bang = bang_cheo(y, nhan).to_numpy(dtype=np.float64)
    n = float(bang.sum())
    if n < 2.0:
        return 0.0
    sum_c = float(_comb2(bang).sum())
    a = float(_comb2(bang.sum(axis=1)).sum())
    b = float(_comb2(bang.sum(axis=0)).sum())
    tot = float(_comb2(n))
    ky_vong = (a * b) / tot
    mau = 0.5 * (a + b) - ky_vong
    return 1.0 if abs(mau) < 1e-12 else float((sum_c - ky_vong) / mau)


def nmi(y: np.ndarray | pd.Series, nhan: np.ndarray | pd.Series) -> float:
    """Chỉ số Normalized Mutual Information (NMI) tự viết dùng trung bình H."""
    bang = bang_cheo(y, nhan).to_numpy(dtype=np.float64)
    n = float(bang.sum())
    if n == 0.0:
        return 0.0
    pxy = bang / n
    px = pxy.sum(axis=1, keepdims=True)
    py = pxy.sum(axis=0, keepdims=True)
    nz = pxy > 0.0
    mi = float(np.sum(pxy[nz] * np.log(pxy[nz] / (px @ py)[nz])))
    hx = float(-np.sum(px[px > 0.0] * np.log(px[px > 0.0])))
    hy = float(-np.sum(py[py > 0.0] * np.log(py[py > 0.0])))
    mau = 0.5 * (hx + hy)
    return 0.0 if mau < 1e-12 else float(mi / mau)


def _chuan_bi_khong_gian(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    n_mau: int,
    seed: int,
    co_ngoai_lai: bool = False,
    chuan_hoa: bool = True,
) -> dict[str, Any]:
    """Chuẩn bị tập Train sạch hoặc đã tiêm 1% ngoại lai, chuẩn hóa và PCA trên chính Train."""
    X_lam = np.asarray(X_tr, dtype=np.float64).copy()
    if co_ngoai_lai:
        X_lam, info = tiem_ngoai_lai(X_lam, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI, cot=COT_NGOAI_LAI, seed=seed)
    else:
        info = {"idx": np.empty(0, dtype=np.int64), "he_so": np.empty(0, dtype=np.float64)}

    if chuan_hoa:
        scaler = khop_chuan_hoa(X_lam)
        Z_tr = ap_chuan_hoa(scaler, X_lam)
        pca_mh = khop_pca(Z_tr)
    else:
        scaler, pca_mh = None, None
        Z_tr = X_lam

    return {
        "X_tr": X_lam,
        "y_tr": y_tr,
        "Z_tr": Z_tr,
        "scaler": scaler,
        "pca_mh": pca_mh,
        "idx_mau": lay_mau_con(y_tr, n_mau=n_mau, seed=seed),
        "idx_ngoai_lai": info["idx"],
        "he_so_ngoai_lai": info["he_so"],
    }


def _lay_ma_tran_d_chieu(du_lieu: dict[str, Any], d: int) -> np.ndarray:
    """Lấy ma trận Train 16 chiều chuẩn hóa hoặc chiếu xuống d chiều PCA."""
    Z_tr = du_lieu["Z_tr"]
    if d >= Z_tr.shape[1] or du_lieu["pca_mh"] is None:
        return Z_tr
    return chieu(du_lieu["pca_mh"], Z_tr, d)


def chay_mot(
    du_lieu: dict[str, Any],
    d: int,
    kc: int,
    seed: int,
    thuat_toan: str,
    co_ngoai_lai: bool = False,
    D_sub: np.ndarray | None = None,
    t_dist: float = 0.0,
    tinh_sil: bool = True,
) -> dict[str, Any]:
    """Chạy một thí nghiệm đơn (PAM / K-Means / Baseline 1 cụm / K-Means chưa chuẩn hóa)."""
    y_tr = du_lieu["y_tr"]
    idx_mau = du_lieu["idx_mau"]
    dk_ten = "ngoai_lai" if co_ngoai_lai else "sach"

    if thuat_toan == "mot_cum":
        nhan_all = np.zeros(len(y_tr), dtype=np.int64)
        return {
            "dieu_kien": dk_ten, "thuat_toan": thuat_toan, "d": int(d), "kc": 1, "seed": int(seed),
            "ari": 0.0, "nmi": 0.0, "sil": 0.0, "sil_goc16": 0.0, "thoi_gian_s": 0.0,
            "chi_phi": float("nan"), "medoid_toan_cuc": None, "nhan_toan_bo": nhan_all,
        }

    space = du_lieu["X_tr"] if thuat_toan == "kmeans_chua_chuan_hoa" else _lay_ma_tran_d_chieu(du_lieu, d)
    med_list = None
    t0 = time.perf_counter()

    if thuat_toan == "pam":
        D_use = ma_tran_khoang_cach(space[idx_mau], co_khoi=1024) if D_sub is None else D_sub
        res = pam(D_use, k=int(kc))
        med_g = idx_mau[res["medoid"]]
        nhan_all = gan_medoid(space, space[med_g])
        tg = (time.perf_counter() - t0) + (0.0 if D_sub is None else float(t_dist))
        chi_phi_val = float(res["chi_phi"])
        med_list = med_g.tolist()
    elif thuat_toan in ("kmeans", "kmeans_chua_chuan_hoa"):
        # Khớp trên cùng mẫu con idx_mau với PAM rồi gán toàn bộ tập Train để so sánh công bằng
        res = kmeans(space[idx_mau], k=int(kc), n_init=N_INIT_KMEANS, max_iter=300, tol=1e-4, seed=int(seed))
        nhan_all, _ = gan_gan_nhat(space, res["tam"])
        tg = time.perf_counter() - t0
        chi_phi_val = float(res["sse"])
    else:
        raise ValueError(f"Thuật toán không hợp lệ: {thuat_toan}")

    sil_val = silhouette_theo_khoi(space, nhan_all, co_khoi=1024)[1] if tinh_sil else float("nan")
    sil_goc16 = (
        sil_val
        if (d >= du_lieu["Z_tr"].shape[1] or not tinh_sil or thuat_toan == "kmeans_chua_chuan_hoa")
        else silhouette_theo_khoi(du_lieu["Z_tr"], nhan_all, co_khoi=1024)[1]
    )
    return {
        "dieu_kien": dk_ten,
        "thuat_toan": thuat_toan,
        "d": int(space.shape[1]),
        "kc": int(kc),
        "seed": int(seed),
        "ari": ari(y_tr, nhan_all),
        "nmi": nmi(y_tr, nhan_all),
        "sil": float(sil_val),
        "sil_goc16": float(sil_goc16),
        "thoi_gian_s": float(tg),
        "chi_phi": chi_phi_val,
        "medoid_toan_cuc": med_list,
        "nhan_toan_bo": nhan_all,
    }


def _chay_mot_seed_dk(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    theo_d: dict[int, list[int]],
    n_mau: int,
    seed: int,
    co_out: bool,
    chay_baseline: bool,
    gioi_han_blas: bool = False,
) -> list[dict[str, Any]]:
    """Chạy trọn một cặp (điều kiện, seed) trên lưới (d, k)."""
    if gioi_han_blas:
        os.environ.setdefault("OMP_NUM_THREADS", "1")
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        os.environ.setdefault("MKL_NUM_THREADS", "1")

    t_s = time.perf_counter()
    ten_dk = "ngoai_lai" if co_out else "sach"
    du_lieu = _chuan_bi_khong_gian(X_tr, y_tr, n_mau=n_mau, seed=seed, co_ngoai_lai=co_out, chuan_hoa=True)
    hang: list[dict[str, Any]] = []
    can_sil16: list[tuple[int, np.ndarray]] = []

    for d, k_list in theo_d.items():
        space = _lay_ma_tran_d_chieu(du_lieu, d)
        t0 = time.perf_counter()
        D_sub = ma_tran_khoang_cach(space[du_lieu["idx_mau"]], co_khoi=1024)
        t_dist = time.perf_counter() - t0

        rows_d, nhan_d = [], []
        for kc in k_list:
            for algo in ("pam", "kmeans"):
                kq = chay_mot(
                    du_lieu, d=d, kc=kc, seed=seed, thuat_toan=algo,
                    co_ngoai_lai=co_out, D_sub=D_sub if algo == "pam" else None,
                    t_dist=t_dist if algo == "pam" else 0.0, tinh_sil=False,
                )
                nhan_all = kq.pop("nhan_toan_bo")
                kq.pop("medoid_toan_cuc", None)
                rows_d.append(kq)
                nhan_d.append(nhan_all)

        # Tính Silhouette toàn khối 1 lần cho mọi phân hoạch cùng chiều d
        for kq, sil_v, nhan_all in zip(rows_d, silhouette_nhieu_phan_hoach(space, nhan_d, co_khoi=1024), nhan_d):
            kq["sil"] = float(sil_v)
            if d >= du_lieu["Z_tr"].shape[1]:
                kq["sil_goc16"] = float(sil_v)
            elif kq["kc"] == 7:
                can_sil16.append((len(hang), nhan_all))
            hang.append(kq)

    if can_sil16:
        ds16 = silhouette_nhieu_phan_hoach(du_lieu["Z_tr"], [nh for _, nh in can_sil16], co_khoi=1024)
        for (row_idx, _), s16 in zip(can_sil16, ds16):
            hang[row_idx]["sil_goc16"] = float(s16)

    if chay_baseline:
        for algo, kc_b in (("mot_cum", 1), ("kmeans_chua_chuan_hoa", 7)):
            kq_b = chay_mot(du_lieu, d=16, kc=kc_b, seed=seed, thuat_toan=algo, co_ngoai_lai=co_out)
            kq_b.pop("nhan_toan_bo", None)
            kq_b.pop("medoid_toan_cuc", None)
            hang.append(kq_b)

    print(f"  [Quét] {ten_dk:9s} | seed={seed} | {time.perf_counter() - t_s:.1f}s", flush=True)
    return hang


def quet(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    luoi_d: Iterable[int] = LUOI_D_TNB,
    luoi_kc: Iterable[int] = LUOI_KC_TNB,
    seeds: Iterable[int] = SEEDS_DAY_DU,
    ngoai_lai: bool | Iterable[bool] = (False, True),
    n_mau: int = N_MAU_DAY_DU,
    cap_dk_bo_sung: Iterable[tuple[int, int]] | None = None,
    chay_baseline: bool = True,
    thu_muc_checkpoint: Path | None = None,
    workers: int = 1,
) -> pd.DataFrame:
    """Quét toàn bộ lưới (d, k) × seeds × sạch/ngoại lai (hỗ trợ song song theo seed)."""
    del thu_muc_checkpoint
    dk_set = {(int(d), int(k)) for d in luoi_d for k in luoi_kc}
    if cap_dk_bo_sung is not None:
        dk_set.update((int(d), int(k)) for d, k in cap_dk_bo_sung)

    theo_d: dict[int, list[int]] = {}
    for d, k in sorted(dk_set):
        theo_d.setdefault(d, []).append(k)

    dk_list = [ngoai_lai] if isinstance(ngoai_lai, bool) else [bool(v) for v in ngoai_lai]
    nhiem_vu = [(co_out, int(seed)) for co_out in dk_list for seed in seeds]
    hang: list[dict[str, Any]] = []

    if int(workers) <= 1 or len(nhiem_vu) <= 1:
        for co_out, seed in nhiem_vu:
            hang.extend(_chay_mot_seed_dk(X_tr, y_tr, theo_d, n_mau, seed, co_out, chay_baseline, False))
    else:
        with ProcessPoolExecutor(max_workers=int(workers)) as pool:
            futs = [
                pool.submit(_chay_mot_seed_dk, X_tr, y_tr, theo_d, n_mau, seed, co_out, chay_baseline, True)
                for co_out, seed in nhiem_vu
            ]
            for fut in as_completed(futs):
                hang.extend(fut.result())

    cot = ["dieu_kien", "thuat_toan", "d", "kc", "seed", "ari", "nmi", "sil", "sil_goc16", "thoi_gian_s", "chi_phi"]
    return pd.DataFrame(hang)[cot]


def _std_ddof1(s: pd.Series) -> float:
    return float(np.std(s, ddof=1)) if len(s) > 1 else 0.0


def tong_hop(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Gộp kết quả nhiều seed thành Mean ± SD cho dữ liệu sạch, ngoại lai và bảng Trước–Sau."""
    def _nhom(sub: pd.DataFrame) -> pd.DataFrame:
        return (
            sub.groupby(["dieu_kien", "thuat_toan", "d", "kc"], as_index=False)
            .agg(
                ari_mean=("ari", "mean"), ari_std=("ari", _std_ddof1),
                nmi_mean=("nmi", "mean"), nmi_std=("nmi", _std_ddof1),
                sil_mean=("sil", "mean"), sil_std=("sil", _std_ddof1),
                sil_goc16_mean=("sil_goc16", "mean"), sil_goc16_std=("sil_goc16", _std_ddof1),
                time_mean=("thoi_gian_s", "mean"), time_std=("thoi_gian_s", _std_ddof1),
                so_seed=("seed", "nunique"),
            )
            .sort_values(["thuat_toan", "d", "kc"])
            .reset_index(drop=True)
        )

    df_sach = _nhom(df[df["dieu_kien"] == "sach"])
    df_out = _nhom(df[df["dieu_kien"] == "ngoai_lai"])

    keys = ["thuat_toan", "d", "kc"]
    m = pd.merge(
        df[df["dieu_kien"] == "sach"][keys + ["seed", "ari", "nmi", "sil", "thoi_gian_s"]],
        df[df["dieu_kien"] == "ngoai_lai"][keys + ["seed", "ari", "nmi", "sil", "thoi_gian_s"]],
        on=keys + ["seed"],
        suffixes=("_sach", "_ngoai_lai"),
    )
    m["delta_ari"] = m["ari_ngoai_lai"] - m["ari_sach"]
    m["delta_nmi"] = m["nmi_ngoai_lai"] - m["nmi_sach"]

    df_ts = (
        m.groupby(keys, as_index=False)
        .agg(
            ari_sach_mean=("ari_sach", "mean"), ari_sach_std=("ari_sach", _std_ddof1),
            ari_ngoai_lai_mean=("ari_ngoai_lai", "mean"), ari_ngoai_lai_std=("ari_ngoai_lai", _std_ddof1),
            delta_ari_mean=("delta_ari", "mean"), delta_ari_std=("delta_ari", _std_ddof1),
            nmi_sach_mean=("nmi_sach", "mean"), nmi_ngoai_lai_mean=("nmi_ngoai_lai", "mean"),
            delta_nmi_mean=("delta_nmi", "mean"),
            sil_sach_mean=("sil_sach", "mean"), sil_sach_std=("sil_sach", _std_ddof1),
            sil_ngoai_lai_mean=("sil_ngoai_lai", "mean"), sil_ngoai_lai_std=("sil_ngoai_lai", _std_ddof1),
            time_sach_mean=("thoi_gian_s_sach", "mean"), time_sach_std=("thoi_gian_s_sach", _std_ddof1),
            time_ngoai_lai_mean=("thoi_gian_s_ngoai_lai", "mean"), time_ngoai_lai_std=("thoi_gian_s_ngoai_lai", _std_ddof1),
        )
        .sort_values(keys)
        .reset_index(drop=True)
    )
    return df_sach, df_out, df_ts


def _fmt_ms(mean: float, std: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f}±{std:.{digits}f}"


def xuat_benchmark_table(bang_truoc_sau: pd.DataFrame) -> dict[str, list[dict[str, Any]]]:
    """Định dạng bảng tóm tắt JSON cho giao diện web theo từng số chiều d."""
    out: dict[str, list[dict[str, Any]]] = {}
    for d in sorted(bang_truoc_sau["d"].unique()):
        p = bang_truoc_sau[(bang_truoc_sau["d"] == d) & (bang_truoc_sau["thuat_toan"] == "pam")].set_index("kc")
        k = bang_truoc_sau[(bang_truoc_sau["d"] == d) & (bang_truoc_sau["thuat_toan"] == "kmeans")].set_index("kc")
        ks = sorted(set(p.index).intersection(k.index))
        if not ks:
            continue
        out[str(int(d))] = [
            {
                "k": int(kc),
                "cMed": _fmt_ms(p.loc[kc, "ari_sach_mean"], p.loc[kc, "ari_sach_std"]),
                "cKm": _fmt_ms(k.loc[kc, "ari_sach_mean"], k.loc[kc, "ari_sach_std"]),
                "cSil": _fmt_ms(p.loc[kc, "sil_sach_mean"], p.loc[kc, "sil_sach_std"]),
                "cSilKm": _fmt_ms(k.loc[kc, "sil_sach_mean"], k.loc[kc, "sil_sach_std"]),
                "cTime": _fmt_ms(p.loc[kc, "time_sach_mean"], p.loc[kc, "time_sach_std"], 2),
                "oMed": _fmt_ms(p.loc[kc, "ari_ngoai_lai_mean"], p.loc[kc, "ari_ngoai_lai_std"]),
                "oKm": _fmt_ms(k.loc[kc, "ari_ngoai_lai_mean"], k.loc[kc, "ari_ngoai_lai_std"]),
                "oSil": _fmt_ms(p.loc[kc, "sil_ngoai_lai_mean"], p.loc[kc, "sil_ngoai_lai_std"]),
                "oTime": _fmt_ms(p.loc[kc, "time_ngoai_lai_mean"], p.loc[kc, "time_ngoai_lai_std"], 2),
                "dMed": round(float(p.loc[kc, "delta_ari_mean"]), 4),
                "dKm": round(float(k.loc[kc, "delta_ari_mean"]), 4),
            }
            for kc in ks
        ]
    return out


def kiem_dinh_wilcoxon(df: pd.DataFrame, cac_d: Iterable[int] = (2, 4, 16), kc: int = 7) -> pd.DataFrame:
    """Kiểm định Wilcoxon ghép cặp giữa PAM và K-Means theo đúng cùng seed."""
    hang: list[dict[str, Any]] = []
    for d in cac_d:
        sub_s = df[(df["dieu_kien"] == "sach") & (df["d"] == d) & (df["kc"] == kc)]
        sub_o = df[(df["dieu_kien"] == "ngoai_lai") & (df["d"] == d) & (df["kc"] == kc)]
        ps = sub_s[sub_s["thuat_toan"] == "pam"].set_index("seed")
        ks = sub_s[sub_s["thuat_toan"] == "kmeans"].set_index("seed")
        po = sub_o[sub_o["thuat_toan"] == "pam"].set_index("seed")
        ko = sub_o[sub_o["thuat_toan"] == "kmeans"].set_index("seed")
        seeds = sorted(set(ps.index) & set(ks.index) & set(po.index) & set(ko.index))
        if not seeds:
            continue

        cap_so = [
            ("ARI_sach_PAM_vs_KMeans", ps.loc[seeds, "ari"].to_numpy(), ks.loc[seeds, "ari"].to_numpy()),
            ("ARI_ngoai_lai_PAM_vs_KMeans", po.loc[seeds, "ari"].to_numpy(), ko.loc[seeds, "ari"].to_numpy()),
            ("Sil_sach_PAM_vs_KMeans", ps.loc[seeds, "sil"].to_numpy(), ks.loc[seeds, "sil"].to_numpy()),
            ("Delta_ARI_PAM_vs_KMeans", po.loc[seeds, "ari"].to_numpy() - ps.loc[seeds, "ari"].to_numpy(), ko.loc[seeds, "ari"].to_numpy() - ks.loc[seeds, "ari"].to_numpy()),
            ("Time_sach_PAM_vs_KMeans", ps.loc[seeds, "thoi_gian_s"].to_numpy(), ks.loc[seeds, "thoi_gian_s"].to_numpy()),
        ]
        for ten, a, b in cap_so:
            if np.allclose(a - b, 0.0):
                stat, p_val = 0.0, 1.0
            else:
                res_w = wilcoxon(a, b, zero_method="wilcox", alternative="two-sided")
                stat, p_val = float(res_w.statistic), float(res_w.pvalue)
            hang.append({
                "phep_so": ten, "d": int(d), "kc": int(kc), "so_cap_seed": len(seeds),
                "trung_binh_pam": float(np.mean(a)), "trung_binh_kmeans": float(np.mean(b)),
                "chenh_lech_tb": float(np.mean(a - b)),
                "wilcoxon_stat": stat, "p_value": p_val, "co_y_nghia_005": bool(p_val < 0.05),
            })
    return pd.DataFrame(hang)


def phan_lop_moc_tren(X: np.ndarray, y: np.ndarray, seed: int = HAT_GIONG) -> tuple[pd.DataFrame, pd.DataFrame, Pipeline]:
    """Baseline sàn (Dummy phổ biến nhất) và Mốc trên có giám sát (Random Forest + CV 5-fold)."""
    data = chia_phan_tang(X, y, ty_le_test=TY_LE_KIEM_TRA, seed=seed)
    X_tr, X_te, y_tr, y_te = data[0], data[1], data[2], data[3]
    y_tr_int, ten_lop = ma_hoa_nhan(y_tr)
    lop_map = {c: i for i, c in enumerate(ten_lop)}
    y_te_int = np.array([lop_map[str(v)] for v in y_te], dtype=np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=int(seed))

    cau_hinh = [
        ("Dummy_LopPhoBienNhat", 16, Pipeline([("clf", DummyClassifier(strategy="most_frequent"))])),
        ("RF_16D_StandardScaler", 16, Pipeline([("scaler", StandardScaler()), ("clf", RandomForestClassifier(n_estimators=200, random_state=int(seed), n_jobs=-1))])),
        ("RF_PCA_d4_StandardScaler", 4, Pipeline([("scaler", StandardScaler()), ("pca", SklearnPCA(n_components=4, random_state=int(seed))), ("clf", RandomForestClassifier(n_estimators=200, random_state=int(seed), n_jobs=-1))])),
        ("RF_PCA_d2_StandardScaler", 2, Pipeline([("scaler", StandardScaler()), ("pca", SklearnPCA(n_components=2, random_state=int(seed))), ("clf", RandomForestClassifier(n_estimators=200, random_state=int(seed), n_jobs=-1))])),
        ("RF_PCA_d7_StandardScaler", 7, Pipeline([("scaler", StandardScaler()), ("pca", SklearnPCA(n_components=7, random_state=int(seed))), ("clf", RandomForestClassifier(n_estimators=200, random_state=int(seed), n_jobs=-1))])),
    ]

    hang, cm_rf, rf_16d = [], None, None
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    for ten, dim, pipe in cau_hinh:
        cv_res = cross_validate(pipe, X_tr, y_tr_int, cv=cv, scoring=("accuracy", "f1_macro"))
        pipe.fit(X_tr, y_tr_int)
        pred = pipe.predict(X_te)
        hang.append({
            "cau_hinh": ten, "so_chieu": dim,
            "test_accuracy": float(accuracy_score(y_te_int, pred)),
            "test_f1_macro": float(f1_score(y_te_int, pred, average="macro", zero_division=0)),
            "test_f1_weighted": float(f1_score(y_te_int, pred, average="weighted", zero_division=0)),
            "test_ari": ari(y_te, pred), "test_nmi": nmi(y_te, pred),
            "cv5_accuracy_mean": float(np.mean(cv_res["test_accuracy"])),
            "cv5_accuracy_std": float(np.std(cv_res["test_accuracy"], ddof=1)),
            "cv5_f1_macro_mean": float(np.mean(cv_res["test_f1_macro"])),
            "cv5_f1_macro_std": float(np.std(cv_res["test_f1_macro"], ddof=1)),
        })
        if ten == "RF_16D_StandardScaler":
            rf_16d = pipe
            cm_rf = pd.DataFrame(confusion_matrix(y_te_int, pred), index=ten_lop, columns=[f"Du_doan_{c}" for c in ten_lop])

    assert rf_16d is not None and cm_rf is not None
    return pd.DataFrame(hang), cm_rf, rf_16d


def khao_sat_nhom_dac_trung(X_tr: np.ndarray, y_tr: np.ndarray, seeds: Iterable[int], n_mau: int) -> pd.DataFrame:
    """So sánh 12 cột đo thẳng vs 4 ShapeFactor dẫn xuất vs cả 16 cột (k = 7)."""
    nhom = {"12_cot_doc_thang": list(range(12)), "4_he_so_dan_xuat": list(range(12, 16)), "ca_16_cot": list(range(16))}
    hang: list[dict[str, Any]] = []

    for seed in [int(s) for s in seeds]:
        idx_mau = lay_mau_con(y_tr, n_mau=n_mau, seed=seed)
        X_out, _ = tiem_ngoai_lai(X_tr, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI, cot=COT_NGOAI_LAI, seed=seed)
        for ten_dk, X_dk in (("sach", X_tr), ("ngoai_lai", X_out)):
            Z_dk = ap_chuan_hoa(khop_chuan_hoa(X_dk), X_dk)
            for ten_nhom, cols in nhom.items():
                sp = Z_dk[:, cols]
                D_sub = ma_tran_khoang_cach(sp[idx_mau], co_khoi=1024)
                nh_pam = gan_medoid(sp, sp[idx_mau[pam(D_sub, k=7)["medoid"]]])
                nh_km, _ = gan_gan_nhat(sp, kmeans(sp[idx_mau], k=7, n_init=N_INIT_KMEANS, seed=seed)["tam"])
                sil_p, sil_k = silhouette_nhieu_phan_hoach(sp, [nh_pam, nh_km], co_khoi=1024)
                hang.append({
                    "nhom_dac_trung": ten_nhom, "so_cot": len(cols), "dieu_kien": ten_dk, "seed": seed,
                    "ari_pam": ari(y_tr, nh_pam), "sil_pam": sil_p,
                    "ari_kmeans": ari(y_tr, nh_km), "sil_kmeans": sil_k,
                })

    return (
        pd.DataFrame(hang)
        .groupby(["nhom_dac_trung", "so_cot", "dieu_kien"], as_index=False)
        .agg(
            ari_pam_mean=("ari_pam", "mean"), ari_pam_std=("ari_pam", _std_ddof1),
            ari_kmeans_mean=("ari_kmeans", "mean"), ari_kmeans_std=("ari_kmeans", _std_ddof1),
            sil_pam_mean=("sil_pam", "mean"), sil_kmeans_mean=("sil_kmeans", "mean"),
        )
    )


def chay_mo_rong_ward(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    cm_rf: pd.DataFrame,
    n_mau_coph: int = N_MAU_DAY_DU,
    chay_toan_bo_train: bool = True,
    thu_muc_luu: Path = THU_MUC_BANG,
) -> dict[str, Any]:
    """Hướng mở rộng B: Gom cụm phân cấp Ward (tự viết), cắt k=2..15, Dendrogram & đối chiếu RF."""
    Z_tr = ap_chuan_hoa(khop_chuan_hoa(X_tr), X_tr)
    classes = sorted(str(c) for c in np.unique(y_tr))
    tam_7 = np.vstack([Z_tr[y_tr == c].mean(axis=0) for c in classes])
    Z_7 = ward(tam_7)
    coph_7 = cophenetic(tam_7, Z_7)

    # Lưu bảng lịch sử 6 bước gộp của 7 tâm giống đậu
    names = {i: c for i, c in enumerate(classes)}
    hang_7 = []
    for s, row in enumerate(Z_7):
        c1, c2, h, sz = int(row[0]), int(row[1]), float(row[2]), int(row[3])
        names[7 + s] = f"({names[c1]} + {names[c2]})"
        hang_7.append({"buoc": s + 1, "nhanh_1": names[c1], "nhanh_2": names[c2], "chieu_cao_ward": h, "so_giong": sz})
    df_7giong = pd.DataFrame(hang_7)
    df_7giong.to_csv(thu_muc_luu / "mo_rong_ward_7giong.csv", index=False, encoding="utf-8-sig")
    np.save(thu_muc_luu / "mo_rong_ward_Z_7giong.npy", Z_7)

    # Chạy Ward trên toàn bộ hạt Train (hoặc mẫu khi --nhanh) & cắt k = 2..15
    if chay_toan_bo_train:
        X_w, y_w = Z_tr, y_tr
    else:
        idx_w = lay_mau_con(y_tr, n_mau=n_mau_coph, seed=HAT_GIONG)
        X_w, y_w = Z_tr[idx_w], y_tr[idx_w]

    Z_w = ward(X_w)
    df_quet = pd.DataFrame(quet_ward(X_w, y_w, Z=Z_w, k_list=LUOI_KC_WARD, ham_ari=ari))
    df_quet.to_csv(thu_muc_luu / "mo_rong_ward_quet_k.csv", index=False, encoding="utf-8-sig")

    k_tot = int(df_quet.loc[df_quet["ari"].idxmax(), "k"])
    bang_cheo(y_w, cat_cay(Z_w, k_tot)).to_csv(thu_muc_luu / "mo_rong_ward_bang_cheo.csv", encoding="utf-8-sig")
    bang_cheo(y_w, cat_cay(Z_w, 7)).to_csv(thu_muc_luu / "mo_rong_ward_bang_cheo_k7.csv", encoding="utf-8-sig")

    # Đối chiếu khớp SciPy & tính tương quan cophenetic trên mẫu phân tầng
    idx_coph = lay_mau_con(y_tr, n_mau=min(n_mau_coph, len(y_tr)), seed=HAT_GIONG)
    Z_coph = ward(Z_tr[idx_coph])
    coph_mau = cophenetic(Z_tr[idx_coph], Z_coph)
    Z_ref_sp = ward_scipy(Z_tr[idx_coph], k=7)["Z"]
    max_lech_scipy = float(np.max(np.abs(Z_coph[:, 2] - Z_ref_sp[:, 2])))

    # Xếp hạng 21 cặp giống bị Random Forest nhầm lẫn nhiều nhất
    tat_ca_cap = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, b = classes[i], classes[j]
            sl = int(cm_rf.loc[a, f"Du_doan_{b}"] + cm_rf.loc[b, f"Du_doan_{a}"])
            tat_ca_cap.append({"cap": [a, b], "so_nham_rf": sl})
    tat_ca_cap.sort(key=lambda r: r["so_nham_rf"], reverse=True)

    c1_0, c2_0 = int(Z_7[0, 0]), int(Z_7[0, 1])
    cap_gan = sorted([classes[c1_0], classes[c2_0]])
    hang_rf, so_nham = next((idx + 1, r["so_nham_rf"]) for idx, r in enumerate(tat_ca_cap) if sorted(r["cap"]) == cap_gan)

    tom_tat = {
        "so_hat_ward": int(len(X_w)),
        "k_tot_ari": k_tot,
        "ari_k_tot": float(df_quet.loc[df_quet["k"] == k_tot, "ari"].iloc[0]),
        "sil_k_tot": float(df_quet.loc[df_quet["k"] == k_tot, "silhouette"].iloc[0]),
        "ari_k7": float(df_quet.loc[df_quet["k"] == 7, "ari"].iloc[0]),
        "sil_k7": float(df_quet.loc[df_quet["k"] == 7, "silhouette"].iloc[0]),
        "cophenetic_7giong": float(coph_7),
        "cophenetic_mau": float(coph_mau),
        "n_mau_cophenetic": int(len(idx_coph)),
        "max_lech_scipy": max_lech_scipy,
        "cap_gan_nhat_ward": cap_gan,
        "chieu_cao_gop_dau_7giong": float(Z_7[0, 2]),
        "so_nham_rf_cap_gan_nhat": int(so_nham),
        "hang_nham_rf_trong_21_cap": int(hang_rf),
        "top5_cap_nham_rf": tat_ca_cap[:5],
        "thu_tu_giong": classes,
    }
    with open(thu_muc_luu / "mo_rong_ward_kiem_chung.json", "w", encoding="utf-8") as f:
        json.dump(tom_tat, f, ensure_ascii=False, indent=2)
    return {"quet_k": df_quet, "giong7": df_7giong, "tom_tat": tom_tat}


def _nguong_p99(space: np.ndarray, tam: np.ndarray) -> np.ndarray:
    """Phân vị thứ 99 khoảng cách nội cụm phục vụ cảnh báo ngoại lai trên app."""
    nhan, d_min = gan_gan_nhat(space, tam)
    return np.array([float(np.percentile(d_min[nhan == c], 99)) if np.any(nhan == c) else 0.0 for c in range(len(tam))])


def luu_mo_hinh(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    seed: int = HAT_GIONG,
    n_mau: int = N_MAU_DAY_DU,
    rf_16d: Pipeline | None = None,
    thu_muc_mo_hinh: Path = THU_MUC_MO_HINH,
) -> None:
    """Đóng gói các mô hình chuẩn sạch sang `app/models/` để chạy web offline."""
    thu_muc_mo_hinh.mkdir(parents=True, exist_ok=True)
    scaler = khop_chuan_hoa(X_tr)
    Z_tr = ap_chuan_hoa(scaler, X_tr)
    pca_mh = khop_pca(Z_tr)
    idx_mau = lay_mau_con(y_tr, n_mau=n_mau, seed=seed)

    joblib.dump(scaler, thu_muc_mo_hinh / "scaler.joblib")
    joblib.dump(pca_mh, thu_muc_mo_hinh / "pca_svd.joblib")

    pam_dict, km_dict = {}, {}
    for d in (4, 7, 16):
        sp = Z_tr if d == 16 else chieu(pca_mh, Z_tr, d)
        res_p = pam(ma_tran_khoang_cach(sp[idx_mau], co_khoi=1024), k=7)
        med_g = idx_mau[res_p["medoid"]]
        pam_dict[f"d{d}"] = {
            "medoid_idx_train": med_g, "medoid_toa_do": sp[med_g],
            "chi_phi": float(res_p["chi_phi"]), "lich_su_chi_phi": res_p["lich_su_chi_phi"],
            "p99_dist": _nguong_p99(sp, sp[med_g]),
        }
        res_k = kmeans(sp, k=7, n_init=N_INIT_KMEANS, max_iter=300, tol=1e-4, seed=seed)
        km_dict[f"d{d}"] = {"tam": res_k["tam"], "sse": float(res_k["sse"]), "p99_dist": _nguong_p99(sp, res_k["tam"])}

    joblib.dump(pam_dict, thu_muc_mo_hinh / "pam_k7.joblib")
    joblib.dump(km_dict, thu_muc_mo_hinh / "kmeans_k7.joblib")

    res_raw = kmeans(X_tr, k=7, n_init=N_INIT_KMEANS, max_iter=300, tol=1e-4, seed=seed)
    joblib.dump({"tam": res_raw["tam"], "sse": float(res_raw["sse"]), "p99_dist": _nguong_p99(X_tr, res_raw["tam"])}, thu_muc_mo_hinh / "kmeans_raw_k7.joblib")

    if rf_16d is not None:
        joblib.dump(rf_16d, thu_muc_mo_hinh / "rf_moc_tren.joblib")


def _don_dep_file_cu(thu_muc_luu: Path) -> None:
    """Xóa các tệp Hướng A Mahalanobis và checkpoint cũ nếu còn sót lại."""
    for p in thu_muc_luu.glob("mo_rong_mahalanobis_*.csv"):
        p.unlink(missing_ok=True)
    shutil.rmtree(thu_muc_luu / "checkpoints", ignore_errors=True)
    p_hinh_cu = ROOT_DIR / "results" / "hinh" / "hinh_14_mo_rong_mahalanobis.png"
    p_hinh_cu.unlink(missing_ok=True)


def main(nhanh: bool = False, workers: int = 1) -> dict[str, Any]:
    """Chạy trọn bộ pipeline thực nghiệm DA-14 từ dữ liệu đến bảng kết quả và mô hình."""
    t0 = time.perf_counter()
    THU_MUC_BANG.mkdir(parents=True, exist_ok=True)
    _don_dep_file_cu(THU_MUC_BANG)
    warnings.filterwarnings("ignore", category=UserWarning)

    seeds = SEEDS_NHANH if nhanh else SEEDS_DAY_DU
    n_mau = N_MAU_NHANH if nhanh else N_MAU_DAY_DU
    luoi_kc = [2, 4, 7, 10] if nhanh else LUOI_KC_TNB
    cap_bo_sung = None if nhanh else [(d, 7) for d in LUOI_D_TNA]

    _, X_df, y_s = doc_va_kiem_ke()
    X_all, y_all = X_df.to_numpy(dtype=np.float64), y_s.to_numpy(dtype=str)
    X_tr, _, y_tr, _, _, _ = chia_phan_tang(X_all, y_all, ty_le_test=TY_LE_KIEM_TRA, seed=HAT_GIONG)

    print(f"\n=== CHẠY THỰC NGHIỆM DA-14 ({'NHANH' if nhanh else 'ĐẦY ĐỦ 10 SEEDS'}, workers={workers}) ===")
    do_bo_nho(cac_n=(500, 1000, 2000) if nhanh else (1000, 2000, 3000, 5000), duong_dan_luu=THU_MUC_BANG / "bo_nho_ma_tran.csv")

    tiem_log = {
        str(s): {
            "seed": int(s), "cot": COT_NGOAI_LAI, "so_hat_tiem": len(info["idx"]),
            "idx": list(info["idx"]), "he_so": [round(float(v), 4) for v in info["he_so"]],
        }
        for s in seeds
        for _, info in [tiem_ngoai_lai(X_tr, ty_le=TY_LE_NGOAI_LAI, he_so=HE_SO_NGOAI_LAI, cot=COT_NGOAI_LAI, seed=s)]
    }
    with open(THU_MUC_BANG / "tiem_ngoai_lai_seed.json", "w", encoding="utf-8") as f:
        json.dump(tiem_log, f, ensure_ascii=False, indent=2)

    df_tho = quet(X_tr, y_tr, luoi_d=LUOI_D_TNB, luoi_kc=luoi_kc, seeds=seeds, ngoai_lai=(False, True), n_mau=n_mau, cap_dk_bo_sung=cap_bo_sung, workers=workers)
    df_sach, df_out, df_ts = tong_hop(df_tho)
    df_tho.to_csv(THU_MUC_BANG / "ket_qua_tho.csv", index=False, encoding="utf-8-sig")
    df_sach.to_csv(THU_MUC_BANG / "bang_chinh_sach.csv", index=False, encoding="utf-8-sig")
    df_out.to_csv(THU_MUC_BANG / "bang_phu_ngoai_lai.csv", index=False, encoding="utf-8-sig")
    df_ts.to_csv(THU_MUC_BANG / "bang_truoc_sau.csv", index=False, encoding="utf-8-sig")
    with open(THU_MUC_BANG / "benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(xuat_benchmark_table(df_ts), f, ensure_ascii=False, indent=2)

    df_wil = kiem_dinh_wilcoxon(df_tho, cac_d=LUOI_D_TNB, kc=7)
    df_wil.to_csv(THU_MUC_BANG / "kiem_dinh_wilcoxon.csv", index=False, encoding="utf-8-sig")

    # Bảng chéo k = 7 (PCA d = 4) và k_sil = 2 (16D) cho phân tích hạt nhầm lẫn
    du_lieu_0 = _chuan_bi_khong_gian(X_tr, y_tr, n_mau=n_mau, seed=HAT_GIONG, co_ngoai_lai=False)
    bang_cheo(y_tr, chay_mot(du_lieu_0, d=4, kc=7, seed=HAT_GIONG, thuat_toan="pam", tinh_sil=False)["nhan_toan_bo"]).to_csv(THU_MUC_BANG / "bang_cheo_k7.csv", encoding="utf-8-sig")
    bang_cheo(y_tr, chay_mot(du_lieu_0, d=16, kc=2, seed=HAT_GIONG, thuat_toan="pam", tinh_sil=False)["nhan_toan_bo"]).to_csv(THU_MUC_BANG / "bang_cheo_k_sil.csv", encoding="utf-8-sig")

    df_rf, cm_rf, rf_16d = phan_lop_moc_tren(X_all, y_all, seed=HAT_GIONG)
    df_rf.to_csv(THU_MUC_BANG / "phan_lop_moc_tren.csv", index=False, encoding="utf-8-sig")
    cm_rf.to_csv(THU_MUC_BANG / "ma_tran_nham_lan_rf.csv", encoding="utf-8-sig")

    df_nhom = khao_sat_nhom_dac_trung(X_tr, y_tr, seeds=seeds, n_mau=n_mau)
    df_nhom.to_csv(THU_MUC_BANG / "khao_sat_nhom_dac_trung.csv", index=False, encoding="utf-8-sig")

    mo_rong_ward = chay_mo_rong_ward(X_tr, y_tr, cm_rf=cm_rf, n_mau_coph=n_mau, chay_toan_bo_train=not nhanh, thu_muc_luu=THU_MUC_BANG)
    luu_mo_hinh(X_tr, y_tr, seed=HAT_GIONG, n_mau=n_mau, rf_16d=rf_16d)

    print(f"[OK] Hoàn tất thực nghiệm trong {time.perf_counter() - t0:.1f}s -> {THU_MUC_BANG}")
    return {"tho": df_tho, "truoc_sau": df_ts, "wilcoxon": df_wil, "rf": df_rf, "nhom": df_nhom, "ward": mo_rong_ward}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chạy pipeline thực nghiệm DA-14")
    parser.add_argument("--nhanh", action="store_true", help="Chạy nhanh 2 seeds (n=600) để kiểm thử")
    parser.add_argument("--tat-ca", action="store_true", help="Chạy đầy đủ 10 seeds + Ward toàn bộ tập Train")
    parser.add_argument("--workers", type=int, default=0, help="Số tiến trình chạy song song theo seed (0 = tự chọn)")
    args = parser.parse_args()
    la_nhanh = args.nhanh and not args.tat_ca
    so_workers = args.workers if args.workers > 0 else (1 if la_nhanh else min(3, os.cpu_count() or 1))
    main(nhanh=la_nhanh, workers=so_workers)
