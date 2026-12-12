"""Sinh toàn bộ biểu đồ thực nghiệm cho báo cáo DA-14 từ dữ liệu trong `results/`.

Quy ước 07b:
- Tách riêng bước chạy thí nghiệm (`experiments/chay.py`) và bước vẽ hình (`analysis/ve_hinh.py`).
- Script này KHÔNG huấn luyện lại mô hình; mọi con số được đọc trực tiếp từ
  `results/bang/*.csv` và các mô hình đã lưu trong `app/models/*.joblib`.
- Nếu 6 hình EDA (`hinh_01..hinh_06`) chưa tồn tại trên máy sạch, script tự động gọi
  `analysis/kham_pha.py` để bảo đảm đúng 3 lệnh trong README sinh trọn bộ 14 hình.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.kham_pha import chay_kham_pha
from data.nap import doc_va_kiem_ke
from data.tien_xu_ly import ap_chuan_hoa, chia_phan_tang
from experiments.cau_hinh import HAT_GIONG, TY_LE_KIEM_TRA
from models.khoang_cach import gan_gan_nhat
from models.giam_chieu import chieu
from models.phan_cap import ve_cay_ward

plt.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_theme(style="whitegrid", context="notebook")

THU_MUC_BANG = ROOT_DIR / "results" / "bang"
THU_MUC_HINH = ROOT_DIR / "results" / "hinh"
THU_MUC_MO_HINH = ROOT_DIR / "app" / "models"

# Bảng màu phân biệt tốt cho người mù màu đỏ-lục (Okabe-Ito inspired)
MAU_PAM = "#0F766E"      # Xanh lục lam đậm
MAU_KMEANS = "#2563EB"   # Xanh dương đậm
MAU_SIL = "#D97706"      # Cam hổ phách
MAU_OUTLIER = "#DC2626"  # Đỏ cảnh báo
MAU_RF = "#7C3AED"       # Tím mốc trên


def _dam_bao_hinh_eda() -> None:
    eda_files = [
        "hinh_01_heatmap_tuong_quan.png",
        "hinh_02_boxplot_kich_thuoc.png",
        "hinh_03_scatter_area_perimeter.png",
        "hinh_04_phuong_sai_tich_luy_pca.png",
        "hinh_05_bar_so_luong_giong_dau.png",
        "hinh_06_kde_ty_le_khung_hinh.png",
    ]
    if any(not (THU_MUC_HINH / f).exists() for f in eda_files):
        print("[Info] Chưa đủ 6 hình EDA -> tự động chạy analysis/kham_pha.py...")
        chay_kham_pha()


def ve_hinh_07_hoi_tu_swap() -> Path:
    """Hình 7: Tổng chi phí PAM giảm nghiêm ngặt qua các bước SWAP (chứng minh hội tụ)."""
    pam_data = joblib.load(THU_MUC_MO_HINH / "pam_k7.joblib")
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))

    cau_hinh = [
        ("d4", "Không gian PCA d = 4 (95,0% phương sai)", MAU_PAM),
        ("d16", "Không gian chuẩn hóa gốc d = 16 (100% phương sai)", MAU_KMEANS),
    ]
    for ax, (key, title, color) in zip(axes, cau_hinh):
        hist = pam_data[key]["lich_su_chi_phi"]
        buoc = np.arange(len(hist))
        ax.plot(buoc, hist, marker="o", linewidth=2.4, markersize=7, color=color, label="Tổng chi phí PAM (tổng khoảng cách L2)")
        for x, y in zip(buoc, hist):
            ax.annotate(f"{y:.1f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5)
        giam = hist[0] - hist[-1]
        giam_pct = (giam / hist[0]) * 100.0 if hist[0] > 0 else 0.0
        ax.set_title(f"{title}\nGiảm {giam:.1f} ({giam_pct:.2f}%) sau {len(hist) - 1} bước SWAP", fontsize=11, fontweight="bold")
        ax.set_xlabel("Bước hoán đổi SWAP (0 = ngay sau pha BUILD)", fontsize=10)
        ax.set_ylabel(r"Tổng chi phí $\sum d(x_i, \mathrm{medoid})$ (đơn vị chuẩn hóa $\sigma$)", fontsize=9.8)
        ax.set_xticks(buoc)
        ax.legend(loc="upper right", frameon=True)
        ax.grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Hình 7: Đường hội tụ đơn điệu của pha SWAP trong thuật toán PAM tự viết (k = 7, n = 3.000)", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_07_hoi_tu_swap_pam.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_08_ba_duong_theo_k(bang_ts: pd.DataFrame) -> Path:
    """Hình 8 (HÌNH TRUNG TÂM): 3 đường ARI K-Medoids, ARI K-Means & Silhouette theo k (Mean ± SD)."""
    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10), sharex=True, sharey=True)
    panels = [
        (0, 0, 16, "sach", "Không gian gốc d = 16 · DỮ LIỆU SẠCH"),
        (0, 1, 16, "ngoai_lai", "Không gian gốc d = 16 · TIÊM 1% NGOẠI LAI"),
        (1, 0, 4, "sach", "Không gian PCA d = 4 (95% PS) · DỮ LIỆU SẠCH"),
        (1, 1, 4, "ngoai_lai", "Không gian PCA d = 4 (95% PS) · TIÊM 1% NGOẠI LAI"),
    ]

    for r, c, d_val, dk, title in panels:
        ax = axes[r, c]
        sub_p = bang_ts[(bang_ts["d"] == d_val) & (bang_ts["thuat_toan"] == "pam")].sort_values("kc")
        sub_k = bang_ts[(bang_ts["d"] == d_val) & (bang_ts["thuat_toan"] == "kmeans")].sort_values("kc")

        ks = sub_p["kc"].to_numpy()
        p_m = sub_p[f"ari_{dk}_mean"].to_numpy()
        p_s = sub_p[f"ari_{dk}_std"].to_numpy()
        k_m = sub_k[f"ari_{dk}_mean"].to_numpy()
        k_s = sub_k[f"ari_{dk}_std"].to_numpy()
        sil_m = sub_p[f"sil_{dk}_mean"].to_numpy()
        sil_s = sub_p[f"sil_{dk}_std"].to_numpy()

        ax.plot(ks, p_m, "-o", color=MAU_PAM, linewidth=2.3, markersize=5.5, label="ARI K-Medoids (PAM)")
        ax.fill_between(ks, p_m - p_s, p_m + p_s, color=MAU_PAM, alpha=0.16)

        ax.plot(ks, k_m, "-s", color=MAU_KMEANS, linewidth=2.3, markersize=5.5, label="ARI K-Means")
        ax.fill_between(ks, k_m - k_s, k_m + k_s, color=MAU_KMEANS, alpha=0.16)

        ax.plot(ks, sil_m, "--^", color=MAU_SIL, linewidth=2.0, markersize=5.5, label="Hệ số bóng Silhouette (PAM)")
        ax.fill_between(ks, sil_m - sil_s, sil_m + sil_s, color=MAU_SIL, alpha=0.14)

        ax.axvline(7, color="#475569", linestyle=":", linewidth=1.4, label="k = 7 (số giống thật)")

        # Ghi chú nhanh tại k=7
        p7 = float(sub_p.loc[sub_p["kc"] == 7, f"ari_{dk}_mean"].iloc[0])
        k7 = float(sub_k.loc[sub_k["kc"] == 7, f"ari_{dk}_mean"].iloc[0])
        ax.annotate(
            f"k=7: PAM={p7:.3f}\nKMeans={k7:.3f}",
            xy=(7, max(p7, k7)),
            xytext=(8.6, min(0.76, max(p7, k7) + 0.05)),
            fontsize=8.8,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.3", fc="#FFFBEB", ec="#D97706", alpha=0.92),
            arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
        )

        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.set_xticks(ks)
        ax.set_ylim(0.15, 0.80)
        ax.grid(True, linestyle="--", alpha=0.4)
        if r == 1:
            ax.set_xlabel("Số cụm k (cụm)", fontsize=10.5)
        if c == 0:
            ax.set_ylabel("Giá trị chỉ số ARI / Silhouette (không đơn vị)", fontsize=10.5)
        if r == 0 and c == 0:
            ax.legend(loc="lower right", fontsize=8.8, frameon=True)

    fig.suptitle(
        "Hình 8 (Trung tâm): Ba đường ARI K-Medoids, ARI K-Means và Hệ số bóng theo số cụm k (Mean ± SD, 10 seeds)",
        fontsize=13,
        fontweight="bold",
        y=0.995,
    )
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_08_ba_duong_ari_sil_theo_k.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_09_quet_pca_va_ngoai_lai(bang_ts: pd.DataFrame) -> Path:
    """Hình 9: Khảo sát số chiều PCA d = 2..16 tại k = 7 — Trước và sau tiêm 1% ngoại lai."""
    sub_p = bang_ts[(bang_ts["kc"] == 7) & (bang_ts["thuat_toan"] == "pam")].sort_values("d")
    sub_k = bang_ts[(bang_ts["kc"] == 7) & (bang_ts["thuat_toan"] == "kmeans")].sort_values("d")
    ds = sub_p["d"].to_numpy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

    # Trái: 4 đường ARI theo d (PAM sạch/ngoại lai & K-Means sạch/ngoại lai)
    ax1.plot(ds, sub_p["ari_sach_mean"], "-o", color=MAU_PAM, lw=2.4, label="PAM — Dữ liệu sạch")
    ax1.fill_between(ds, sub_p["ari_sach_mean"] - sub_p["ari_sach_std"], sub_p["ari_sach_mean"] + sub_p["ari_sach_std"], color=MAU_PAM, alpha=0.14)
    ax1.plot(ds, sub_p["ari_ngoai_lai_mean"], "--o", color="#065F46", lw=2.0, label="PAM — Tiêm 1% ngoại lai")

    ax1.plot(ds, sub_k["ari_sach_mean"], "-s", color=MAU_KMEANS, lw=2.4, label="K-Means — Dữ liệu sạch")
    ax1.fill_between(ds, sub_k["ari_sach_mean"] - sub_k["ari_sach_std"], sub_k["ari_sach_mean"] + sub_k["ari_sach_std"], color=MAU_KMEANS, alpha=0.14)
    ax1.plot(ds, sub_k["ari_ngoai_lai_mean"], "--s", color=MAU_OUTLIER, lw=2.3, label="K-Means — Tiêm 1% ngoại lai")
    ax1.fill_between(ds, sub_k["ari_ngoai_lai_mean"] - sub_k["ari_ngoai_lai_std"], sub_k["ari_ngoai_lai_mean"] + sub_k["ari_ngoai_lai_std"], color=MAU_OUTLIER, alpha=0.12)

    if 4 in set(ds):
        ax1.axvline(4, color="#64748B", linestyle=":", lw=1.4)
        ari_p4 = float(sub_p.loc[sub_p["d"] == 4, "ari_sach_mean"].iloc[0])
        ax1.text(4.15, 0.515, f"d=4 (95% PS)\nPAM đạt {ari_p4:.3f}", fontsize=8.5, color="#334155")
    if 7 in set(ds):
        ax1.axvline(7, color="#0F766E", linestyle=":", lw=1.4)
        ari_p7 = float(sub_p.loc[sub_p["d"] == 7, "ari_sach_mean"].iloc[0])
        ax1.text(7.15, 0.708, f"d=7 (99,6% PS)\nĐỉnh PAM = {ari_p7:.3f}", fontsize=8.5, color=MAU_PAM, fontweight="bold")
    if 5 in set(ds):
        ax1.annotate(
            "Từ d ≥ 5, K-Means sụp\nmạnh khi có 1% ngoại lai!",
            xy=(5, float(sub_k.loc[sub_k["d"] == 5, "ari_ngoai_lai_mean"].iloc[0])),
            xytext=(6.5, 0.535),
            fontsize=8.8,
            fontweight="bold",
            color=MAU_OUTLIER,
            arrowprops=dict(arrowstyle="->", color=MAU_OUTLIER, lw=1.3),
        )

    ax1.set_title("(a) ARI của PAM vs K-Means theo số chiều PCA d (k = 7)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel("Số chiều PCA giữ lại d (thành phần chính)", fontsize=10.5)
    ax1.set_ylabel("Adjusted Rand Index — ARI (không đơn vị)", fontsize=10.5)
    ax1.set_xticks(ds)
    ax1.set_ylim(0.49, 0.74)
    ax1.legend(loc="lower right", fontsize=8.5, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.4)

    # Phải: Mức tụt ΔARI = ARI_ngoại_lai - ARI_sạch theo d
    x = np.arange(len(ds))
    w = 0.38
    ax2.bar(x - w / 2, sub_p["delta_ari_mean"], width=w, color=MAU_PAM, alpha=0.88, label="ΔARI K-Medoids (PAM)")
    ax2.bar(x + w / 2, sub_k["delta_ari_mean"], width=w, color=MAU_OUTLIER, alpha=0.85, label="ΔARI K-Means")
    ax2.axhline(0, color="#1E293B", linewidth=1.0)
    ax2.set_title("(b) Mức tụt ΔARI sau khi tiêm 1% ngoại lai vào Area (×8–12)", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel("Số chiều PCA giữ lại d (thành phần chính)", fontsize=10.5)
    ax2.set_ylabel("ΔARI = ARI(ngoại lai) − ARI(sạch) (không đơn vị)", fontsize=10.5)
    ax2.set_xticks(x)
    ax2.set_xticklabels(ds)
    ax2.set_ylim(-0.115, 0.008)
    ax2.legend(loc="lower left", fontsize=8.8, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Hình 9: Ảnh hưởng của giảm chiều PCA (d = 2..16) lên hiệu năng và độ bền trước 1% ngoại lai (10 seeds)", fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_09_quet_chieu_pca_va_ngoai_lai.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_10_so_sanh_silhouette_khong_gian(bang_sach: pd.DataFrame) -> Path:
    """Hình 10 (Mức Xuất sắc): Vì sao Silhouette trên không gian d chiều không so trực tiếp được với 16D."""
    sub_p = bang_sach[(bang_sach["kc"] == 7) & (bang_sach["thuat_toan"] == "pam")].sort_values("d")
    sub_k = bang_sach[(bang_sach["kc"] == 7) & (bang_sach["thuat_toan"] == "kmeans")].sort_values("d")
    ds = sub_p["d"].to_numpy()

    fig, ax = plt.subplots(figsize=(11, 5.8))
    ax.plot(ds, sub_p["sil_mean"], "-o", color=MAU_SIL, lw=2.4, label="PAM — Silhouette tính trên chính không gian d chiều (sil)")
    ax.fill_between(ds, sub_p["sil_mean"] - sub_p["sil_std"], sub_p["sil_mean"] + sub_p["sil_std"], color=MAU_SIL, alpha=0.14)

    ax.plot(ds, sub_p["sil_goc16_mean"], "-D", color=MAU_PAM, lw=2.4, label="PAM — Silhouette quy chiếu về chung không gian 16D (sil_goc16)")
    ax.fill_between(ds, sub_p["sil_goc16_mean"] - sub_p["sil_goc16_std"], sub_p["sil_goc16_mean"] + sub_p["sil_goc16_std"], color=MAU_PAM, alpha=0.14)

    ax.plot(ds, sub_k["sil_mean"], "--s", color="#9333EA", lw=1.8, alpha=0.85, label="K-Means — Silhouette trên không gian d chiều (sil)")
    ax.plot(ds, sub_k["sil_goc16_mean"], "--^", color=MAU_KMEANS, lw=1.8, alpha=0.85, label="K-Means — Silhouette quy chiếu về 16D (sil_goc16)")

    sil_d2 = float(sub_p.loc[sub_p["d"] == 2, "sil_mean"].iloc[0])
    sil16_d2 = float(sub_p.loc[sub_p["d"] == 2, "sil_goc16_mean"].iloc[0])
    ax.annotate(
        f"Ảo giác tăng điểm ở chiều thấp:\nPCA d=2 cho sil = {sil_d2:.3f} nhưng\nquy chiếu 16D chỉ còn {sil16_d2:.3f}!",
        xy=(2, sil_d2),
        xytext=(4.2, 0.405),
        fontsize=9.2,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FEF3C7", ec="#D97706"),
        arrowprops=dict(arrowstyle="->", color="#B45309", lw=1.3),
    )

    ax.set_title("Hình 10 (Mức Xuất sắc): Hệ số bóng nội bộ (d chiều) vs Quy chiếu chung về không gian gốc 16D (k = 7)", fontsize=11.8, fontweight="bold")
    ax.set_xlabel("Số chiều PCA giữ lại d (thành phần chính)", fontsize=10.5)
    ax.set_ylabel("Hệ số bóng Silhouette (không đơn vị, trong [-1, 1])", fontsize=10.5)
    ax.set_xticks(ds)
    ax.set_ylim(0.22, 0.48)
    ax.legend(loc="upper right", fontsize=8.8, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_10_so_sanh_silhouette_khong_gian.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_11_bang_cheo() -> Path:
    """Hình 11: Bảng chéo cụm × giống tại k = 7 và k_sil = 2 (chỉ rõ giống bị trộn & mâu thuẫn Silhouette)."""
    bc_k7 = pd.read_csv(THU_MUC_BANG / "bang_cheo_k7.csv", index_col=0)
    bc_ksil = pd.read_csv(THU_MUC_BANG / "bang_cheo_k_sil.csv", index_col=0)

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.8), gridspec_kw={"width_ratios": [2.2, 1.0]})

    sns.heatmap(bc_k7, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.6, cbar_kws={"label": "Số hạt đậu (hạt)"}, ax=axes[0])
    axes[0].set_title("(a) Bảng chéo PAM tại k = 7 (PCA d = 4)\nBOMBAY sạch 100%; BARBUNYA–CALI bị trộn tại Cum_1", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Cụm máy tự gom (chỉ số cụm)", fontsize=10)
    axes[0].set_ylabel("Giống đậu thật (7 lớp)", fontsize=10)

    sns.heatmap(bc_ksil, annot=True, fmt="d", cmap="OrRd", linewidths=0.6, cbar_kws={"label": "Số hạt đậu (hạt)"}, ax=axes[1])
    axes[1].set_title("(b) Bảng chéo tại k_sil = 2\n(Tách đôi hạt nhỏ vs hạt lớn)", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Cụm máy tự gom (2 cụm)", fontsize=10)
    axes[1].set_ylabel("")

    fig.suptitle("Hình 11: Bảng chéo cụm × giống — Lý giải cặp giống trộn lẫn và mâu thuẫn ARI vs Silhouette", fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_11_bang_cheo_cum_giong.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_12_scatter_pca2d() -> Path:
    """Hình 12 (Yêu cầu e): Chiếu 2D PCA đặt cạnh nhau — 7 giống thật vs 7 cụm PAM kèm hạt Medoid thật."""
    arff_path = ROOT_DIR / "data" / "raw" / "DryBeanDataset" / "Dry_Bean_Dataset.arff"
    _, X_df, y_s = doc_va_kiem_ke(arff_path)
    X_all = X_df.to_numpy(dtype=np.float64)
    y_all = y_s.to_numpy(dtype=str)

    X_tr, _, y_tr, _, _, _ = chia_phan_tang(X_all, y_all, ty_le_test=TY_LE_KIEM_TRA, seed=HAT_GIONG)
    scaler = joblib.load(THU_MUC_MO_HINH / "scaler.joblib")
    pca_mh = joblib.load(THU_MUC_MO_HINH / "pca_svd.joblib")
    pam_mh = joblib.load(THU_MUC_MO_HINH / "pam_k7.joblib")

    Z_tr = ap_chuan_hoa(scaler, X_tr)
    P2 = chieu(pca_mh, Z_tr, 2)
    med_idx = pam_mh["d16"]["medoid_idx_train"]
    nhan_pam, _ = gan_gan_nhat(Z_tr, Z_tr[med_idx])

    pc1_pct = pca_mh["ty_le"][0] * 100.0
    pc2_pct = pca_mh["ty_le"][1] * 100.0

    # Lấy mẫu 4.500 điểm để đồ thị trong trẻo mà vẫn giữ nguyên hình dạng phân bố
    rng = np.random.default_rng(HAT_GIONG)
    vis_idx = rng.choice(len(P2), size=min(4500, len(P2)), replace=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6.2), sharex=True, sharey=True)
    palette = sns.color_palette("tab10", 7)

    for i, lop in enumerate(sorted(np.unique(y_tr))):
        mask = y_tr[vis_idx] == lop
        ax1.scatter(P2[vis_idx[mask], 0], P2[vis_idx[mask], 1], s=10, alpha=0.55, color=palette[i], label=lop, edgecolors="none")
    ax1.set_title("(a) Tô màu theo 7 GIỐNG ĐẬU THẬT (nhãn đối chiếu)", fontsize=11.5, fontweight="bold")
    ax1.set_xlabel(f"Thành phần chính 1 — PC1 ({pc1_pct:.1f}% phương sai, thang σ)", fontsize=10)
    ax1.set_ylabel(f"Thành phần chính 2 — PC2 ({pc2_pct:.1f}% phương sai, thang σ)", fontsize=10)
    ax1.legend(title="7 giống thật", loc="lower right", markerscale=2.2, fontsize=8.5, frameon=True)
    ax1.grid(True, linestyle="--", alpha=0.35)

    for c in range(7):
        mask = nhan_pam[vis_idx] == c
        ax2.scatter(P2[vis_idx[mask], 0], P2[vis_idx[mask], 1], s=10, alpha=0.52, color=palette[c], label=f"Cụm {c}", edgecolors="none")

    # Đánh dấu 7 hạt Medoid thật
    med_p2 = P2[med_idx]
    ax2.scatter(med_p2[:, 0], med_p2[:, 1], s=180, marker="*", color="#FACC15", edgecolors="#111827", linewidths=1.3, zorder=10, label="7 Hạt Medoid thật (sao vàng)")
    for c, (mx, my) in enumerate(med_p2):
        ax2.annotate(f"M{c}", (mx, my), textcoords="offset points", xytext=(6, 5), fontsize=9, fontweight="bold", color="#111827",
                     bbox=dict(boxstyle="round,pad=0.18", fc="#FEF08A", ec="#111827", alpha=0.9))

    ax2.set_title("(b) Tô màu theo 7 CỤM PAM (16D) kèm 7 Hạt Medoid thật", fontsize=11.5, fontweight="bold")
    ax2.set_xlabel(f"Thành phần chính 1 — PC1 ({pc1_pct:.1f}% phương sai, thang σ)", fontsize=10)
    ax2.legend(title="Cụm PAM (k=7)", loc="lower right", markerscale=1.4, fontsize=8.5, frameon=True)
    ax2.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Hình 12: Trực quan hóa 2D PCA — So sánh nhãn giống thật với phân hoạch không giám sát của PAM", fontsize=12.8, fontweight="bold", y=1.01)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_12_scatter_pca2d_that_va_pam.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_13_baseline_va_nhom_dac_trung(bang_ts: pd.DataFrame) -> Path:
    """Hình 13: Thang đo tổng thể (Baseline -> PAM/K-Means -> RF mốc trên) & Khảo sát nhóm đặc trưng."""
    df_rf = pd.read_csv(THU_MUC_BANG / "phan_lop_moc_tren.csv")
    df_nhom = pd.read_csv(THU_MUC_BANG / "khao_sat_nhom_dac_trung.csv")

    p16 = bang_ts[(bang_ts["thuat_toan"] == "pam") & (bang_ts["d"] == 16) & (bang_ts["kc"] == 7)].iloc[0]
    k16 = bang_ts[(bang_ts["thuat_toan"] == "kmeans") & (bang_ts["d"] == 16) & (bang_ts["kc"] == 7)].iloc[0]
    kraw = bang_ts[(bang_ts["thuat_toan"] == "kmeans_chua_chuan_hoa") & (bang_ts["kc"] == 7)].iloc[0]
    rf16_ari = float(df_rf.loc[df_rf["cau_hinh"] == "RF_16D_StandardScaler", "test_ari"].iloc[0])
    rf7_ari = float(df_rf.loc[df_rf["cau_hinh"] == "RF_PCA_d7_StandardScaler", "test_ari"].iloc[0])

    labels = [
        "Baseline 1 cụm\n(Sàn)",
        "K-Means THÔ\n(Chưa chuẩn hóa)",
        "K-Means 16D\n(1% Ngoại lai)",
        "K-Means 16D\n(Sạch)",
        "PAM 16D\n(1% Ngoại lai)",
        "PAM 16D\n(Sạch)",
        "RF 16D\n(Mốc trên)",
        "RF PCA-7\n(Mốc trên)",
    ]
    vals = [
        0.0,
        float(kraw["ari_sach_mean"]),
        float(k16["ari_ngoai_lai_mean"]),
        float(k16["ari_sach_mean"]),
        float(p16["ari_ngoai_lai_mean"]),
        float(p16["ari_sach_mean"]),
        rf16_ari,
        rf7_ari,
    ]
    errs = [
        0.0,
        float(kraw["ari_sach_std"]),
        float(k16["ari_ngoai_lai_std"]),
        float(k16["ari_sach_std"]),
        float(p16["ari_ngoai_lai_std"]),
        float(p16["ari_sach_std"]),
        0.0,
        0.0,
    ]
    colors = ["#94A3B8", "#F97316", MAU_OUTLIER, MAU_KMEANS, "#059669", MAU_PAM, MAU_RF, "#5B21B6"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.0), gridspec_kw={"width_ratios": [1.35, 1.0]})

    y_pos = np.arange(len(labels))
    bars = ax1.barh(y_pos, vals, xerr=errs, color=colors, capsize=4, edgecolor="#1E293B", linewidth=0.7, alpha=0.92)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=9.5)
    ax1.set_xlim(0, 0.94)
    ax1.set_xlabel("Adjusted Rand Index — ARI (không đơn vị, càng cao càng tốt)", fontsize=10.5)
    ax1.set_title("(a) Toàn cảnh từ Baseline sàn → Gom cụm → Mốc trên Random Forest", fontsize=11.2, fontweight="bold")
    for bar, v, e in zip(bars, vals, errs):
        txt = f"{v:.3f} ± {e:.3f}" if e > 0 else f"{v:.3f}"
        ax1.text(v + e + 0.012, bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.8, fontweight="bold")
    ax1.grid(True, axis="x", linestyle="--", alpha=0.4)

    # Phải: Nhóm 12 cột đọc thẳng vs 4 ShapeFactor vs Cả 16 cột (Sạch & Ngoại lai)
    order_nhom = ["12_cot_doc_thang", "4_he_so_dan_xuat", "ca_16_cot"]
    ten_dep = ["12 cột\nđọc thẳng", "4 hệ số\nShapeFactor", "Cả 16 cột\n(đầy đủ)"]
    x = np.arange(len(order_nhom))
    w = 0.2

    def _get_arr(dk: str, col: str) -> list[float]:
        return [float(df_nhom[(df_nhom["nhom_dac_trung"] == nm) & (df_nhom["dieu_kien"] == dk)][col].iloc[0]) for nm in order_nhom]

    ax2.bar(x - 1.5 * w, _get_arr("sach", "ari_pam_mean"), w, yerr=_get_arr("sach", "ari_pam_std"), capsize=3, color=MAU_PAM, label="PAM (Sạch)")
    ax2.bar(x - 0.5 * w, _get_arr("ngoai_lai", "ari_pam_mean"), w, yerr=_get_arr("ngoai_lai", "ari_pam_std"), capsize=3, color="#34D399", label="PAM (1% Ngoại lai)")
    ax2.bar(x + 0.5 * w, _get_arr("sach", "ari_kmeans_mean"), w, yerr=_get_arr("sach", "ari_kmeans_std"), capsize=3, color=MAU_KMEANS, label="K-Means (Sạch)")
    ax2.bar(x + 1.5 * w, _get_arr("ngoai_lai", "ari_kmeans_mean"), w, yerr=_get_arr("ngoai_lai", "ari_kmeans_std"), capsize=3, color=MAU_OUTLIER, label="K-Means (1% Ngoại lai)")

    ax2.set_xticks(x)
    ax2.set_xticklabels(ten_dep, fontsize=9.8)
    ax2.set_ylim(0.42, 0.78)
    ax2.set_ylabel("ARI (Mean ± SD, 10 seeds, k = 7)", fontsize=10.2)
    ax2.set_title("(b) Đóng góp của 12 cột gốc vs 4 hệ số ShapeFactor (Mức Xuất sắc)", fontsize=11.2, fontweight="bold")
    ax2.legend(loc="upper left", fontsize=8.4, ncol=2, frameon=True)
    ax2.grid(True, axis="y", linestyle="--", alpha=0.4)

    fig.suptitle("Hình 13: Đối chiếu các mốc Baseline, Mốc trên có giám sát và Khảo sát nhóm đặc trưng", fontsize=12.8, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_13_so_sanh_baseline_nhom_dac_trung_rf.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def ve_hinh_14_mo_rong_ward() -> Path:
    """Hình 14 (Hướng mở rộng B): Cây Dendrogram 7 giống, quét k=2..15 & Bảng đếm chéo tại mức cắt tốt nhất."""
    df_quet = pd.read_csv(THU_MUC_BANG / "mo_rong_ward_quet_k.csv")
    df_bc = pd.read_csv(THU_MUC_BANG / "mo_rong_ward_bang_cheo.csv", index_col=0)
    Z_7 = np.load(THU_MUC_BANG / "mo_rong_ward_Z_7giong.npy")
    info = json.loads((THU_MUC_BANG / "mo_rong_ward_kiem_chung.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 3, figsize=(18.2, 5.6), gridspec_kw={"width_ratios": [1.15, 1.15, 1.05]})

    # (a) Biểu đồ cây phân cấp Ward của 7 tâm giống đậu
    ax = axes[0]
    ve_cay_ward(
        Z_7,
        nhan_la=info["thu_tu_giong"],
        nguong_cat=float(Z_7[min(3, len(Z_7) - 1), 2]) + 0.65,
        ax=ax,
        tieu_de="(a) Dendrogram Ward 7 tâm giống đậu",
    )
    cap_d = " & ".join(info["cap_gan_nhat_ward"])
    ax.text(
        0.02, 0.97,
        f"Cophenetic (7 giống) = {info['cophenetic_7giong']:.3f}\n"
        f"Cophenetic ({info['n_mau_cophenetic']} hạt) = {info['cophenetic_mau']:.3f}\n"
        f"Gộp đầu: {cap_d}\n(RF nhầm {info['so_nham_rf_cap_gan_nhat']} hạt, hạng #{info['hang_nham_rf_trong_21_cap']}/21)",
        transform=ax.transAxes, va="top", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.3", fc="#F0FDFA", ec="#0F766E", alpha=0.94),
    )

    # (b) Quét số cụm k = 2..15 trên Ward (ARI & Silhouette)
    ax = axes[1]
    ks = df_quet["k"].to_numpy()
    ari_v = df_quet["ari"].to_numpy()
    sil_v = df_quet["silhouette"].to_numpy()
    ax.plot(ks, ari_v, "-o", color=MAU_PAM, lw=2.3, markersize=5.5, label="ARI (Ward tự viết)")
    ax.plot(ks, sil_v, "--^", color=MAU_SIL, lw=2.0, markersize=5.5, label="Hệ số bóng Silhouette")
    ax.axvline(7, color="#475569", linestyle=":", lw=1.4, label="k = 7 (số giống thật)")

    k_tot = int(info["k_tot_ari"])
    ari_tot = float(info["ari_k_tot"])
    ax.scatter([k_tot], [ari_tot], s=110, color="#DC2626", zorder=6)
    ax.annotate(
        f"Tốt nhất: k = {k_tot}\nARI = {ari_tot:.3f}\n(k=7: {info['ari_k7']:.3f})",
        xy=(k_tot, ari_tot),
        xytext=(2.3, 0.65),
        fontsize=8.6, fontweight="bold", color="#991B1B",
        bbox=dict(boxstyle="round,pad=0.3", fc="#FEF2F2", ec="#DC2626", alpha=0.94),
        arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.2),
    )
    ax.set_title(f"(b) Cắt cây Ward k = 2..15 ({info['so_hat_ward']:,} hạt Train)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Số nhóm cắt cây k", fontsize=10)
    ax.set_ylabel("Giá trị chỉ số ARI / Silhouette", fontsize=10)
    ax.set_xticks(ks)
    ax.set_ylim(0.18, 0.80)
    ax.legend(loc="upper right", fontsize=8.4, frameon=True)
    ax.grid(True, linestyle="--", alpha=0.4)

    # (c) Bảng đếm chéo tại mức cắt tốt nhất
    ax = axes[2]
    sns.heatmap(df_bc, annot=True, fmt="d", cmap="YlGnBu", linewidths=0.6, cbar_kws={"label": "Số hạt đậu"}, ax=ax)
    ax.set_title(f"(c) Bảng đếm chéo Ward tại k = {k_tot}", fontsize=11, fontweight="bold")
    ax.set_xlabel("Cụm Ward tự động", fontsize=10)
    ax.set_ylabel("Giống đậu thật (7 lớp)", fontsize=10)

    fig.suptitle("Hình 14 (Hướng mở rộng B): Gom cụm phân cấp Ward, biểu đồ cây Dendrogram và kiểm chứng chéo", fontsize=12.8, fontweight="bold", y=1.03)
    plt.tight_layout()
    out = THU_MUC_HINH / "hinh_14_mo_rong_ward.png"
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


def sinh_tat_ca_hinh() -> list[Path]:
    """Sinh đầy đủ toàn bộ 14 hình cho báo cáo từ `results/`."""
    THU_MUC_HINH.mkdir(parents=True, exist_ok=True)
    _dam_bao_hinh_eda()

    bang_sach = pd.read_csv(THU_MUC_BANG / "bang_chinh_sach.csv")
    bang_ts = pd.read_csv(THU_MUC_BANG / "bang_truoc_sau.csv")

    print("\n--- ĐANG SINH 8 BIỂU ĐỒ THỰC NGHIỆM (HÌNH 07 → HÌNH 14) TỪ results/ ---")
    ds_hinh = [
        ve_hinh_07_hoi_tu_swap(),
        ve_hinh_08_ba_duong_theo_k(bang_ts),
        ve_hinh_09_quet_pca_va_ngoai_lai(bang_ts),
        ve_hinh_10_so_sanh_silhouette_khong_gian(bang_sach),
        ve_hinh_11_bang_cheo(),
        ve_hinh_12_scatter_pca2d(),
        ve_hinh_13_baseline_va_nhom_dac_trung(bang_ts),
        ve_hinh_14_mo_rong_ward(),
    ]
    for i, p in enumerate(ds_hinh, start=7):
        print(f"[{i:02d}/14] Đã lưu {p.name}")

    print(f"\n[OK] Hoàn tất sinh toàn bộ 14 hình tại: {THU_MUC_HINH}")
    return ds_hinh


if __name__ == "__main__":
    sinh_tat_ca_hinh()
