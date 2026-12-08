"""Thuật toán gom cụm K-Medoids (PAM: BUILD + SWAP) và CLARA tự viết từ đầu bằng NumPy.

=============================================================================
HIỂU NHANH K-MEDOIDS / PAM TRONG 60 GIÂY (DÀNH CHO NGƯỜI MỚI)
=============================================================================
1. Khác biệt cốt lõi so với K-Means:
   - K-Means lấy TRUNG BÌNH CỘNG ("hạt ảo") và tối thiểu hóa tổng BÌNH PHƯƠNG khoảng cách (d²).
   - K-Medoids (PAM = Partitioning Around Medoids, Kaufman & Rousseeuw 1990) BẮT BUỘC
     chọn đúng `k` HẠT ĐẬU CÓ THẬT trong dữ liệu làm đại diện (gọi là `medoid`), sao cho
     TỔNG KHOẢNG CÁCH BẬC 1 từ mọi hạt tới medoid gần nhất là NHỎ NHẤT:
         chi_phi = sum_{i=1..n} min_{m in medoids} D[i, m]
   - Nhờ dùng khoảng cách bậc 1 (không bình phương) và bắt buộc chọn hạt nằm giữa đám đông,
     1% hạt ngoại lai dị dạng gần như KHÔNG THỂ kéo lệch medoid đi được!

2. Thuật toán PAM chạy qua đúng 2 PHA:
   - PHA 1 — BUILD (Xây dựng khởi tạo tham lam):
       + Chọn medoid #1: là hạt nằm chính giữa cả tập (có tổng khoảng cách tới mọi hạt khác nhỏ nhất).
       + Chọn medoid #2..#k: mỗi bước thử thêm từng hạt còn lại và chọn hạt giúp GIẢM tổng chi phí
         nhiều nhất -> dừng khi đủ `k` medoid.
   - PHA 2 — SWAP (Hoán đổi cải thiện):
       + Thử đổi chỗ từng cặp (1 medoid hiện tại `r`, 1 hạt thường `h`).
       + Nếu đổi chỗ làm tổng chi phí GIẢM thì chọn cặp giảm nhiều nhất để đổi thật.
       + Lặp lại cho đến khi KHÔNG CÒN cặp nào đổi làm giảm chi phí nữa (tổng chi phí giảm
         đơn điệu nghiêm ngặt qua từng bước SWAP!).

3. Mẹo hiểu công thức `d1` và `d2` trong pha SWAP vector hóa (CÂU HỎI TỦ KHI BẢO VỆ!):
   Hãy hình dung mỗi medoid là một CỬA HÀNG tiện lợi, mỗi hạt đậu là một KHÁCH HÀNG:
   - `d1[j]`: khoảng cách từ khách `j` tới cửa hàng GẦN NHẤT (`c1[j]`).
   - `d2[j]`: khoảng cách từ khách `j` tới cửa hàng GẦN THỨ HAI (`c2[j]`).
   Khi ta đóng cửa cửa hàng `r` và mở cửa hàng mới tại điểm `h`:
   - Với khách KHÔNG thuộc cửa hàng `r` (`c1[j] != r`): họ chỉ sang cửa hàng mới `h` nếu `h`
     gần hơn cửa hàng cũ `d1[j]` -> chi phí giảm `max(d1[j] - D[j, h], 0)` (đặt là `gain`).
   - Với khách ĐANG THUỘC cửa hàng `r` vừa bị đóng (`c1[j] == r`): họ buộc phải chọn giữa
     cửa hàng gần thứ hai `d2[j]` hoặc cửa hàng mới `h` -> khoảng cách mới là `min(d2[j], D[j, h])`!
   -> Nhờ lưu sẵn `d1` và `d2`, ta tính ngay độ chênh chi phí `delta(r, h)` cho TẤT CẢ các cặp
      `(r, h)` chỉ bằng vài phép toán ma trận nhanh hơn `swap_tho()` gấp hàng trăm lần mà cho
      kết quả CHÍNH XÁC TUYỆT ĐỐI 100%!
=============================================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

from data.tien_xu_ly import lay_mau_con
from models.khoang_cach import gan_gan_nhat, ma_tran_khoang_cach


def chi_phi(D: np.ndarray, medoid: list[int] | np.ndarray) -> float:
    """Tính tổng khoảng cách tuyến tính từ mọi hạt đậu tới medoid gần nhất.

    Công thức:  sum_i min_{m in medoid} D[i, m]
    - `D[:, medoid]` trích ra k cột khoảng cách từ mọi hạt tới k medoid hiện tại.
    - `.min(axis=1)` lấy khoảng cách tới medoid gần nhất cho từng hạt.
    - `.sum()` cộng toàn bộ lại thành tổng chi phí.
    """
    return float(D[:, medoid].min(axis=1).sum())


def build(D: np.ndarray, k: int) -> list[int]:
    """PHA 1 (BUILD) của PAM: Chọn tham lam k medoid ban đầu giúp giảm tổng chi phí nhiều nhất."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    # Medoid đầu tiên: hạt nằm ở "trung tâm" nhất (tổng khoảng cách tới toàn bộ các hạt khác nhỏ nhất)
    m0 = int(np.argmin(D_arr.sum(axis=1)))
    medoids = [m0]

    # Lưu khoảng cách từ mỗi hạt tới medoid gần nhất hiện có (ban đầu chỉ có m0)
    d_gan_nhat = D_arr[:, m0].copy()

    # Lần lượt chọn thêm medoid thứ 2, 3, ..., k
    for _ in range(1, k):
        # Nếu thêm hạt ứng viên h, mỗi hạt j sẽ tiết kiệm được max(d_gan_nhat[j] - D[j, h], 0)
        # Cộng theo axis=0 ra tổng chi phí tiết kiệm được (`do_loi`) cho từng ứng viên h
        do_loi = np.maximum(d_gan_nhat[:, None] - D_arr, 0.0).sum(axis=0)
        do_loi[medoids] = -np.inf  # Không chọn trùng các medoid đã có

        # Chọn hạt ứng viên giúp tiết kiệm tổng chi phí NHIỀU NHẤT
        ung_vien = int(np.argmax(do_loi))
        medoids.append(ung_vien)

        # Cập nhật khoảng cách tới medoid gần nhất sau khi thêm `ung_vien`
        d_gan_nhat = np.minimum(d_gan_nhat, D_arr[:, ung_vien])

    return medoids


def swap_tho(
    D: np.ndarray,
    medoid: list[int] | np.ndarray,
    max_iter: int = 500,
) -> tuple[list[int], float, list[float]]:
    """PHA 2 (SWAP) bản ngây thơ dễ đọc nhất: thử từng cặp (r, h) và gọi thẳng `chi_phi()`.

    Hàm này rất chậm O(k·n²·k) nên chỉ dùng cho dữ liệu nhỏ và làm "chuẩn đối chiếu" (oracle)
    trong `tests/test_pam.py` để chứng minh hàm `swap()` vector hóa bên dưới đúng 100%.
    """
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    hien_tai = list(map(int, medoid))
    chi_phi_ht = chi_phi(D_arr, hien_tai)
    lich_su = [chi_phi_ht]

    for _ in range(int(max_iter)):
        medoid_set = set(hien_tai)
        best_delta = 0.0
        best_swap: tuple[int, int] | None = None

        # Duyệt mọi cặp (medoid thứ r, hạt thường h)
        for r in range(len(hien_tai)):
            for h in range(n):
                if h in medoid_set:
                    continue
                thu = list(hien_tai)
                thu[r] = h
                chi_phi_moi = chi_phi(D_arr, thu)
                delta = chi_phi_moi - chi_phi_ht
                if delta < best_delta - 1e-12:
                    best_delta = delta
                    best_swap = (r, h)

        # Không còn cặp nào làm giảm chi phí -> đã hội tụ!
        if best_swap is None:
            break

        r_chon, h_chon = best_swap
        medoid_cu = hien_tai[r_chon]
        hien_tai[r_chon] = h_chon
        chi_phi_moi = chi_phi(D_arr, hien_tai)
        if chi_phi_moi >= lich_su[-1] - 1e-12:
            # Hoàn tác medoid cũ nếu sai số dấu phẩy động làm chi phí không thực sự giảm
            hien_tai[r_chon] = medoid_cu
            break
        chi_phi_ht = chi_phi_moi
        lich_su.append(chi_phi_ht)

    return hien_tai, chi_phi_ht, lich_su


def swap(
    D: np.ndarray,
    medoid: list[int] | np.ndarray,
    max_iter: int = 500,
) -> tuple[list[int], float, list[float]]:
    """PHA 2 (SWAP) vector hóa O(k·n²) — tính chính xác cùng nghiệm với `swap_tho()` nhưng cực nhanh.

    Trả về:
        - `hien_tai`: Danh sách k chỉ số hạt đậu làm medoid cuối cùng.
        - `chi_phi_ht`: Tổng chi phí cuối cùng (đã tối thiểu cục bộ).
        - `lich_su`: Danh sách tổng chi phí sau mỗi bước SWAP (giảm đơn điệu nghiêm ngặt).
    """
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    hien_tai = list(map(int, medoid))
    k = len(hien_tai)
    chi_phi_ht = chi_phi(D_arr, hien_tai)
    lich_su = [chi_phi_ht]

    # Trường hợp đặc biệt k = 1: chỉ cần tìm 1 điểm có tổng cột nhỏ nhất
    if k == 1:
        tong_cot = D_arr.sum(axis=0)
        for _ in range(int(max_iter)):
            ung_vien_cost = tong_cot.copy()
            ung_vien_cost[hien_tai[0]] = np.inf
            h_chon = int(np.argmin(ung_vien_cost))
            if ung_vien_cost[h_chon] - chi_phi_ht < -1e-12:
                medoid_cu = hien_tai[0]
                hien_tai[0] = h_chon
                chi_phi_moi = chi_phi(D_arr, hien_tai)
                if chi_phi_moi >= lich_su[-1] - 1e-12:
                    hien_tai[0] = medoid_cu
                    break
                chi_phi_ht = chi_phi_moi
                lich_su.append(chi_phi_ht)
            else:
                break
        return hien_tai, chi_phi_ht, lich_su

    rows = np.arange(n)
    buf = np.empty_like(D_arr)  # Tái sử dụng 1 bộ đệm RAM thay vì cấp phát mới mỗi vòng

    for _ in range(int(max_iter)):
        # Ma trận khoảng cách từ n hạt đậu tới k medoid hiện tại: cỡ (n, k)
        D_m = D_arr[:, hien_tai]

        # Tìm ĐỒNG THỜI vị trí medoid gần nhất (c1) và gần thứ hai (c2) cho từng hạt đậu
        # Dùng argpartition(kth=1) nhanh O(k) thay vì sort toàn bộ O(k log k)
        part = np.argpartition(D_m, kth=1, axis=1)[:, :2]
        c1 = part[:, 0]  # Chỉ số cụm (0..k-1) gần nhất của từng hạt
        c2 = part[:, 1]  # Chỉ số cụm (0..k-1) gần thứ hai của từng hạt
        d1 = D_m[rows, c1]  # Khoảng cách tới medoid gần nhất
        d2 = D_m[rows, c2]  # Khoảng cách tới medoid gần thứ hai

        # Phần lợi ích chung `gain[h]` nếu MỞ THÊM cửa hàng `h` (khi chưa đóng cửa hàng nào):
        # gain[h] = sum_j max(d1[j] - D[j, h], 0)
        np.subtract(d1[:, None], D_arr, out=buf)
        np.maximum(buf, 0.0, out=buf)
        gain = buf.sum(axis=0)  # Mảng cỡ (n,)

        # Tính ma trận thay đổi chi phí `delta_mat[r, h]` khi ĐỔI medoid `r` lấy hạt thường `h`
        # Chứng minh rút gọn đại số cho mọi hạt j thuộc cụm r (mask = c1 == r):
        #   Thay đổi chi phí của hạt j = min(d2[j], D[j, h]) - d1[j]
        #   Nhưng trong `-gain[h]` ta đã lỡ trừ mất lượng `d1[j] - min(d1[j], D[j, h])` của hạt j,
        #   nên bù lại đúng:  + min(d2[j], D[j, h]) - min(d1[j], D[j, h])!
        delta_mat = np.empty((k, n), dtype=np.float64)
        for r in range(k):
            mask = c1 == r
            m_r = int(np.count_nonzero(mask))
            if m_r > 0:
                D_r = D_arr[mask, :]
                b_view = buf[:m_r]
                np.minimum(d2[mask, None], D_r, out=b_view)
                delta_mat[r] = -gain + b_view.sum(axis=0)
                np.minimum(d1[mask, None], D_r, out=b_view)
                delta_mat[r] -= b_view.sum(axis=0)
            else:
                delta_mat[r] = -gain

        # Không được đổi medoid với chính các medoid đang có
        delta_mat[:, hien_tai] = np.inf

        # Tìm cặp (r_chon, h_chon) làm chi phí GIẢM MẠNH NHẤT (delta âm sâu nhất)
        flat_best = int(np.argmin(delta_mat))
        r_chon, h_chon = divmod(flat_best, n)
        best_delta = float(delta_mat[r_chon, h_chon])

        # Nếu cặp tốt nhất cũng không làm giảm chi phí -> hội tụ!
        if best_delta >= -1e-12:
            break

        # Thực hiện hoán đổi thật và xác nhận tổng chi phí giảm nghiêm ngặt
        medoid_cu = hien_tai[r_chon]
        hien_tai[r_chon] = h_chon
        chi_phi_moi = chi_phi(D_arr, hien_tai)
        if chi_phi_moi >= chi_phi_ht - 1e-12:
            # Sửa lỗi an toàn: hoàn tác medoid cũ nếu sai số số học làm chi phí không giảm
            hien_tai[r_chon] = medoid_cu
            break
        chi_phi_ht = chi_phi_moi
        lich_su.append(chi_phi_ht)

    return hien_tai, chi_phi_ht, lich_su


def pam(
    D: np.ndarray,
    k: int,
    init: list[int] | np.ndarray | None = None,
    max_iter: int = 500,
) -> dict[str, Any]:
    """Chạy trọn bộ thuật toán K-Medoids PAM hai pha (BUILD + SWAP) từ ma trận khoảng cách `D`."""
    D_arr = np.asarray(D, dtype=np.float64)
    n = D_arr.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    # Pha 1: Nếu chưa cho medoid khởi tạo thì chạy BUILD
    medoids_0 = build(D_arr, k) if init is None else list(map(int, init))
    # Pha 2: Tinh chỉnh bằng SWAP đến khi hội tụ
    medoids, chi_phi_cuoi, lich_su = swap(D_arr, medoids_0, max_iter=max_iter)
    # Gán mỗi hạt vào medoid gần nhất
    nhan = np.argmin(D_arr[:, medoids], axis=1).astype(np.int64)

    return {
        "medoid": medoids,
        "nhan": nhan,
        "chi_phi": float(chi_phi_cuoi),
        "lich_su_chi_phi": lich_su,
        "n_swap": len(lich_su) - 1,
    }


def gan_medoid(
    X: np.ndarray,
    X_medoid: np.ndarray,
    co_khoi: int = 4096,
) -> np.ndarray:
    """Gán các hạt đậu bên ngoài mẫu con (ví dụ toàn bộ 10.888 hạt Train hoặc Test) về medoid gần nhất."""
    nhan, _ = gan_gan_nhat(X, X_medoid, co_khoi=co_khoi)
    return nhan


def clara(
    X: np.ndarray,
    k: int,
    n_mau: int = 3000,
    so_lan: int = 5,
    seed: int = 0,
    y: np.ndarray | None = None,
) -> dict[str, Any]:
    """Biến thể CLARA (Clustering Large Applications) cho dữ liệu lớn không vừa RAM ma trận n×n.

    Ý tưởng:
    - Chạy PAM đầy đủ trên `so_lan` mẫu con kích thước `n_mau` khác nhau.
    - Với mỗi bộ medoid tìm được, đem gán toàn bộ tập `X` để tính tổng chi phí toàn cục.
    - Giữ lại bộ medoid có tổng chi phí toàn cục NHỎ NHẤT.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    rng = np.random.default_rng(int(seed))
    best_res: dict[str, Any] | None = None

    for lan in range(int(so_lan)):
        if y is not None:
            idx_sub = lay_mau_con(y, n_mau=min(n_mau, n), seed=int(seed) + lan)
        else:
            m = min(n_mau, n)
            idx_sub = np.sort(rng.choice(n, size=m, replace=False)).astype(np.int64)

        D_sub = ma_tran_khoang_cach(X_arr[idx_sub])
        res_sub = pam(D_sub, k)
        med_toan_cuc = idx_sub[res_sub["medoid"]].tolist()
        nhan_all, d_min_all = gan_gan_nhat(X_arr, X_arr[med_toan_cuc])
        tong_chi_phi = float(np.sum(d_min_all))

        if best_res is None or tong_chi_phi < best_res["chi_phi"]:
            best_res = {
                "medoid": med_toan_cuc,
                "nhan": nhan_all,
                "chi_phi": tong_chi_phi,
                "lich_su_chi_phi": res_sub["lich_su_chi_phi"],
                "n_swap": res_sub["n_swap"],
            }

    assert best_res is not None
    return best_res
