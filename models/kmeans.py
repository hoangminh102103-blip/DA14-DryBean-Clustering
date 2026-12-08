"""Thuật toán gom cụm K-Means (Lloyd) với khởi tạo K-Means++ tự viết từ đầu bằng NumPy.

=============================================================================
HIỂU NHANH K-MEANS & K-MEANS++ TRONG 30 GIÂY
=============================================================================
1. K-Means là gì? ("Lớp trưởng ẢO")
   - Muốn chia `n` hạt đậu thành `k` cụm (ví dụ k = 7 giống đậu).
   - Mỗi cụm được đại diện bởi 1 TÂM TRUNG BÌNH (centroid) = trung bình cộng tọa độ
     của tất cả các hạt trong cụm đó. Vì lấy trung bình cộng nên tâm này thường là
     một "hạt đậu ẢO" không tồn tại trong dữ liệu thật.
   - Thuật toán lặp đi lặp lại đúng 2 bước (thuật toán Lloyd):
       + Bước 1 (Gán cụm): Mỗi hạt đậu tìm tâm gần mình nhất (theo khoảng cách Euclid)
                           rồi nhảy vào cụm đó.
       + Bước 2 (Cập nhật tâm): Tính lại tâm mới của mỗi cụm bằng trung bình cộng các hạt vừa vào.
     Dừng khi không còn hạt nào đổi cụm hoặc các tâm dịch chuyển nhỏ hơn ngưỡng `tol`.

2. Tại sao cần khởi tạo K-Means++?
   - Nếu bốc `k` tâm ban đầu bừa bãi, nhiều tâm có thể rơi chụm vào cùng 1 góc -> kết quả tồi.
   - K-Means++ chọn tâm đầu tiên ngẫu nhiên, sau đó mỗi tâm tiếp theo được bốc NGẪU NHIÊN
     với XÁC SUẤT TỶ LỆ THUẬN VỚI D² (bình phương khoảng cách tới tâm gần nhất đã có).
   - Điểm càng xa các tâm cũ thì có xác suất được chọn càng cao -> các tâm trải đều ra!
   - LƯU Ý KHI BẢO VỆ: K-Means++ KHÔNG phải lúc nào cũng chọn điểm xa nhất (nó vẫn bốc ngẫu
     nhiên theo trọng số D²). Chính vì chọn theo D², khi có 1% ngoại lai nằm rất xa, K-Means++
     rất dễ bốc trúng ngoại lai làm tâm khởi tạo và bị kéo hỏng cụm!

3. Hàm mục tiêu của K-Means là SSE (tổng BÌNH PHƯƠNG khoảng cách: sum(d²)):
   - Vì bình phương khoảng cách (`d²`), chỉ 1 hạt ngoại lai cách xa gấp 10 lần sẽ gây lực kéo
     gấp 100 lần -> đây là lý do K-Means kém bền trước ngoại lai hơn K-Medoids (PAM dùng bậc 1 `d`).
=============================================================================
"""

from __future__ import annotations

from typing import Any

import numpy as np

from models.khoang_cach import gan_gan_nhat


def kmeanspp(X: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Khởi tạo `k` tâm cụm theo thuật toán K-Means++ (xác suất tỷ lệ thuận với D²).

    Cách mô phỏng vòng quay xác suất bằng `cumsum` + `searchsorted`:
    - Giả sử 3 điểm có D² là [1, 3, 6] -> tổng = 10 -> mảng cộng dồn `tich_luy = [1, 4, 10]`.
    - Quay một số ngẫu nhiên `nguong` đều trong [0, 10):
        + Rơi vào [0, 1)  -> chọn điểm 0 (xác suất 1/10 = 10%)
        + Rơi vào [1, 4)  -> chọn điểm 1 (xác suất 3/10 = 30%)
        + Rơi vào [4, 10) -> chọn điểm 2 (xác suất 6/10 = 60%)
    - `np.searchsorted(tich_luy, nguong, side='right')` tìm ngay điểm trúng thưởng trong O(log n)!
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    tam = np.empty((k, d), dtype=np.float64)

    # Bước 1: Chọn tâm đầu tiên hoàn toàn ngẫu nhiên trong n hạt đậu
    idx0 = int(rng.integers(0, n))
    tam[0] = X_arr[idx0]

    # Tính D² (bình phương khoảng cách Euclid) từ mọi hạt tới tâm đầu tiên vừa chọn
    d2_min = np.sum((X_arr - tam[0]) ** 2, axis=1)

    # Bước 2: Lần lượt chọn tiếp các tâm từ c = 1 đến k - 1
    for c in range(1, k):
        tong_d2 = float(np.sum(d2_min))
        if tong_d2 <= 0.0:
            # Trường hợp hiếm: mọi điểm còn lại đều trùng hệt các tâm đã chọn
            idx = int(rng.integers(0, n))
        else:
            # Vòng quay xác suất tỷ lệ với d2_min (điểm càng xa -> xác suất càng lớn)
            tich_luy = np.cumsum(d2_min)
            nguong = rng.random() * float(tich_luy[-1])
            idx = min(int(np.searchsorted(tich_luy, nguong, side="right")), n - 1)

        tam[c] = X_arr[idx]

        # Cập nhật khoảng cách bình phương nhỏ nhất tới BẤT KỲ tâm nào đã chọn
        d2_toi_tam_moi = np.sum((X_arr - tam[c]) ** 2, axis=1)
        d2_min = np.minimum(d2_min, d2_toi_tam_moi)

    return tam


def gan_cum(
    X: np.ndarray,
    tam: np.ndarray,
    co_khoi: int = 4096,
) -> tuple[np.ndarray, np.ndarray]:
    """Bước 1 của Lloyd: Gán mỗi điểm trong `X` vào tâm gần nhất.

    Trả về:
        - `nhan`: Mảng chỉ số cụm (0 .. k-1) của từng điểm.
        - `d2_min`: Bình phương khoảng cách từ từng điểm tới tâm cụm của nó (để cộng ra SSE).
    """
    nhan, d_min = gan_gan_nhat(X, tam, co_khoi=co_khoi)
    return nhan, d_min * d_min


def cap_nhat_tam(
    X: np.ndarray,
    nhan: np.ndarray,
    k: int,
    tam_cu: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Bước 2 của Lloyd: Cập nhật tâm mới của từng cụm bằng trung bình cộng.

    Xử lý trường hợp đặc biệt (cụm rỗng — không có hạt nào rơi vào cụm c):
    - Nếu cụm `c` bị rỗng, không thể chia cho 0 để tính trung bình.
    - Ta "cứu" cụm rỗng bằng cách lấy điểm dữ liệu đang nằm XA tâm cụm hiện tại nhất
      làm tâm mới cho cụm `c` (giúp giảm mạnh SSE ở vòng tiếp theo, giống cách làm của sklearn).
    """
    X_arr = np.asarray(X, dtype=np.float64)
    tam_moi = np.empty((k, X_arr.shape[1]), dtype=np.float64)

    cum_rong: list[int] = []
    for c in range(k):
        mask = nhan == c
        if np.any(mask):
            # Tâm mới = trung bình cộng các hạt thuộc cụm c (đây là "hạt ảo")
            tam_moi[c] = X_arr[mask].mean(axis=0)
        else:
            cum_rong.append(c)

    # Nếu có cụm rỗng -> đặt lại tâm vào những điểm đang cách tâm hiện tại xa nhất
    if cum_rong:
        d2_hien_tai = np.sum((X_arr - tam_cu[nhan]) ** 2, axis=1)
        thu_tu_xa_nhat = np.argsort(d2_hien_tai)[::-1]
        da_chon: set[int] = set()
        for c in cum_rong:
            chon = None
            for idx in thu_tu_xa_nhat:
                idx_int = int(idx)
                if idx_int not in da_chon:
                    chon = idx_int
                    da_chon.add(idx_int)
                    break
            if chon is None:
                chon = int(rng.integers(0, len(X_arr)))
            tam_moi[c] = X_arr[chon]

    return tam_moi


def kmeans(
    X: np.ndarray,
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    tol: float = 1e-4,
    seed: int = 0,
    init: np.ndarray | None = None,
) -> dict[str, Any]:
    """Chạy đầy đủ thuật toán K-Means (Lloyd + K-Means++) tự viết bằng NumPy.

    Tham số:
        - `X`: Dữ liệu đầu vào cỡ (n, d).
        - `k`: Số cụm muốn chia.
        - `n_init`: Số lần khởi tạo ngẫu nhiên K-Means++ khác nhau (mặc định 10)
                    rồi giữ lần có tổng bình phương sai số `SSE` NHỎ NHẤT.
        - `max_iter`: Số vòng lặp Lloyd tối đa mỗi lần chạy (mặc định 300).
        - `tol`: Ngưỡng dừng tương đối theo độ dịch chuyển tâm (khớp quy ước scikit-learn).
        - `seed`: Hạt giống cho bộ sinh riêng `np.random.default_rng(seed)` (không dùng seed toàn cục).
        - `init`: Nếu truyền sẵn mảng tâm ban đầu cỡ (k, d), chạy đúng 1 lần từ `init` (dùng khi test khớp sklearn).

    Trả về dict gồm: `tam`, `nhan`, `sse`, `n_iter`, `lich_su_sse`.
    """
    X_arr = np.asarray(X, dtype=np.float64)
    n, d = X_arr.shape
    if k < 1 or k > n:
        raise ValueError(f"k={k} không hợp lệ với n={n}.")

    rng = np.random.default_rng(int(seed))

    # Ngưỡng dịch chuyển tâm hiệu dụng (nhân với phương sai trung bình, giống sklearn)
    var_tb = float(np.mean(np.var(X_arr, axis=0)))
    tol_hieu_dung = float(tol) * max(var_tb, 1e-12)

    so_lan = 1 if init is not None else max(1, int(n_init))
    best_ket_qua: dict[str, Any] | None = None

    for lan in range(so_lan):
        # 1. Khởi tạo k tâm cụm
        if init is not None and lan == 0:
            tam = np.array(init, dtype=np.float64, copy=True)
            if tam.shape != (k, d):
                raise ValueError(f"init có kích thước {tam.shape}, kỳ vọng ({k}, {d}).")
        else:
            tam = kmeanspp(X_arr, k, rng)

        nhan_cu: np.ndarray | None = None
        lich_su_sse: list[float] = []
        n_iter = 0

        # 2. Vòng lặp Lloyd: Gán cụm <-> Cập nhật tâm
        for it in range(1, int(max_iter) + 1):
            nhan, d2_min = gan_cum(X_arr, tam)
            sse = float(np.sum(d2_min))
            lich_su_sse.append(sse)
            n_iter = it

            # Điều kiện dừng 1: Không còn hạt đậu nào đổi cụm -> đã hội tụ hoàn toàn!
            if nhan_cu is not None and np.array_equal(nhan, nhan_cu):
                break

            # Cập nhật tâm mới và kiểm tra độ dịch chuyển tâm
            tam_moi = cap_nhat_tam(X_arr, nhan, k, tam, rng)
            dich_chuyen = float(np.sum((tam_moi - tam) ** 2))
            tam = tam_moi
            nhan_cu = nhan

            # Điều kiện dừng 2: Các tâm hầu như đứng yên (dịch chuyển <= tol_hieu_dung)
            if dich_chuyen <= tol_hieu_dung:
                break

        # 3. Đồng bộ lại nhãn và SSE cuối cùng khớp đúng với bộ tâm sau cùng
        nhan_cuoi, d2_cuoi = gan_cum(X_arr, tam)
        sse_cuoi = float(np.sum(d2_cuoi))
        if not lich_su_sse or sse_cuoi < lich_su_sse[-1] - 1e-12:
            lich_su_sse.append(sse_cuoi)

        # 4. Giữ lại lần chạy có SSE nhỏ nhất trong số `n_init` lần thử
        if best_ket_qua is None or sse_cuoi < best_ket_qua["sse"]:
            best_ket_qua = {
                "tam": tam,
                "nhan": nhan_cuoi,
                "sse": sse_cuoi,
                "n_iter": n_iter,
                "lich_su_sse": lich_su_sse,
            }

    assert best_ket_qua is not None
    return best_ket_qua
