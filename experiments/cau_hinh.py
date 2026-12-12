"""Cấu hình trung tâm cho toàn bộ thực nghiệm DA-14 (hạt giống & tham số)."""

import io
import sys


def bat_utf8_console() -> None:
    """Đưa stdout/stderr sang UTF-8 trên Windows để in tiếng Việt không lỗi."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper) and (stream.encoding or "").lower() not in ("utf-8", "utf8"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, io.UnsupportedOperation, ValueError):
                pass


bat_utf8_console()

# Hạt giống ngẫu nhiên gốc — cố định tại một chỗ duy nhất theo 07b
HAT_GIONG = 20262027
SO_LAN_CHAY = 10
TY_LE_KIEM_TRA = 0.2

SEEDS_DAY_DU = [HAT_GIONG + i for i in range(SO_LAN_CHAY)]
SEEDS_NHANH = [HAT_GIONG, HAT_GIONG + 1]

# Lấy mẫu phân tầng cho PAM do ma trận 13.611 x 13.611 chiếm ~1,48 GB RAM
N_MAU_DAY_DU = 3000
N_MAU_NHANH = 600

# Tham số K-Means & kịch bản tiêm 1% ngoại lai
N_INIT_KMEANS = 10
TY_LE_NGOAI_LAI = 0.01
HE_SO_NGOAI_LAI = (8.0, 12.0)
COT_NGOAI_LAI = "Area"

# Lưới khảo sát chiều PCA, số cụm PAM/K-Means và số nhóm cắt cây Ward (Hướng B)
LUOI_D_TNA = list(range(2, 17))
LUOI_D_TNB = [2, 4, 16]
LUOI_KC_TNB = list(range(2, 17))
LUOI_KC_WARD = list(range(2, 16))


if __name__ == "__main__":
    print(f"[OK] experiments/cau_hinh.py | HAT_GIONG={HAT_GIONG} | N_MAU={N_MAU_DAY_DU} | Ward k=2..15")
