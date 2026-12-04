"""
Bộ phận kiểm soát và giải phóng bộ nhớ RAM tức thì (In-Memory Zero-Retention).
Tuân thủ nguyên tắc G2: Tuyệt đối không ghi dữ liệu ảnh xuống ổ cứng,
ghi đè bằng 0 đối với các vùng đệm mảng khả biến và kích hoạt thu gom rác ngay khi hoàn thành.
Tuân thủ nguyên tắc G4: Tuyệt đối không dùng từ ngữ thuộc danh mục cấm.
"""

import gc
from typing import Any
import numpy as np


def purge_image_data(*objects: Any) -> None:
    """
    Xóa trắng vùng nhớ của các mảng pixel / bộ đệm khả biến trong RAM
    và kích hoạt bộ thu gom rác gc.collect() ngay lập tức.
    """
    for obj in objects:
        if obj is None:
            continue
        try:
            if isinstance(obj, np.ndarray) and obj.flags.writeable:
                obj.fill(0)
            elif isinstance(obj, bytearray):
                obj[:] = b"\x00" * len(obj)
        except Exception:
            pass
    gc.collect()
