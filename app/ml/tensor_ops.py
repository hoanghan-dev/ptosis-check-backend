"""
Các phép toán chuẩn hóa Tensor, Letterbox RGB giữ nguyên tỷ lệ khung hình,
ánh xạ ngược tọa độ về không gian ảnh gốc và giải mã kỳ vọng không gian sub-pixel.
Làm việc trực tiếp trên mảng NumPy / PyTorch trong RAM, loại bỏ chuyển đổi trung gian dư thừa.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class LetterboxTransform:
    """Thông số biến đổi hình học khi chuẩn hóa ảnh mắt về khung vuông mạng nơ-ron."""

    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    scaled_w: int
    scaled_h: int
    target_size: int
    orig_w: int
    orig_h: int
    flipped_horizontal: bool


def prepare_letterbox_rgb_tensor(
    crop_bgr: np.ndarray,
    size: int,
    flip_horizontal: bool = False,
) -> Tuple[np.ndarray, LetterboxTransform]:
    """
    Chuẩn hóa vùng ảnh mắt BGR bất kỳ về mảng float32 RGB (3, size, size) trong [0.0, 1.0]
    kèm đệm viền đen đối xứng bảo toàn tỷ lệ giải phẫu.
    """
    orig_h, orig_w = crop_bgr.shape[:2]
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    if flip_horizontal:
        rgb = cv2.flip(rgb, 1)

    factor = min(float(size) / max(orig_w, 1), float(size) / max(orig_h, 1))
    scaled_w = max(1, int(round(orig_w * factor)))
    scaled_h = max(1, int(round(orig_h * factor)))
    pad_left = (size - scaled_w) // 2
    pad_top = (size - scaled_h) // 2

    interp = cv2.INTER_AREA if factor < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(rgb, (scaled_w, scaled_h), interpolation=interp)

    canvas = np.zeros((size, size, 3), dtype=np.float32)
    canvas[pad_top : pad_top + scaled_h, pad_left : pad_left + scaled_w] = (
        resized.astype(np.float32) / 255.0
    )
    chw = np.ascontiguousarray(canvas.transpose(2, 0, 1))

    tf = LetterboxTransform(
        scale_x=scaled_w / float(max(orig_w, 1)),
        scale_y=scaled_h / float(max(orig_h, 1)),
        pad_left=pad_left,
        pad_top=pad_top,
        scaled_w=scaled_w,
        scaled_h=scaled_h,
        target_size=size,
        orig_w=orig_w,
        orig_h=orig_h,
        flipped_horizontal=flip_horizontal,
    )
    return chw, tf


def unmap_letterbox_point(
    x_net: float,
    y_net: float,
    box: Tuple[int, int, int, int],
    tf: LetterboxTransform,
) -> Tuple[float, float]:
    """Ánh xạ ngược tọa độ (x_net, y_net) từ không gian mạng vuông về hệ tọa độ pixel ảnh gốc."""
    local_x = (float(x_net) - float(tf.pad_left)) / max(tf.scale_x, 1e-6)
    local_y = (float(y_net) - float(tf.pad_top)) / max(tf.scale_y, 1e-6)
    if tf.flipped_horizontal:
        local_x = float(tf.orig_w - 1) - local_x
    return (float(box[0]) + local_x, float(box[1]) + local_y)


def decode_spatial_expectation(
    logits: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[float, float]:
    """
    Giải mã tâm kỳ vọng không gian sub-pixel trên bản đồ xác suất softmax 2D.
    Đầu vào logits có kích thước (1, H, W) hoặc (H, W).
    """
    if logits.ndim == 2:
        logits = logits.unsqueeze(0)
    h, w = logits.shape[-2:]
    masked = logits.masked_fill(~valid_mask, -1e9) if valid_mask is not None else logits
    probs = masked.flatten(1).softmax(-1).reshape_as(logits)
    yy, xx = torch.meshgrid(
        torch.arange(h, device=logits.device, dtype=logits.dtype),
        torch.arange(w, device=logits.device, dtype=logits.dtype),
        indexing="ij",
    )
    center_x = float((probs * xx).sum((1, 2))[0].item())
    center_y = float((probs * yy).sum((1, 2))[0].item())
    return (center_x, center_y)


def square_height_context(
    box: Tuple[int, int, int, int],
    img_w: int,
    img_h: int,
) -> Tuple[int, int, int, int]:
    """
    Mở rộng không gian hộp bao theo chiều cao vuông góc khi vùng cắt mắt ban đầu quá hẹp dọc.
    """
    x0, y0, x1, y1 = box
    box_w = max(1, x1 - x0)
    box_h = max(1, y1 - y0)
    target = min(img_h, max(box_w, box_h))
    top = max(0, min(img_h - target, int(round((y0 + y1 - target) / 2.0))))
    return (x0, top, x1, top + target)
