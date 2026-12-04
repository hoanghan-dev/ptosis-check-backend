"""
Mô-đun Tinh chỉnh Hộp bao Vùng Mắt bằng Mạng Hạt Giống Học sâu (eye_crop_seed.pt).
Định vị tâm nhãn cầu thông qua bản đồ nhiệt của EyeCropSeedLocalizer (192x192 RGB)
để chuẩn hóa khung cắt trước khi đưa vào IrisCoordNet, EyelidCurveUNet và LocalizerFCN.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from typing import Tuple
import cv2
import numpy as np
import torch

from app.core.config import settings
from app.core.model_registry import model_registry


def refine_eye_bbox_with_seed(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    eye_side: str = "OD",
) -> Tuple[Tuple[int, int, int, int], bool]:
    """
    Sử dụng mạng Tiny U-Net (eye_crop_seed.pt) để định vị tâm nhãn cầu
    và căn chỉnh lại hộp bao ROI sao cho mắt nằm cân đối ở trung tâm khung cắt.

    Returns:
        Tuple[(x0, y0, x1, y1), refined_by_dl]
    """
    if image_bgr is None or image_bgr.size == 0:
        return bbox, False

    model = model_registry.get_eye_crop_seed_model()
    if model is None:
        return bbox, False

    img_h, img_w = image_bgr.shape[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, min(img_w - 1, int(x0)))
    y0 = max(0, min(img_h - 1, int(y0)))
    x1 = max(x0 + 1, min(img_w, int(x1)))
    y1 = max(y0 + 1, min(img_h, int(y1)))

    crop = image_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 10 or cw < 10:
        return (x0, y0, x1, y1), False

    try:
        resized_bgr = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_LINEAR)
        resized_rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        is_flip = eye_side.upper() == "OS"
        if is_flip:
            resized_rgb = cv2.flip(resized_rgb, 1)

        arr = np.ascontiguousarray(resized_rgb.transpose(2, 0, 1), dtype=np.float32) / 255.0
        tensor = torch.from_numpy(arr[None]).to(settings.TORCH_DEVICE)

        with torch.inference_mode():
            heat, _ = model(tensor)
            probs = heat[:, 0].flatten(1).softmax(-1).reshape(192, 192)

        # Giải mã sub-pixel quanh đỉnh xác suất kênh đồng tử (kênh 0)
        flat_idx = int(probs.argmax().item())
        px_peak = flat_idx % 192
        py_peak = flat_idx // 192

        win = 8
        wx0 = max(0, px_peak - win)
        wx1 = min(192, px_peak + win + 1)
        wy0 = max(0, py_peak - win)
        wy1 = min(192, py_peak + win + 1)
        patch = probs[wy0:wy1, wx0:wx1]
        patch_sum = float(patch.sum().item())
        if patch_sum > 1e-6:
            yy, xx = torch.meshgrid(
                torch.arange(wy0, wy1, device=probs.device, dtype=probs.dtype),
                torch.arange(wx0, wx1, device=probs.device, dtype=probs.dtype),
                indexing="ij",
            )
            peak_x = float((patch * xx).sum().item() / patch_sum)
            peak_y = float((patch * yy).sum().item() / patch_sum)
        else:
            peak_x = float(px_peak)
            peak_y = float(py_peak)

        if is_flip:
            peak_x = 191.0 - peak_x

        center_x = x0 + (peak_x / 192.0) * cw
        center_y = y0 + (peak_y / 192.0) * ch

        target_w = int(round(cw * 1.10))
        target_h = int(min(max(ch * 1.25, target_w * 0.70), img_h))
        if target_h == img_h and target_w > int(round(target_h * 2.25)):
            target_w = int(round(target_h * 2.25))
        half_w = max(8, target_w // 2)
        half_h = max(8, target_h // 2)

        new_x0 = max(0, int(round(center_x - half_w)))
        new_y0 = max(0, int(round(center_y - half_h)))
        new_x1 = min(img_w, int(round(center_x + half_w)))
        new_y1 = min(img_h, int(round(center_y + half_h)))

        if new_x1 - new_x0 < 12 or new_y1 - new_y0 < 12:
            return (x0, y0, x1, y1), False

        return (new_x0, new_y0, new_x1, new_y1), True
    except Exception:
        return (x0, y0, x1, y1), False
