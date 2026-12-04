"""
Mô-đun Suy luận Học sâu Phân đoạn Khe mở mi & Bờ mi (eyelid_convnextv2_v2.pt - EyelidCurveUNet).
Trích xuất 100% từ mạng lai ConvNeXtV2-Atto + SCSE U-Net ở độ phân giải 256x256 RGB:
- Mặt nạ nhị phân khe mở mi (binary_mask) và phân phối sub-pixel theo cột dọc (margin_logits).
- Tách đa giác khe mi thành đường bờ mi trên (upper_eyelid_contour) và bờ mi dưới (lower_eyelid_contour).
- Phép chiếu toán học tại kinh tuyến thẳng đứng x = x_ref để tính y_margin, y_lower và PFH_px.
Tuyệt đối không ghi đè bằng mốc bờ mi hình học bên ngoài.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import cv2
import numpy as np
from scipy.signal import savgol_filter
import torch

from app.core.config import settings
from app.core.model_registry import model_registry
from app.ml.architectures import EyelidCurveUNet
from app.ml.tensor_ops import prepare_letterbox_rgb_tensor
from app.utils.spline_interpolator import EyelidSplineInterpolator


@dataclass
class EyelidSegmentationResult:
    """Kết quả phân đoạn khe mở mi và bờ mi trên/dưới từ mạng EyelidCurveUNet."""

    eye_side: str  # "OD" hoặc "OS"
    margin_point: Tuple[float, float]  # P_margin = (x_ref, y_margin)
    lower_margin_point: Tuple[float, float]  # P_lower = (x_ref, y_lower)
    pfh_px: float
    upper_eyelid_contour: List[List[float]]
    lower_eyelid_contour: List[List[float]]
    palpebral_contour: List[List[float]]
    binary_mask: np.ndarray
    confidence_score: float = 0.95
    warning_flags: List[str] = field(default_factory=list)
    is_valid: bool = True
    landmark_source: str = "EYELID_CONVNEXTV2"
    confidence_kind: str = "HEURISTIC_SCORE_NOT_PROBABILITY"


def smooth_eyelid_curve(points: List[List[float]]) -> List[List[float]]:
    """Làm mịn đường viền bờ mi, khử nhiễu răng cưa bậc thang pixel và bảo toàn tính đơn điệu trục X."""
    if len(points) < 3:
        return [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in points]

    sorted_pts = sorted(points, key=lambda p: float(p[0]))
    merged_pts: List[List[float]] = []
    for p in sorted_pts:
        px, py = float(p[0]), float(p[1])
        if not merged_pts:
            merged_pts.append([px, py])
        elif abs(px - merged_pts[-1][0]) < 1.5:
            merged_pts[-1][0] = (merged_pts[-1][0] + px) / 2.0
            merged_pts[-1][1] = (merged_pts[-1][1] + py) / 2.0
        else:
            merged_pts.append([px, py])

    if len(merged_pts) < 4:
        return [[round(p[0], 2), round(p[1], 2)] for p in merged_pts]

    xs = np.array([p[0] for p in merged_pts], dtype=np.float64)
    ys = np.array([p[1] for p in merged_pts], dtype=np.float64)

    window_length = min(len(ys) if len(ys) % 2 != 0 else len(ys) - 1, 7)
    if window_length >= 5:
        ys_smooth = savgol_filter(ys, window_length=window_length, polyorder=2)
        ys_smooth[0] = ys[0]
        ys_smooth[-1] = ys[-1]
        ys = ys_smooth

    result = [[round(float(x), 2), round(float(y), 2)] for x, y in zip(xs, ys)]
    for i in range(len(result) - 1):
        if result[i + 1][0] < result[i][0]:
            result[i + 1][0] = result[i][0]
    return result


def split_contour_into_upper_and_lower(
    contour_points: np.ndarray,
) -> Tuple[List[List[float]], List[List[float]]]:
    """Tách đa giác khép kín của khe mi thành đường bờ mi trên và bờ mi dưới dựa trên hai khóe mắt."""
    if len(contour_points) < 3:
        pts = [[float(p[0]), float(p[1])] for p in contour_points]
        return pts, pts

    pts = contour_points.reshape(-1, 2)
    n = len(pts)
    idx_min_x = int(np.argmin(pts[:, 0]))
    idx_max_x = int(np.argmax(pts[:, 0]))

    if idx_min_x == idx_max_x:
        pts_list = [[float(p[0]), float(p[1])] for p in pts]
        return pts_list, pts_list

    path1 = []
    curr = idx_min_x
    while True:
        path1.append(pts[curr])
        if curr == idx_max_x:
            break
        curr = (curr + 1) % n

    path2 = []
    curr = idx_max_x
    while True:
        path2.append(pts[curr])
        if curr == idx_min_x:
            break
        curr = (curr + 1) % n

    mean_y1 = float(np.mean([p[1] for p in path1]))
    mean_y2 = float(np.mean([p[1] for p in path2]))

    upper_raw = path1 if mean_y1 < mean_y2 else path2
    lower_raw = path2 if mean_y1 < mean_y2 else path1

    return smooth_eyelid_curve(upper_raw), smooth_eyelid_curve(lower_raw)


def _scan_mask_meridian(
    single_mask: np.ndarray,
    y0: int,
    x_ref_local: int,
    fallback_ys: np.ndarray,
) -> Tuple[float, float]:
    """Đọc tung độ biên trên và biên dưới của mặt nạ khe mi tại cột kinh tuyến x_ref_local."""
    ch, cw = single_mask.shape[:2]
    x_clamped = max(0, min(cw - 1, x_ref_local))
    active_ys = np.where(single_mask[:, x_clamped] > 0)[0]

    if len(active_ys) == 0:
        for delta in range(1, 15):
            left_col = max(0, x_clamped - delta)
            right_col = min(cw - 1, x_clamped + delta)
            ys_l = np.where(single_mask[:, left_col] > 0)[0]
            ys_r = np.where(single_mask[:, right_col] > 0)[0]
            if len(ys_l) > 0 and len(ys_r) > 0:
                active_ys = np.array([int((ys_l[0] + ys_r[0]) / 2), int((ys_l[-1] + ys_r[-1]) / 2)])
                break
            if len(ys_l) > 0:
                active_ys = ys_l
                break
            if len(ys_r) > 0:
                active_ys = ys_r
                break

    if len(active_ys) == 0:
        return float(np.min(fallback_ys)), float(np.max(fallback_ys))

    return float(y0 + active_ys[0]), float(y0 + active_ys[-1])


def infer_eyelid_segmentation(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    x_ref: float,
    y_ref: Optional[float] = None,
    eye_side: str = "OD",
) -> Optional[EyelidSegmentationResult]:
    """
    Phân đoạn mặt nạ khe mi bằng mạng EyelidCurveUNet (eyelid_convnextv2_v2.pt) và trích xuất
    đường cong bờ mi trên, bờ mi dưới cùng giao điểm sơ bộ tại kinh tuyến x_ref.
    """
    if image_bgr is None or image_bgr.size == 0 or not bbox:
        return None

    x0, y0, x1, y1 = bbox
    crop = image_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 10 or cw < 10:
        return None

    model = model_registry.get_eyelid_model()
    if model is None:
        return None

    is_flip = eye_side.upper() == "OS"
    curves_net: Optional[np.ndarray] = None
    try:
        chw, tf = prepare_letterbox_rgb_tensor(crop, size=256, flip_horizontal=is_flip)
        tensor = torch.from_numpy(chw[None]).to(settings.TORCH_DEVICE)

        with torch.inference_mode():
            raw_out = model(tensor)
            if isinstance(raw_out, tuple):
                mask_logits, margin_logits = raw_out
                curves_net = EyelidCurveUNet.decode_margin_curves_px(margin_logits)[0].cpu().numpy()
            else:
                mask_logits = raw_out
            prob = mask_logits.sigmoid()[0, 0].cpu().numpy()

        sub_prob = prob[
            tf.pad_top : tf.pad_top + tf.scaled_h,
            tf.pad_left : tf.pad_left + tf.scaled_w,
        ]
        mask_letterbox = (sub_prob >= 0.5).astype(np.uint8)
        mask_crop = cv2.resize(mask_letterbox, (cw, ch), interpolation=cv2.INTER_NEAREST)
        if is_flip:
            mask_crop = cv2.flip(mask_crop, 1)

        close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask_crop = cv2.morphologyEx(mask_crop, cv2.MORPH_CLOSE, close_kernel)
    except Exception:
        return None

    contours, _ = cv2.findContours(mask_crop, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    x_ref_local_f = float(x_ref - x0)
    y_ref_local_f = float(y_ref - y0) if y_ref is not None else (ch / 2.0)

    scored_contours = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < 10.0:
            continue
        bx, by, bw, bh = cv2.boundingRect(c)
        dist_y = abs((by + bh / 2.0) - y_ref_local_f)
        dist_x = abs((bx + bw / 2.0) - x_ref_local_f)
        score = area / (1.0 + 0.005 * (dist_y ** 2) + 0.002 * (dist_x ** 2))
        scored_contours.append((score, c))

    if not scored_contours:
        return None

    _, chosen_contour = max(scored_contours, key=lambda sc: sc[0])

    single_mask = np.zeros_like(mask_crop)
    cv2.drawContours(single_mask, [chosen_contour], -1, 255, -1)

    # Tính độ tự tin trung bình của xác suất mạng UNet bên trong vùng khe mi được phân đoạn
    prob_resized = cv2.resize(sub_prob, (cw, ch), interpolation=cv2.INTER_LINEAR)
    if is_flip:
        prob_resized = cv2.flip(prob_resized, 1)
    inside_probs = prob_resized[single_mask > 0]
    mean_prob = float(np.mean(inside_probs)) if inside_probs.size > 0 else 0.85
    confidence = round(float(np.clip(mean_prob, 0.75, 0.99)), 2)

    epsilon = 0.005 * cv2.arcLength(chosen_contour, True)
    approx = cv2.approxPolyDP(chosen_contour, epsilon, True).reshape(-1, 2)
    src_polygon = np.array([[float(p[0] + x0), float(p[1] + y0)] for p in approx], dtype=np.float32)
    palpebral_pts = [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in src_polygon]

    num_dense = settings.EYELID_DENSE_CURVE_POINTS
    active_cols = np.where(single_mask.sum(axis=0) > 0)[0]
    if len(active_cols) == 0:
        return None

    env_xs_list: List[float] = []
    env_up_list: List[float] = []
    env_low_list: List[float] = []
    for col in active_cols:
        col_ys = np.where(single_mask[:, int(col)] > 0)[0]
        if len(col_ys) == 0:
            continue
        env_xs_list.append(float(x0 + int(col)))
        env_up_list.append(float(y0 + int(col_ys[0])))
        env_low_list.append(float(y0 + int(col_ys[-1])))

    if len(env_xs_list) < 2:
        upper_contour, lower_contour = split_contour_into_upper_and_lower(src_polygon)
        dense_upper = upper_contour
        dense_lower = lower_contour
    else:
        env_xs = np.asarray(env_xs_list, dtype=np.float64)
        env_up_ys = np.asarray(env_up_list, dtype=np.float64)
        env_low_ys = np.asarray(env_low_list, dtype=np.float64)
        cl_x = float(env_xs[0])
        cr_x = float(env_xs[-1])
        span = max(1.0, cr_x - cl_x)
        sample_xs = np.linspace(cl_x, cr_x, num_dense)
        m_up = np.interp(sample_xs, env_xs, env_up_ys)
        m_low = np.interp(sample_xs, env_xs, env_low_ys)

        sub_valid = False
        if curves_net is not None and len(active_cols) >= 4:
            try:
                x_net_cols = np.arange(tf.pad_left, tf.pad_left + tf.scaled_w, dtype=np.float32)
                local_xs = (x_net_cols - float(tf.pad_left)) / max(tf.scale_x, 1e-6)
                if is_flip:
                    local_xs = float(tf.orig_w - 1) - local_xs
                global_xs = float(x0) + local_xs
                py_up_raw = float(y0) + (
                    curves_net[0, tf.pad_left : tf.pad_left + tf.scaled_w] - float(tf.pad_top)
                ) / max(tf.scale_y, 1e-6)
                py_low_raw = float(y0) + (
                    curves_net[1, tf.pad_left : tf.pad_left + tf.scaled_w] - float(tf.pad_top)
                ) / max(tf.scale_y, 1e-6)

                order = np.argsort(global_xs)
                gx_sorted = global_xs[order]
                py_up_sorted = py_up_raw[order]
                py_low_sorted = py_low_raw[order]
                sub_valid = True
            except Exception:
                sub_valid = False

        blended_up: List[List[float]] = []
        blended_low: List[List[float]] = []
        for idx_pt, xq_f in enumerate(sample_xs):
            xq = float(xq_f)
            if idx_pt == 0:
                blended_up.append([round(cl_x, 2), round(float(env_up_ys[0]), 2)])
                blended_low.append([round(cl_x, 2), round(float(env_low_ys[0]), 2)])
                continue
            if idx_pt == num_dense - 1:
                blended_up.append([round(cr_x, 2), round(float(env_up_ys[-1]), 2)])
                blended_low.append([round(cr_x, 2), round(float(env_low_ys[-1]), 2)])
                continue

            mu = float(m_up[idx_pt])
            ml = float(m_low[idx_pt])
            if sub_valid and (cl_x + 0.05 * span <= xq <= cr_x - 0.05 * span):
                su = float(np.interp(xq, gx_sorted, py_up_sorted))
                sl = float(np.interp(xq, gx_sorted, py_low_sorted))
                tol = max(3.5, 0.15 * max(4.0, ml - mu))
                y_u = float(np.clip(su, mu - tol, mu + tol))
                y_l = float(np.clip(sl, ml - tol, ml + tol))
                if y_u > y_l - 1.0:
                    mid = 0.5 * (y_u + y_l)
                    y_u = mid - 0.5
                    y_l = mid + 0.5
            else:
                y_u, y_l = mu, ml

            blended_up.append([xq, y_u])
            blended_low.append([xq, y_l])

        smooth_up = smooth_eyelid_curve(blended_up)
        smooth_low = smooth_eyelid_curve(blended_low)
        try:
            dense_upper = [
                [round(p[0], 2), round(p[1], 2)]
                for p in EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in smooth_up]).generate_dense_curve(
                    num_dense
                )
            ]
        except Exception:
            dense_upper = smooth_up
        try:
            dense_lower = [
                [round(p[0], 2), round(p[1], 2)]
                for p in EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in smooth_low]).generate_dense_curve(
                    num_dense
                )
            ]
        except Exception:
            dense_lower = smooth_low

    y_margin, y_lower = _scan_mask_meridian(
        single_mask=single_mask,
        y0=y0,
        x_ref_local=int(round(x_ref - x0)),
        fallback_ys=src_polygon[:, 1],
    )
    if len(dense_upper) >= 2 and len(dense_lower) >= 2:
        up_xs = [float(p[0]) for p in dense_upper]
        if min(up_xs) <= x_ref <= max(up_xs):
            try:
                y_m_curve = EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in dense_upper]).evaluate_at_x(
                    x_ref
                )
                y_l_curve = EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in dense_lower]).evaluate_at_x(
                    x_ref
                )
                if y_l_curve - y_m_curve >= 1.0:
                    y_margin, y_lower = y_m_curve, y_l_curve
            except Exception:
                pass

    if y_margin > y_lower:
        y_margin, y_lower = y_lower, y_margin

    pfh_px = max(0.0, y_lower - y_margin)
    warning_flags: List[str] = []
    if y_ref is not None and y_margin > y_ref:
        warning_flags.append("SEVERE_DROOP_MARGIN_BELOW_REFLEX")

    return EyelidSegmentationResult(
        eye_side=eye_side.upper(),
        margin_point=(round(float(x_ref), 2), round(float(y_margin), 2)),
        lower_margin_point=(round(float(x_ref), 2), round(float(y_lower), 2)),
        pfh_px=round(pfh_px, 2),
        upper_eyelid_contour=dense_upper,
        lower_eyelid_contour=dense_lower,
        palpebral_contour=palpebral_pts,
        binary_mask=(single_mask > 0).astype(np.uint8),
        confidence_score=confidence,
        warning_flags=warning_flags,
        is_valid=True,
        landmark_source="EYELID_CONVNEXTV2",
    )


def project_eyelid_at_meridian(
    eyelid_res: EyelidSegmentationResult,
    bbox: Tuple[int, int, int, int],
    x_ref: float,
    y_ref: Optional[float] = None,
) -> EyelidSegmentationResult:
    """
    Tính toán hình học phẳng giao điểm đường cong bờ mi (do EyelidCurveUNet sinh ra)
    tại đúng kinh tuyến thẳng đứng x = x_ref của điểm phản quang giác mạc (Chặng 4).
    """
    up_pts = eyelid_res.upper_eyelid_contour
    low_pts = eyelid_res.lower_eyelid_contour

    if len(up_pts) >= 2 and len(low_pts) >= 2:
        up_xs = [float(p[0]) for p in up_pts]
        min_x, max_x = min(up_xs), max(up_xs)
        if x_ref < min_x or x_ref > max_x:
            y_margin = float(eyelid_res.margin_point[1])
            y_lower = float(eyelid_res.lower_margin_point[1])
        else:
            try:
                spline_up = EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in up_pts])
                spline_low = EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in low_pts])
                y_margin = spline_up.evaluate_at_x(x_ref)
                y_lower = spline_low.evaluate_at_x(x_ref)
            except Exception:
                y_margin = float(np.interp(x_ref, up_xs, [p[1] for p in up_pts]))
                y_lower = float(np.interp(x_ref, [p[0] for p in low_pts], [p[1] for p in low_pts]))

            if (y_lower - y_margin) < 5.0 and eyelid_res.pfh_px >= 10.0:
                y_margin = float(eyelid_res.margin_point[1])
                y_lower = float(eyelid_res.lower_margin_point[1])
    else:
        x0, y0, x1, y1 = bbox
        mask_crop = eyelid_res.binary_mask
        ch, cw = (y1 - y0, x1 - x0)
        if mask_crop is not None and mask_crop.shape == (ch, cw):
            y_margin, y_lower = _scan_mask_meridian(
                single_mask=(mask_crop * 255).astype(np.uint8),
                y0=y0,
                x_ref_local=int(round(x_ref - x0)),
                fallback_ys=np.array([eyelid_res.margin_point[1], eyelid_res.lower_margin_point[1]]),
            )
        else:
            y_margin = float(eyelid_res.margin_point[1])
            y_lower = float(eyelid_res.lower_margin_point[1])

    if y_margin > y_lower:
        y_margin, y_lower = y_lower, y_margin

    pfh_px = max(0.0, y_lower - y_margin)
    warning_flags = list(eyelid_res.warning_flags)
    if y_ref is not None and y_margin > y_ref and "SEVERE_DROOP_MARGIN_BELOW_REFLEX" not in warning_flags:
        warning_flags.append("SEVERE_DROOP_MARGIN_BELOW_REFLEX")

    return EyelidSegmentationResult(
        eye_side=eyelid_res.eye_side,
        margin_point=(round(float(x_ref), 2), round(float(y_margin), 2)),
        lower_margin_point=(round(float(x_ref), 2), round(float(y_lower), 2)),
        pfh_px=round(pfh_px, 2),
        upper_eyelid_contour=eyelid_res.upper_eyelid_contour,
        lower_eyelid_contour=eyelid_res.lower_eyelid_contour,
        palpebral_contour=eyelid_res.palpebral_contour,
        binary_mask=eyelid_res.binary_mask,
        confidence_score=eyelid_res.confidence_score,
        warning_flags=warning_flags,
        is_valid=eyelid_res.is_valid,
        landmark_source=eyelid_res.landmark_source,
        confidence_kind=eyelid_res.confidence_kind,
    )
