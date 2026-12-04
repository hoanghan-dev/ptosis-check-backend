"""
Mô-đun Suy luận Học sâu Định vị Phản quang Giác mạc Purkinje I & Tâm Đồng tử
(reflex_localizer.pt & pupil_direct.pt - LocalizerFCN 256x256).

Thiết kế theo kiến trúc đã phê duyệt (Chính sách 1B + 2A):
1. Mạng DirectPupilCNN (pupil_direct.pt, in_channels=6) kết hợp bản đồ tiên nghiệm Gauss mềm
   từ IrisCoordNet -> giải mã tâm kỳ vọng không gian pupil_coordinates phục vụ hiển thị Canvas và kiểm tra trục nhìn.
2. Mạng ReflexLocalizerFCN (reflex_localizer.pt, in_channels=5) -> sinh bản đồ nhiệt không gian
   heat_pr[:, 1] và visible_logits định vị vùng neo phản quang giác mạc Purkinje I.
3. Bộ xác thực đốm sáng cục bộ quanh đỉnh heatmap của mạng FCN (2A):
   - Xác nhận tồn tại đốm phản xạ quang học thực sự trên giác mạc (loại trừ ảnh tối không bật flash,
     vệt lóa kéo dài hoặc cụm phản xạ đèn kép cạnh tranh).
   - Trích xuất tọa độ trọng tâm cường độ sáng sub-pixel chính xác.
4. Chính sách nghiêm ngặt 1B:
   - Chỉ khi xác nhận được phản quang Purkinje I hợp lệ mới đặt status = SUCCESS
     và reference_point_used = "CORNEAL_LIGHT_REFLEX" (has_fallback = False) để tính MRD1.
   - Không bao giờ dùng tâm đồng tử hay tâm mống mắt làm mốc thay thế tính MRD1.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from dataclasses import dataclass, field
from enum import Enum
import math
from typing import List, Optional, Tuple
import cv2
import numpy as np
import torch

from app.core.config import settings
from app.core.model_registry import model_registry
from app.ml.eyelid_infer import EyelidSegmentationResult
from app.ml.iris_infer import IrisGeometryResult
from app.ml.tensor_ops import (
    LetterboxTransform,
    decode_spatial_expectation,
    prepare_letterbox_rgb_tensor,
    unmap_letterbox_point,
)
from app.schemas.measurement import ReflexVisibilityEnum


class ReflexDetectionStatus(str, Enum):
    """Trạng thái định vị và xác thực phản quang giác mạc từ mạng LocalizerFCN."""

    SUCCESS = "SUCCESS"
    LARGE_OR_ELONGATED_GLARE = "LARGE_OR_ELONGATED_GLARE"
    CLUSTERED_REFLEX_CANDIDATES = "CLUSTERED_REFLEX_CANDIDATES"
    NO_REFLEX_FOUND = "NO_REFLEX_FOUND"
    AMBIGUOUS_MULTI_REFLECTION = "AMBIGUOUS_MULTI_REFLECTION"


@dataclass
class ReflexModelResult:
    """Kết quả suy luận phản quang giác mạc Purkinje I và tâm đồng tử từ LocalizerFCN."""

    eye_side: str
    reference_point: Optional[Tuple[float, float]]
    reference_point_used: str  # "CORNEAL_LIGHT_REFLEX" khi hợp lệ, "NONE" khi không xác định
    confidence_score: float = 1.0
    has_fallback: bool = False
    fallback_type: Optional[str] = None
    status: ReflexDetectionStatus = ReflexDetectionStatus.SUCCESS
    reflex_visibility: ReflexVisibilityEnum = ReflexVisibilityEnum.VISIBLE
    glint_intensity: Optional[float] = None
    glint_area_px: Optional[int] = None
    glint_aspect_ratio: Optional[float] = None
    reflex_coordinates: Optional[Tuple[float, float]] = None
    pupil_coordinates: Optional[Tuple[float, float]] = None
    neural_reflex_hint: Optional[Tuple[float, float]] = None
    neural_visibility_prob: Optional[float] = None
    warning_flags: List[str] = field(default_factory=list)
    landmark_source: str = "REFLEX_LOCALIZER_FCN"


def _compute_iris_soft_prior(
    iris_geom: IrisGeometryResult,
    box: Tuple[int, int, int, int],
    tf: LetterboxTransform,
) -> np.ndarray:
    """Tạo bản đồ tiên nghiệm Gauss 2D (1, 256, 256) từ hình học mống mắt IrisCoordNet."""
    crop_w = box[2] - box[0]
    cx_local = iris_geom.iris_center[0] - box[0]
    if tf.flipped_horizontal:
        cx_local = float(crop_w - 1) - cx_local
    cy_local = iris_geom.iris_center[1] - box[1]

    x = cx_local * tf.scale_x + tf.pad_left
    y = cy_local * tf.scale_y + tf.pad_top
    rx = max(1e-4, (iris_geom.hvid_px / 2.0) * tf.scale_x)
    ry = max(1e-4, (iris_geom.vvid_px / 2.0) * tf.scale_y)

    yy, xx = np.mgrid[: tf.target_size, : tf.target_size]
    prior = np.exp(-0.5 * (((xx - x) / rx) ** 2 + ((yy - y) / ry) ** 2))[None].astype(np.float32)
    return prior


def _verify_and_refine_glint_around_cnn_anchor(
    crop_bgr: np.ndarray,
    box: Tuple[int, int, int, int],
    iris_center: Tuple[float, float],
    iris_radius: float,
    cnn_anchor: Tuple[float, float],
    eyelid_mask_crop: Optional[np.ndarray],
) -> Tuple[ReflexDetectionStatus, Optional[Tuple[float, float]], Optional[float], Optional[int], Optional[float]]:
    """
    Xác thực sự hiện diện của đốm phản xạ quang học Purkinje I quanh vùng neo của mạng
    reflex_localizer.pt và tính trọng tâm cường độ sáng sub-pixel (Phương án 2A).
    """
    ch, cw = crop_bgr.shape[:2]
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)

    x0, y0, _, _ = box
    cx_loc = iris_center[0] - x0
    cy_loc = iris_center[1] - y0

    yy, xx = np.mgrid[:ch, :cw]
    dist_iris = np.sqrt((xx - cx_loc) ** 2 + (yy - cy_loc) ** 2)
    corneal_disc = dist_iris <= max(14.0, iris_radius * 1.05)

    search_mask = corneal_disc.copy()
    if eyelid_mask_crop is not None and eyelid_mask_crop.shape == (ch, cw):
        dilated_lid = cv2.dilate(
            eyelid_mask_crop.astype(np.uint8),
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)),
            iterations=1,
        )
        masked_with_lid = search_mask & (dilated_lid > 0)
        if masked_with_lid.any():
            search_mask = masked_with_lid

    if not search_mask.any():
        return ReflexDetectionStatus.NO_REFLEX_FOUND, None, None, None, None

    corneal_pixels = gray[search_mask]
    if corneal_pixels.size == 0:
        return ReflexDetectionStatus.NO_REFLEX_FOUND, None, None, None, None

    max_val = float(np.max(corneal_pixels))
    if max_val < settings.REFLEX_MIN_PEAK_INTENSITY:
        return ReflexDetectionStatus.NO_REFLEX_FOUND, None, None, None, None

    p95 = float(np.percentile(corneal_pixels, 95.0))
    # Ưu tiên ngưỡng đỉnh sắc nét Purkinje >= max(230, P95) để không làm phình diện tích đốm sáng trên ảnh phân giải cao;
    # nếu ảnh flash nhẹ (180 <= max_val < 230), hạ ngưỡng mềm theo max_val - 24.
    if max_val >= float(settings.PURKINJE_MIN_INTENSITY):
        threshold_val = max(float(settings.PURKINJE_MIN_INTENSITY), p95)
    else:
        threshold_val = max(settings.REFLEX_MIN_PEAK_INTENSITY, max_val - 24.0, p95)

    glint_binary = ((gray >= threshold_val) & search_mask).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(glint_binary, connectivity=8)

    # Diện tích tối đa tự thích ứng với độ phân giải đĩa mống mắt (hỗ trợ cả ảnh toàn mặt và ảnh crop cận cảnh độ phân giải cao)
    dynamic_max_area = max(
        int(settings.REFLEX_MAX_AREA_PX),
        int(math.pi * (iris_radius ** 2) * settings.REFLEX_MAX_AREA_IRIS_RATIO),
    )

    candidates = []
    rejected_glare = 0

    for label in range(1, count):
        bx, by, bw, bh, area = map(int, stats[label])
        if area < 1:
            continue
        aspect = float(max(bw, bh)) / float(max(1, min(bw, bh)))
        if area > dynamic_max_area or (aspect > settings.REFLEX_MAX_ASPECT_RATIO and area >= 4):
            rejected_glare += 1
            continue

        comp_mask = labels[by : by + bh, bx : bx + bw] == label
        ys, xs = np.nonzero(comp_mask)
        if len(xs) == 0:
            continue

        patch_gray = gray[by : by + bh, bx : bx + bw].astype(np.float32)
        weights = patch_gray[comp_mask]
        weight_sum = float(np.sum(weights))
        if weight_sum <= 0.0:
            continue

        sub_x = float(np.sum((xs + bx) * weights) / weight_sum) + x0
        sub_y = float(np.sum((ys + by) * weights) / weight_sum) + y0
        peak_intensity = float(np.max(weights))

        dist_cnn = math.hypot(sub_x - cnn_anchor[0], sub_y - cnn_anchor[1])
        dist_iris_center = math.hypot(sub_x - iris_center[0], sub_y - iris_center[1])
        if dist_iris_center > settings.REFLEX_MAX_IRIS_OFFSET_RATIO * (iris_radius * 2.0):
            continue

        # Chấm điểm ứng viên ưu tiên khớp với đỉnh bản đồ nhiệt của mạng reflex_localizer.pt
        score = (
            0.75 * dist_cnn
            + 0.25 * dist_iris_center
            + 0.10 * float(area)
            + 1.5 * max(0.0, aspect - 1.0)
            - 0.03 * (peak_intensity - threshold_val)
        )
        candidates.append({
            "x": sub_x,
            "y": sub_y,
            "area": area,
            "aspect": round(aspect, 2),
            "peak": round(peak_intensity, 2),
            "score": score,
        })

    if not candidates:
        if rejected_glare > 0:
            return ReflexDetectionStatus.LARGE_OR_ELONGATED_GLARE, None, None, None, None
        return ReflexDetectionStatus.NO_REFLEX_FOUND, None, None, None, None

    candidates.sort(key=lambda c: c["score"])

    # Chốt chặn cụm phản xạ kép cạnh tranh (Cluster Guard)
    cluster_dist_limit = max(
        settings.REFLEX_CLUSTER_DISTANCE_PX,
        iris_radius * settings.REFLEX_CLUSTER_DISTANCE_IRIS_RATIO,
    )
    if len(candidates) > 1:
        best = candidates[0]
        for other in candidates[1:]:
            d = math.hypot(other["x"] - best["x"], other["y"] - best["y"])
            if d <= cluster_dist_limit and (other["score"] - best["score"]) <= settings.REFLEX_CLUSTER_SCORE_GAP:
                return ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES, None, None, None, None

    chosen = candidates[0]
    return (
        ReflexDetectionStatus.SUCCESS,
        (round(chosen["x"], 2), round(chosen["y"], 2)),
        chosen["peak"],
        chosen["area"],
        chosen["aspect"],
    )


def infer_reflex_and_pupil(
    image_bgr: np.ndarray,
    bbox: Tuple[int, int, int, int],
    iris_geom: IrisGeometryResult,
    eyelid_seg: Optional[EyelidSegmentationResult] = None,
    eye_side: str = "OD",
) -> ReflexModelResult:
    """
    Chạy song hành hai mạng LocalizerFCN (pupil_direct.pt & reflex_localizer.pt)
    và xác thực phản quang giác mạc Purkinje I theo chính sách 1B + 2A.
    """
    x0, y0, x1, y1 = bbox
    crop = image_bgr[y0:y1, x0:x1]
    ch, cw = crop.shape[:2]
    if ch < 10 or cw < 10:
        return ReflexModelResult(
            eye_side=eye_side.upper(),
            reference_point=None,
            reference_point_used="NONE",
            confidence_score=0.0,
            has_fallback=True,
            status=ReflexDetectionStatus.NO_REFLEX_FOUND,
            reflex_visibility=ReflexVisibilityEnum.NOT_VISIBLE_QUALITY,
            warning_flags=["REFLEX_UNDETERMINED"],
        )

    is_flip = eye_side.upper() == "OS"
    chw_256, tf_256 = prepare_letterbox_rgb_tensor(crop, size=256, flip_horizontal=is_flip)

    yy_grid, xx_grid = np.mgrid[:256, :256]
    valid_mask = torch.from_numpy(
        (xx_grid >= tf_256.pad_left)
        & (xx_grid < tf_256.pad_left + tf_256.scaled_w)
        & (yy_grid >= tf_256.pad_top)
        & (yy_grid < tf_256.pad_top + tf_256.scaled_h)
    )[None].to(settings.TORCH_DEVICE)

    # 1. Suy luận tâm đồng tử từ mạng DirectPupilCNN (pupil_direct.pt)
    pupil_model = model_registry.get_pupil_model()
    pupil_point: Optional[Tuple[float, float]] = None
    if pupil_model is not None:
        try:
            prior = _compute_iris_soft_prior(iris_geom, bbox, tf_256)
            tensor_pupil = torch.from_numpy(np.concatenate((chw_256, prior), axis=0)[None]).float().to(
                settings.TORCH_DEVICE
            )
            with torch.inference_mode():
                heat_pupil, _ = pupil_model(tensor_pupil)
                px_256, py_256 = decode_spatial_expectation(heat_pupil[:, 0], valid_mask)
            cand_pupil = unmap_letterbox_point(px_256, py_256, bbox, tf_256)
            if math.dist(cand_pupil, iris_geom.iris_center) <= settings.PUPIL_MAX_OFFSET_FROM_IRIS * iris_geom.hvid_px:
                pupil_point = (round(cand_pupil[0], 2), round(cand_pupil[1], 2))
        except Exception:
            pupil_point = None

    if pupil_point is None:
        pupil_point = iris_geom.iris_center

    # 2. Suy luận bản đồ nhiệt phản quang Purkinje I từ mạng ReflexLocalizerFCN (reflex_localizer.pt)
    reflex_model = model_registry.get_reflex_model()
    if reflex_model is None:
        return ReflexModelResult(
            eye_side=eye_side.upper(),
            reference_point=None,
            reference_point_used="NONE",
            confidence_score=0.0,
            has_fallback=True,
            status=ReflexDetectionStatus.NO_REFLEX_FOUND,
            reflex_visibility=ReflexVisibilityEnum.INDETERMINATE,
            pupil_coordinates=pupil_point,
            warning_flags=["REFLEX_MODEL_UNAVAILABLE"],
        )

    reflex_hint: Tuple[float, float] = pupil_point
    vis_visible_prob: float = 0.0
    try:
        tensor_pr = torch.from_numpy(chw_256[None]).float().to(settings.TORCH_DEVICE)
        with torch.inference_mode():
            heat_pr, vis_logits = reflex_model(tensor_pr)
            vis_probs = vis_logits[0, 1].softmax(-1)
            vis_visible_prob = float(vis_probs[0].item())

            # Giải mã kỳ vọng cục bộ quanh đỉnh bản đồ nhiệt kênh phản quang (kênh 1)
            masked_pr = heat_pr[0, 1].masked_fill(~valid_mask[0], -1e9)
            flat_idx = int(masked_pr.argmax().item())
            peak_x_256 = flat_idx % 256
            peak_y_256 = flat_idx // 256

            win = 10
            wx0, wx1 = max(0, peak_x_256 - win), min(256, peak_x_256 + win + 1)
            wy0, wy1 = max(0, peak_y_256 - win), min(256, peak_y_256 + win + 1)
            local_logits = masked_pr[wy0:wy1, wx0:wx1]
            lx, ly = decode_spatial_expectation(local_logits)
            rx_256, ry_256 = float(wx0) + lx, float(wy0) + ly

        cand_hint = unmap_letterbox_point(rx_256, ry_256, bbox, tf_256)
        reflex_hint = (round(cand_hint[0], 2), round(cand_hint[1], 2))
    except Exception:
        reflex_hint = pupil_point

    # 3. Xác thực quang học quanh vùng neo của mạng FCN (Phương án 2A)
    eyelid_mask_crop = eyelid_seg.binary_mask if (eyelid_seg is not None and eyelid_seg.binary_mask is not None) else None
    status_val, verified_pt, glint_peak, glint_area, glint_aspect = _verify_and_refine_glint_around_cnn_anchor(
        crop_bgr=crop,
        box=bbox,
        iris_center=iris_geom.iris_center,
        iris_radius=iris_geom.hvid_px / 2.0,
        cnn_anchor=reflex_hint,
        eyelid_mask_crop=eyelid_mask_crop,
    )

    # 4. Áp dụng chính sách nghiêm ngặt 1B: chỉ trả về reference_point hợp lệ khi có phản quang thật
    if status_val == ReflexDetectionStatus.SUCCESS and verified_pt is not None:
        warning_flags: List[str] = []
        if math.dist(verified_pt, pupil_point) > 0.35 * iris_geom.hvid_px:
            warning_flags.append("STRABISMUS_DISPLACED_REFLEX")

        conf = round(float(np.clip(0.85 + 0.15 * vis_visible_prob, 0.85, 1.0)), 2)
        return ReflexModelResult(
            eye_side=eye_side.upper(),
            reference_point=verified_pt,
            reference_point_used="CORNEAL_LIGHT_REFLEX",
            confidence_score=conf,
            has_fallback=False,
            fallback_type=None,
            status=ReflexDetectionStatus.SUCCESS,
            reflex_visibility=ReflexVisibilityEnum.VISIBLE,
            glint_intensity=glint_peak,
            glint_area_px=glint_area,
            glint_aspect_ratio=glint_aspect,
            reflex_coordinates=verified_pt,
            pupil_coordinates=pupil_point,
            neural_reflex_hint=reflex_hint,
            neural_visibility_prob=round(vis_visible_prob, 3),
            warning_flags=warning_flags,
        )

    rej_flags = ["REFLEX_UNDETERMINED"]
    if status_val == ReflexDetectionStatus.LARGE_OR_ELONGATED_GLARE:
        rej_flags.append("REFLEX_GLARE_ARTIFACT")
    elif status_val == ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES:
        rej_flags.append("CLUSTERED_REFLEX_CANDIDATES")

    return ReflexModelResult(
        eye_side=eye_side.upper(),
        reference_point=None,
        reference_point_used="NONE",
        confidence_score=0.0,
        has_fallback=True,
        fallback_type=None,
        status=status_val,
        reflex_visibility=ReflexVisibilityEnum.NOT_VISIBLE_QUALITY,
        glint_aspect_ratio=glint_aspect,
        reflex_coordinates=None,
        pupil_coordinates=pupil_point,
        neural_reflex_hint=reflex_hint,
        neural_visibility_prob=round(vis_visible_prob, 3),
        warning_flags=rej_flags,
    )
