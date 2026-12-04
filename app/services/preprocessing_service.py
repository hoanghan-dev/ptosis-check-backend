"""
Dịch vụ Tiền Xử Lý & Kiểm Định Đầu Vào (Chặng 2: Preprocessing).
Đảm nhiệm duy nhất các tác vụ tiền xử lý trước khi suy luận Học sâu:
1. Phân loại dạng ảnh đầu vào: FULL_FACE, DUAL_EYE_CROP hoặc UNSUPPORTED (tái sử dụng kết quả FaceMesh 1 lượt).
2. Cổng Sàng lọc Chất lượng Hình ảnh (độ sáng, độ phân giải, góc đầu 3D solvePnP / Roll 2D, nhắm mắt, lóa, độ nét Laplacian).
3. Trích xuất cung mày (phục vụ chỉ số nhướng mày bù trừ delta_brow_px) và hộp bao vùng mắt thô.
4. Tinh chỉnh hộp bao vùng mắt bằng mô hình học sâu EyeCropSeedLocalizer (eye_crop_seed.pt).

Ranh giới kiến trúc nghiêm ngặt (Phương án 3A):
Tuyệt đối KHÔNG trích xuất hay truyền mốc mống mắt, bờ mi hay phản quang của MediaPipe sang tầng đo lường.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np

from app.core.config import settings
from app.core.model_registry import model_registry
from app.ml.roi_refiner import refine_eye_bbox_with_seed
from app.schemas.quality import PoseAudit, QualityGateResult, QualityRejection
from app.utils.geometry import estimate_head_pose_3d
from app.utils.mediapipe_lock import mediapipe_lock


class InputType(str, Enum):
    FULL_FACE = "FULL_FACE"
    DUAL_EYE_CROP = "DUAL_EYE_CROP"
    UNSUPPORTED = "UNSUPPORTED"


@dataclass
class PreprocessedContext:
    """Ngữ cảnh đầu ra của chặng Tiền xử lý chuyển giao cho chặng Deep Learning Inference."""

    input_type: InputType
    gray_image: np.ndarray
    quality_gate: QualityGateResult
    bbox_od: Tuple[int, int, int, int]
    bbox_os: Tuple[int, int, int, int]
    seed_refined_od: bool
    seed_refined_os: bool
    eyebrow_od: List[Tuple[float, float]]
    eyebrow_os: List[Tuple[float, float]]
    head_roll_deg: float


# Các chỉ số mốc phục vụ duy nhất cho kiểm định tư thế đầu, vùng biên thô và cung mày ở Preprocessing
_LM_NOSE_TIP = 1
_LM_CHIN = 152
_LM_OD_OUTER, _LM_OD_INNER, _LM_OD_TOP, _LM_OD_BOT = 33, 133, 159, 145
_LM_OS_OUTER, _LM_OS_INNER, _LM_OS_TOP, _LM_OS_BOT = 263, 362, 386, 374
_LM_OD_IRIS_CTR, _LM_OD_IRIS_1, _LM_OD_IRIS_2 = 468, 469, 471
_LM_OS_IRIS_CTR, _LM_OS_IRIS_1, _LM_OS_IRIS_2 = 473, 474, 476
_LM_OD_CONTOUR = (33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246)
_LM_OS_CONTOUR = (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398)
_LM_EYEBROW_OD = (70, 63, 105, 66, 107)
_LM_EYEBROW_OS = (336, 296, 334, 293, 300)


class PreprocessingRejectedError(Exception):
    """Ngoại lệ có cấu trúc khi ảnh không vượt qua chặng Tiền xử lý / Cổng chất lượng."""

    def __init__(self, rejection: QualityRejection):
        super().__init__(rejection.rejection_reason)
        self.rejection = rejection


def _get_canvas_configs(w: int, h: int) -> List[Tuple[int, int, int, int, str]]:
    cw_a = int(w * 1.4)
    ch_a = int(cw_a * 1.3)
    yo_a = int(ch_a * 0.33)
    xo_a = int((cw_a - w) / 2)

    cw_b = int(w * 1.3)
    ch_b = int(h * 2.2)
    yo_b = int(ch_b * 0.25)
    xo_b = int((cw_b - w) / 2)

    ch_c = int(max(h * 3.0, w * 1.2))
    cw_c = int(w * 1.5)
    yo_c = int(ch_c * 0.35)
    xo_c = int((cw_c - w) / 2)

    return [
        (cw_a, ch_a, xo_a, yo_a, "Face-Proportional"),
        (cw_b, ch_b, xo_b, yo_b, "Compact-Wide"),
        (cw_c, ch_c, xo_c, yo_c, "Height-Proportional"),
    ]


def paired_eye_rois_haar(
    image_bgr: np.ndarray,
) -> Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]:
    """Phát hiện cặp hộp bao mắt thô đối xứng ngang qua Haar Cascade (dự phòng cho ảnh crop sát)."""
    height, width = image_bgr.shape[:2]
    scale = min(1.0, 1280.0 / max(height, width))
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    if scale < 1.0:
        gray = cv2.resize(gray, (round(width * scale), round(height * scale)))

    detector = model_registry.get_haar_eye_cascade()
    if detector is None:
        return None

    found = detector.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=3, minSize=(20, 20))
    if len(found) < 2:
        return None

    boxes = sorted([list(map(int, b)) for b in found], key=lambda b: b[2] * b[3], reverse=True)[:20]
    pairs = []
    for i, a in enumerate(boxes):
        for b in boxes[i + 1 :]:
            left, right = sorted([a, b], key=lambda c: c[0] + c[2] / 2.0)
            ax, ay = left[0] + left[2] / 2.0, left[1] + left[3] / 2.0
            bx, by = right[0] + right[2] / 2.0, right[1] + right[3] / 2.0
            if bx - ax <= max(left[2], right[2]) * 0.5:
                continue
            if abs(ay - by) > 0.6 * max(left[3], right[3]):
                continue
            if min(left[2], right[2]) / max(left[2], right[2]) < 0.4:
                continue
            pairs.append((left[2] * left[3] + right[2] * right[3], left, right))

    if not pairs:
        return None

    _, left, right = max(pairs, key=lambda r: r[0])

    def _to_roi(b: List[int]) -> Tuple[int, int, int, int]:
        x, y, w, h = b
        return (
            max(0, round(x / scale)),
            max(0, round((y + 0.12 * h) / scale)),
            min(width, round((x + w) / scale)),
            min(height, round((y + 0.88 * h) / scale)),
        )

    return _to_roi(left), _to_roi(right)


def classify_input_image(
    image_bgr: np.ndarray,
    cached_landmarks_px: Optional[np.ndarray] = None,
) -> Tuple[InputType, Dict[str, Any]]:
    """
    Phân loại ảnh đầu vào thành FULL_FACE, DUAL_EYE_CROP hoặc UNSUPPORTED.
    Tái sử dụng cached_landmarks_px từ bước định hướng nếu đã có để tránh chạy lại FaceMesh.
    """
    if image_bgr is None or not isinstance(image_bgr, np.ndarray) or image_bgr.size == 0:
        return InputType.UNSUPPORTED, {"reason": "EMPTY_OR_INVALID_IMAGE"}

    mesh, init_err = model_registry.get_face_mesh(0.5)
    if mesh is None:
        return InputType.UNSUPPORTED, {
            "reason": "FACEMESH_NOT_AVAILABLE",
            "detail": init_err,
        }

    h, w = image_bgr.shape[:2]
    aspect_ratio = round(w / max(h, 1), 2)

    # Giai đoạn 1: Kiểm tra trực tiếp ảnh toàn mặt
    direct_lms_px: Optional[np.ndarray] = None
    if cached_landmarks_px is not None and len(cached_landmarks_px) >= 478:
        direct_lms_px = cached_landmarks_px
    else:
        rgb_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        with mediapipe_lock:
            res_direct = mesh.process(rgb_image)
        if res_direct.multi_face_landmarks and len(res_direct.multi_face_landmarks) > 0:
            face_lms = res_direct.multi_face_landmarks[0].landmark
            if len(face_lms) >= 478:
                direct_lms_px = np.array([[lm.x * w, lm.y * h] for lm in face_lms], dtype=np.float64)

    if direct_lms_px is not None and len(direct_lms_px) >= 478:
        if direct_lms_px[_LM_CHIN, 1] > direct_lms_px[_LM_NOSE_TIP, 1]:
            return InputType.FULL_FACE, {
                "method": "FACEMESH_DIRECT",
                "classification_scope": "ROUTING_CANDIDATE",
                "aspect_ratio": aspect_ratio,
                "landmarks_count": len(direct_lms_px),
                "_landmarks_px": direct_lms_px,
            }

    # Giai đoạn 2: Kiểm tra ảnh crop hai mắt qua Synthetic Canvas Injection (thu nhỏ ảnh đệm nếu độ phân giải cao)
    ci_scale = min(1.0, 960.0 / max(w, h, 1))
    if ci_scale < 1.0:
        sw = max(1, int(round(w * ci_scale)))
        sh = max(1, int(round(h * ci_scale)))
        ci_img = cv2.resize(image_bgr, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        sw, sh = w, h
        ci_img = image_bgr

    mean_skin_color = np.median(ci_img, axis=(0, 1)).astype(np.uint8)
    for cw, ch, xo, yo, label in _get_canvas_configs(sw, sh):
        ch_eff = max(ch, yo + sh + 10)
        cw_eff = max(cw, xo + sw + 10)
        canvas = np.full((ch_eff, cw_eff, 3), mean_skin_color, dtype=np.uint8)
        canvas[yo : yo + sh, xo : xo + sw] = ci_img

        canvas_rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
        with mediapipe_lock:
            res_canvas = mesh.process(canvas_rgb)

        if res_canvas.multi_face_landmarks and len(res_canvas.multi_face_landmarks) > 0:
            c_lms = res_canvas.multi_face_landmarks[0].landmark
            if len(c_lms) >= 478:
                x_od = (c_lms[_LM_OD_IRIS_CTR].x * cw_eff - xo) / ci_scale
                y_od = (c_lms[_LM_OD_IRIS_CTR].y * ch_eff - yo) / ci_scale
                x_os = (c_lms[_LM_OS_IRIS_CTR].x * cw_eff - xo) / ci_scale
                y_os = (c_lms[_LM_OS_IRIS_CTR].y * ch_eff - yo) / ci_scale

                margin_x = w * 0.08
                margin_y = h * 0.15
                od_inside = (-margin_x <= x_od <= w + margin_x) and (-margin_y <= y_od <= h + margin_y)
                os_inside = (-margin_x <= x_os <= w + margin_x) and (-margin_y <= y_os <= h + margin_y)

                if od_inside and os_inside and x_od < x_os:
                    landmarks_px = np.array(
                        [
                            [
                                (float(lm.x) * cw_eff - xo) / ci_scale,
                                (float(lm.y) * ch_eff - yo) / ci_scale,
                            ]
                            for lm in c_lms
                        ],
                        dtype=np.float64,
                    )
                    return InputType.DUAL_EYE_CROP, {
                        "method": "CANVAS_INJECTION",
                        "classification_scope": "ROUTING_CANDIDATE",
                        "canvas_config": label,
                        "aspect_ratio": aspect_ratio,
                        "canvas_shape": [cw_eff, ch_eff],
                        "canvas_offset": [xo, yo],
                        "_landmarks_px": landmarks_px,
                    }

    # Giai đoạn 3: Dự phòng Haar Cascade đối xứng ngang cho ảnh crop cực sát hai mắt
    haar_pair = paired_eye_rois_haar(image_bgr)
    if haar_pair is not None:
        return InputType.DUAL_EYE_CROP, {
            "method": "HAAR_PAIRED_EYES",
            "classification_scope": "ROUTING_CANDIDATE",
            "aspect_ratio": aspect_ratio,
            "_haar_bboxes": haar_pair,
        }

    return InputType.UNSUPPORTED, {
        "reason": "NO_FACE_OR_EYES_DETECTED",
        "aspect_ratio": aspect_ratio,
    }


def _compute_eye_sharpness(gray_image: np.ndarray, landmarks_px: np.ndarray, w: int, h: int) -> float:
    scores = []
    for indices in (
        [_LM_OD_OUTER, _LM_OD_INNER, _LM_OD_TOP, _LM_OD_BOT],
        [_LM_OS_OUTER, _LM_OS_INNER, _LM_OS_TOP, _LM_OS_BOT],
    ):
        pts = landmarks_px[indices]
        x0 = max(0, int(np.min(pts[:, 0])) - 10)
        x1 = min(w, int(np.max(pts[:, 0])) + 10)
        y0 = max(0, int(np.min(pts[:, 1])) - 10)
        y1 = min(h, int(np.max(pts[:, 1])) + 10)
        if x1 > x0 and y1 > y0:
            crop = gray_image[y0:y1, x0:x1]
            if crop.size > 0:
                scores.append(float(cv2.Laplacian(crop, cv2.CV_64F).var()))
    return float(min(scores)) if scores else float(cv2.Laplacian(gray_image, cv2.CV_64F).var())


def _compute_iris_glare_ratio(gray_image: np.ndarray, center_px: np.ndarray, radius_px: float) -> float:
    radius = max(5, int(round(radius_px)))
    cx, cy = int(round(center_px[0])), int(round(center_px[1]))
    h, w = gray_image.shape
    x0, x1 = max(0, cx - radius), min(w, cx + radius + 1)
    y0, y1 = max(0, cy - radius), min(h, cy + radius + 1)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    crop = gray_image[y0:y1, x0:x1]
    yy, xx = np.ogrid[: crop.shape[0], : crop.shape[1]]
    mask = ((xx + x0 - cx) ** 2 + (yy + y0 - cy) ** 2) <= radius ** 2
    iris_pixels = crop[mask]
    if iris_pixels.size == 0:
        return 0.0
    return float(np.sum(iris_pixels >= 245)) / float(iris_pixels.size)


def _extract_coarse_eye_bboxes_from_landmarks(
    landmarks_px: np.ndarray,
    w: int,
    h: int,
) -> Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]:
    """Chỉ trích xuất khung chữ nhật thô bao quanh hai mắt để đưa vào mạng eye_crop_seed.pt."""
    boxes = []
    for lid_indices, i1, i2 in (
        (_LM_OD_CONTOUR, _LM_OD_IRIS_1, _LM_OD_IRIS_2),
        (_LM_OS_CONTOUR, _LM_OS_IRIS_1, _LM_OS_IRIS_2),
    ):
        pts = landmarks_px[list(lid_indices)]
        iris_diam = float(np.linalg.norm(landmarks_px[i1] - landmarks_px[i2]))
        min_x, max_x = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
        min_y, max_y = float(np.min(pts[:, 1])), float(np.max(pts[:, 1]))
        dx = (max_x - min_x) * 0.18
        dy = max(max_y - min_y, iris_diam) * 0.35
        x0 = max(0, int(round(min_x - dx)))
        y0 = max(0, int(round(min_y - dy)))
        x1 = min(w, int(round(max_x + dx)))
        y1 = min(h, int(round(max_y + dy)))
        boxes.append((x0, y0, max(x0 + 12, x1), max(y0 + 12, y1)))

    boxes.sort(key=lambda b: b[0])
    return boxes[0], boxes[1]


def _extract_valid_eyebrows(
    landmarks_px: Optional[np.ndarray],
    w: int,
    h: int,
) -> Tuple[List[Tuple[float, float]], List[Tuple[float, float]]]:
    if landmarks_px is None or len(landmarks_px) < 478:
        return [], []
    od_pts = [(float(landmarks_px[i, 0]), float(landmarks_px[i, 1])) for i in _LM_EYEBROW_OD]
    os_pts = [(float(landmarks_px[i, 0]), float(landmarks_px[i, 1])) for i in _LM_EYEBROW_OS]
    # Trong ảnh crop cận cảnh, nếu cung mày nằm ngoài khung hình thực tế (y < 0), trả về rỗng
    if any(p[1] < 0 or p[1] >= h or p[0] < 0 or p[0] >= w for p in od_pts + os_pts):
        return [], []
    return od_pts, os_pts


def preprocess_and_validate(
    image_bgr: np.ndarray,
    orientation_meta: Optional[Dict[str, Any]] = None,
) -> PreprocessedContext:
    """
    Thực thi trọn vẹn Chặng 2 (Preprocessing):
    Kiểm tra độ sáng -> Phân loại ảnh -> Kiểm định chất lượng -> Tinh chỉnh ROI bằng eye_crop_seed.pt.
    """
    orientation_meta = dict(orientation_meta or {})
    cached_lms = orientation_meta.pop("_cached_landmarks_px", None)

    height, width = image_bgr.shape[:2]
    gray_image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(np.mean(gray_image))

    # 1. Kiểm tra độ sáng toàn cục
    if mean_brightness < settings.MIN_BRIGHTNESS:
        raise PreprocessingRejectedError(
            QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="TOO_DARK",
                rejection_message_vi="Ảnh quá tối, thiếu ánh sáng ở vùng mặt và mắt. Vui lòng bật thêm đèn hoặc chuyển tới nơi đủ sáng và chụp lại.",
                audit_details={
                    "mean_brightness": round(mean_brightness, 2),
                    "min_allowed_brightness": settings.MIN_BRIGHTNESS,
                },
            )
        )

    if mean_brightness > settings.MAX_BRIGHTNESS:
        raise PreprocessingRejectedError(
            QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="TOO_BRIGHT",
                rejection_message_vi="Ảnh quá sáng hoặc bị cháy sáng. Vui lòng giảm bớt ánh sáng chiếu trực tiếp vào mặt và chụp lại.",
                audit_details={
                    "mean_brightness": round(mean_brightness, 2),
                    "max_allowed_brightness": settings.MAX_BRIGHTNESS,
                },
            )
        )

    # 2. Phân loại nhánh đầu vào
    input_type, router_meta = classify_input_image(image_bgr, cached_landmarks_px=cached_lms)
    landmarks_px: Optional[np.ndarray] = router_meta.pop("_landmarks_px", None)
    haar_bboxes: Optional[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]] = router_meta.pop(
        "_haar_bboxes", None
    )

    if input_type == InputType.UNSUPPORTED or (
        input_type == InputType.DUAL_EYE_CROP and not settings.PERIOCULAR_PIPELINE_ENABLED
    ):
        raise PreprocessingRejectedError(
            QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="UNSUPPORTED_INPUT_FORMAT",
                rejection_message_vi="Không phát hiện khuôn mặt hoặc vùng hai mắt rõ ràng. Vui lòng chụp trực diện rõ hai mắt hoặc toàn khuôn mặt.",
                audit_details=router_meta,
            )
        )

    # 3A. Kiểm định chất lượng cho nhánh Toàn Khuôn Mặt (FULL_FACE)
    if input_type == InputType.FULL_FACE:
        if height < 200 or width < 200 or landmarks_px is None:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="LOW_RESOLUTION",
                    rejection_message_vi="Độ phân giải ảnh quá nhỏ. Vui lòng chụp ảnh rõ nét hơn với độ phân giải cao hơn.",
                    audit_details={"height": height, "width": width, "min_required": 200},
                )
            )

        try:
            pitch, yaw, roll = estimate_head_pose_3d(landmarks_px, width, height)
        except Exception as exc:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="HEAD_POSE_ERROR",
                    rejection_message_vi="Không thể xác định góc tư thế đầu. Vui lòng giữ thẳng đầu nhìn trực diện.",
                    audit_details={"error": str(exc)},
                )
            ) from exc

        pose_audit = PoseAudit(pitch=round(pitch, 2), yaw=round(yaw, 2), roll=round(roll, 2))

        if abs(roll) > settings.MAX_ROLL_DEG:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="HEAD_ROLL_EXCEEDED",
                    rejection_message_vi="Đầu đang bị nghiêng sang một bên. Vui lòng giữ thẳng đầu thăng bằng và chụp lại.",
                    audit_details={"roll_deg": round(roll, 2), "max_allowed_roll_deg": settings.MAX_ROLL_DEG},
                )
            )
        if abs(yaw) > settings.MAX_YAW_DEG:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="HEAD_YAW_EXCEEDED",
                    rejection_message_vi="Đầu đang bị quay sang bên. Vui lòng nhìn thẳng trực diện vào camera và chụp lại.",
                    audit_details={"yaw_deg": round(yaw, 2), "max_allowed_yaw_deg": settings.MAX_YAW_DEG},
                )
            )
        if abs(pitch) > settings.MAX_PITCH_DEG:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="HEAD_PITCH_EXCEEDED",
                    rejection_message_vi="Cằm đang ngửa hoặc cúi đầu. Vui lòng giữ điện thoại ngang tầm mắt, giữ thẳng đầu và chụp lại.",
                    audit_details={"pitch_deg": round(pitch, 2), "max_allowed_pitch_deg": settings.MAX_PITCH_DEG},
                )
            )

        edge_margin = settings.OCULAR_EDGE_MARGIN_PX
        ocular_indices = [
            _LM_OD_OUTER, _LM_OD_INNER, _LM_OD_TOP, _LM_OD_BOT,
            _LM_OS_OUTER, _LM_OS_INNER, _LM_OS_TOP, _LM_OS_BOT,
            _LM_OD_IRIS_CTR, _LM_OS_IRIS_CTR,
        ]
        if any(
            landmarks_px[idx, 0] <= edge_margin
            or landmarks_px[idx, 0] >= (width - edge_margin)
            or landmarks_px[idx, 1] <= edge_margin
            or landmarks_px[idx, 1] >= (height - edge_margin)
            for idx in ocular_indices
        ):
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="OCULAR_REGION_TOUCHES_IMAGE_EDGE",
                    rejection_message_vi="Vùng mắt bị sát mép ảnh hoặc mất một phần. Vui lòng căn khuôn mặt vào giữa khung hình và chụp lại.",
                    audit_details={"edge_margin_px": edge_margin},
                )
            )

        width_od = float(np.linalg.norm(landmarks_px[_LM_OD_OUTER] - landmarks_px[_LM_OD_INNER]))
        height_od = float(np.linalg.norm(landmarks_px[_LM_OD_TOP] - landmarks_px[_LM_OD_BOT]))
        ratio_od = height_od / max(width_od, 1.0)

        width_os = float(np.linalg.norm(landmarks_px[_LM_OS_OUTER] - landmarks_px[_LM_OS_INNER]))
        height_os = float(np.linalg.norm(landmarks_px[_LM_OS_TOP] - landmarks_px[_LM_OS_BOT]))
        ratio_os = height_os / max(width_os, 1.0)

        if min(ratio_od, ratio_os) < settings.MIN_EYE_APERTURE_RATIO:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="EYES_CLOSED",
                    rejection_message_vi="Mắt đang nhắm hoặc nheo mi. Vui lòng mở mắt to tự nhiên khi chụp lại.",
                    audit_details={
                        "aperture_ratio_od": round(ratio_od, 3),
                        "aperture_ratio_os": round(ratio_os, 3),
                        "min_allowed_ratio": settings.MIN_EYE_APERTURE_RATIO,
                    },
                )
            )

        iris_d_od = float(np.linalg.norm(landmarks_px[_LM_OD_IRIS_1] - landmarks_px[_LM_OD_IRIS_2]))
        iris_d_os = float(np.linalg.norm(landmarks_px[_LM_OS_IRIS_1] - landmarks_px[_LM_OS_IRIS_2]))
        if min(width_od, width_os) < settings.MIN_EYE_WIDTH_PX or min(iris_d_od, iris_d_os) < settings.MIN_IRIS_DIAMETER_PX:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="LOW_RESOLUTION",
                    rejection_message_vi="Khuôn mặt hoặc mắt quá nhỏ trong khung hình. Vui lòng đưa camera lại gần hơn và chụp lại.",
                    audit_details={
                        "eye_width_od_px": round(width_od, 1),
                        "eye_width_os_px": round(width_os, 1),
                        "iris_diameter_od_px": round(iris_d_od, 1),
                        "iris_diameter_os_px": round(iris_d_os, 1),
                    },
                )
            )

        glare_od = _compute_iris_glare_ratio(gray_image, landmarks_px[_LM_OD_IRIS_CTR], iris_d_od / 2.0)
        glare_os = _compute_iris_glare_ratio(gray_image, landmarks_px[_LM_OS_IRIS_CTR], iris_d_os / 2.0)
        max_glare = max(glare_od, glare_os)
        if max_glare > settings.MAX_GLARE_RATIO:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="GLARE_DETECTED",
                    rejection_message_vi="Mống mắt bị lóa sáng do ánh đèn hoặc phản quang gắt. Vui lòng tránh nguồn sáng chiếu trực diện và chụp lại.",
                    audit_details={"glare_ratio_od": round(glare_od, 3), "glare_ratio_os": round(glare_os, 3)},
                )
            )

        sharpness = _compute_eye_sharpness(gray_image, landmarks_px, width, height)
        if sharpness < settings.LAPLACIAN_SHARP_THRESHOLD:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="BLUR_DETECTED",
                    rejection_message_vi="Ảnh bị mờ nhòe do rung tay hoặc lấy nét sai. Vui lòng giữ chắc máy và chụp lại.",
                    audit_details={"sharpness_score": round(sharpness, 2), "min_allowed_sharpness": settings.LAPLACIAN_SHARP_THRESHOLD},
                )
            )

        raw_bbox_od, raw_bbox_os = _extract_coarse_eye_bboxes_from_landmarks(landmarks_px, width, height)
        head_roll_deg = float(roll)
        eyebrow_od, eyebrow_os = _extract_valid_eyebrows(landmarks_px, width, height)

        audit_details: Dict[str, Any] = {
            "input_type": "FULL_FACE",
            "applied_rotation_deg": orientation_meta.get("applied_rotation_deg", 0),
            "orientation_method": orientation_meta.get("method", "NONE"),
            "probe_rotation_deg": orientation_meta.get("probe_rotation_deg", 0),
            "pose": pose_audit.model_dump(),
            "sharpness_score": round(sharpness, 2),
            "mean_illumination": round(mean_brightness, 2),
            "glare_ratio_od": round(glare_od, 3),
            "glare_ratio_os": round(glare_os, 3),
            "aperture_ratio_od": round(ratio_od, 3),
            "aperture_ratio_os": round(ratio_os, 3),
        }

    # 3B. Kiểm định chất lượng cho nhánh Ảnh Crop Hai Mắt (DUAL_EYE_CROP)
    else:
        if height < settings.MIN_PERIOCULAR_CROP_HEIGHT or width < settings.MIN_PERIOCULAR_CROP_WIDTH:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="LOW_RESOLUTION",
                    rejection_message_vi="Độ phân giải ảnh crop quá nhỏ. Vui lòng chụp hoặc cắt ảnh rõ nét hơn với độ phân giải cao hơn.",
                    audit_details={
                        "height": height,
                        "width": width,
                        "min_height_required": settings.MIN_PERIOCULAR_CROP_HEIGHT,
                        "min_width_required": settings.MIN_PERIOCULAR_CROP_WIDTH,
                    },
                )
            )

        if landmarks_px is not None and len(landmarks_px) >= 478:
            p33, p263 = landmarks_px[_LM_OD_OUTER], landmarks_px[_LM_OS_OUTER]
            p133, p362 = landmarks_px[_LM_OD_INNER], landmarks_px[_LM_OS_INNER]
            roll_lat = float(np.degrees(np.arctan2(p263[1] - p33[1], p263[0] - p33[0])))
            roll_med = float(np.degrees(np.arctan2(p362[1] - p133[1], p362[0] - p133[0])))
            roll_2d = float((roll_lat + roll_med) / 2.0)

            width_od = float(np.linalg.norm(p33 - p133))
            height_od = float(np.linalg.norm(landmarks_px[_LM_OD_TOP] - landmarks_px[_LM_OD_BOT]))
            ratio_od = height_od / max(width_od, 1.0)

            width_os = float(np.linalg.norm(p263 - p362))
            height_os = float(np.linalg.norm(landmarks_px[_LM_OS_TOP] - landmarks_px[_LM_OS_BOT]))
            ratio_os = height_os / max(width_os, 1.0)

            if min(ratio_od, ratio_os) < settings.MIN_EYE_APERTURE_RATIO:
                raise PreprocessingRejectedError(
                    QualityRejection(
                        rejection_reason="EYES_CLOSED",
                        rejection_message_vi="Mắt đang nhắm hoặc nheo mi. Vui lòng mở mắt to tự nhiên khi chụp lại.",
                        audit_details={
                            "aperture_ratio_od": round(ratio_od, 3),
                            "aperture_ratio_os": round(ratio_os, 3),
                            "min_allowed_ratio": settings.MIN_EYE_APERTURE_RATIO,
                        },
                    )
                )

            iris_d_od = float(np.linalg.norm(landmarks_px[_LM_OD_IRIS_1] - landmarks_px[_LM_OD_IRIS_2]))
            iris_d_os = float(np.linalg.norm(landmarks_px[_LM_OS_IRIS_1] - landmarks_px[_LM_OS_IRIS_2]))
            glare_od = _compute_iris_glare_ratio(gray_image, landmarks_px[_LM_OD_IRIS_CTR], iris_d_od / 2.0)
            glare_os = _compute_iris_glare_ratio(gray_image, landmarks_px[_LM_OS_IRIS_CTR], iris_d_os / 2.0)
            max_glare = max(glare_od, glare_os)
            raw_bbox_od, raw_bbox_os = _extract_coarse_eye_bboxes_from_landmarks(landmarks_px, width, height)
            eyebrow_od, eyebrow_os = _extract_valid_eyebrows(landmarks_px, width, height)
        elif haar_bboxes is not None:
            raw_bbox_od, raw_bbox_os = haar_bboxes
            cx_od = (raw_bbox_od[0] + raw_bbox_od[2]) / 2.0
            cy_od = (raw_bbox_od[1] + raw_bbox_od[3]) / 2.0
            cx_os = (raw_bbox_os[0] + raw_bbox_os[2]) / 2.0
            cy_os = (raw_bbox_os[1] + raw_bbox_os[3]) / 2.0
            roll_2d = float(np.degrees(np.arctan2(cy_os - cy_od, max(1.0, cx_os - cx_od))))
            ratio_od = ratio_os = 0.25
            glare_od = glare_os = max_glare = 0.0
            eyebrow_od, eyebrow_os = [], []
        else:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="UNSUPPORTED_INPUT_FORMAT",
                    rejection_message_vi="Không nhận diện được vùng hai mắt hợp lệ.",
                )
            )

        pose_audit = PoseAudit(yaw=0.0, pitch=0.0, roll=round(roll_2d, 2))
        if abs(roll_2d) > settings.PERIOCULAR_MAX_ROLL_DEG:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="HEAD_ROLL_EXCEEDED",
                    rejection_message_vi="Đầu hoặc ảnh chụp đang bị nghiêng sang một bên. Vui lòng giữ thẳng máy và chụp lại.",
                    audit_details={"roll_deg": round(roll_2d, 2), "max_allowed_roll_deg": settings.PERIOCULAR_MAX_ROLL_DEG},
                )
            )

        sharpness = float(cv2.Laplacian(gray_image, cv2.CV_64F).var())
        if sharpness < settings.PERIOCULAR_SHARP_THRESHOLD:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="BLUR_DETECTED",
                    rejection_message_vi="Ảnh bị mờ nhòe do rung tay hoặc lấy nét sai. Vui lòng giữ chắc máy và chụp lại.",
                    audit_details={"sharpness_score": round(sharpness, 2), "min_allowed_sharpness": settings.PERIOCULAR_SHARP_THRESHOLD},
                )
            )

        if max_glare > settings.MAX_GLARE_RATIO:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="GLARE_DETECTED",
                    rejection_message_vi="Mống mắt bị lóa sáng do ánh đèn hoặc phản quang gắt. Vui lòng tránh nguồn sáng chiếu trực diện và chụp lại.",
                    audit_details={"glare_ratio_od": round(glare_od, 3), "glare_ratio_os": round(glare_os, 3)},
                )
            )

        head_roll_deg = roll_2d
        audit_details = {
            "pipeline": "DEEP_LEARNING_PERIOCULAR",
            "input_type": "DUAL_EYE_CROP",
            "router_meta": router_meta,
            "applied_rotation_deg": orientation_meta.get("applied_rotation_deg", 0),
            "orientation_method": orientation_meta.get("method", "NONE"),
            "probe_rotation_deg": orientation_meta.get("probe_rotation_deg", 0),
            "pose": pose_audit.model_dump(),
            "sharpness_score": round(sharpness, 2),
            "mean_illumination": round(mean_brightness, 2),
            "glare_ratio_od": round(glare_od, 3),
            "glare_ratio_os": round(glare_os, 3),
            "aperture_ratio_od": round(ratio_od, 3),
            "aperture_ratio_os": round(ratio_os, 3),
        }

    # 4. Tinh chỉnh hộp bao ROI hai mắt bằng mạng học sâu eye_crop_seed.pt
    refined_od, seed_ok_od = refine_eye_bbox_with_seed(image_bgr, raw_bbox_od, eye_side="OD")
    refined_os, seed_ok_os = refine_eye_bbox_with_seed(image_bgr, raw_bbox_os, eye_side="OS")

    quality_gate = QualityGateResult(
        passed=True,
        pose=pose_audit,
        sharpness_score=round(sharpness, 2),
        mean_illumination=round(mean_brightness, 2),
        glare_ratio=round(max_glare, 3),
        aperture_ratio_od=round(ratio_od, 3),
        aperture_ratio_os=round(ratio_os, 3),
        audit_details=audit_details,
    )

    return PreprocessedContext(
        input_type=input_type,
        gray_image=gray_image,
        quality_gate=quality_gate,
        bbox_od=refined_od,
        bbox_os=refined_os,
        seed_refined_od=seed_ok_od,
        seed_refined_os=seed_ok_os,
        eyebrow_od=eyebrow_od,
        eyebrow_os=eyebrow_os,
        head_roll_deg=head_roll_deg,
    )
