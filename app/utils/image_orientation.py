"""
Tiện ích Giải mã & Tự Động Định Hướng Ảnh (EXIF & 4-Direction Auto-Orientation).
Thực hiện 100% trong bộ nhớ RAM (G2 Compliance), sử dụng singleton FaceMesh dùng chung
từ ModelRegistry và lưu đệm kết quả probe để tránh chạy trùng lặp ở bước Preprocessing.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

import io
from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
from PIL import Image, ImageOps

from app.core.config import settings
from app.core.model_registry import model_registry
from app.utils.geometry import estimate_head_pose_3d
from app.utils.mediapipe_lock import mediapipe_lock

LANDMARK_RIGHT_EYE_OUTER = 33
LANDMARK_LEFT_EYE_OUTER = 263


def decode_and_orient_image(contents: bytes) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
    """
    Giải mã luồng byte ảnh tải lên và tự động xoay về hướng đứng tự nhiên:
    1. Giải mã thẻ xoay EXIF Orientation (Tags 1-8) in-memory bằng Pillow ImageOps.
    2. Fallback xoay 4 hướng (0°, 90°, 270°, 180°) nếu ảnh không có EXIF nhưng bị xoay ngang/ngược.
    """
    applied_rotation_deg = 0
    method = "NONE"
    exif_orientation = None

    if not contents or len(contents) == 0:
        return None, {
            "applied_rotation_deg": 0,
            "method": "EMPTY_INPUT",
            "exif_orientation": None,
        }

    try:
        pil_img = Image.open(io.BytesIO(contents))
        exif = pil_img.getexif()
        if exif:
            exif_orientation = exif.get(0x0112)
            if exif_orientation is not None and exif_orientation != 1:
                transposed = ImageOps.exif_transpose(pil_img)
                if exif_orientation == 6:
                    applied_rotation_deg = 90
                elif exif_orientation == 3:
                    applied_rotation_deg = 180
                elif exif_orientation == 8:
                    applied_rotation_deg = 270
                method = "EXIF"
                pil_img = transposed

        if pil_img.mode != "RGB":
            pil_img = pil_img.convert("RGB")
        image_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    except Exception:
        nparr = np.frombuffer(contents, np.uint8)
        image_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if image_bgr is None:
            return None, {
                "applied_rotation_deg": 0,
                "method": "DECODE_FAILED",
                "exif_orientation": None,
            }

    probe_mesh, _ = model_registry.get_face_mesh(0.5)
    if not settings.AUTO_ORIENTATION_ENABLED or probe_mesh is None:
        return image_bgr, {
            "applied_rotation_deg": applied_rotation_deg,
            "method": method,
            "exif_orientation": exif_orientation,
        }

    max_roll_threshold = settings.MAX_ORIENTATION_PROBE_ROLL_DEG

    def _evaluate_candidate(img: np.ndarray) -> Tuple[bool, Optional[float], float, Optional[np.ndarray]]:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        with mediapipe_lock:
            res = probe_mesh.process(rgb)
        if not res.multi_face_landmarks:
            return False, None, float("inf"), None

        lm = res.multi_face_landmarks[0].landmark
        if len(lm) < 478:
            return False, None, float("inf"), None

        h, w = img.shape[:2]
        landmarks_px = np.array([[pt.x * w, pt.y * h] for pt in lm], dtype=np.float64)

        p33 = landmarks_px[LANDMARK_RIGHT_EYE_OUTER]
        p263 = landmarks_px[LANDMARK_LEFT_EYE_OUTER]
        if p263[0] <= p33[0]:
            return False, None, float("inf"), None

        try:
            pitch, yaw, roll = estimate_head_pose_3d(landmarks_px, w, h)
        except Exception:
            return False, None, float("inf"), None

        if abs(roll) <= max_roll_threshold and abs(pitch) <= 15.0 and abs(yaw) <= 20.0:
            score = abs(roll) * 2.0 + abs(pitch) + abs(yaw)
            return True, float(roll), score, landmarks_px
        return False, float(roll), float("inf"), landmarks_px

    is_valid_0, roll_0, _, lms_0 = _evaluate_candidate(image_bgr)
    if is_valid_0:
        return image_bgr, {
            "applied_rotation_deg": applied_rotation_deg,
            "method": method if method != "NONE" else "NONE",
            "exif_orientation": exif_orientation,
            "canthus_roll_deg": roll_0,
            "_cached_landmarks_px": lms_0,
        }

    probe_candidates = [
        (90, cv2.ROTATE_90_CLOCKWISE),
        (270, cv2.ROTATE_90_COUNTERCLOCKWISE),
        (180, cv2.ROTATE_180),
    ]

    best_candidate_deg = 0
    best_img = image_bgr
    best_roll = None
    best_score = float("inf")
    best_lms = None

    for candidate_deg, cv2_code in probe_candidates:
        candidate_img = cv2.rotate(image_bgr, cv2_code)
        is_valid, roll, score, cand_lms = _evaluate_candidate(candidate_img)
        if is_valid and score < best_score:
            best_score = score
            best_candidate_deg = candidate_deg
            best_img = candidate_img
            best_roll = roll
            best_lms = cand_lms

    if best_score < float("inf"):
        total_rotation = (applied_rotation_deg + best_candidate_deg) % 360
        return best_img, {
            "applied_rotation_deg": total_rotation,
            "method": "PROBE",
            "probe_rotation_deg": best_candidate_deg,
            "exif_orientation": exif_orientation,
            "canthus_roll_deg": best_roll,
            "_cached_landmarks_px": best_lms,
        }

    return image_bgr, {
        "applied_rotation_deg": applied_rotation_deg,
        "method": method,
        "exif_orientation": exif_orientation,
        "_cached_landmarks_px": lms_0,
    }
