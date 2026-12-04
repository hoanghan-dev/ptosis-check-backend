"""
Kiểm thử đơn vị cho Chặng 2: Dịch vụ Tiền xử lý & Cổng Sàng lọc Chất lượng (preprocessing_service.py).
Bao phủ toàn bộ điều kiện từ chối ảnh xấu (quá tối, quá sáng, nghiêng đầu, chạm mép khung hình, nhắm mắt, mờ, lóa).
"""

from unittest.mock import MagicMock
import numpy as np
import pytest

from app.core.config import settings
from app.services import preprocessing_service
from app.services.preprocessing_service import (
    PreprocessingRejectedError,
    _LM_OD_IRIS_CTR,
    _LM_OD_OUTER,
    _LM_OD_TOP,
    _LM_OS_BOT,
    _LM_OS_IRIS_CTR,
    _LM_OS_OUTER,
    preprocess_and_validate,
)


def _create_base_landmarks(w: int = 640, h: int = 480) -> np.ndarray:
    lms = np.full((478, 2), [w / 2.0, h / 2.0], dtype=np.float64)
    lms[1] = [320.0, 260.0]    # Nose tip
    lms[152] = [320.0, 420.0]  # Chin (> nose_y)
    # OD (left side of image)
    lms[33] = [180.0, 200.0]
    lms[133] = [270.0, 200.0]
    lms[159] = [225.0, 182.0]
    lms[145] = [225.0, 218.0]
    lms[468] = [225.0, 200.0]
    lms[469] = [205.0, 200.0]
    lms[471] = [245.0, 200.0]
    # OS (right side of image)
    lms[362] = [370.0, 200.0]
    lms[263] = [460.0, 200.0]
    lms[386] = [415.0, 182.0]
    lms[374] = [415.0, 218.0]
    lms[473] = [415.0, 200.0]
    lms[474] = [395.0, 200.0]
    lms[476] = [435.0, 200.0]
    return lms


def _create_sharp_textured_image(w: int = 640, h: int = 480, mean_val: int = 125) -> np.ndarray:
    rng = np.random.default_rng(42)
    noise = rng.integers(-35, 35, (h, w, 3), dtype=np.int16)
    return np.clip(mean_val + noise, 45, 200).astype(np.uint8)


def test_rejects_too_dark_and_too_bright():
    dark = np.full((480, 640, 3), 15, dtype=np.uint8)
    with pytest.raises(PreprocessingRejectedError) as exc_dark:
        preprocess_and_validate(dark)
    assert exc_dark.value.rejection.rejection_reason == "TOO_DARK"

    bright = np.full((480, 640, 3), 240, dtype=np.uint8)
    with pytest.raises(PreprocessingRejectedError) as exc_bright:
        preprocess_and_validate(bright)
    assert exc_bright.value.rejection.rejection_reason == "TOO_BRIGHT"


@pytest.mark.parametrize(
    "landmark_idx, test_x, test_y",
    [
        (_LM_OD_OUTER, 1.0, 240.0),
        (_LM_OS_OUTER, 639.0, 240.0),
        (_LM_OD_TOP, 320.0, 1.0),
        (_LM_OS_BOT, 320.0, 479.0),
        (_LM_OD_IRIS_CTR, 2.0, 240.0),
        (_LM_OS_IRIS_CTR, 320.0, 478.0),
    ],
)
def test_ocular_landmarks_touching_any_edge_rejected(monkeypatch, landmark_idx, test_x, test_y):
    img = _create_sharp_textured_image(640, 480)
    lms = _create_base_landmarks(640, 480)
    lms[landmark_idx] = [test_x, test_y]

    monkeypatch.setattr(preprocessing_service, "estimate_head_pose_3d", lambda *args: (0.0, 0.0, 0.0))

    with pytest.raises(PreprocessingRejectedError) as exc:
        preprocess_and_validate(img, {"_cached_landmarks_px": lms})
    assert exc.value.rejection.rejection_reason == "OCULAR_REGION_TOUCHES_IMAGE_EDGE"
    assert exc.value.rejection.audit_details["edge_margin_px"] == settings.OCULAR_EDGE_MARGIN_PX


@pytest.mark.parametrize(
    "pose, expected_reason",
    [
        ((0.0, 0.0, 8.5), "HEAD_ROLL_EXCEEDED"),
        ((0.0, 14.0, 0.0), "HEAD_YAW_EXCEEDED"),
        ((14.0, 0.0, 0.0), "HEAD_PITCH_EXCEEDED"),
    ],
)
def test_head_pose_limits_rejected(monkeypatch, pose, expected_reason):
    img = _create_sharp_textured_image(640, 480)
    lms = _create_base_landmarks(640, 480)
    monkeypatch.setattr(preprocessing_service, "estimate_head_pose_3d", lambda *args: pose)

    with pytest.raises(PreprocessingRejectedError) as exc:
        preprocess_and_validate(img, {"_cached_landmarks_px": lms})
    assert exc.value.rejection.rejection_reason == expected_reason


def test_eyes_closed_and_blur_rejected(monkeypatch):
    monkeypatch.setattr(preprocessing_service, "estimate_head_pose_3d", lambda *args: (0.0, 0.0, 0.0))

    # Nhắm mắt: chiều cao khe mi ~ 2 px
    img = _create_sharp_textured_image(640, 480)
    lms_closed = _create_base_landmarks(640, 480)
    lms_closed[159] = [225.0, 199.0]
    lms_closed[145] = [225.0, 201.0]
    with pytest.raises(PreprocessingRejectedError) as exc_closed:
        preprocess_and_validate(img, {"_cached_landmarks_px": lms_closed})
    assert exc_closed.value.rejection.rejection_reason == "EYES_CLOSED"

    # Ảnh mờ đồng màu (Laplacian ~ 0)
    blurry = np.full((480, 640, 3), 120, dtype=np.uint8)
    lms_open = _create_base_landmarks(640, 480)
    with pytest.raises(PreprocessingRejectedError) as exc_blur:
        preprocess_and_validate(blurry, {"_cached_landmarks_px": lms_open})
    assert exc_blur.value.rejection.rejection_reason == "BLUR_DETECTED"
