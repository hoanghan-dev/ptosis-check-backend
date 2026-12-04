"""
Kiểm thử đơn vị và tích hợp cho Chặng 4 & 5: Measurement Service (MRD1, PFH, Bất đối xứng, Độ tin cậy).
Xác thực công thức toán học MRD1_px = y_ref - y_margin, quy đổi mm qua S_iris,
kiểm định nhất quán HVID (kèm hiệu chuẩn đối bên), điểm tin cậy tổng hợp và tích hợp API.
"""

from fastapi.testclient import TestClient
import numpy as np
import pytest

from app.core.config import settings
from app.main import app
from app.ml.eyelid_infer import EyelidSegmentationResult
from app.ml.iris_infer import IrisGeometryResult
from app.ml.reflex_infer import ReflexDetectionStatus, ReflexModelResult
from app.services.measurement_service import compute_measurements
from tests.test_helpers import get_sample_image_path

client = TestClient(app)
SAMPLE_IMAGE_PATH = get_sample_image_path()


def create_dummy_iris(
    side: str = "OD",
    cx: float = 50.0,
    cy: float = 60.0,
    hvid: float = 46.84,
    scale: float = 0.25,
    axis_ratio: float = 1.0,
) -> IrisGeometryResult:
    r = hvid / 2.0
    vr = r * axis_ratio
    return IrisGeometryResult(
        eye_side=side,
        iris_left=(cx - r, cy),
        iris_right=(cx + r, cy),
        iris_top=(cx, cy - vr),
        iris_bottom=(cx, cy + vr),
        iris_center=(cx, cy),
        hvid_px=hvid,
        vvid_px=vr * 2.0,
        axis_ratio=axis_ratio,
        scale_factor_mm_per_px=scale,
        is_circular=axis_ratio >= settings.IRIS_MIN_AXIS_RATIO,
        confidence_score=0.95,
        landmark_source="IRIS_FOUR_CNN",
    )


def create_dummy_margin(
    side: str = "OD",
    x_ref: float = 50.0,
    y_margin: float = 44.0,
    y_lower: float = 76.0,
    conf: float = 1.0,
) -> EyelidSegmentationResult:
    return EyelidSegmentationResult(
        eye_side=side,
        margin_point=(x_ref, y_margin),
        lower_margin_point=(x_ref, y_lower),
        pfh_px=max(0.0, y_lower - y_margin),
        upper_eyelid_contour=[[x_ref - 20, y_margin + 3], [x_ref, y_margin], [x_ref + 20, y_margin + 3]],
        lower_eyelid_contour=[[x_ref - 20, y_lower - 3], [x_ref, y_lower], [x_ref + 20, y_lower - 3]],
        palpebral_contour=[],
        binary_mask=np.ones((40, 60), dtype=np.uint8),
        confidence_score=conf,
        landmark_source="EYELID_UNET",
    )


def create_dummy_reflex(
    side: str = "OD",
    x_ref: float = 50.0,
    y_ref: float = 60.0,
    conf: float = 1.0,
    has_fallback: bool = False,
) -> ReflexModelResult:
    return ReflexModelResult(
        eye_side=side,
        reference_point=(x_ref, y_ref) if not has_fallback else None,
        reference_point_used="CORNEAL_LIGHT_REFLEX" if not has_fallback else "NONE",
        confidence_score=conf,
        has_fallback=has_fallback,
        status=ReflexDetectionStatus.SUCCESS if not has_fallback else ReflexDetectionStatus.NO_REFLEX_FOUND,
        reflex_coordinates=(x_ref, y_ref) if not has_fallback else None,
        pupil_coordinates=(x_ref, y_ref),
    )


def test_compute_measurements_mrd1_formula():
    iris_od = create_dummy_iris("OD", cx=50.0, scale=0.25)
    iris_os = create_dummy_iris("OS", cx=150.0, scale=0.25)
    reflex_od = create_dummy_reflex("OD", 50.0, 60.0)
    reflex_os = create_dummy_reflex("OS", 150.0, 60.0)
    margin_od = create_dummy_margin("OD", 50.0, 44.0, 76.0)
    margin_os = create_dummy_margin("OS", 150.0, 48.0, 76.0)

    meas, comp = compute_measurements(
        iris_od=iris_od,
        iris_os=iris_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
        margin_od=margin_od,
        margin_os=margin_os,
        sharpness_score=100.0,
    )

    assert meas.right_eye_od.mrd1_px == 16.0
    assert meas.right_eye_od.mrd1_mm == 4.0
    assert meas.right_eye_od.mrd1_estimated_range == "3.5 - 4.5 mm"
    assert meas.left_eye_os.mrd1_px == 12.0
    assert meas.left_eye_os.mrd1_mm == 3.0
    assert comp.delta_mrd1_mm == 1.0
    assert comp.signed_delta_mrd1_mm == -1.0
    assert comp.asymmetry_classification == "PHYSIOLOGICAL_SYMMETRY"


def test_mrd1_negative_sign_convention():
    iris_od = create_dummy_iris("OD", cx=50.0, scale=0.25)
    iris_os = create_dummy_iris("OS", cx=150.0, scale=0.25)
    reflex_od = create_dummy_reflex("OD", 50.0, 60.0)
    reflex_os = create_dummy_reflex("OS", 150.0, 60.0)
    margin_od = create_dummy_margin("OD", 50.0, 64.0, 76.0)
    margin_os = create_dummy_margin("OS", 150.0, 48.0, 76.0)

    meas, _ = compute_measurements(
        iris_od=iris_od,
        iris_os=iris_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
        margin_od=margin_od,
        margin_os=margin_os,
    )
    assert meas.right_eye_od.mrd1_px == 0.0
    assert meas.right_eye_od.mrd1_mm == 0.0
    assert meas.right_eye_od.status == "VALID"
    assert "ANATOMICAL_NEGATIVE_SUSPECTED" in meas.right_eye_od.warning_flags

    margin_extreme = create_dummy_margin("OD", 50.0, 80.0, 76.0)
    meas_extreme, _ = compute_measurements(
        iris_od=iris_od,
        iris_os=iris_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
        margin_od=margin_extreme,
        margin_os=margin_os,
    )
    assert meas_extreme.right_eye_od.mrd1_mm is None
    assert meas_extreme.right_eye_od.status == "MEASUREMENT_UNAVAILABLE"
    assert "MEASUREMENT_GEOMETRY_INCONSISTENT" in meas_extreme.right_eye_od.warning_flags


@pytest.mark.parametrize(
    "od_margin_y, os_margin_y, expected_class, expected_delta",
    [
        (44.0, 44.0, "PHYSIOLOGICAL_SYMMETRY", 0.0),
        (44.0, 48.0, "PHYSIOLOGICAL_SYMMETRY", 1.0),
        (44.0, 49.0, "PHYSIOLOGICAL_SYMMETRY", 1.25),
        (44.0, 50.0, "BORDERLINE_ASYMMETRY", 1.5),
        (44.0, 51.0, "BORDERLINE_ASYMMETRY", 1.75),
        (44.0, 52.0, "SIGNIFICANT_ASYMMETRY", 2.0),
        (44.0, 53.0, "SIGNIFICANT_ASYMMETRY", 2.25),
    ],
)
def test_asymmetry_classification_thresholds(od_margin_y, os_margin_y, expected_class, expected_delta):
    iris_od = create_dummy_iris("OD", cx=50.0, scale=0.25)
    iris_os = create_dummy_iris("OS", cx=150.0, scale=0.25)
    reflex_od = create_dummy_reflex("OD", 50.0, 60.0)
    reflex_os = create_dummy_reflex("OS", 150.0, 60.0)
    margin_od = create_dummy_margin("OD", 50.0, od_margin_y, 76.0)
    margin_os = create_dummy_margin("OS", 150.0, os_margin_y, 76.0)

    _, comp = compute_measurements(iris_od, iris_os, reflex_od, reflex_os, margin_od, margin_os)
    assert comp.asymmetry_classification == expected_class
    assert abs(comp.delta_mrd1_mm - expected_delta) < 1e-4


def test_contralateral_scale_calibration_when_head_is_straight():
    # OD mở rộng bình thường (HVID=60px), OS bị sụp mi che bớt rìa ngang (HVID=45px -> lệch 25%)
    iris_od = create_dummy_iris("OD", cx=50.0, hvid=60.0, scale=11.71 / 60.0)
    iris_os = create_dummy_iris("OS", cx=150.0, hvid=45.0, scale=11.71 / 45.0)
    reflex_od = create_dummy_reflex("OD", 50.0, 60.0)
    reflex_os = create_dummy_reflex("OS", 150.0, 60.0)
    margin_od = create_dummy_margin("OD", 50.0, 42.0, 72.0)  # pfh=30, ap=0.5
    margin_os = create_dummy_margin("OS", 150.0, 54.0, 72.0)

    # Khi đầu thẳng (roll=1.0 <= 5.0): kích hoạt CONTRALATERAL_SCALE_APPLIED
    meas_ok, _ = compute_measurements(
        iris_od, iris_os, reflex_od, reflex_os, margin_od, margin_os, head_roll_deg=1.0
    )
    assert meas_ok.right_eye_od.status == "VALID"
    assert "CONTRALATERAL_SCALE_APPLIED" in meas_ok.left_eye_os.warning_flags

    # Khi đầu nghiêng mạnh (roll=12.0 > 7.0): từ chối UNRELIABLE_SCALE_GEOMETRY
    meas_tilted, _ = compute_measurements(
        iris_od, iris_os, reflex_od, reflex_os, margin_od, margin_os, head_roll_deg=12.0
    )
    assert meas_tilted.right_eye_od.mrd1_mm is None
    assert "UNRELIABLE_SCALE_GEOMETRY" in meas_tilted.right_eye_od.warning_flags


def test_compute_measurements_real_image_dynamic_values():
    if not SAMPLE_IMAGE_PATH.exists():
        pytest.skip("Không tìm thấy tệp ảnh mẫu thực tế.")

    with open(SAMPLE_IMAGE_PATH, "rb") as f:
        response = client.post(
            "/api/v1/screening/analyze",
            files={"file": ("test_benchmark.jpg", f.read(), "image/jpeg")},
        )

    assert response.status_code == 200
    data = response.json()
    od = data["measurements"]["right_eye_od"]
    os_eye = data["measurements"]["left_eye_os"]
    comp = data["bilateral_comparison"]

    assert abs(comp["delta_mrd1_mm"] - abs(os_eye["mrd1_mm"] - od["mrd1_mm"])) < 0.03
    assert od["pfh_mm"] > 0 and os_eye["pfh_mm"] > 0
