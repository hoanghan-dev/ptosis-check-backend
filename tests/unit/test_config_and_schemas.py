"""
Kiểm thử đơn vị cấu hình tham số hệ thống và tính hợp lệ của lược đồ dữ liệu.
Xác thực tương thích ngược 100% (Guardrail G5) và an toàn thuật ngữ phi can thiệp chuyên sâu (G4).
"""

from app.core.config import settings
from app.schemas.measurement import (
    AnnotatedOverlayContainer,
    BilateralComparison,
    EyeAnnotationPoints,
    EyeFloatPair,
    ImageQualityAudit,
    MeasurementPayload,
    MeasurementsContainer,
    PointCoordinates,
    ScaleReference,
    SingleEyeMeasurement,
)
from app.schemas.quality import PoseAudit


def test_dl_pipeline_configuration_constants():
    """Kiểm tra các hằng số ngưỡng kiến trúc Deep Learning-Centric được nạp chính xác từ settings."""
    assert settings.REFLEX_MAX_ASPECT_RATIO == 2.8
    assert settings.REFLEX_MAX_AREA_PX == 60
    assert settings.REFLEX_MAX_AREA_IRIS_RATIO == 0.05
    assert settings.REFLEX_CLUSTER_DISTANCE_PX == 8.0
    assert settings.REFLEX_CLUSTER_DISTANCE_IRIS_RATIO == 0.20
    assert settings.REFLEX_CLUSTER_SCORE_GAP == 3.0
    assert settings.PUPIL_MAX_OFFSET_FROM_IRIS == 0.25
    assert settings.IRIS_MIN_AXIS_RATIO == 0.85
    assert settings.IRIS_MAX_BILATERAL_DIFF_RATIO == 0.15
    assert settings.OCULAR_EDGE_MARGIN_PX == 2
    assert settings.WEIGHTS_DIR.exists()
    assert settings.TORCH_DEVICE == "cpu"
    assert isinstance(settings.ALLOW_RESEARCH_WEIGHTS, bool)
    assert isinstance(settings.WARMUP_MODELS_ON_STARTUP, bool)


def test_single_eye_measurement_backward_compatibility():
    """Xác thực SingleEyeMeasurement hoạt động khi không truyền các trường mở rộng (tương thích ngược G5)."""
    item = SingleEyeMeasurement(
        mrd1_px=24.5,
        mrd1_mm=3.2,
        mrd1_estimated_range="2.7 - 3.7 mm",
        reference_point_used="CORNEAL_LIGHT_REFLEX",
        status="VALID",
        confidence_score=1.0,
        warning_flags=[],
    )

    assert item.glint_aspect_ratio is None
    assert item.pupil_diameter_px is None
    assert item.fallback_type is None

    dumped = item.model_dump()
    restored = SingleEyeMeasurement.model_validate(dumped)
    assert restored.mrd1_mm == 3.2
    assert restored.glint_aspect_ratio is None


def test_single_eye_measurement_with_optional_fields():
    """Xác thực SingleEyeMeasurement khi được cung cấp đầy đủ các trường mở rộng."""
    item = SingleEyeMeasurement(
        mrd1_px=22.0,
        mrd1_mm=2.8,
        mrd1_estimated_range="2.3 - 3.3 mm",
        reference_point_used="CORNEAL_LIGHT_REFLEX",
        reference_coordinates=PointCoordinates(x=120.5, y=140.2),
        eyelid_margin_point=PointCoordinates(x=120.5, y=118.2),
        status="VALID",
        confidence_score=0.92,
        warning_flags=[],
        glint_aspect_ratio=1.45,
        pupil_diameter_px=None,
        fallback_type=None,
    )

    assert item.glint_aspect_ratio == 1.45
    dumped = item.model_dump()
    assert dumped["glint_aspect_ratio"] == 1.45


def test_measurement_payload_end_to_end_schema():
    """Xác thực toàn bộ cây dữ liệu MeasurementPayload bảo toàn cấu trúc G5."""
    payload = MeasurementPayload(
        session_id="session_test_dl",
        timestamp="2026-11-29T00:00:00Z",
        image_quality_audit=ImageQualityAudit(
            passed=True,
            pose=PoseAudit(yaw=1.0, pitch=-2.0, roll=0.5),
            sharpness_score=120.0,
            mean_illumination=140.0,
        ),
        scale_reference=ScaleReference(
            hvid_pixels=EyeFloatPair(right_eye=48.0, left_eye=48.5),
            scale_factor_mm_per_px=EyeFloatPair(right_eye=0.244, left_eye=0.241),
        ),
        measurements=MeasurementsContainer(
            right_eye_od=SingleEyeMeasurement(
                mrd1_px=25.0,
                mrd1_mm=3.1,
                mrd1_estimated_range="2.6 - 3.6 mm",
                reference_point_used="CORNEAL_LIGHT_REFLEX",
                glint_aspect_ratio=1.1,
            ),
            left_eye_os=SingleEyeMeasurement(
                mrd1_px=20.0,
                mrd1_mm=2.4,
                mrd1_estimated_range="1.9 - 2.9 mm",
                reference_point_used="CORNEAL_LIGHT_REFLEX",
                glint_aspect_ratio=1.2,
            ),
        ),
        bilateral_comparison=BilateralComparison(
            delta_mrd1_mm=0.7,
            signed_delta_mrd1_mm=-0.7,
            asymmetry_classification="PHYSIOLOGICAL_SYMMETRY",
        ),
        annotated_overlay_coordinates=AnnotatedOverlayContainer(
            right_eye=EyeAnnotationPoints(
                corneal_reflex=[100.0, 100.0],
                pupil_center=[100.0, 100.0],
            ),
            left_eye=EyeAnnotationPoints(
                corneal_reflex=[200.0, 100.0],
                pupil_center=[200.0, 100.0],
            ),
        ),
    )

    data = payload.model_dump()
    assert data["measurements"]["right_eye_od"]["glint_aspect_ratio"] == 1.1
