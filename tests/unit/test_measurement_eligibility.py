"""Measurement safety and API eligibility; no substitute reference is MRD1."""

from unittest.mock import Mock
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.api.v1.endpoints import screening
from app.main import app
from app.ml.reflex_infer import ReflexDetectionStatus
from app.schemas.quality import PoseAudit, QualityGateResult
from app.services import screening_pipeline
from app.services.dl_inference_service import BilateralDLInferenceOutput
from app.services.measurement_service import compute_measurements
from app.services.preprocessing_service import InputType, PreprocessedContext
from tests.unit.test_measurement_service import (
    create_dummy_iris,
    create_dummy_margin,
    create_dummy_reflex,
)


def measurement_inputs():
    return dict(
        iris_od=create_dummy_iris("OD", cx=50.0, scale=0.25),
        iris_os=create_dummy_iris("OS", cx=150.0, scale=0.25),
        reflex_od=create_dummy_reflex("OD", 50.0, 60.0),
        reflex_os=create_dummy_reflex("OS", 150.0, 60.0),
        margin_od=create_dummy_margin("OD", 50.0, 44.0, 76.0),
        margin_os=create_dummy_margin("OS", 150.0, 44.0, 76.0),
        sharpness_score=100.0,
        eyebrow_od=[(30.0, 25.0), (40.0, 22.0), (50.0, 20.0), (60.0, 22.0), (70.0, 25.0)],
        eyebrow_os=[(130.0, 25.0), (140.0, 22.0), (150.0, 20.0), (160.0, 22.0), (170.0, 25.0)],
        head_roll_deg=0.0,
    )


def test_missing_inputs_do_not_create_default_measurements():
    measurements, comparison = compute_measurements()
    assert measurements.right_eye_od.mrd1_mm is None
    assert measurements.right_eye_od.reference_coordinates is None
    assert measurements.left_eye_os.pfh_mm is None
    assert comparison.asymmetry_classification == "UNKNOWN"
    assert comparison.delta_brow_px is None


@pytest.mark.parametrize("side", ["od", "os"])
def test_fallback_reference_is_not_mrd1(side):
    args = measurement_inputs()
    reflex = args[f"reflex_{side}"]
    reflex.has_fallback = True
    reflex.reference_point_used = "PUPIL_CENTER_FALLBACK"
    reflex.status = ReflexDetectionStatus.NO_REFLEX_FOUND
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert result.left_eye_os.mrd1_mm is None
    assert comparison.delta_mrd1_mm is None
    assert comparison.asymmetry_classification == "UNKNOWN"


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0, -1])
def test_invalid_scale_never_creates_mm(value):
    args = measurement_inputs()
    args["iris_od"].scale_factor_mm_per_px = value
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert comparison.delta_mrd1_mm is None


def test_nonfinite_reference_is_unavailable():
    args = measurement_inputs()
    args["reflex_os"].reference_point = (150.0, float("nan"))
    result, _ = compute_measurements(**args)
    assert result.left_eye_os.mrd1_mm is None


def test_inconsistent_hvid_is_not_a_verified_mm_scale():
    args = measurement_inputs()
    args["iris_od"].hvid_px = 80.0
    args["iris_os"].hvid_px = 45.0
    args["head_roll_deg"] = 12.0  # nghiêng đầu vượt ngưỡng -> không áp dụng hiệu chuẩn đối bên
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert comparison.delta_mrd1_mm is None
    assert "UNRELIABLE_SCALE_GEOMETRY" in result.right_eye_od.warning_flags


def test_low_confidence_suppresses_measurement_and_comparison():
    args = measurement_inputs()
    args["sharpness_score"] = 0.0
    args["margin_od"].confidence_score = 0.2
    args["reflex_od"].confidence_score = 0.1
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert result.right_eye_od._mrd1_mm_unrounded is None
    assert comparison.delta_mrd1_mm is None


def test_private_precision_is_not_serialized_and_missing_brow_is_unknown():
    args = measurement_inputs()
    args["eyebrow_od"] = []
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od._mrd1_mm_unrounded == 4.0
    assert "_mrd1_mm_unrounded" not in result.right_eye_od.model_dump()
    assert comparison.delta_brow_px is None


def test_endpoint_missing_reflex_stops_before_measurement_and_triage(monkeypatch):
    image = np.full((300, 600, 3), 128, np.uint8)
    monkeypatch.setattr(screening, "decode_and_orient_image", lambda contents: (image, {}))

    fake_ctx = PreprocessedContext(
        input_type=InputType.FULL_FACE,
        gray_image=np.full((300, 600), 128, dtype=np.uint8),
        quality_gate=QualityGateResult(passed=True, pose=PoseAudit(yaw=0.0, pitch=0.0, roll=0.0), sharpness_score=100.0, mean_illumination=128.0),
        bbox_od=(50, 50, 250, 250),
        bbox_os=(350, 50, 550, 250),
        seed_refined_od=True,
        seed_refined_os=True,
        eyebrow_od=[],
        eyebrow_os=[],
        head_roll_deg=0.0,
    )
    fake_dl = BilateralDLInferenceOutput(
        bbox_od=(50, 50, 250, 250),
        bbox_os=(350, 50, 550, 250),
        iris_od=create_dummy_iris("OD", cx=150.0),
        iris_os=create_dummy_iris("OS", cx=450.0),
        eyelid_od=create_dummy_margin("OD", 150.0, 130.0, 170.0),
        eyelid_os=create_dummy_margin("OS", 450.0, 130.0, 170.0),
        reflex_od=create_dummy_reflex("OD", 150.0, 150.0, has_fallback=True),
        reflex_os=create_dummy_reflex("OS", 450.0, 150.0, has_fallback=True),
    )

    monkeypatch.setattr(screening_pipeline, "preprocess_and_validate", lambda *args, **kwargs: fake_ctx)
    monkeypatch.setattr(screening_pipeline, "run_bilateral_dl_inference", lambda *args, **kwargs: fake_dl)
    measure = Mock(side_effect=AssertionError("Must not measure without reflex"))
    triage = Mock(side_effect=AssertionError("Must not triage without reflex"))
    monkeypatch.setattr(screening_pipeline, "compute_measurements", measure)
    monkeypatch.setattr(screening_pipeline, "evaluate_triage", triage)

    response = TestClient(app).post(
        "/api/v1/screening/analyze",
        files={"file": ("eyes.png", b"x" * 61440, "image/png")},
    )
    assert response.status_code == 422
    assert response.json()["rejection_reason"] == "REFLEX_UNDETERMINED"
    assert "triage_result" not in response.json()
    assert "annotated_overlay_coordinates" not in response.json()
    measure.assert_not_called()
    triage.assert_not_called()
