"""Measurement safety and API eligibility; no substitute reference is MRD1."""

import math
import numpy as np
import pytest
from fastapi.testclient import TestClient
from unittest.mock import Mock

from app.main import app
from app.api.v1.endpoints import screening
from app.schemas.quality import QualityGateResult
from app.services.input_router_service import InputType
from app.services.measurement_service import compute_measurements
from app.services.reflex_service import ReflexResult, ReflexDetectionStatus
from app.services.eyelid_margin_service import MarginResult
from tests.unit.test_measurement_service import create_dummy_landmark_result


def measurement_inputs():
    return dict(
        landmarks=create_dummy_landmark_result(),
        reflex_od=ReflexResult((50, 60), "CORNEAL_LIGHT_REFLEX", 1, False),
        reflex_os=ReflexResult((150, 60), "CORNEAL_LIGHT_REFLEX", 1, False),
        margin_od=MarginResult((50, 44), 44, 44, [], 35, True),
        margin_os=MarginResult((150, 44), 44, 44, [], 35, True),
        sharpness_score=100,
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
    args["landmarks"].scale_factor_od = value
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert comparison.delta_mrd1_mm is None


def test_nonfinite_reference_is_unavailable():
    args = measurement_inputs()
    args["reflex_os"].reflex_point = (150, float("nan"))
    result, _ = compute_measurements(**args)
    assert result.left_eye_os.mrd1_mm is None


def test_inconsistent_hvid_is_not_a_verified_mm_scale():
    args = measurement_inputs()
    args["landmarks"].is_hvid_biologically_consistent = False
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert comparison.delta_mrd1_mm is None
    assert "UNRELIABLE_SCALE_GEOMETRY" in result.right_eye_od.warning_flags


def test_low_confidence_suppresses_measurement_and_comparison():
    args = measurement_inputs()
    args["sharpness_score"] = 0
    args["margin_od"].is_gradient_refined = False
    args["reflex_od"].confidence_score = .1
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od.mrd1_mm is None
    assert result.right_eye_od._mrd1_mm_unrounded is None
    assert comparison.delta_mrd1_mm is None


def test_private_precision_is_not_serialized_and_missing_brow_is_unknown():
    args = measurement_inputs()
    args["landmarks"].eyebrow_od = []
    result, comparison = compute_measurements(**args)
    assert result.right_eye_od._mrd1_mm_unrounded == 4
    assert "_mrd1_mm_unrounded" not in result.right_eye_od.model_dump()
    assert comparison.delta_brow_px is None


def test_endpoint_missing_reflex_stops_before_measurement_and_triage(monkeypatch):
    image = np.full((300, 600, 3), 128, np.uint8)
    monkeypatch.setattr(screening, "decode_and_orient_image", lambda contents: (image, {}))
    monkeypatch.setattr(screening, "classify_input_image", lambda image: (InputType.FULL_FACE, {}))
    monkeypatch.setattr(screening, "evaluate_quality", lambda image: QualityGateResult(passed=True))
    monkeypatch.setattr(screening, "detect_landmarks", lambda image: create_dummy_landmark_result())
    monkeypatch.setattr(screening, "detect_corneal_reflex", lambda *args: ReflexResult(
        (50, 60), "PUPIL_CENTER_FALLBACK", .6, True, status=ReflexDetectionStatus.NO_REFLEX_FOUND,
    ))
    measure = Mock(side_effect=AssertionError("Must not measure without reflex"))
    triage = Mock(side_effect=AssertionError("Must not triage without reflex"))
    monkeypatch.setattr(screening, "compute_measurements", measure)
    monkeypatch.setattr(screening, "evaluate_triage", triage)
    response = TestClient(app).post("/api/v1/screening/analyze", files={"file": ("eyes.png", b"x" * 61440, "image/png")})
    assert response.status_code == 422
    assert response.json()["rejection_reason"] == "REFLEX_UNDETERMINED"
    assert "triage_result" not in response.json()
    assert "annotated_overlay_coordinates" not in response.json()
    measure.assert_not_called()
    triage.assert_not_called()
