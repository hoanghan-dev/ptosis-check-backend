"""
Kiểm thử chuyên sâu các chốt chặn an toàn (Safety Guards & Clinical Invariants)
cho kiến trúc Deep Learning-Centric.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.schemas.triage import ScreeningTier
from app.services.measurement_service import compute_measurements
from app.services.triage_service import evaluate_triage
from tests.unit.test_measurement_service import (
    create_dummy_iris,
    create_dummy_margin,
    create_dummy_reflex,
)

client = TestClient(app)
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"


def test_a1_critical_severe_threshold_setting():
    assert settings.CRITICAL_SEVERE_MRD1_MM == 2.0


@pytest.mark.parametrize(
    "od, os, expected_tier, expected_bilateral, expected_reason",
    [
        (1.9, 1.9, ScreeningTier.TIER_A, False, "PHYSIOLOGICAL_NORMAL"),
        (1.99, 1.99, ScreeningTier.TIER_A, False, "PHYSIOLOGICAL_NORMAL"),
        (2.0, 2.0, ScreeningTier.TIER_A, False, "PHYSIOLOGICAL_NORMAL"),
        (2.5, 2.5, ScreeningTier.TIER_A, False, "PHYSIOLOGICAL_NORMAL"),
        (3.5, 3.5, ScreeningTier.TIER_A, False, "PHYSIOLOGICAL_NORMAL"),
    ],
)
def test_a1_threshold_boundaries_below_equal_above_2mm(
    od, os, expected_tier, expected_bilateral, expected_reason
):
    res = evaluate_triage(od_mrd1_mm=od, os_mrd1_mm=os)
    assert res.tier == expected_tier
    assert res.is_bilateral_severe_triggered == expected_bilateral
    assert expected_reason in res.trigger_reasons


def test_a2_negative_mrd1_guard():
    iris_od = create_dummy_iris("OD", cx=50.0, scale=0.25)
    iris_os = create_dummy_iris("OS", cx=150.0, scale=0.25)
    reflex_od = create_dummy_reflex("OD", 50.0, 60.0)
    reflex_os = create_dummy_reflex("OS", 150.0, 60.0)
    margin_od = create_dummy_margin("OD", 50.0, 65.0, 76.0)  # raw = -5px * 0.25 = -1.25mm
    margin_os = create_dummy_margin("OS", 150.0, 48.0, 76.0)  # raw = +12px * 0.25 = +3.0mm

    meas, comp = compute_measurements(
        iris_od=iris_od,
        iris_os=iris_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
        margin_od=margin_od,
        margin_os=margin_os,
    )

    assert meas.right_eye_od.mrd1_px == 0.0
    assert meas.right_eye_od.mrd1_mm == 0.0
    assert meas.right_eye_od.mrd1_estimated_range == "0.0 - 0.5 mm"
    assert meas.right_eye_od.status == "VALID"
    assert "ANATOMICAL_NEGATIVE_SUSPECTED" in meas.right_eye_od.warning_flags
    assert meas.left_eye_os.mrd1_mm == 3.0
    assert comp.delta_mrd1_mm == 4.25
    assert comp.asymmetry_classification == "SIGNIFICANT_ASYMMETRY"

    margin_od_invalid = create_dummy_margin("OD", 50.0, 80.0, 76.0)  # -5.0mm
    meas_inv, _ = compute_measurements(
        iris_od=iris_od,
        iris_os=iris_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
        margin_od=margin_od_invalid,
        margin_os=margin_os,
    )
    assert meas_inv.right_eye_od.mrd1_px is None
    assert meas_inv.right_eye_od.status == "MEASUREMENT_UNAVAILABLE"
    assert "MEASUREMENT_GEOMETRY_INCONSISTENT" in meas_inv.right_eye_od.warning_flags


def test_a6_regression_patient_07_dl_pipeline():
    fixture_path = FIXTURES_DIR / "patient_07_image.jpg"
    if not fixture_path.exists():
        pytest.skip("Fixture không tồn tại.")

    with open(fixture_path, "rb") as f:
        resp = client.post("/api/v1/screening/analyze", files={"file": ("p07.jpg", f, "image/jpeg")})

    assert resp.status_code == 200
    data = resp.json()
    assert data["triage_result"]["tier"] == "TIER_B"
    assert "BROW_COMPENSATION_SUSPECTED" in data["triage_result"]["trigger_reasons"]
    prov = data["image_quality_audit"]["audit_details"]["detection_provenance"]["OD"]
    assert prov["margin"] == "EYELID_CONVNEXTV2"


def test_a6_regression_patient_09_dl_pipeline():
    fixture_path = FIXTURES_DIR / "patient_09_image.jpg"
    if not fixture_path.exists():
        pytest.skip("Fixture không tồn tại.")

    with open(fixture_path, "rb") as f:
        resp = client.post("/api/v1/screening/analyze", files={"file": ("p09.jpg", f, "image/jpeg")})

    assert resp.status_code == 200
    data = resp.json()
    assert data["triage_result"]["tier"] in ["TIER_B", "TIER_C"]
    assert data["measurements"]["left_eye_os"]["status"] == "VALID"


def test_margin_location_does_not_confirm_missing_reflex():
    assert evaluate_triage(None, 3.0, is_reflex_occluded=True) is None


def test_remediation_unilateral_unavailable_never_reports_under_2mm_code():
    for od, os, occluded in [(1.05, None, True), (None, 2.5, False), (None, None, False)]:
        assert evaluate_triage(od, os, is_reflex_occluded=occluded) is None


def test_remediation_measured_values_correctly_report_under_2mm_code():
    res = evaluate_triage(od_mrd1_mm=1.5, os_mrd1_mm=3.8)
    assert res.tier == ScreeningTier.TIER_C
    assert "SIGNIFICANT_ASYMMETRY_AT_LEAST_2MM" in res.trigger_reasons
    assert "UNILATERAL_SEVERE_MRD1_UNDER_2MM" in res.trigger_reasons
