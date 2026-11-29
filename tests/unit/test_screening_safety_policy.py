"""Approved raw-value asymmetry boundaries and no-tier missing-data semantics."""

import pytest

from app.schemas.measurement import ReflexVisibilityEnum
from app.services.triage_service import evaluate_triage
from app.services.measurement_service import compute_measurements
from tests.unit.test_measurement_eligibility import measurement_inputs


@pytest.mark.parametrize("delta,tier", [(1.499,"TIER_A"), (1.5,"TIER_B"), (1.501,"TIER_B"), (1.999,"TIER_B"), (2.,"TIER_C"), (2.001,"TIER_C")])
def test_triage_uses_unrounded_approved_boundaries(delta, tier):
    result = evaluate_triage(2.5, 2.5 + delta)
    assert result.tier == tier


@pytest.mark.parametrize("od,os", [(None,None), (None,3), (3,None), (float("nan"),3), (3,float("inf"))])
def test_missing_or_nonfinite_mrd1_has_no_tier(od, os):
    assert evaluate_triage(od, os, delta_mrd1_mm=5) is None


@pytest.mark.parametrize("visibility", [ReflexVisibilityEnum.NOT_VISIBLE_QUALITY, ReflexVisibilityEnum.INDETERMINATE, ReflexVisibilityEnum.OCCLUDED_BY_LID])
def test_visibility_cannot_create_tier(visibility):
    assert evaluate_triage(3, 3, reflex_visibility_od=visibility) is None


def test_fallback_and_legacy_occlusion_flags_have_no_tier():
    assert evaluate_triage(3, 3, is_pupil_fallback_used=True) is None
    assert evaluate_triage(3, 3, is_reflex_occluded=True) is None


def test_stale_supplied_delta_is_not_trusted():
    assert evaluate_triage(3, 3, delta_mrd1_mm=10).tier == "TIER_A"
    assert evaluate_triage(2.5, 4.5, delta_mrd1_mm=0).tier == "TIER_C"


@pytest.mark.parametrize("od,os,tier", [(.8,.9,"TIER_C"), (1.4,1.4,"TIER_C"), (.8,2.5,"TIER_C"), (1.55,1.7,"TIER_B"), (3,3,"TIER_A")])
def test_approved_absolute_rules_are_preserved(od,os,tier):
    assert evaluate_triage(od,os).tier == tier


@pytest.mark.parametrize("delta,classification", [(1.499,"PHYSIOLOGICAL_SYMMETRY"), (1.5,"BORDERLINE_ASYMMETRY"), (1.999,"BORDERLINE_ASYMMETRY"), (2.,"SIGNIFICANT_ASYMMETRY")])
def test_measurement_comparison_keeps_raw_boundary(delta,classification):
    args = measurement_inputs()
    args["margin_os"].margin_point = (150, 44 + delta / .25)
    measurements, comparison = compute_measurements(**args)
    assert comparison.asymmetry_classification == classification
    result = evaluate_triage(measurements.right_eye_od._mrd1_mm_unrounded, measurements.left_eye_os._mrd1_mm_unrounded)
    assert result is not None
