"""Provenance failures must not be upgraded to anatomical detection evidence."""

from unittest.mock import Mock

import numpy as np

from app.services import eye_roi_service as roi_service
from app.services import iris_model_service as iris_service
from app.services import eyelid_model_service as lid_service
from app.services.quality_gate_service import _evaluate_quality_eye_crop_deep_learning_fallback


def test_bilateral_split_is_only_a_localization_hypothesis(monkeypatch):
    monkeypatch.setattr(roi_service, "paired_eye_rois", lambda image: None)
    monkeypatch.setattr(roi_service, "_MP_FACE_MESH_CROP", None)
    monkeypatch.setattr(roi_service, "refine_eye_bbox_with_seed", lambda image, box, side: box)
    result = roi_service.extract_bilateral_eye_rois(np.full((300, 900, 3), 128, np.uint8), "eye_crop")
    assert result.detection_method == "eye_crop_bilateral_split"
    assert not result.is_valid
    assert not result.has_bilateral_detection_evidence
    assert result.od.localization_source == "BILATERAL_SPLIT_HYPOTHESIS"
    assert result.od.bbox[2] > result.od.bbox[0]


def test_estimated_iris_is_not_detected_landmarks(monkeypatch):
    monkeypatch.setattr(iris_service, "get_iris_model", lambda: object())
    monkeypatch.setattr(iris_service, "_infer_iris_four", lambda *args: None)
    monkeypatch.setattr(iris_service, "_segment_dark_cornea", lambda image: None)
    result = iris_service.detect_iris_geometry(np.full((100, 100, 3), 128, np.uint8), (10, 10, 90, 90))
    assert result.landmark_source == "ESTIMATED_ROI_GEOMETRY"
    assert not result.has_detected_landmarks
    assert result.confidence_kind == "HEURISTIC_SCORE_NOT_PROBABILITY"


def test_dark_component_retains_estimation_provenance(monkeypatch):
    monkeypatch.setattr(iris_service, "get_iris_model", lambda: object())
    monkeypatch.setattr(iris_service, "_infer_iris_four", lambda *args: None)
    monkeypatch.setattr(iris_service, "_segment_dark_cornea", lambda image: (40, 40, 15))
    result = iris_service.detect_iris_geometry(np.full((100, 100, 3), 128, np.uint8), (10, 10, 90, 90))
    assert result.landmark_source == "DARK_COMPONENT_ESTIMATE"
    assert not result.has_detected_landmarks


def test_missing_segmentation_is_structured_rejection(monkeypatch):
    image = np.random.default_rng(0).integers(50, 200, (300, 600, 3), dtype=np.uint8)
    od = roi_service.EyeRoi("OD", (50, 50, 250, 250), (0, 0, .4, .8), method="PAIRED_CASCADE_SEED_REFINED")
    os = roi_service.EyeRoi("OS", (350, 50, 550, 250), (.6, 0, 1, .8), method="PAIRED_CASCADE_SEED_REFINED")
    result = roi_service.BilateralEyeRoiResult(od, os, "eye_crop_paired_cascade_seed", "eye_crop", True, "test")
    monkeypatch.setattr(roi_service, "extract_bilateral_eye_rois", lambda *args, **kwargs: result)

    def iris(image, bbox, eye_side, **kwargs):
        cx = 150 if eye_side == "OD" else 450
        return iris_service.IrisGeometryResult(
            eye_side, (cx-30, 150), (cx+30, 150), (cx, 120), (cx, 180),
            (cx, 150), 60, 60, 1, 11.71/60, True, landmark_source="IRISFOUR",
        )

    monkeypatch.setattr(iris_service, "detect_iris_geometry", iris)
    segment = Mock(return_value=None)
    monkeypatch.setattr(lid_service, "segment_eyelid_margins", segment)
    quality = _evaluate_quality_eye_crop_deep_learning_fallback(image, image[:, :, 0], 128, 600, 300)
    assert not quality.passed
    assert quality.rejection_reason == "EYELID_MARGIN_UNAVAILABLE"
    assert quality.aperture_ratio_od is None
    assert quality.aperture_ratio_os is None
