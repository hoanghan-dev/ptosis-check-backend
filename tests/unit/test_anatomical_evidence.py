"""Provenance failures must never fabricate anatomical detection evidence."""

import numpy as np
import pytest

from app.core.memory_guard import purge_image_data
from app.ml import iris_infer
from app.schemas.quality import PoseAudit, QualityGateResult
from app.services import dl_inference_service, screening_pipeline
from app.services.dl_inference_service import BilateralDLInferenceOutput
from app.services.preprocessing_service import (
    InputType,
    PreprocessedContext,
    PreprocessingRejectedError,
)


def test_failed_iris_four_returns_none_instead_of_estimated_box_geometry(monkeypatch):
    monkeypatch.setattr(iris_infer, "_infer_iris_four_single_box", lambda *args, **kwargs: None)
    result = iris_infer.infer_iris_geometry(np.full((100, 100, 3), 128, np.uint8), (10, 10, 90, 90), "OD")
    assert result is None


def test_missing_eyelid_segmentation_raises_structured_rejection(monkeypatch):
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
    fake_iris_od = iris_infer.IrisGeometryResult(
        "OD", (120, 150), (180, 150), (150, 120), (150, 180), (150, 150), 60.0, 60.0, 1.0, 11.71 / 60.0, True
    )
    fake_iris_os = iris_infer.IrisGeometryResult(
        "OS", (420, 150), (480, 150), (450, 120), (450, 180), (450, 150), 60.0, 60.0, 1.0, 11.71 / 60.0, True
    )
    fake_dl = BilateralDLInferenceOutput(
        bbox_od=(50, 50, 250, 250),
        bbox_os=(350, 50, 550, 250),
        iris_od=fake_iris_od,
        iris_os=fake_iris_os,
        eyelid_od=None,
        eyelid_os=None,
        reflex_od=None,
        reflex_os=None,
    )

    monkeypatch.setattr(screening_pipeline, "preprocess_and_validate", lambda *args, **kwargs: fake_ctx)
    monkeypatch.setattr(screening_pipeline, "run_bilateral_dl_inference", lambda *args, **kwargs: fake_dl)

    with pytest.raises(PreprocessingRejectedError) as exc:
        screening_pipeline.execute_screening_pipeline(np.full((300, 600, 3), 128, dtype=np.uint8), {})
    assert exc.value.rejection.rejection_reason == "EYELID_MARGIN_UNAVAILABLE"


def test_memory_guard_zero_fills_writable_numpy_arrays():
    arr = np.full((64, 64, 3), 210, dtype=np.uint8)
    buf = bytearray(b"sensitive_pixel_bytes")
    purge_image_data(arr, buf)
    assert int(arr.max()) == 0
    assert all(b == 0 for b in buf)
