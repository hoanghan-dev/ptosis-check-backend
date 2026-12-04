"""
Kiểm thử đơn vị cho tầng Suy luận Học sâu (app/ml/*, app/core/model_registry.py, dl_inference_service.py).
Xác thực toàn bộ 5 mô hình PyTorch (eye_crop_seed.pt, iris_four.pt, eyelid_unet.pt,
reflex_localizer.pt, pupil_direct.pt) nạp đúng kiến trúc, warmup trên CPU và suy luận chính xác.
"""

import cv2
import numpy as np
import pytest
import torch

from app.core.config import settings
from app.core.model_registry import ModelRegistry, model_registry
from app.ml.architectures import (
    EyeCropSeedLocalizer,
    EyelidCurveUNet,
    IrisCoordNet,
    LocalizerFCN,
)
from app.ml.eyelid_infer import (
    infer_eyelid_segmentation,
    project_eyelid_at_meridian,
    split_contour_into_upper_and_lower,
)
from app.ml.iris_infer import infer_iris_geometry
from app.ml.reflex_infer import ReflexDetectionStatus, infer_reflex_and_pupil
from app.ml.roi_refiner import refine_eye_bbox_with_seed
from app.ml.tensor_ops import decode_spatial_expectation, square_height_context
from app.services.dl_inference_service import run_bilateral_dl_inference
from app.services.preprocessing_service import preprocess_and_validate
from tests.test_helpers import get_sample_image_path

SAMPLE_IMAGE_PATH = get_sample_image_path()


@pytest.fixture
def sample_image() -> np.ndarray:
    img = cv2.imread(str(SAMPLE_IMAGE_PATH))
    assert img is not None
    return img


def test_model_registry_loads_and_warms_up_all_five_pytorch_models():
    status_map = model_registry.warmup_all_models()
    assert status_map["eye_crop_seed"] is True
    assert status_map["iris_convnextv2"] is True
    assert status_map["eyelid_convnextv2"] is True
    assert status_map["reflex_localizer"] is True
    assert status_map["pupil_direct"] is True
    assert status_map["haar_cascade"] is True

    assert isinstance(model_registry.get_eye_crop_seed_model(), EyeCropSeedLocalizer)
    assert isinstance(model_registry.get_iris_model(), IrisCoordNet)
    assert isinstance(model_registry.get_eyelid_model(), EyelidCurveUNet)
    assert isinstance(model_registry.get_reflex_model(), LocalizerFCN)
    assert isinstance(model_registry.get_pupil_model(), LocalizerFCN)

    meta = model_registry.get_checkpoint_metadata()
    assert meta["iris_convnextv2"]["filename"] == settings.IRIS_WEIGHTS_FILENAME
    assert meta["eyelid_convnextv2"]["filename"] == settings.EYELID_WEIGHTS_FILENAME


def test_model_registry_blocks_research_weights_when_configured(monkeypatch):
    isolated_registry = ModelRegistry()
    monkeypatch.setattr(settings, "ALLOW_RESEARCH_WEIGHTS", False)

    assert isolated_registry.get_reflex_model() is None
    assert isolated_registry.get_pupil_model() is None
    # eye_crop_seed.pt, iris_convnextv2.pt, eyelid_convnextv2.pt không mang cờ research_only/proposal_only nên vẫn nạp được
    assert isolated_registry.get_eye_crop_seed_model() is not None
    assert isolated_registry.get_iris_model() is not None
    assert isolated_registry.get_eyelid_model() is not None

    meta = isolated_registry.get_checkpoint_metadata()
    assert meta["reflex_localizer"]["reason"] == "RESEARCH_WEIGHTS_BLOCKED_BY_CONFIG"
    assert meta["pupil_direct"]["reason"] == "RESEARCH_WEIGHTS_BLOCKED_BY_CONFIG"


def test_convnextv2_architectures_forward_and_column_curve_decoding():
    x = torch.rand((1, 3, 256, 256), dtype=torch.float32)
    iris_m = IrisCoordNet().eval()
    eyelid_m = EyelidCurveUNet().eval()

    with torch.no_grad():
        coords = iris_m(x)
        mask_logits, margin_logits = eyelid_m(x)
        curves = EyelidCurveUNet.decode_margin_curves_px(margin_logits)

    assert coords.shape == (1, 8)
    assert float(coords.min()) >= 0.0 and float(coords.max()) <= 1.0
    assert mask_logits.shape == (1, 1, 256, 256)
    assert margin_logits.shape == (1, 2, 256, 256)
    assert curves.shape == (1, 2, 256)
    assert float(curves.min()) >= 0.0 and float(curves.max()) <= 255.0


def test_expected_center_and_square_context_helpers():
    logits = torch.zeros((1, 256, 256), dtype=torch.float32)
    logits[0, 150, 100] = 50.0
    cx, cy = decode_spatial_expectation(logits, torch.ones((1, 256, 256), dtype=torch.bool))
    assert abs(cx - 100.0) < 1.0
    assert abs(cy - 150.0) < 1.0

    expanded = square_height_context((100, 200, 300, 250), img_w=1000, img_h=1000)
    assert expanded[3] - expanded[1] == 200


def test_split_contour_into_upper_and_lower():
    ellipse_pts = [
        [100.0 + 40.0 * np.cos(np.radians(deg)), 50.0 + 15.0 * np.sin(np.radians(deg))]
        for deg in range(0, 360, 20)
    ]
    upper, lower = split_contour_into_upper_and_lower(np.array(ellipse_pts, dtype=np.float32))
    assert np.mean([p[1] for p in upper]) < np.mean([p[1] for p in lower])
    assert all(upper[i][0] <= upper[i + 1][0] for i in range(len(upper) - 1))


def test_bilateral_dl_inference_end_to_end_on_sample_image(sample_image: np.ndarray):
    ctx = preprocess_and_validate(sample_image)
    assert ctx.seed_refined_od is True
    assert ctx.seed_refined_os is True

    dl_out = run_bilateral_dl_inference(sample_image, ctx.bbox_od, ctx.bbox_os)
    assert dl_out.iris_od is not None and dl_out.iris_os is not None
    assert dl_out.iris_od.landmark_source in {"IRIS_CONVNEXTV2", "IRIS_CONVNEXTV2_EXPANDED_CONTEXT"}
    assert dl_out.iris_od.hvid_px > 30.0
    assert dl_out.iris_os.hvid_px > 30.0

    assert dl_out.eyelid_od is not None and dl_out.eyelid_os is not None
    assert dl_out.eyelid_od.landmark_source == "EYELID_CONVNEXTV2"
    assert dl_out.eyelid_od.pfh_px > 15.0
    assert len(dl_out.eyelid_od.upper_eyelid_contour) >= 10

    assert dl_out.reflex_od is not None and dl_out.reflex_os is not None
    assert dl_out.reflex_od.status == ReflexDetectionStatus.SUCCESS
    assert dl_out.reflex_od.reference_point_used == "CORNEAL_LIGHT_REFLEX"
    assert dl_out.reflex_od.has_fallback is False
    assert dl_out.reflex_od.pupil_coordinates is not None

    proj_od = project_eyelid_at_meridian(
        dl_out.eyelid_od,
        ctx.bbox_od,
        dl_out.reflex_od.reference_point[0],
        dl_out.reflex_od.reference_point[1],
    )
    assert proj_od.margin_point[0] == dl_out.reflex_od.reference_point[0]


def test_policy_1b_rejects_darkened_nonflash_eye_while_retaining_pupil_coords(sample_image: np.ndarray):
    ctx = preprocess_and_validate(sample_image)
    iris_od = infer_iris_geometry(sample_image, ctx.bbox_od, "OD")
    eyelid_od = infer_eyelid_segmentation(
        sample_image, ctx.bbox_od, iris_od.iris_center[0], iris_od.iris_center[1], "OD"
    )

    dark_img = sample_image.copy()
    x0, y0, x1, y1 = ctx.bbox_od
    dark_img[y0:y1, x0:x1] = np.clip(dark_img[y0:y1, x0:x1].astype(np.float32) * 0.45, 0, 140).astype(np.uint8)

    res = infer_reflex_and_pupil(dark_img, ctx.bbox_od, iris_od, eyelid_od, "OD")
    assert res.status == ReflexDetectionStatus.NO_REFLEX_FOUND
    assert res.has_fallback is True
    assert res.reference_point is None
    assert res.reference_point_used == "NONE"
    assert res.pupil_coordinates is not None


def test_empty_and_invalid_inputs_handled_safely():
    empty = np.zeros((0, 0, 3), dtype=np.uint8)
    assert refine_eye_bbox_with_seed(empty, (0, 0, 10, 10), "OD")[1] is False
    assert infer_iris_geometry(empty, (0, 0, 10, 10), "OD") is None
    assert infer_eyelid_segmentation(empty, (0, 0, 10, 10), x_ref=5.0) is None
