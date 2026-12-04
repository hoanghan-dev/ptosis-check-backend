"""
Kiểm thử tích hợp toàn diện quy trình Học sâu 7 Chặng (Full Deep Learning Pipeline Integration Test):
Image Input -> Preprocessing -> Deep Learning Inference (EyeCropSeed + IrisCoordNet + EyelidCurveUNet + LocalizerFCN)
-> Geometric Measurement -> Confidence & Validation -> Clinical Decision -> API Response.

Xác minh trực tiếp qua detection_provenance rằng toàn bộ 5 mô hình PyTorch thực sự tham gia runtime.
Tuân thủ G2 (100% RAM), G4 (Non-Diagnostic Safety) và G5 (Frontend Canvas Contract).
"""

import io
from pathlib import Path
import time
import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from tests.test_helpers import get_sample_image_path

client = TestClient(app)
SAMPLE_IMAGE_PATH = get_sample_image_path()


@pytest.fixture
def sample_image_bytes() -> bytes:
    assert SAMPLE_IMAGE_PATH.exists(), f"Không tìm thấy ảnh mẫu tại: {SAMPLE_IMAGE_PATH}"
    with open(SAMPLE_IMAGE_PATH, "rb") as f:
        return f.read()


def test_full_ai_pipeline_fullface_mode_verifies_dl_provenance(sample_image_bytes: bytes):
    start_time = time.perf_counter()

    response = client.post(
        "/api/v1/screening/analyze",
        data={"image_type": "fullface"},
        files={"file": ("test_fullface.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
    )

    elapsed_time = time.perf_counter() - start_time
    assert response.status_code == 200, f"Mã lỗi HTTP: {response.status_code} - {response.text}"
    assert elapsed_time <= 3.0, f"Thời gian xử lý ({elapsed_time:.2f}s) vượt quá NFR-001 (<= 3.0s)"

    data = response.json()
    audit = data["image_quality_audit"]
    assert audit["passed"] is True

    # Khẳng định bằng chứng provenance rằng cả 5 mô hình PyTorch đều thực thi trong runtime
    prov = audit["audit_details"]["detection_provenance"]
    for side in ("OD", "OS"):
        assert prov[side]["roi_seed"] == "EYE_CROP_SEED_UNET"
        assert prov[side]["iris"] in {"IRIS_CONVNEXTV2", "IRIS_CONVNEXTV2_EXPANDED_CONTEXT"}
        assert prov[side]["margin"] == "EYELID_CONVNEXTV2"
        assert prov[side]["reference"] == "REFLEX_LOCALIZER_FCN"
        assert prov[side]["pupil"] == "PUPIL_DIRECT_FCN"

    scale = data["scale_reference"]
    assert scale["assumed_corneal_diameter_mm"] == 11.71
    assert scale["hvid_pixels"]["right_eye"] > 20.0
    assert scale["hvid_pixels"]["left_eye"] > 20.0

    meas = data["measurements"]
    for eye_key in ("right_eye_od", "left_eye_os"):
        eye = meas[eye_key]
        assert eye["mrd1_mm"] is not None
        assert " - " in eye["mrd1_estimated_range"]
        assert eye["status"] == "VALID"
        assert eye["pfh_mm"] > 0.0
        assert eye["reference_point_used"] == "CORNEAL_LIGHT_REFLEX"

    coords = data["annotated_overlay_coordinates"]
    for side in ("right_eye", "left_eye"):
        assert len(coords[side]["corneal_reflex"]) == 2
        assert len(coords[side]["pupil_center"]) == 2
        assert len(coords[side]["iris_limbus_contour"]) == 2
        assert len(coords[side]["upper_eyelid_contour"]) >= 10
        assert len(coords[side]["lower_eyelid_contour"]) >= 10

    triage = data["triage_result"]
    assert triage["tier"] in ["TIER_A", "TIER_B", "TIER_C"]
    assert "chỉ mang tính sàng lọc" in triage["safety_disclaimer_vi"]


def test_full_ai_pipeline_eye_crop_mode_verifies_dl_provenance(sample_image_bytes: bytes):
    nparr = np.frombuffer(sample_image_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    eye_strip = img[int(h * 0.2) : int(h * 0.6), int(w * 0.1) : int(w * 0.9)]
    _, encoded_crop = cv2.imencode(".jpg", eye_strip)

    response = client.post(
        "/api/v1/screening/analyze",
        data={"image_type": "eye_crop"},
        files={"file": ("test_crop.jpg", io.BytesIO(encoded_crop.tobytes()), "image/jpeg")},
    )

    assert response.status_code == 200, f"Mã lỗi HTTP: {response.status_code} - {response.text}"
    data = response.json()
    assert data["image_quality_audit"]["passed"] is True
    prov = data["image_quality_audit"]["audit_details"]["detection_provenance"]
    assert prov["OD"]["margin"] == "EYELID_CONVNEXTV2"
    assert prov["OS"]["reference"] == "REFLEX_LOCALIZER_FCN"
    assert data["measurements"]["right_eye_od"]["mrd1_mm"] is not None
    assert data["measurements"]["left_eye_os"]["mrd1_mm"] is not None


def test_full_ai_pipeline_zero_disk_write(sample_image_bytes: bytes):
    backend_path = Path("app") if Path("app").exists() else Path("backend/app")
    files_before = set(backend_path.rglob("*.jpg")) | set(backend_path.rglob("*.png")) | set(backend_path.rglob("*.tmp"))

    response = client.post(
        "/api/v1/screening/analyze",
        files={"file": ("test_g2.jpg", io.BytesIO(sample_image_bytes), "image/jpeg")},
    )
    assert response.status_code == 200

    files_after = set(backend_path.rglob("*.jpg")) | set(backend_path.rglob("*.png")) | set(backend_path.rglob("*.tmp"))
    assert files_before == files_after


def test_full_ai_pipeline_empty_image_rejection():
    response = client.post(
        "/api/v1/screening/analyze",
        files={"file": ("empty.jpg", io.BytesIO(b""), "image/jpeg")},
    )
    assert response.status_code == 400
    assert "trống hoặc không hợp lệ" in response.json()["detail"]
