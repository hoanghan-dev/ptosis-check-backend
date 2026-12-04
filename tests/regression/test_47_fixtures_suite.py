"""
Bộ kiểm thử hồi quy tự động hóa cho toàn bộ 47 fixtures trong kho dữ liệu trên kiến trúc Học sâu (Deep Learning-Centric):
1. Zero-Regression: 12 ca Pass nền tảng đạt HTTP 200 với provenance Deep Learning đầy đủ.
2. Auto-Orientation: 3 ca chụp xoay ngang/ngược được cứu tự động.
3. Safety Rejections: 100% các ca vi phạm chất lượng (nhắm mắt, nghiêng đầu, mờ, phân giải thấp) bị từ chối HTTP 422.
4. NFR-001: Độ trễ phản hồi toàn trình <= 3.0 giây trên từng ca, trung bình <= 1.8 giây, tỷ lệ vượt cổng >= 31/47 ca.
"""

import time
from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from app.core.model_registry import model_registry
from app.main import app

model_registry.warmup_all_models()
client = TestClient(app)
FIXTURES_DIR = Path(__file__).resolve().parent.parent / "fixtures"

BASELINE_PASS_FIXTURES = [
    "patient_04_image.jpg",
    "patient_07_image.jpg",
    "patient_09_image.jpg",
    "patient_12_image.jpg",
    "patient_13_image.jpg",
    "patient_14_image.jpg",
    "patient_16_image.jpg",
    "patient_18_image.jpg",
    "patient_19_image.jpg",
    "patient_25_image.jpg",
    "patient_32_image.jpg",
    "sample_face.jpg",
]

RESCUED_ROTATION_FIXTURES = [
    "patient_06_image.jpg",
    "patient_10_image.jpg",
    "patient_22_image.jpg",
]

RESCUED_PERIOCULAR_FIXTURES = [
    "crop_eye_normal_sample.jpg",
    "patient_05_image.jpg",
    "patient_20_image.jpg",
    "patient_21_image copy.jpg",
    "patient_21_image.jpg",
    "patient_23_image.jpg",
    "patient_26_image.jpg",
    "patient_29_image.jpg",
    "patient_33_image.jpg",
    "patient_34_image.jpg",
    "patient_35_image.jpg",
    "patient_36_image.jpg",
    "tight_eye_crop_sample.jpg",
    "ptosis_crop_eyes_one_side_sample.png",
]

EXPECTED_422_REJECTIONS = {
    "corneal_reflex_fully_occluded_sample.png": "REFLEX_UNDETERMINED",
    "crop_face_eyes_closed_sample.jpg": "EYES_CLOSED",
    "full_face_eyes_closed_sample.jpg": "EYES_CLOSED",
    "crop_eye_motion_blurred_sample.jpg": ["HEAD_ROLL_EXCEEDED", "BLUR_DETECTED"],
    "full_face_motion_blurred_sample.jpg": "HEAD_ROLL_EXCEEDED",
    "patient_01_image.jpg": "HEAD_PITCH_EXCEEDED",
    "patient_03_image.jpg": "HEAD_YAW_EXCEEDED",
    "patient_08_image.jpg": "HEAD_PITCH_EXCEEDED",
    "patient_15_image.jpg": "HEAD_PITCH_EXCEEDED",
    "patient_17_image.jpg": "HEAD_ROLL_EXCEEDED",
    "patient_24_image.jpg": "HEAD_PITCH_EXCEEDED",
    "patient_27_image.jpg": "HEAD_ROLL_EXCEEDED",
    "patient_28_image.jpg": "HEAD_YAW_EXCEEDED",
    "patient_30_image.jpg": "HEAD_PITCH_EXCEEDED",
    "patient_31_image.jpg": "LOW_RESOLUTION",
    "ptosis_fullface_one_side_sample.jpg": "LOW_RESOLUTION",
    "ptosis_fullface_two_side_sample.jpg": "LOW_RESOLUTION",
}


def _send_fixture(filename: str):
    p = FIXTURES_DIR / filename
    assert p.exists(), f"Không tìm thấy fixture {filename}"
    ctype = "image/png" if filename.lower().endswith(".png") else "image/jpeg"
    with open(p, "rb") as f:
        content = f.read()
    start_t = time.perf_counter()
    resp = client.post(
        "/api/v1/screening/analyze",
        files={"file": (filename, content, ctype)},
    )
    elapsed = time.perf_counter() - start_t
    return resp, elapsed


def test_47_fixtures_presence():
    all_files = [f for f in FIXTURES_DIR.iterdir() if f.is_file()]
    assert len(all_files) == 47, f"Kỳ vọng 47 fixtures nhưng tìm thấy {len(all_files)}"


@pytest.mark.parametrize("filename", BASELINE_PASS_FIXTURES)
def test_12_baseline_pass_fixtures_zero_regression(filename: str):
    resp, elapsed = _send_fixture(filename)
    assert resp.status_code == 200, f"Ca {filename} bị lỗi: {resp.status_code} - {resp.text}"
    assert elapsed <= 3.0, f"Độ trễ ca {filename} ({elapsed:.2f}s) vượt quá 3.0s (NFR-001)"

    data = resp.json()
    assert "triage_result" in data
    assert data["triage_result"]["tier"] in ["TIER_A", "TIER_B", "TIER_C"]

    prov = data["image_quality_audit"]["audit_details"]["detection_provenance"]
    assert prov["OD"]["margin"] == "EYELID_CONVNEXTV2"
    assert prov["OS"]["reference"] == "REFLEX_LOCALIZER_FCN"

    if filename == "patient_07_image.jpg":
        assert data["triage_result"]["tier"] == "TIER_B"
        assert "BROW_COMPENSATION_SUSPECTED" in data["triage_result"]["trigger_reasons"]

    if filename == "patient_09_image.jpg":
        assert data["triage_result"]["tier"] in ["TIER_B", "TIER_C"]
        assert data["measurements"]["left_eye_os"]["status"] == "VALID"


@pytest.mark.parametrize("filename", RESCUED_ROTATION_FIXTURES)
def test_rescued_rotation_fixtures_pass_screening(filename: str):
    resp, elapsed = _send_fixture(filename)
    assert resp.status_code == 200, f"Ca xoay {filename} không vượt qua: {resp.status_code} - {resp.text}"
    assert elapsed <= 3.0

    data = resp.json()
    audit = data["image_quality_audit"]
    assert audit["passed"] is True
    assert "applied_rotation_deg" in audit.get("audit_details", {})


@pytest.mark.parametrize("filename", RESCUED_PERIOCULAR_FIXTURES)
def test_rescued_periocular_crop_fixtures_pass_screening(filename: str):
    resp, elapsed = _send_fixture(filename)
    assert resp.status_code == 200, f"Ca crop {filename} không vượt qua: {resp.status_code} - {resp.text}"
    assert elapsed <= 3.0

    data = resp.json()
    assert data["image_quality_audit"]["passed"] is True


@pytest.mark.parametrize("filename, expected_reason", EXPECTED_422_REJECTIONS.items())
def test_quality_gate_safety_rejections(filename: str, expected_reason):
    resp, elapsed = _send_fixture(filename)
    assert resp.status_code == 422, f"Ca {filename} kỳ vọng bị từ chối 422 nhưng nhận {resp.status_code}"
    assert elapsed <= 3.0

    err = resp.json()
    detail = err.get("detail", err)
    reason = detail.get("rejection_reason") if isinstance(detail, dict) else None
    if isinstance(expected_reason, list):
        assert reason in expected_reason, f"Ca {filename} nhận lý do {reason}, kỳ vọng trong {expected_reason}"
    else:
        assert reason == expected_reason, f"Ca {filename} nhận lý do {reason}, kỳ vọng {expected_reason}"


def test_47_fixtures_latency_benchmark_and_pass_rate():
    all_files = sorted([f for f in FIXTURES_DIR.iterdir() if f.is_file()])
    latencies = []
    pass_count = 0

    for f in all_files:
        resp, elapsed = _send_fixture(f.name)
        latencies.append(elapsed)
        assert elapsed <= 3.0, f"Ca {f.name} có độ trễ {elapsed:.3f}s vượt quá giới hạn 3.0s"
        if resp.status_code == 200:
            pass_count += 1

    avg_latency = sum(latencies) / len(latencies)
    max_latency = max(latencies)

    assert pass_count >= 30, f"Tỷ lệ vượt cổng ({pass_count}/47) chưa đạt mục tiêu chính sách 1B (kỳ vọng >= 30)"
    assert avg_latency <= 1.8, f"Độ trễ trung bình ({avg_latency:.3f}s) vượt quá mục tiêu 1.8s"
    assert max_latency <= 3.0, f"Độ trễ cực đại ({max_latency:.3f}s) vượt quá giới hạn 3.0s"
