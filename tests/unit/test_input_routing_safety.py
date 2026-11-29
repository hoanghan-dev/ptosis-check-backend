"""Routing safety at the API boundary; synthetic inputs are not clinical evidence."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.api.v1.endpoints import screening
from app.services import input_router_service
from app.services.input_router_service import InputType
from tests.test_helpers import get_sample_image_path


@pytest.mark.parametrize("image_type", [None, "fullface", "eye_crop", "unsupported-mode"])
@pytest.mark.parametrize("width", [300, 900])
@pytest.mark.parametrize("scene", ["no_eyes", "single_eye_candidate"])
def test_unsupported_input_cannot_be_rescued_by_mode_or_aspect(
    monkeypatch, image_type, width, scene
):
    image = np.full((300, width, 3), 128, dtype=np.uint8)
    if scene == "single_eye_candidate":
        image[120:180, 50:150] = 32
    monkeypatch.setattr(
        screening, "decode_and_orient_image",
        lambda contents: (image, {"applied_rotation_deg": 0, "method": "NONE"}),
    )
    monkeypatch.setattr(
        screening, "classify_input_image",
        lambda image: (InputType.UNSUPPORTED, {
            "reason": "NO_FACE_OR_EYES_DETECTED", "aspect_ratio": width / 300,
        }),
    )
    blocked_calls = []
    for name in (
        "evaluate_quality", "evaluate_periocular_quality", "process_periocular_crop",
        "detect_landmarks", "detect_corneal_reflex", "compute_measurements", "evaluate_triage",
    ):
        call = Mock(side_effect=AssertionError(f"Unsupported image reached {name}"))
        monkeypatch.setattr(screening, name, call)
        blocked_calls.append(call)

    data = {} if image_type is None else {"image_type": image_type}
    response = TestClient(app).post(
        "/api/v1/screening/analyze",
        files={"file": ("candidate.png", b"x" * (60 * 1024), "image/png")},
        data=data,
    )
    assert response.status_code == 422
    body = response.json()
    assert body["error_code"] == "QUALITY_GATE_REJECTED"
    assert body["rejection_reason"] == "UNSUPPORTED_INPUT_FORMAT"
    assert body["audit_details"]["reason"] == "NO_FACE_OR_EYES_DETECTED"
    for name in ("measurements", "triage_result", "annotated_overlay_coordinates"):
        assert name not in body
    for call in blocked_calls:
        call.assert_not_called()


def test_router_without_detections_does_not_accept_a_wide_image(monkeypatch):
    detector = Mock()
    detector.process.return_value = SimpleNamespace(multi_face_landmarks=None)
    monkeypatch.setattr(input_router_service, "_ROUTER_FACE_MESH", detector)
    image = np.full((300, 900, 3), 128, dtype=np.uint8)
    route, meta = input_router_service.classify_input_image(image)
    assert route == InputType.UNSUPPORTED
    assert meta["reason"] == "NO_FACE_OR_EYES_DETECTED"
    assert meta["aspect_ratio"] == 3.0


@pytest.mark.parametrize("scene", ["textured_nonface", "diagram_nonface", "single_eye"])
def test_real_router_rejects_negative_inputs_without_measurements(scene):
    """Run the actual routing pipeline; these are not substitutes for the missing werewolf image."""
    if scene == "single_eye":
        image = cv2.imread(str(get_sample_image_path()))
        h, w = image.shape[:2]
        image = image[int(h*.44):int(h*.57), int(w*.20):int(w*.45)].copy()
    elif scene == "textured_nonface":
        image = np.random.default_rng(7).integers(50, 200, (400, 900, 3), dtype=np.uint8)
    else:
        image = np.full((400, 900, 3), 100, np.uint8)
        for x in range(40, 860, 120):
            cv2.rectangle(image, (x, 70), (x+60, 320), (180, 180, 180), 5)
            cv2.putText(image, "DESIGN", (x, 200), cv2.FONT_HERSHEY_SIMPLEX, .4, (50, 50, 50))
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    response = TestClient(app).post(
        "/api/v1/screening/analyze",
        files={"file": (scene+".png", encoded.tobytes(), "image/png")},
        data={"image_type": "eye_crop"},
    )
    assert response.status_code == 422, response.text
    body = response.json()
    assert body["error_code"] == "QUALITY_GATE_REJECTED"
    for field in ("measurements", "triage_result", "annotated_overlay_coordinates"):
        assert field not in body
