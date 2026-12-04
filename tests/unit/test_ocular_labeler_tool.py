"""
Kiểm thử đơn vị và tích hợp cho công cụ lọc dữ liệu, sinh pre-annotation
và máy chủ gán nhãn Web Local (`tools/ocular_labeler/`).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import shutil
import sys

import cv2
from fastapi.testclient import TestClient
import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

pytest.importorskip("tools.ocular_labeler.geometry_spline")
from tools.ocular_labeler import server as labeler_server  # noqa: E402
from tools.ocular_labeler.curate_and_preannotate import curate_and_generate_preannotations  # noqa: E402
from tools.ocular_labeler.geometry_spline import (  # noqa: E402
    compute_derived_eye_geometry,
    evaluate_eyelid_pchip,
    validate_item_geometry,
)


def test_pchip_spline_monotonicity_closure_and_qa_rules():
    """Xác minh nội suy PCHIP 64 điểm khép kín tại 2 khóe mắt và phát hiện đúng lỗi QA."""
    cl = [100.0, 150.0]
    cr = [180.0, 152.0]
    # Cố tình truyền 2 điểm trùng X để kiểm tra chốt chống lỗi trùng tọa độ X
    ctrl = [[120.0, 138.0], [120.0, 136.0], [140.0, 130.0], [160.0, 137.0]]
    dense = evaluate_eyelid_pchip(cl, ctrl, cr, num_points=64)

    assert len(dense) == 64
    assert dense[0] == cl
    assert dense[-1] == cr
    xs = [p[0] for p in dense]
    assert all(xs[i] <= xs[i + 1] for i in range(len(xs) - 1))

    # Dựng 2 mắt hợp lệ rồi kiểm tra các trường hợp vi phạm QA
    good_od = compute_derived_eye_geometry({
        "seed_bbox": [80, 100, 200, 190],
        "iris_ellipse": {"cx": 140.0, "cy": 145.0, "rx": 22.0, "ry": 22.0, "lock_circle": True},
        "eyelid_ctrl": {
            "canthus_left": [100.0, 150.0],
            "canthus_right": [180.0, 150.0],
            "upper_ctrl_pts": [[120.0, 132.0], [140.0, 128.0], [160.0, 133.0]],
            "lower_ctrl_pts": [[120.0, 158.0], [140.0, 160.0], [160.0, 157.0]],
        },
    })
    good_os = compute_derived_eye_geometry({
        "seed_bbox": [380, 100, 500, 190],
        "iris_ellipse": {"cx": 440.0, "cy": 145.0, "rx": 22.0, "ry": 22.0, "lock_circle": True},
        "eyelid_ctrl": {
            "canthus_left": [400.0, 150.0],
            "canthus_right": [480.0, 150.0],
            "upper_ctrl_pts": [[420.0, 132.0], [440.0, 128.0], [460.0, 133.0]],
            "lower_ctrl_pts": [[420.0, 158.0], [440.0, 160.0], [460.0, 157.0]],
        },
    })
    assert validate_item_geometry(good_od, good_os, 650, 280) == []

    # 1) Bờ mi trên cắt xuống dưới bờ mi dưới -> error EYELID_CROSSOVER
    crossed_od = copy.deepcopy(good_od)
    crossed_od["eyelid_ctrl"]["upper_ctrl_pts"][1][1] = 175.0
    crossed_od = compute_derived_eye_geometry(crossed_od)
    codes = {w["code"]: w["severity"] for w in validate_item_geometry(crossed_od, good_os, 650, 280)}
    assert codes.get("EYELID_CROSSOVER") == "error"

    # 2) Bán kính mống mắt < 5 px -> error IRIS_RADIUS_INVALID
    tiny_od = copy.deepcopy(good_od)
    tiny_od["iris_ellipse"]["rx"] = 3.0
    tiny_od = compute_derived_eye_geometry(tiny_od)
    codes = {w["code"]: w["severity"] for w in validate_item_geometry(tiny_od, good_os, 650, 280)}
    assert codes.get("IRIS_RADIUS_INVALID") == "error"

    # 3) HVID hai mắt lệch > 12% -> warning HVID_BILATERAL_DIFF_HIGH
    diff_os = copy.deepcopy(good_os)
    diff_os["iris_ellipse"]["rx"] = 28.0
    diff_os = compute_derived_eye_geometry(diff_os)
    codes = {w["code"]: w["severity"] for w in validate_item_geometry(good_od, diff_os, 650, 280)}
    assert codes.get("HVID_BILATERAL_DIFF_HIGH") == "warning"


def test_real_curated_dataset_and_preannotations_integrity():
    """Xác nhận trạng thái sạch của 109 ảnh người Đông Á/ĐNÁ (0_cfd..108_cfd) và đủ 218 mắt."""
    ds_dir = REPO_ROOT / "docs" / "datasets"
    if not ds_dir.exists():
        pytest.skip("Dataset directory outside backend repo")
    ann_dir = ds_dir / "annotations"

    assert not (REPO_ROOT / "docs" / "cfd_output_images").exists()

    jpgs = list(ds_dir.glob("*.jpg"))
    assert len(jpgs) == 109
    assert {p.name for p in jpgs} == {f"{i}_cfd.jpg" for i in range(109)}

    report = json.loads((ann_dir / "curation_report.json").read_text(encoding="utf-8"))
    assert report["excluded_count"] == 66
    assert report["qualified_count"] == 109
    assert all(entry["action"] == "DELETED" for entry in report["excluded_images"])

    manifest = json.loads((ann_dir / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["total"] == 109
    assert manifest["counts_by_split"] == {"train": 76, "val": 16, "test": 17}
    assert manifest["calibration_total"] == 10
    assert manifest["calibration_verified"] == 10

    item_jsons = list((ann_dir / "items").glob("*.json"))
    assert len(item_jsons) == 109

    for row in manifest["items"]:
        item_path = ann_dir / "items" / f"{row['image_id']}.json"
        assert item_path.exists()
        doc = json.loads(item_path.read_text(encoding="utf-8"))
        assert doc["status"] in {"pre_annotated", "verified", "flagged"}
        if row["image_id"] in {f"{k}_cfd" for k in range(1, 11)}:
            assert doc["status"] == "verified"
        for side in ("OD", "OS"):
            assert len(doc[side]["derived"]["upper_dense_64"]) == 64
            assert len(doc[side]["derived"]["lower_dense_64"]) == 64
            assert doc[side]["derived"]["iris_extrema"]["hvid_px"] > 0


def test_isolated_curation_idempotency_and_labeler_api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Kiểm thử toàn trình tạo nhãn nháp, lọc nhân khẩu học, API gán nhãn, khóa QA 422 và bảo toàn verified."""
    real_ds = REPO_ROOT / "docs" / "datasets"
    if not real_ds.exists():
        pytest.skip("Dataset directory outside backend repo")
    tmp_ds = tmp_path / "datasets"
    tmp_ann = tmp_ds / "annotations"
    tmp_ds.mkdir(parents=True)

    shutil.copy(real_ds / "1_cfd.jpg", tmp_ds / "1_cfd.jpg")
    shutil.copy(real_ds / "2_cfd.jpg", tmp_ds / "2_cfd.jpg")
    # Mẫu ngoài nhóm Đông Á/ĐNÁ (120_cfd.jpg = Black) phải bị lọc bỏ theo scope east_se_asian
    shutil.copy(real_ds / "1_cfd.jpg", tmp_ds / "120_cfd.jpg")

    tiny_img = np.full((100, 240, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", tiny_img)
    assert ok
    (tmp_ds / "999_celeb_crop_celeb.jpg").write_bytes(buf.tobytes())

    report = curate_and_generate_preannotations(
        tmp_ds,
        tmp_ann,
        delete_rejected=True,
        seed=42,
        demographic_scope="east_se_asian",
    )
    assert report["qualified_count"] == 2
    assert report["excluded_count"] == 2
    assert not (tmp_ds / "120_cfd.jpg").exists()
    assert not (tmp_ds / "999_celeb_crop_celeb.jpg").exists()

    monkeypatch.setattr(labeler_server, "DATASET_DIR", tmp_ds)
    monkeypatch.setattr(labeler_server, "ANNOTATIONS_DIR", tmp_ann)
    client = TestClient(labeler_server.app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "Ocular Web Labeler" in r_home.text

    r_man = client.get("/api/manifest")
    assert r_man.status_code == 200
    assert r_man.json()["total"] == 2

    r_item = client.get("/api/item/1_cfd")
    assert r_item.status_code == 200
    item = r_item.json()

    # Kiểm tra chặn HTTP 422 nếu bờ mi trên cắt xuống dưới bờ mi dưới khi verify
    bad_od = copy.deepcopy(item["OD"])
    bad_od["eyelid_ctrl"]["upper_ctrl_pts"][2][1] = bad_od["eyelid_ctrl"]["lower_ctrl_pts"][2][1] + 25.0
    r_bad = client.put(
        "/api/item/1_cfd",
        json={"status": "verified", "notes": "bad", "OD": bad_od, "OS": item["OS"]},
    )
    assert r_bad.status_code == 422

    # Lưu verified hợp lệ với chỉnh sửa nhẹ
    good_od = copy.deepcopy(item["OD"])
    good_od["iris_ellipse"]["cx"] = round(good_od["iris_ellipse"]["cx"] + 1.5, 2)
    r_ok = client.put(
        "/api/item/1_cfd",
        json={"status": "verified", "notes": "checked ok", "OD": good_od, "OS": item["OS"]},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["status"] == "verified"
    assert r_ok.json()["OD"]["iris_ellipse"]["cx"] == good_od["iris_ellipse"]["cx"]

    # Chạy lại curation không được ghi đè lên bản đã verified
    rerun = curate_and_generate_preannotations(tmp_ds, tmp_ann, delete_rejected=True, seed=42)
    assert rerun["preserved_verified_count"] == 1
    assert json.loads((tmp_ann / "items" / "1_cfd.json").read_text(encoding="utf-8"))["status"] == "verified"

    # Kiểm tra reset về pre_annotation ban đầu
    r_reset = client.post("/api/item/1_cfd/reset", json={"eye": "OD"})
    assert r_reset.status_code == 200
    assert r_reset.json()["status"] == "pre_annotated"
    assert r_reset.json()["OD"]["iris_ellipse"]["cx"] == item["OD"]["iris_ellipse"]["cx"]

    # Kiểm tra xuất QA preview contact sheet
    r_qa = client.post("/api/export-qa-preview", json={"scope": "calibration10"})
    assert r_qa.status_code == 200
    assert Path(r_qa.json()["output_path"]).exists()
