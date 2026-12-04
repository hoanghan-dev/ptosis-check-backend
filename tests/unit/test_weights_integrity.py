"""
Kiểm thử tính toàn vẹn và hợp thức của các tệp trọng số mô hình học sâu (Phase 1).
Tuân thủ tuyệt đối quy tắc không dùng từ ngữ thuộc danh mục cấm (G4).
"""

import hashlib
from pathlib import Path
import pytest
import torch

from app.core.config import settings

# Bảng mã băm SHA256 và kích thước chuẩn đã kiểm toán của 5 mô hình học sâu đang sử dụng
EXPECTED_CHECKPOINTS = {
    "reflex_localizer.pt": {
        "size_bytes": 483103,
        "sha256": "cbcd29ef7065dfc28be3f09cca399395db2087bb1f87a51413719128748a4f44",
        "description": "Mô hình định vị phản xạ giác mạc Purkinje I và tâm đồng tử sơ bộ",
    },
    "pupil_direct.pt": {
        "size_bytes": 1460519,
        "sha256": "b275bd844a5ad0638898b1d7e38fa497029de8776964504229019e4a2db312d7",
        "description": "Mô hình định vị tâm đồng tử dự phòng với hàm tiên nghiệm mống mắt mềm",
    },
    "eye_crop_seed.pt": {
        "size_bytes": 496513,
        "sha256": "cc1e9558be005b809b0d5ee79644a56bfe6d8342d251e748d32230b6530d9941",
        "description": "Mô hình hỗ trợ cắt và chuẩn hóa hộp bao ROI mắt độc lập",
    },
    "iris_convnextv2_v2.pt": {
        "size_bytes": 7299267,
        "sha256": "a3c54658d870ee7f1eb7f92c39e925976074ed984293102a692b0e4c5dd25bcb",
        "description": "Mô hình ConvNeXtV2-Atto 256x256 v2.0.0 định vị 4 cực mống mắt và HVID (Dev_v2 717 verified)",
    },
    "eyelid_convnextv2_v2.pt": {
        "size_bytes": 8415491,
        "sha256": "82598b8f90d5769db8fad128e7972160b8a44d39d6ac766422eae61d46e5033e",
        "description": "Mô hình lai ConvNeXtV2-Atto + SCSE U-Net 256x256 v2.0.0 phân đoạn khe và bờ mi (Dev_v2 717 verified)",
    },
}

BACKUP_V1_CHECKPOINTS = {
    "backup_v1/iris_convnextv2.pt": {
        "size_bytes": 7298046,
        "sha256": "112f3e3e6ab9eb8640a90ba993ac29d06264a3cfa80a0e66fb700b041c8cee36",
    },
    "backup_v1/eyelid_convnextv2.pt": {
        "size_bytes": 8414122,
        "sha256": "17543881caaec539f80bbf13683ec481a6db5c61a6c37467123cccbd9292fedc",
    },
}

V2_PROMOTED_CHECKPOINTS = ("iris_convnextv2_v2.pt", "eyelid_convnextv2_v2.pt")


def test_weights_directory_configuration():
    """Xác thực thư mục quản lý trọng số được cấu hình chính xác và tồn tại."""
    assert isinstance(settings.WEIGHTS_DIR, Path)
    assert settings.WEIGHTS_DIR.exists(), f"Thư mục trọng số không tồn tại: {settings.WEIGHTS_DIR}"
    assert settings.WEIGHTS_DIR.is_dir(), f"Đường dẫn không phải thư mục: {settings.WEIGHTS_DIR}"
    assert settings.TORCH_DEVICE == "cpu", f"Thiết bị tính toán mặc định phải là CPU: {settings.TORCH_DEVICE}"


@pytest.mark.parametrize("filename,meta", EXPECTED_CHECKPOINTS.items())
def test_checkpoint_file_existence_and_size(filename: str, meta: dict):
    """Xác thực từng tệp trọng số tồn tại với kích thước khớp tuyệt đối."""
    file_path = settings.WEIGHTS_DIR / filename
    assert file_path.exists(), f"Thiếu tệp trọng số: {filename}"
    assert file_path.is_file(), f"Đường dẫn không phải là tệp: {filename}"
    actual_size = file_path.stat().st_size
    assert actual_size == meta["size_bytes"], (
        f"Kích thước tệp {filename} không khớp: mong đợi {meta['size_bytes']}, thực tế {actual_size}"
    )


@pytest.mark.parametrize("filename,meta", EXPECTED_CHECKPOINTS.items())
def test_checkpoint_sha256_integrity(filename: str, meta: dict):
    """Xác thực mã SHA256 từng tệp trọng số khớp chuẩn xác với giá trị kiểm toán."""
    file_path = settings.WEIGHTS_DIR / filename
    with open(file_path, "rb") as f:
        actual_hash = hashlib.sha256(f.read()).hexdigest()
    assert actual_hash == meta["sha256"], (
        f"Mã SHA256 của {filename} không hợp lệ! Mong đợi: {meta['sha256']}, Thực tế: {actual_hash}"
    )


@pytest.mark.parametrize("filename", list(EXPECTED_CHECKPOINTS.keys()))
def test_checkpoint_pytorch_loadable_on_cpu(filename: str):
    """Xác thực PyTorch nạp được từng tệp checkpoint trên CPU mà không bị lỗi cấu trúc."""
    file_path = settings.WEIGHTS_DIR / filename
    checkpoint = torch.load(file_path, map_location=settings.TORCH_DEVICE, weights_only=False)
    assert isinstance(checkpoint, dict), f"Nội dung {filename} không phải là từ điển checkpoint"
    assert "state_dict" in checkpoint, f"Checkpoint {filename} không chứa trường 'state_dict'"
    state_dict = checkpoint["state_dict"]
    assert len(state_dict) > 0, f"Trọng số state_dict trong {filename} rỗng"


@pytest.mark.parametrize("rel_path,meta", BACKUP_V1_CHECKPOINTS.items())
def test_v1_backup_archive_existence_and_size(rel_path: str, meta: dict):
    """Xác thực trọng số v1 đã được sao lưu an toàn trong backup_v1/."""
    if not (settings.WEIGHTS_DIR / "backup_v1").exists():
        pytest.skip("Bản sao lưu cục bộ backup_v1/ được bỏ qua trên môi trường CI.")
    file_path = settings.WEIGHTS_DIR / rel_path
    assert file_path.exists(), f"Thiếu bản sao lưu v1: {file_path}"
    assert file_path.stat().st_size == meta["size_bytes"]


@pytest.mark.parametrize("rel_path,meta", BACKUP_V1_CHECKPOINTS.items())
def test_v1_backup_archive_sha256_integrity(rel_path: str, meta: dict):
    """Xác thực SHA-256 của bản sao lưu trọng số v1 nguyên vẹn."""
    if not (settings.WEIGHTS_DIR / "backup_v1").exists():
        pytest.skip("Bản sao lưu cục bộ backup_v1/ được bỏ qua trên môi trường CI.")
    file_path = settings.WEIGHTS_DIR / rel_path
    actual_hash = hashlib.sha256(file_path.read_bytes()).hexdigest()
    assert actual_hash == meta["sha256"]


@pytest.mark.parametrize("filename", V2_PROMOTED_CHECKPOINTS)
def test_v2_checkpoint_metadata_and_release_flags(filename: str):
    """Xác thực metadata phiên bản 2.0.0 và các cờ phát hành trên bộ đôi trọng số v2."""
    file_path = settings.WEIGHTS_DIR / filename
    checkpoint = torch.load(file_path, map_location=settings.TORCH_DEVICE, weights_only=False)
    assert checkpoint.get("version") == "2.0.0"
    assert checkpoint.get("trained_dataset") == "Dev_v2_MultiEthnic_717_HumanVerified"
    assert checkpoint.get("warm_start") is False
    assert checkpoint.get("research_only") is False
    assert checkpoint.get("proposal_only") is False
