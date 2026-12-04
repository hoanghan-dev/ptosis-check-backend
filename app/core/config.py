"""
Cấu hình hệ thống và các ngưỡng tham số lâm sàng sàng lọc mi mắt.
Tuân thủ tuyệt đối quy tắc không dùng từ ngữ thuộc danh mục cấm (G4).
"""

from pathlib import Path
from typing import List
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    PROJECT_NAME: str = "PtosisCheck API"
    VERSION: str = "2.0.0"
    API_V1_PREFIX: str = "/api/v1"

    # CORS: chỉ cho phép các frontend origin đã xác định
    CORS_ORIGINS: List[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "https://ptosis-check.remicare.id.vn",
        "https://remicare.id.vn",
    ]

    # Ngưỡng phân tầng sàng lọc mi mắt (Đông Á / Dân số học - Asymmetry-First)
    CRITICAL_SEVERE_MRD1_MM: float = 2.0
    ABSOLUTE_SEVERE_MRD1_MM: float = 2.0
    HIGH_SYMMETRY_DELTA_MAX_MM: float = 0.5
    SYMMETRIC_MIN_MRD1_MM: float = 2.0
    TIER_A_MIN_MRD1_MM: float = 2.5
    TIER_B_MIN_MRD1_MM: float = 2.0
    PHYSIOLOGICAL_ASYMMETRY_MAX_MM: float = 1.5
    BORDERLINE_ASYMMETRY_MAX_MM: float = 2.0
    BROW_ASYMMETRY_THRESHOLD_PX: float = 8.0

    # Ngưỡng cổng chất lượng tư thế và hình ảnh (Chặng 2: Preprocessing)
    MAX_YAW_DEG: float = 10.0
    MAX_PITCH_DEG: float = 10.0
    MAX_ROLL_DEG: float = 5.0
    MIN_EYE_WIDTH_PX: int = 80
    MIN_IRIS_DIAMETER_PX: int = 30
    MIN_BRIGHTNESS: float = 40.0
    MAX_BRIGHTNESS: float = 220.0
    MAX_GLARE_RATIO: float = 0.15
    MIN_EYE_APERTURE_RATIO: float = 0.15
    LAPLACIAN_SHARP_THRESHOLD: float = 50.0
    OCULAR_EDGE_MARGIN_PX: int = 2

    # Ngưỡng chuyên biệt cho chế độ tải ảnh crop hai mắt (Dual-Eye Crop)
    EYE_CROP_MIN_RESOLUTION_PX: int = 150
    EYE_CROP_EDGE_MARGIN_PX: int = 2
    PERIOCULAR_PIPELINE_ENABLED: bool = True
    PERIOCULAR_SHARP_THRESHOLD: float = 20.0
    PERIOCULAR_MAX_ROLL_DEG: float = 7.0
    MIN_PERIOCULAR_CROP_HEIGHT: int = 180
    MIN_PERIOCULAR_CROP_WIDTH: int = 300
    PERIOCULAR_MIN_SCALE_FACTOR: float = 0.015
    PERIOCULAR_MAX_SCALE_FACTOR: float = 0.60

    # Ngưỡng dung lượng tệp tải lên (Chặng 1: Image Input)
    MIN_FILE_SIZE_FULLFACE_BYTES: int = 50 * 1024  # 50 KB
    MIN_FILE_SIZE_EYE_CROP_BYTES: int = 10 * 1024  # 10 KB
    MAX_FILE_SIZE_BYTES: int = 15 * 1024 * 1024  # 15 MB

    # Cấu hình tự động định hướng ảnh (EXIF & 4-Direction Auto-Orientation)
    AUTO_ORIENTATION_ENABLED: bool = True
    MAX_ORIENTATION_PROBE_ROLL_DEG: float = 15.0

    # Thước đo giải phẫu quy chuẩn & kiểm định mống mắt (Chặng 4 & 5)
    ASSUMED_CORNEAL_DIAMETER_MM: float = 11.71
    NOMINAL_TOLERANCE_MM: float = 0.5
    IRIS_MIN_AXIS_RATIO: float = 0.85
    IRIS_MAX_BILATERAL_DIFF_RATIO: float = 0.15

    # Tham số xác thực phản quang Purkinje I & đồng tử học sâu (Chặng 3)
    PURKINJE_MIN_INTENSITY: int = 230
    REFLEX_MIN_PEAK_INTENSITY: float = 180.0
    PURKINJE_NORMAL_CONFIDENCE: float = 1.0
    REFLEX_MAX_ASPECT_RATIO: float = 2.8
    REFLEX_MAX_AREA_PX: int = 60
    REFLEX_MAX_AREA_IRIS_RATIO: float = 0.05
    REFLEX_CLUSTER_DISTANCE_PX: float = 8.0
    REFLEX_CLUSTER_DISTANCE_IRIS_RATIO: float = 0.20
    REFLEX_CLUSTER_SCORE_GAP: float = 3.0
    REFLEX_MAX_IRIS_OFFSET_RATIO: float = 0.55
    PUPIL_MAX_OFFSET_FROM_IRIS: float = 0.25

    # Số điểm nội suy đường cong bờ mi mượt cho Frontend Canvas (G5)
    EYELID_DENSE_CURVE_POINTS: int = 30

    # Ngưỡng độ tin cậy đo lường (Chặng 5: Confidence & Validation)
    CONFIDENCE_VALID_THRESHOLD: float = 0.70
    CONFIDENCE_LOW_THRESHOLD: float = 0.50

    # Quản lý trọng số mô hình học sâu và vòng đời khởi chạy
    WEIGHTS_DIR: Path = Path(__file__).resolve().parent.parent / "models" / "weights"
    IRIS_WEIGHTS_FILENAME: str = "iris_convnextv2_v2.pt"
    EYELID_WEIGHTS_FILENAME: str = "eyelid_convnextv2_v2.pt"
    TORCH_DEVICE: str = "cpu"
    ALLOW_RESEARCH_WEIGHTS: bool = True
    WARMUP_MODELS_ON_STARTUP: bool = True

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=True,
        extra="ignore",
    )


settings = Settings()
