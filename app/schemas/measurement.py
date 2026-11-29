"""
Định nghĩa cấu trúc dữ liệu MeasurementPayload chuẩn hóa cho Khối Đo lường PtosisCheck.
Khớp 100% với giao ước tại Mục 15 của 04-measurement-specification.md
và Mục 9.1 của 06-system-architecture.md.
Tuyệt đối tuân thủ G4: Phi can thiệp y tế chuyên sâu.
"""

from enum import Enum
from typing import List, Optional, Tuple, Dict, Any, Union
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr
from app.schemas.triage import TriageResult
from app.schemas.quality import PoseAudit


class MeasurementStatusEnum(str, Enum):
    VALID = "VALID"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    INVALID = "INVALID"
    NOT_DETECTABLE = "NOT_DETECTABLE"
    MEASUREMENT_UNAVAILABLE = "MEASUREMENT_UNAVAILABLE"
    INDETERMINATE = "INDETERMINATE"


class ReflexVisibilityEnum(str, Enum):
    VISIBLE = "VISIBLE"
    OCCLUDED_BY_LID = "OCCLUDED_BY_LID"
    NOT_VISIBLE_QUALITY = "NOT_VISIBLE_QUALITY"
    INDETERMINATE = "INDETERMINATE"


class PointCoordinates(BaseModel):
    x: float
    y: float

    model_config = ConfigDict(populate_by_name=True)


class ImageQualityAudit(BaseModel):
    passed: bool
    rejection_reason: Optional[str] = None
    pose: PoseAudit
    sharpness_score: float
    mean_illumination: float
    audit_details: Optional[Dict[str, Any]] = None

    model_config = ConfigDict(populate_by_name=True)


class EyeFloatPair(BaseModel):
    right_eye: float
    left_eye: float

    model_config = ConfigDict(populate_by_name=True)


class ScaleReference(BaseModel):
    method: str = "HVID_WTW_POPULATION_AVERAGE"
    assumed_corneal_diameter_mm: float = 11.71
    hvid_pixels: EyeFloatPair
    scale_factor_mm_per_px: EyeFloatPair

    model_config = ConfigDict(populate_by_name=True)


class SingleEyeMeasurement(BaseModel):
    # Internal precision for triage; never part of the public payload/schema.
    _mrd1_mm_unrounded: Optional[float] = PrivateAttr(default=None)
    mrd1_px: Optional[float] = None
    mrd1_mm: Optional[float] = None
    mrd1_estimated_range: Optional[str] = None
    pfh_px: Optional[float] = None
    pfh_mm: Optional[float] = None
    reference_point_used: str = "CORNEAL_LIGHT_REFLEX"
    reference_coordinates: Optional[PointCoordinates] = None
    eyelid_margin_point: Optional[PointCoordinates] = None
    status: MeasurementStatusEnum = MeasurementStatusEnum.VALID
    confidence_score: float = 1.0
    warning_flags: List[str] = Field(default_factory=list)
    reflex_visibility: ReflexVisibilityEnum = ReflexVisibilityEnum.VISIBLE
    # Các trường mở rộng từ V2 (Optional - tương thích ngược G5)
    glint_aspect_ratio: Optional[float] = None
    pupil_diameter_px: Optional[float] = None
    fallback_type: Optional[str] = None

    model_config = ConfigDict(populate_by_name=True)


class MeasurementsContainer(BaseModel):
    right_eye_od: SingleEyeMeasurement
    left_eye_os: SingleEyeMeasurement

    model_config = ConfigDict(populate_by_name=True)


class BilateralComparison(BaseModel):
    delta_mrd1_mm: Optional[float] = None
    signed_delta_mrd1_mm: Optional[float] = None
    asymmetry_classification: str
    delta_pfh_mm: Optional[float] = None
    delta_brow_px: Optional[float] = None
    eyebrow_height_discrepancy_px: Optional[float] = None

    model_config = ConfigDict(populate_by_name=True)


class EyeAnnotationPoints(BaseModel):
    corneal_reflex: Optional[List[float]] = Field(default=None, description="[x, y] phản quang")
    pupil_center: Optional[List[float]] = Field(default=None, description="[x, y] tâm mống mắt/đồng tử")
    iris_limbus_contour: List[List[float]] = Field(default_factory=list, description="Danh sách các điểm viền mống mắt")
    upper_eyelid_contour: List[List[float]] = Field(default_factory=list, description="Danh sách các điểm bờ mi trên")
    lower_eyelid_contour: Optional[List[List[float]]] = Field(default=None, description="Danh sách các điểm bờ mi dưới")

    model_config = ConfigDict(populate_by_name=True)


class AnnotatedOverlayContainer(BaseModel):
    right_eye: EyeAnnotationPoints
    left_eye: EyeAnnotationPoints

    model_config = ConfigDict(populate_by_name=True)


class MeasurementPayload(BaseModel):
    session_id: str
    timestamp: str
    image_quality_audit: ImageQualityAudit
    scale_reference: ScaleReference
    measurements: MeasurementsContainer
    bilateral_comparison: BilateralComparison
    annotated_overlay_coordinates: AnnotatedOverlayContainer
    triage_result: Optional[TriageResult] = None

    model_config = ConfigDict(populate_by_name=True)
