"""
Dịch vụ Đo lường Toán học & Kiểm định Độ tin cậy (Chặng 4 & 5: Geometric Measurement + Confidence & Validation).
Chỉ thực hiện công thức toán học phẳng trên kết quả suy luận của các mô hình Học sâu:
- IrisGeometryResult (từ mạng IrisCoordNet) -> HVID_px, S_iris = 11.71 / HVID_px.
- EyelidSegmentationResult (từ mạng EyelidCurveUNet) -> y_margin, y_lower, PFH_px.
- ReflexModelResult (từ mạng LocalizerFCN) -> P_ref = (x_ref, y_ref).
- MRD1_px = y_ref - y_margin, MRD1_mm = MRD1_px * S_iris.
- So sánh bất đối xứng hai bên (delta_MRD1, signed_delta_MRD1, delta_PFH, delta_brow_px).
- Kiểm định nhất quán sinh học HVID (kèm hiệu chuẩn đối bên cho ca sa trễ một bên khi đầu thẳng) và điểm tin cậy tổng hợp.

Tuân thủ tuyệt đối G2 (In-Memory Zero-Retention) và G4 (Non-Diagnostic Safety).
"""

import math
from typing import Any, List, Optional, Tuple
import numpy as np

from app.core.config import settings
from app.ml.eyelid_infer import EyelidSegmentationResult
from app.ml.iris_infer import IrisGeometryResult
from app.ml.reflex_infer import ReflexDetectionStatus, ReflexModelResult
from app.schemas.measurement import (
    BilateralComparison,
    MeasurementStatusEnum,
    MeasurementsContainer,
    PointCoordinates,
    ReflexVisibilityEnum,
    SingleEyeMeasurement,
)

PHYSIOLOGICAL_MRD1_MAX_MM: float = 6.8
PHYSIOLOGICAL_MRD1_MIN_MM: float = 0.0
MIN_ACCEPTABLE_IRIS_AXIS_RATIO: float = 0.65


def _calculate_single_eye_confidence(
    sharpness_score: Optional[float],
    c_bo_mi: float,
    c_phan_quang: float,
    is_hvid_consistent: bool,
    hvid_asymmetry_ratio: float,
    is_iris_circular: bool = True,
) -> float:
    """
    Tính điểm tin cậy tổng hợp:
    C_MRD1 = 0.25 * Q_anh + 0.35 * C_bo_mi + 0.25 * C_phan_quang + 0.15 * G_nhat_quan
    """
    if not all(math.isfinite(float(v)) for v in (c_bo_mi, c_phan_quang, hvid_asymmetry_ratio)):
        return 0.0

    sharp = sharpness_score if sharpness_score is not None else 100.0
    if not math.isfinite(float(sharp)):
        return 0.0
    q_anh = float(np.clip(sharp / 100.0, 0.50, 1.0))

    if is_hvid_consistent and is_iris_circular:
        g_nhat_quan = 1.0
    elif is_hvid_consistent:
        g_nhat_quan = 0.80
    else:
        g_nhat_quan = float(np.clip(1.0 - hvid_asymmetry_ratio * 4.0, 0.40, 0.90))

    composite_score = (
        0.25 * q_anh
        + 0.35 * c_bo_mi
        + 0.25 * c_phan_quang
        + 0.15 * g_nhat_quan
    )
    return round(float(np.clip(composite_score, 0.0, 1.0)), 2)


def _determine_measurement_status(confidence_score: float) -> MeasurementStatusEnum:
    if confidence_score >= settings.CONFIDENCE_VALID_THRESHOLD:
        return MeasurementStatusEnum.VALID
    if confidence_score >= settings.CONFIDENCE_LOW_THRESHOLD:
        return MeasurementStatusEnum.LOW_CONFIDENCE
    return MeasurementStatusEnum.INVALID


def _unavailable_response(reason: str) -> Tuple[MeasurementsContainer, BilateralComparison]:
    def _empty_eye() -> SingleEyeMeasurement:
        return SingleEyeMeasurement(
            reference_point_used="NONE",
            status=MeasurementStatusEnum.MEASUREMENT_UNAVAILABLE,
            confidence_score=0.0,
            warning_flags=[reason],
            reflex_visibility=ReflexVisibilityEnum.INDETERMINATE,
        )

    return (
        MeasurementsContainer(right_eye_od=_empty_eye(), left_eye_os=_empty_eye()),
        BilateralComparison(asymmetry_classification="UNKNOWN"),
    )


def _compute_single_eye_metrics(
    raw_mrd1_px: float,
    scale_mm_per_px: float,
    x_ref: float,
    y_ref: float,
    x_margin: float,
    y_margin: float,
    y_lower: float,
    pfh_px: float,
    sharpness_score: Optional[float],
    iris_res: IrisGeometryResult,
    margin_res: EyelidSegmentationResult,
    reflex_res: ReflexModelResult,
    is_hvid_consistent: bool,
    hvid_asymmetry_ratio: float,
    extra_flags: List[str],
) -> Tuple[SingleEyeMeasurement, float]:
    tol = settings.NOMINAL_TOLERANCE_MM
    flags = list(
        dict.fromkeys(extra_flags + iris_res.warning_flags + reflex_res.warning_flags + margin_res.warning_flags)
    )
    pfh_mm = pfh_px * scale_mm_per_px

    if raw_mrd1_px < 0.0:
        is_anatomical_droop = (
            raw_mrd1_px * scale_mm_per_px >= -2.5 and y_margin <= y_lower + 2.0
        )
        if is_anatomical_droop:
            if "ANATOMICAL_NEGATIVE_SUSPECTED" not in flags:
                flags.append("ANATOMICAL_NEGATIVE_SUSPECTED")
            mrd1_px: Optional[float] = 0.0
            mrd1_mm: Optional[float] = 0.0
            range_str: Optional[str] = "0.0 - 0.5 mm"
            conf = 0.85
            status = MeasurementStatusEnum.VALID
            ref_coords: Optional[PointCoordinates] = PointCoordinates(x=x_ref, y=y_ref)
            reflex_vis = reflex_res.reflex_visibility
        else:
            mrd1_px = None
            mrd1_mm = None
            range_str = None
            status = MeasurementStatusEnum.MEASUREMENT_UNAVAILABLE
            conf = 0.0
            ref_coords = None
            reflex_vis = ReflexVisibilityEnum.INDETERMINATE
            if "MEASUREMENT_GEOMETRY_INCONSISTENT" not in flags:
                flags.append("MEASUREMENT_GEOMETRY_INCONSISTENT")
    else:
        mrd1_px = round(raw_mrd1_px, 2)
        mrd1_mm = round(raw_mrd1_px * scale_mm_per_px, 2)
        range_str = f"{mrd1_mm - tol:.1f} - {mrd1_mm + tol:.1f} mm"
        conf = _calculate_single_eye_confidence(
            sharpness_score=sharpness_score,
            c_bo_mi=margin_res.confidence_score,
            c_phan_quang=reflex_res.confidence_score,
            is_hvid_consistent=is_hvid_consistent,
            hvid_asymmetry_ratio=hvid_asymmetry_ratio,
            is_iris_circular=iris_res.is_circular,
        )
        status = _determine_measurement_status(conf)
        ref_coords = PointCoordinates(x=x_ref, y=y_ref)
        reflex_vis = reflex_res.reflex_visibility

    if mrd1_mm is not None and (mrd1_mm > PHYSIOLOGICAL_MRD1_MAX_MM or mrd1_mm < PHYSIOLOGICAL_MRD1_MIN_MM):
        if "PHYSIOLOGICAL_LIMIT_EXCEEDED_MRD1" not in flags:
            flags.append("PHYSIOLOGICAL_LIMIT_EXCEEDED_MRD1")
        conf = min(conf, 0.49)
        status = MeasurementStatusEnum.LOW_CONFIDENCE

    if y_ref > y_lower:
        if "REFLEX_BELOW_LOWER_MARGIN" not in flags:
            flags.append("REFLEX_BELOW_LOWER_MARGIN")
        conf = min(conf, 0.40)
        status = MeasurementStatusEnum.LOW_CONFIDENCE

    if status == MeasurementStatusEnum.LOW_CONFIDENCE and "LOW_MEASUREMENT_CONFIDENCE" not in flags:
        flags.append("LOW_MEASUREMENT_CONFIDENCE")

    single = SingleEyeMeasurement(
        mrd1_px=mrd1_px,
        mrd1_mm=mrd1_mm,
        mrd1_estimated_range=range_str,
        pfh_px=round(pfh_px, 2),
        pfh_mm=round(pfh_mm, 2),
        reference_point_used=reflex_res.reference_point_used,
        reference_coordinates=ref_coords,
        eyelid_margin_point=PointCoordinates(x=x_margin, y=round(y_margin, 2)),
        status=status,
        confidence_score=conf,
        warning_flags=flags,
        reflex_visibility=reflex_vis,
        glint_aspect_ratio=reflex_res.glint_aspect_ratio,
        pupil_diameter_px=None,
        fallback_type=reflex_res.fallback_type,
    )

    if single.status == MeasurementStatusEnum.VALID and single.mrd1_mm is not None:
        single._mrd1_mm_unrounded = raw_mrd1_px * scale_mm_per_px
    else:
        single.mrd1_px = None
        single.mrd1_mm = None
        single.mrd1_estimated_range = None
        single.reference_coordinates = None

    return single, pfh_mm


def compute_measurements(
    iris_od: Optional[IrisGeometryResult] = None,
    iris_os: Optional[IrisGeometryResult] = None,
    reflex_od: Optional[ReflexModelResult] = None,
    reflex_os: Optional[ReflexModelResult] = None,
    margin_od: Optional[EyelidSegmentationResult] = None,
    margin_os: Optional[EyelidSegmentationResult] = None,
    sharpness_score: Optional[float] = None,
    eyebrow_od: Optional[List[Tuple[float, float]]] = None,
    eyebrow_os: Optional[List[Tuple[float, float]]] = None,
    head_roll_deg: float = 0.0,
    max_roll_for_contralateral_deg: Optional[float] = None,
) -> Tuple[MeasurementsContainer, BilateralComparison]:
    """
    Tính toán MRD1, PFH, độ bất đối xứng hai bên và kiểm định chất lượng đo lường
    từ kết quả của chuỗi mô hình Học sâu (IrisCoordNet + EyelidCurveUNet + LocalizerFCN).
    """
    if iris_od is None or iris_os is None or margin_od is None or margin_os is None:
        return _unavailable_response("INSUFFICIENT_ANATOMICAL_EVIDENCE")

    if not iris_od.has_detected_landmarks or not iris_os.has_detected_landmarks:
        return _unavailable_response("INSUFFICIENT_ANATOMICAL_EVIDENCE")

    if any(not getattr(m, "is_valid", True) for m in (margin_od, margin_os)):
        return _unavailable_response("EYELID_MARGIN_UNAVAILABLE")

    for reflex in (reflex_od, reflex_os):
        if (
            not isinstance(reflex, ReflexModelResult)
            or reflex.reference_point_used != "CORNEAL_LIGHT_REFLEX"
            or reflex.has_fallback
            or reflex.status != ReflexDetectionStatus.SUCCESS
            or reflex.reflex_visibility != ReflexVisibilityEnum.VISIBLE
            or reflex.reference_point is None
        ):
            return _unavailable_response("REFLEX_UNDETERMINED")
        if not all(math.isfinite(float(v)) for v in (*reflex.reference_point, reflex.confidence_score)):
            return _unavailable_response("NONFINITE_MEASUREMENT_INPUT")

    if not all(
        all(math.isfinite(float(v)) for v in (*m.margin_point, *m.lower_margin_point))
        for m in (margin_od, margin_os)
    ):
        return _unavailable_response("NONFINITE_MEASUREMENT_INPUT")

    diameters = (iris_od.hvid_px, iris_os.hvid_px)
    if not all(math.isfinite(float(d)) and d > 0.0 for d in diameters):
        return _unavailable_response("UNRELIABLE_SCALE_GEOMETRY")

    if min(iris_od.axis_ratio, iris_os.axis_ratio) < 0.50 or max(
        iris_od.axis_ratio, iris_os.axis_ratio
    ) < MIN_ACCEPTABLE_IRIS_AXIS_RATIO:
        return _unavailable_response("UNRELIABLE_SCALE_GEOMETRY")

    scale_od = float(iris_od.scale_factor_mm_per_px)
    scale_os = float(iris_os.scale_factor_mm_per_px)
    if not all(math.isfinite(s) and s > 0.0 for s in (scale_od, scale_os)):
        return _unavailable_response("INVALID_SCALE_CALIBRATION")

    # Kiểm tra nhất quán sinh học HVID hai mắt (|HVID_OD - HVID_OS| / max <= 15%) và tỷ lệ trục
    max_hvid = max(iris_od.hvid_px, iris_os.hvid_px, 1e-6)
    hvid_asymmetry_ratio = abs(iris_od.hvid_px - iris_os.hvid_px) / max_hvid
    is_hvid_consistent = (
        hvid_asymmetry_ratio <= settings.IRIS_MAX_BILATERAL_DIFF_RATIO
        and min(iris_od.axis_ratio, iris_os.axis_ratio) >= MIN_ACCEPTABLE_IRIS_AXIS_RATIO
    )
    scale_flags: List[str] = []

    if not is_hvid_consistent:
        # Hiệu chuẩn thang đo đối bên có kiểm soát khi 1 mắt bị mi trên sa trễ che lấp một phần rìa ngang mống mắt
        roll_limit = (
            max_roll_for_contralateral_deg
            if max_roll_for_contralateral_deg is not None
            else settings.PERIOCULAR_MAX_ROLL_DEG
        )
        min_s = settings.PERIOCULAR_MIN_SCALE_FACTOR
        max_s = settings.PERIOCULAR_MAX_SCALE_FACTOR
        ap_od = margin_od.pfh_px / max(iris_od.hvid_px, 1.0)
        ap_os = margin_os.pfh_px / max(iris_os.hvid_px, 1.0)

        if abs(head_roll_deg) <= roll_limit and math.isfinite(head_roll_deg):
            if (
                iris_od.hvid_px > iris_os.hvid_px
                and ap_od >= settings.MIN_EYE_APERTURE_RATIO
                and iris_od.axis_ratio >= 0.78
                and min_s <= scale_od <= max_s
            ):
                scale_os = scale_od
                is_hvid_consistent = True
                scale_flags.append("CONTRALATERAL_SCALE_APPLIED")
            elif (
                iris_os.hvid_px > iris_od.hvid_px
                and ap_os >= settings.MIN_EYE_APERTURE_RATIO
                and iris_os.axis_ratio >= 0.78
                and min_s <= scale_os <= max_s
            ):
                scale_od = scale_os
                is_hvid_consistent = True
                scale_flags.append("CONTRALATERAL_SCALE_APPLIED")

    if not is_hvid_consistent:
        return _unavailable_response("UNRELIABLE_SCALE_GEOMETRY")

    if not (
        settings.PERIOCULAR_MIN_SCALE_FACTOR <= scale_od <= settings.PERIOCULAR_MAX_SCALE_FACTOR
        and settings.PERIOCULAR_MIN_SCALE_FACTOR <= scale_os <= settings.PERIOCULAR_MAX_SCALE_FACTOR
    ):
        scale_flags.append("SCALE_FACTOR_OUTSIDE_EXPECTED_RANGE")

    assert reflex_od is not None and reflex_od.reference_point is not None
    assert reflex_os is not None and reflex_os.reference_point is not None

    x_ref_od, y_ref_od = reflex_od.reference_point
    x_margin_od, y_margin_od = margin_od.margin_point
    y_lower_od = margin_od.lower_margin_point[1]
    raw_mrd1_px_od = y_ref_od - y_margin_od

    single_od, pfh_mm_od = _compute_single_eye_metrics(
        raw_mrd1_px=raw_mrd1_px_od,
        scale_mm_per_px=scale_od,
        x_ref=x_ref_od,
        y_ref=y_ref_od,
        x_margin=x_margin_od,
        y_margin=y_margin_od,
        y_lower=y_lower_od,
        pfh_px=margin_od.pfh_px,
        sharpness_score=sharpness_score,
        iris_res=iris_od,
        margin_res=margin_od,
        reflex_res=reflex_od,
        is_hvid_consistent=is_hvid_consistent,
        hvid_asymmetry_ratio=hvid_asymmetry_ratio,
        extra_flags=scale_flags,
    )

    x_ref_os, y_ref_os = reflex_os.reference_point
    x_margin_os, y_margin_os = margin_os.margin_point
    y_lower_os = margin_os.lower_margin_point[1]
    raw_mrd1_px_os = y_ref_os - y_margin_os

    single_os, pfh_mm_os = _compute_single_eye_metrics(
        raw_mrd1_px=raw_mrd1_px_os,
        scale_mm_per_px=scale_os,
        x_ref=x_ref_os,
        y_ref=y_ref_os,
        x_margin=x_margin_os,
        y_margin=y_margin_os,
        y_lower=y_lower_os,
        pfh_px=margin_os.pfh_px,
        sharpness_score=sharpness_score,
        iris_res=iris_os,
        margin_res=margin_os,
        reflex_res=reflex_os,
        is_hvid_consistent=is_hvid_consistent,
        hvid_asymmetry_ratio=hvid_asymmetry_ratio,
        extra_flags=scale_flags,
    )

    measurements_container = MeasurementsContainer(
        right_eye_od=single_od,
        left_eye_os=single_os,
    )

    if single_od._mrd1_mm_unrounded is not None and single_os._mrd1_mm_unrounded is not None:
        raw_delta = abs(single_os._mrd1_mm_unrounded - single_od._mrd1_mm_unrounded)
        delta_mrd1_mm: Optional[float] = round(raw_delta, 2)
        signed_delta_mrd1_mm: Optional[float] = round(
            single_os._mrd1_mm_unrounded - single_od._mrd1_mm_unrounded, 2
        )
        if raw_delta < settings.PHYSIOLOGICAL_ASYMMETRY_MAX_MM:
            asymmetry_classification = "PHYSIOLOGICAL_SYMMETRY"
        elif raw_delta < settings.BORDERLINE_ASYMMETRY_MAX_MM:
            asymmetry_classification = "BORDERLINE_ASYMMETRY"
        else:
            asymmetry_classification = "SIGNIFICANT_ASYMMETRY"
    else:
        delta_mrd1_mm = None
        signed_delta_mrd1_mm = None
        asymmetry_classification = "UNKNOWN"

    delta_pfh_mm = abs(pfh_mm_os - pfh_mm_od)

    if eyebrow_od and eyebrow_os and len(eyebrow_od) > 2 and len(eyebrow_os) > 2:
        brow_height_od = y_ref_od - eyebrow_od[2][1]
        brow_height_os = y_ref_os - eyebrow_os[2][1]
        delta_brow_px: Optional[float] = round(abs(brow_height_os - brow_height_od), 2)
    else:
        delta_brow_px = None

    bilateral_comparison = BilateralComparison(
        delta_mrd1_mm=delta_mrd1_mm,
        signed_delta_mrd1_mm=signed_delta_mrd1_mm,
        asymmetry_classification=asymmetry_classification,
        delta_pfh_mm=round(delta_pfh_mm, 2),
        delta_brow_px=delta_brow_px,
        eyebrow_height_discrepancy_px=delta_brow_px,
    )

    return measurements_container, bilateral_comparison
