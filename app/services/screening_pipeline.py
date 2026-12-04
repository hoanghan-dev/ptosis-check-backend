"""
Đường ống Điều phối Sàng lọc Hình thái Mi mắt 7 Chặng (Deep Learning-Centric Pipeline):
Image Input -> Preprocessing -> Deep Learning Inference -> Geometric Measurement
-> Confidence & Validation -> Clinical Decision -> API Response.

Tuân thủ G1: Backend chịu trách nhiệm 100% logic đo đạc.
Tuân thủ G2: Xử lý hoàn toàn trong RAM (In-Memory Zero-Retention).
Tuân thủ G3: Đánh giá song phương hai mắt & ưu tiên bất đối xứng.
Tuân thủ G4: Tuyệt đối không dùng từ ngữ thuộc danh mục cấm.
Tuân thủ G5: Tương thích 100% cấu trúc MeasurementPayload của giao diện Frontend Canvas.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
import uuid
import numpy as np

from app.core.config import settings
from app.core.model_registry import model_registry
from app.ml.eyelid_infer import project_eyelid_at_meridian
from app.ml.reflex_infer import ReflexDetectionStatus
from app.schemas.measurement import (
    AnnotatedOverlayContainer,
    EyeAnnotationPoints,
    EyeFloatPair,
    ImageQualityAudit,
    MeasurementPayload,
    MeasurementStatusEnum,
    ScaleReference,
)
from app.schemas.quality import PoseAudit, QualityRejection
from app.services.dl_inference_service import run_bilateral_dl_inference
from app.services.measurement_service import compute_measurements
from app.services.preprocessing_service import (
    InputType,
    PreprocessingRejectedError,
    preprocess_and_validate,
)
from app.services.triage_service import evaluate_triage
from app.utils.spline_interpolator import EyelidSplineInterpolator


def _ensure_dense_contour(points: Optional[List[List[float]]], min_points: int = 10) -> List[List[float]]:
    """Đảm bảo đường viền bờ mi luôn có >= 10 điểm trơn tru cho Canvas Frontend (G5)."""
    if not points:
        return []
    if len(points) >= min_points:
        return [[float(p[0]), float(p[1])] for p in points]
    try:
        dense = EyelidSplineInterpolator([(float(p[0]), float(p[1])) for p in points]).generate_dense_curve(
            num_points=settings.EYELID_DENSE_CURVE_POINTS
        )
        return [[float(p[0]), float(p[1])] for p in dense]
    except Exception:
        return [[float(p[0]), float(p[1])] for p in points]


def execute_screening_pipeline(
    image_bgr: np.ndarray,
    orientation_meta: Dict[str, Any],
    is_explicit_eye_crop: bool = False,
) -> MeasurementPayload:
    """
    Thực thi tuần tự từ Chặng 2 đến Chặng 7 trên mảng ảnh BGR trong RAM.
    Ném PreprocessingRejectedError (HTTP 422) ngay khi phát hiện vi phạm an toàn.
    """
    # -------------------------------------------------------------------------
    # CHẶNG 2: PREPROCESSING (Orient + Input Routing + Quality Gate + EyeCropSeed ROI)
    # -------------------------------------------------------------------------
    ctx = preprocess_and_validate(image_bgr, orientation_meta)

    # -------------------------------------------------------------------------
    # CHẶNG 3: DEEP LEARNING INFERENCE (IrisCoordNet + EyelidCurveUNet + LocalizerFCN)
    # -------------------------------------------------------------------------
    dl_out = run_bilateral_dl_inference(image_bgr, ctx.bbox_od, ctx.bbox_os)

    if dl_out.iris_od is None or dl_out.iris_os is None:
        raise PreprocessingRejectedError(
            QualityRejection(
                rejection_reason="INSUFFICIENT_ANATOMICAL_EVIDENCE",
                rejection_message_vi="Mô hình học sâu không nhận diện được đầy đủ 4 cực mống mắt ở cả hai mắt. Vui lòng chụp lại rõ nét hơn.",
            )
        )

    if dl_out.eyelid_od is None or dl_out.eyelid_os is None:
        raise PreprocessingRejectedError(
            QualityRejection(
                rejection_reason="EYELID_MARGIN_UNAVAILABLE",
                rejection_message_vi="Mô hình phân đoạn không xác định được rõ ràng bờ mi ở cả hai mắt. Vui lòng chụp lại.",
            )
        )

    if dl_out.reflex_od is None or dl_out.reflex_os is None:
        raise PreprocessingRejectedError(
            QualityRejection(
                rejection_reason="REFLEX_UNDETERMINED",
                rejection_message_vi="Không xác định được phản quang giác mạc đáng tin cậy ở cả hai mắt. Vui lòng bật đèn flash và chụp lại.",
            )
        )

    if (
        dl_out.reflex_od.status == ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES
        or dl_out.reflex_os.status == ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES
    ):
        raise PreprocessingRejectedError(
            QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="REFLEX_AMBIGUOUS_CLUSTER",
                rejection_message_vi="Xuất hiện nhiều đốm phản xạ ánh sáng cạnh tranh trên giác mạc. Vui lòng tránh chụp dưới nguồn sáng chùm kép hoặc bóng đèn đôi.",
            )
        )

    # Chính sách nghiêm ngặt 1B: Bắt buộc phải có phản quang giác mạc Purkinje I xác thực
    for side, reflex in (("OD", dl_out.reflex_od), ("OS", dl_out.reflex_os)):
        if (
            reflex.has_fallback
            or reflex.status != ReflexDetectionStatus.SUCCESS
            or reflex.reference_point is None
        ):
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="REFLEX_UNDETERMINED",
                    rejection_message_vi="Không xác định được phản quang giác mạc đáng tin cậy ở cả hai mắt. Vui lòng chọn ảnh khác rõ phản quang.",
                    audit_details={"eye": side, "reflex_status": reflex.status.value},
                )
            )

    assert dl_out.reflex_od.reference_point is not None
    assert dl_out.reflex_os.reference_point is not None

    # -------------------------------------------------------------------------
    # CHẶNG 4: GEOMETRIC MEASUREMENT (Phép chiếu kinh tuyến x_ref & Công thức MRD1/PFH)
    # -------------------------------------------------------------------------
    margin_od = project_eyelid_at_meridian(
        eyelid_res=dl_out.eyelid_od,
        bbox=ctx.bbox_od,
        x_ref=dl_out.reflex_od.reference_point[0],
        y_ref=dl_out.reflex_od.reference_point[1],
    )
    margin_os = project_eyelid_at_meridian(
        eyelid_res=dl_out.eyelid_os,
        bbox=ctx.bbox_os,
        x_ref=dl_out.reflex_os.reference_point[0],
        y_ref=dl_out.reflex_os.reference_point[1],
    )

    max_roll_limit = (
        settings.PERIOCULAR_MAX_ROLL_DEG
        if ctx.input_type == InputType.DUAL_EYE_CROP
        else settings.MAX_ROLL_DEG
    )

    measurements_container, bilateral_comparison = compute_measurements(
        iris_od=dl_out.iris_od,
        iris_os=dl_out.iris_os,
        reflex_od=dl_out.reflex_od,
        reflex_os=dl_out.reflex_os,
        margin_od=margin_od,
        margin_os=margin_os,
        sharpness_score=ctx.quality_gate.sharpness_score,
        eyebrow_od=ctx.eyebrow_od,
        eyebrow_os=ctx.eyebrow_os,
        head_roll_deg=ctx.head_roll_deg,
        max_roll_for_contralateral_deg=max_roll_limit,
    )

    # -------------------------------------------------------------------------
    # CHẶNG 5: CONFIDENCE & VALIDATION
    # -------------------------------------------------------------------------
    if (is_explicit_eye_crop or ctx.input_type == InputType.DUAL_EYE_CROP) and not ctx.eyebrow_od:
        for eye_m in (measurements_container.right_eye_od, measurements_container.left_eye_os):
            if "EYEBROW_NOT_AVAILABLE_IN_CROP" not in eye_m.warning_flags:
                eye_m.warning_flags.append("EYEBROW_NOT_AVAILABLE_IN_CROP")

    if ctx.input_type == InputType.DUAL_EYE_CROP:
        for eye_m in (measurements_container.right_eye_od, measurements_container.left_eye_os):
            if "PROCESSED_VIA_PERIOCULAR_PIPELINE" not in eye_m.warning_flags:
                eye_m.warning_flags.append("PROCESSED_VIA_PERIOCULAR_PIPELINE")

    # Kiểm tra độ lệch ngang của phản quang so với tâm mống mắt (cảnh báo lệch trục nhìn)
    eff_scale_od = (
        dl_out.iris_os.scale_factor_mm_per_px
        if "CONTRALATERAL_SCALE_APPLIED" in measurements_container.right_eye_od.warning_flags
        and dl_out.iris_os.hvid_px > dl_out.iris_od.hvid_px
        else dl_out.iris_od.scale_factor_mm_per_px
    )
    eff_scale_os = (
        dl_out.iris_od.scale_factor_mm_per_px
        if "CONTRALATERAL_SCALE_APPLIED" in measurements_container.left_eye_os.warning_flags
        and dl_out.iris_od.hvid_px > dl_out.iris_os.hvid_px
        else dl_out.iris_os.scale_factor_mm_per_px
    )
    eff_hvid_od = round(settings.ASSUMED_CORNEAL_DIAMETER_MM / eff_scale_od, 2)
    eff_hvid_os = round(settings.ASSUMED_CORNEAL_DIAMETER_MM / eff_scale_os, 2)

    offset_od_mm = abs(dl_out.reflex_od.reference_point[0] - dl_out.iris_od.iris_center[0]) * eff_scale_od
    offset_os_mm = abs(dl_out.reflex_os.reference_point[0] - dl_out.iris_os.iris_center[0]) * eff_scale_os
    if offset_od_mm > 1.2 or offset_os_mm > 1.2:
        for eye_m in (measurements_container.right_eye_od, measurements_container.left_eye_os):
            if "ASYMMETRIC_GAZE_OBSERVED" not in eye_m.warning_flags:
                eye_m.warning_flags.append("ASYMMETRIC_GAZE_OBSERVED")

    for side, eye in (
        ("OD", measurements_container.right_eye_od),
        ("OS", measurements_container.left_eye_os),
    ):
        if eye.status != MeasurementStatusEnum.VALID or eye._mrd1_mm_unrounded is None:
            raise PreprocessingRejectedError(
                QualityRejection(
                    rejection_reason="INSUFFICIENT_MEASUREMENT_EVIDENCE",
                    rejection_message_vi="Ảnh chưa đủ dữ liệu tin cậy để đo MRD1 ở cả hai mắt. Vui lòng chụp lại.",
                    audit_details={
                        "eye": side,
                        "measurement_status": eye.status.value,
                        "warning_flags": eye.warning_flags,
                    },
                )
            )

    # -------------------------------------------------------------------------
    # CHẶNG 6: CLINICAL DECISION (Asymmetry-First Triage Engine)
    # -------------------------------------------------------------------------
    triage_result = evaluate_triage(
        od_mrd1_mm=measurements_container.right_eye_od._mrd1_mm_unrounded,
        os_mrd1_mm=measurements_container.left_eye_os._mrd1_mm_unrounded,
        delta_brow_px=bilateral_comparison.delta_brow_px,
        reflex_visibility_od=measurements_container.right_eye_od.reflex_visibility,
        reflex_visibility_os=measurements_container.left_eye_os.reflex_visibility,
        is_reflex_occluded=False,
        is_pupil_fallback_used=False,
    )

    if triage_result is None:
        raise PreprocessingRejectedError(
            QualityRejection(
                rejection_reason="INSUFFICIENT_MEASUREMENT_EVIDENCE",
                rejection_message_vi="Không đủ dữ liệu hợp lệ để đưa ra khuyến cáo sàng lọc. Vui lòng chọn ảnh khác.",
            )
        )

    # -------------------------------------------------------------------------
    # CHẶNG 7: API RESPONSE (G5 Frontend Canvas Payload)
    # -------------------------------------------------------------------------
    audit_details = dict(ctx.quality_gate.audit_details or {})
    audit_details["detection_provenance"] = {
        "OD": {
            "roi_seed": "EYE_CROP_SEED_UNET" if ctx.seed_refined_od else "COARSE_PREPROCESSING_BBOX",
            "iris": dl_out.iris_od.landmark_source,
            "margin": margin_od.landmark_source,
            "reference": dl_out.reflex_od.landmark_source,
            "pupil": "PUPIL_DIRECT_FCN",
            "measurement_eligible": True,
            "confidence_kind": "HEURISTIC_SCORE_NOT_PROBABILITY",
        },
        "OS": {
            "roi_seed": "EYE_CROP_SEED_UNET" if ctx.seed_refined_os else "COARSE_PREPROCESSING_BBOX",
            "iris": dl_out.iris_os.landmark_source,
            "margin": margin_os.landmark_source,
            "reference": dl_out.reflex_os.landmark_source,
            "pupil": "PUPIL_DIRECT_FCN",
            "measurement_eligible": True,
            "confidence_kind": "HEURISTIC_SCORE_NOT_PROBABILITY",
        },
        "weights_audit": model_registry.get_checkpoint_metadata(),
    }

    upper_pts_od = _ensure_dense_contour(margin_od.upper_eyelid_contour)
    lower_pts_od = _ensure_dense_contour(margin_od.lower_eyelid_contour)
    upper_pts_os = _ensure_dense_contour(margin_os.upper_eyelid_contour)
    lower_pts_os = _ensure_dense_contour(margin_os.lower_eyelid_contour)

    pupil_od = dl_out.reflex_od.pupil_coordinates or dl_out.iris_od.iris_center
    pupil_os = dl_out.reflex_os.pupil_coordinates or dl_out.iris_os.iris_center

    return MeasurementPayload(
        session_id=str(uuid.uuid4()),
        timestamp=datetime.now(timezone.utc).isoformat(),
        image_quality_audit=ImageQualityAudit(
            passed=True,
            rejection_reason=None,
            pose=ctx.quality_gate.pose or PoseAudit(yaw=0.0, pitch=0.0, roll=0.0),
            sharpness_score=ctx.quality_gate.sharpness_score or 100.0,
            mean_illumination=ctx.quality_gate.mean_illumination or 120.0,
            audit_details=audit_details,
        ),
        scale_reference=ScaleReference(
            method="HVID_WTW_POPULATION_AVERAGE",
            assumed_corneal_diameter_mm=settings.ASSUMED_CORNEAL_DIAMETER_MM,
            hvid_pixels=EyeFloatPair(
                right_eye=eff_hvid_od,
                left_eye=eff_hvid_os,
            ),
            scale_factor_mm_per_px=EyeFloatPair(
                right_eye=round(eff_scale_od, 4),
                left_eye=round(eff_scale_os, 4),
            ),
        ),
        measurements=measurements_container,
        bilateral_comparison=bilateral_comparison,
        triage_result=triage_result,
        annotated_overlay_coordinates=AnnotatedOverlayContainer(
            right_eye=EyeAnnotationPoints(
                corneal_reflex=[
                    dl_out.reflex_od.reference_point[0],
                    dl_out.reflex_od.reference_point[1],
                ],
                pupil_center=[pupil_od[0], pupil_od[1]],
                iris_limbus_contour=[
                    [dl_out.iris_od.iris_left[0], dl_out.iris_od.iris_left[1]],
                    [dl_out.iris_od.iris_right[0], dl_out.iris_od.iris_right[1]],
                ],
                upper_eyelid_contour=upper_pts_od,
                lower_eyelid_contour=lower_pts_od if lower_pts_od else None,
            ),
            left_eye=EyeAnnotationPoints(
                corneal_reflex=[
                    dl_out.reflex_os.reference_point[0],
                    dl_out.reflex_os.reference_point[1],
                ],
                pupil_center=[pupil_os[0], pupil_os[1]],
                iris_limbus_contour=[
                    [dl_out.iris_os.iris_left[0], dl_out.iris_os.iris_left[1]],
                    [dl_out.iris_os.iris_right[0], dl_out.iris_os.iris_right[1]],
                ],
                upper_eyelid_contour=upper_pts_os,
                lower_eyelid_contour=lower_pts_os if lower_pts_os else None,
            ),
        ),
    )
