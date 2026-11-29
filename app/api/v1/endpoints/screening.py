"""
Endpoint tiếp nhận ảnh và thực thi quy trình phân tích sàng lọc mi mắt (Phase 6 Full AI Pipeline).
Tích hợp khép kín toàn bộ hệ thống mô hình học sâu:
Eye ROI -> Iris Geometry & HVID -> Eyelid UNet Segmentation -> Reflex & Pupil Fallback -> Measurement -> Triage.
Tuân thủ G2: Xử lý hoàn toàn trong RAM (In-Memory Zero-Retention).
Tuân thủ G4: Tuyệt đối không sử dụng từ ngữ thuộc danh mục cấm.
Tuân thủ G5: Giữ nguyên cấu trúc payload và tương thích 100% với giao diện Frontend Canvas.
"""

from datetime import datetime, timezone
import gc
import uuid
import cv2
import numpy as np
from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from app.core.config import settings
from app.core.memory_guard import purge_image_data
from app.utils.image_orientation import decode_and_orient_image
from app.utils.spline_interpolator import EyelidSplineInterpolator
from app.schemas.measurement import (
    AnnotatedOverlayContainer,
    BilateralComparison,
    EyeAnnotationPoints,
    EyeFloatPair,
    ImageQualityAudit,
    MeasurementPayload,
    MeasurementStatusEnum,
    MeasurementsContainer,
    PointCoordinates,
    ReflexVisibilityEnum,
    ScaleReference,
    SingleEyeMeasurement,
)
from app.schemas.quality import PoseAudit, QualityRejection
from app.schemas.triage import ScreeningTier, TriageFlags, TriageResult
from app.services.eyelid_margin_service import extract_upper_margin
from app.services.input_router_service import InputType, classify_input_image
from app.services.periocular_adapter_service import process_periocular_crop
from app.services.quality_gate_service import evaluate_periocular_quality, evaluate_quality
from app.services.landmark_service import detect_landmarks
from app.services.measurement_service import compute_measurements
from app.services.pupil_service import detect_pupil_in_iris_roi
from app.services.reflex_service import ReflexDetectionStatus, detect_corneal_reflex
from app.services.triage_service import evaluate_triage

router = APIRouter()


@router.post(
    "/analyze",
    response_model=MeasurementPayload,
    status_code=status.HTTP_200_OK,
    summary="Phân tích ảnh khuôn mặt phục vụ sàng lọc hình thái mi mắt",
)
async def analyze_eye_image(
    file: UploadFile = File(..., description="Tệp ảnh nhị phân (JPEG, PNG, WebP)"),
    image_type: Optional[str] = Form(default=None, description="Loại ảnh: 'fullface' (ảnh toàn mặt) hoặc 'eye_crop' (ảnh crop cận cảnh 2 mắt)"),
) -> MeasurementPayload:
    """
    Tiếp nhận ảnh, nạp vào RAM qua buffer nhị phân, giải mã bằng OpenCV và kiểm tra
    Cổng Sàng lọc Chất lượng Hình ảnh Lâm sàng (Module M2).
    Hỗ trợ 2 chế độ: ảnh toàn mặt ('fullface') và ảnh crop cận cảnh 2 mắt ('eye_crop').
    Sau khi xử lý, toàn bộ dữ liệu ảnh trên RAM được giải phóng triệt để.
    """
    # 1. Đọc luồng bytes trực tiếp vào RAM
    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp ảnh tải lên trống hoặc không hợp lệ.",
        )

    raw_image_type = (image_type or "").strip().lower()
    is_explicit_fullface = (raw_image_type == "fullface")
    is_eye_crop = (raw_image_type == "eye_crop")

    # Kiểm tra dung lượng tệp:
    # Nếu chỉ định rõ 'fullface': yêu cầu từ 50KB đến 15MB.
    # Nếu chỉ định rõ 'eye_crop': yêu cầu từ 10KB đến 15MB.
    # Nếu không chỉ định (auto mode): không chặn cứng dung lượng tối thiểu ban đầu để hỗ trợ ảnh crop/nội suy tự động.
    file_size = len(contents)
    if is_explicit_fullface and file_size < settings.MIN_FILE_SIZE_FULLFACE_BYTES:
        purge_image_data(contents)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dung lượng tệp quá nhỏ (< 50KB). Vui lòng chọn ảnh chụp có độ phân giải và chất lượng tốt hơn.",
        )
    if is_eye_crop and file_size < settings.MIN_FILE_SIZE_EYE_CROP_BYTES:
        purge_image_data(contents)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dung lượng tệp quá nhỏ (< 10KB). Vui lòng chọn ảnh chụp có độ phân giải và chất lượng tốt hơn.",
        )
    if file_size > settings.MAX_FILE_SIZE_BYTES:
        purge_image_data(contents)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Dung lượng tệp vượt quá giới hạn 15MB. Vui lòng tối ưu kích thước ảnh trước khi tải lên.",
        )

    # 2. Giải mã bằng buffer trong RAM và tự động định hướng (Module M1 / Phase B: EXIF & 4-Direction Auto-Orientation)
    image_bgr, orientation_meta = decode_and_orient_image(contents)

    if image_bgr is None:
        purge_image_data(contents)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể giải mã dữ liệu ảnh.",
        )

    try:
        # 3. Tiêu chí chất lượng toàn cục tiên quyết (Global Illumination Pre-Check)
        gray_initial = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        mean_brightness = float(np.mean(gray_initial))

        if mean_brightness < settings.MIN_BRIGHTNESS:
            rejection = QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="TOO_DARK",
                rejection_message_vi="Ảnh quá tối, thiếu ánh sáng ở vùng mặt và mắt. Vui lòng bật thêm đèn hoặc chuyển tới nơi đủ sáng và chụp lại.",
                audit_details={
                    "mean_brightness": round(mean_brightness, 2),
                    "min_allowed_brightness": settings.MIN_BRIGHTNESS,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=rejection.model_dump(),
            )

        if mean_brightness > settings.MAX_BRIGHTNESS:
            rejection = QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="TOO_BRIGHT",
                rejection_message_vi="Ảnh quá sáng hoặc bị cháy sáng. Vui lòng giảm bớt ánh sáng chiếu trực tiếp vào mặt và chụp lại.",
                audit_details={
                    "mean_brightness": round(mean_brightness, 2),
                    "max_allowed_brightness": settings.MAX_BRIGHTNESS,
                },
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=rejection.model_dump(),
            )

        # 4. Điều tuyến dạng ảnh đầu vào: Toàn Mặt (Full-Face) hay Cận cảnh Hai Mắt (Dual-Eye Crop)
        input_type, router_meta = classify_input_image(image_bgr)
        landmarks = None
        quality_gate = None

        # Chế độ do người dùng chọn và tỷ lệ ảnh không phải bằng chứng có hai mắt.
        # Không mở lại ảnh bị router từ chối bằng ROI hoặc landmarks ước lượng.
        if input_type == InputType.UNSUPPORTED:
            rejection = QualityRejection(
                error_code="QUALITY_GATE_REJECTED",
                rejection_reason="UNSUPPORTED_INPUT_FORMAT",
                rejection_message_vi="Không phát hiện khuôn mặt hoặc vùng hai mắt rõ ràng. Vui lòng chụp trực diện rõ hai mắt hoặc toàn khuôn mặt.",
                audit_details=router_meta,
            )
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=rejection.model_dump(),
            )

        if input_type == InputType.DUAL_EYE_CROP and settings.PERIOCULAR_PIPELINE_ENABLED:
            # Router chỉ đề xuất nhánh; quality gate vẫn phải chạy trên ảnh này.
            landmarks = process_periocular_crop(image_bgr, router_meta)
            quality_gate = evaluate_periocular_quality(image_bgr, landmarks)
            if quality_gate.audit_details is None:
                quality_gate.audit_details = {}
            quality_gate.audit_details["applied_rotation_deg"] = orientation_meta.get("applied_rotation_deg", 0)
            quality_gate.audit_details["orientation_method"] = orientation_meta.get("method", "NONE")
            quality_gate.audit_details["probe_rotation_deg"] = orientation_meta.get("probe_rotation_deg", 0)
            quality_gate.audit_details["input_type"] = "DUAL_EYE_CROP"
            quality_gate.audit_details["router_meta"] = router_meta

            if not quality_gate.passed:
                rejection = QualityRejection(
                    error_code="QUALITY_GATE_REJECTED",
                    rejection_reason=quality_gate.rejection_reason or "QUALITY_CRITERIA_FAILED",
                    rejection_message_vi=quality_gate.rejection_message_vi or "Hình ảnh không đạt tiêu chuẩn sàng lọc.",
                    audit_details=quality_gate.audit_details,
                )
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=rejection.model_dump(),
                )
        else:
            # Nhánh 1: Xử lý ảnh Toàn Khuôn Mặt chuẩn (Full-Face Pipeline)
            quality_gate = evaluate_quality(image_bgr)
            if quality_gate.audit_details is None:
                quality_gate.audit_details = {}
            quality_gate.audit_details["applied_rotation_deg"] = orientation_meta.get("applied_rotation_deg", 0)
            quality_gate.audit_details["orientation_method"] = orientation_meta.get("method", "NONE")
            quality_gate.audit_details["probe_rotation_deg"] = orientation_meta.get("probe_rotation_deg", 0)
            quality_gate.audit_details["input_type"] = "FULL_FACE"

            if not quality_gate.passed:
                rejection = QualityRejection(
                    error_code="QUALITY_GATE_REJECTED",
                    rejection_reason=quality_gate.rejection_reason or "QUALITY_CRITERIA_FAILED",
                    rejection_message_vi=quality_gate.rejection_message_vi or "Hình ảnh không đạt tiêu chuẩn sàng lọc.",
                    audit_details=quality_gate.audit_details,
                )
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=rejection.model_dump(),
                )

            # 4. Định vị Mốc Mống mắt & Xác lập Thước đo HVID (Module M3)
            landmarks = detect_landmarks(image_bgr)

        if landmarks.landmark_source not in {"MEDIAPIPE_DIRECT", "MEDIAPIPE_CANVAS"}:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=QualityRejection(
                    rejection_reason="INSUFFICIENT_ANATOMICAL_EVIDENCE",
                    rejection_message_vi="Chưa có nguồn mốc giải phẫu đủ rõ ràng để thực hiện phép đo. Vui lòng chụp lại.",
                ).model_dump(),
            )

        # 5. Phát hiện Phản quang Giác mạc Purkinje (Module M4)
        image_gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        r_iris_od = landmarks.hvid_od_px / 2.0
        r_iris_os = landmarks.hvid_os_px / 2.0
        reflex_od = detect_corneal_reflex(image_gray, landmarks.iris_center_od, r_iris_od)
        reflex_os = detect_corneal_reflex(image_gray, landmarks.iris_center_os, r_iris_os)

        # Chốt chặn Cổng Chất lượng từ chối ảnh khi có cụm đốm sáng cạnh tranh (HTTP 422)
        if (
            reflex_od.status == ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES
            or reflex_os.status == ReflexDetectionStatus.CLUSTERED_REFLEX_CANDIDATES
        ):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=QualityRejection(
                    error_code="QUALITY_GATE_REJECTED",
                    rejection_reason="REFLEX_AMBIGUOUS_CLUSTER",
                    rejection_message_vi="Xuất hiện nhiều đốm phản xạ ánh sáng cạnh tranh trên giác mạc. Vui lòng tránh chụp dưới nguồn sáng chùm kép hoặc bóng đèn đôi.",
                ).model_dump(),
            )

        # Missing reflex never establishes occlusion and cannot be replaced by pupil/iris center.
        for side, reflex in (("OD", reflex_od), ("OS", reflex_os)):
            if reflex.has_fallback or reflex.status != ReflexDetectionStatus.SUCCESS:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=QualityRejection(
                        rejection_reason="REFLEX_UNDETERMINED",
                        rejection_message_vi="Không xác định được phản quang giác mạc đáng tin cậy ở cả hai mắt. Vui lòng chọn ảnh khác rõ phản quang.",
                        audit_details={"eye": side, "reflex_status": reflex.status.value},
                    ).model_dump(),
                )
        fallback_type_od = fallback_type_os = "NONE"
        pupil_diam_od = pupil_diam_os = None
        glint_aspect_od = reflex_od.glint_aspect_ratio
        glint_aspect_os = reflex_os.glint_aspect_ratio

        # 6. Phân đoạn Bờ Sụn mi Trên (Module M5)
        margin_od = extract_upper_margin(
            landmarks_upper=landmarks.upper_eyelid_od,
            reflex_point=reflex_od.reflex_point,
            image_gray=image_gray,
            r_iris=r_iris_od,
        )
        margin_os = extract_upper_margin(
            landmarks_upper=landmarks.upper_eyelid_os,
            reflex_point=reflex_os.reflex_point,
            image_gray=image_gray,
            r_iris=r_iris_os,
        )

        # 7. Khối Đo lường MRD1, Độ Bất đối xứng & Độ Tin cậy (Module M6)
        measurements_container, bilateral_comparison = compute_measurements(
            landmarks=landmarks,
            reflex_od=reflex_od,
            reflex_os=reflex_os,
            margin_od=margin_od,
            margin_os=margin_os,
            sharpness_score=quality_gate.sharpness_score,
        )

        # Bổ sung các trường hình thái học V2 vào kết quả đo từng mắt
        measurements_container.right_eye_od.fallback_type = fallback_type_od
        measurements_container.right_eye_od.glint_aspect_ratio = glint_aspect_od
        measurements_container.right_eye_od.pupil_diameter_px = pupil_diam_od

        measurements_container.left_eye_os.fallback_type = fallback_type_os
        measurements_container.left_eye_os.glint_aspect_ratio = glint_aspect_os
        measurements_container.left_eye_os.pupil_diameter_px = pupil_diam_os

        # Ghi nhận cảnh báo cung mày nếu không có trong ảnh crop
        if is_eye_crop and (landmarks is None or not landmarks.eyebrow_od):
            if "EYEBROW_NOT_AVAILABLE_IN_CROP" not in measurements_container.right_eye_od.warning_flags:
                measurements_container.right_eye_od.warning_flags.append("EYEBROW_NOT_AVAILABLE_IN_CROP")
            if "EYEBROW_NOT_AVAILABLE_IN_CROP" not in measurements_container.left_eye_os.warning_flags:
                measurements_container.left_eye_os.warning_flags.append("EYEBROW_NOT_AVAILABLE_IN_CROP")

        # Ghi nhận cảnh báo độ lệch trục nhìn nếu phản quang lệch tâm mống mắt đáng kể
        offset_od_mm = abs(reflex_od.reflex_point[0] - landmarks.iris_center_od[0]) * landmarks.scale_factor_od
        offset_os_mm = abs(reflex_os.reflex_point[0] - landmarks.iris_center_os[0]) * landmarks.scale_factor_os
        if offset_od_mm > 1.2 or offset_os_mm > 1.2:
            if "ASYMMETRIC_GAZE_OBSERVED" not in measurements_container.right_eye_od.warning_flags:
                measurements_container.right_eye_od.warning_flags.append("ASYMMETRIC_GAZE_OBSERVED")
            if "ASYMMETRIC_GAZE_OBSERVED" not in measurements_container.left_eye_os.warning_flags:
                measurements_container.left_eye_os.warning_flags.append("ASYMMETRIC_GAZE_OBSERVED")

        if input_type == InputType.DUAL_EYE_CROP:
            if "PROCESSED_VIA_PERIOCULAR_PIPELINE" not in measurements_container.right_eye_od.warning_flags:
                measurements_container.right_eye_od.warning_flags.append("PROCESSED_VIA_PERIOCULAR_PIPELINE")
            if "PROCESSED_VIA_PERIOCULAR_PIPELINE" not in measurements_container.left_eye_os.warning_flags:
                measurements_container.left_eye_os.warning_flags.append("PROCESSED_VIA_PERIOCULAR_PIPELINE")

        # Do not infer lid occlusion from missing reflex or a negative fallback distance.
        # No independently validated occlusion classifier is available in this pipeline.
        is_occluded_od = is_occluded_os = False
        for side, eye in (("OD", measurements_container.right_eye_od), ("OS", measurements_container.left_eye_os)):
            if eye.status != MeasurementStatusEnum.VALID or eye._mrd1_mm_unrounded is None:
                raise HTTPException(
                    status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                    detail=QualityRejection(
                        rejection_reason="INSUFFICIENT_MEASUREMENT_EVIDENCE",
                        rejection_message_vi="Ảnh chưa đủ dữ liệu tin cậy để đo MRD1 ở cả hai mắt. Vui lòng chụp lại.",
                        audit_details={"eye": side, "measurement_status": eye.status.value, "warning_flags": eye.warning_flags},
                    ).model_dump(),
                )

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
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=QualityRejection(
                    rejection_reason="INSUFFICIENT_MEASUREMENT_EVIDENCE",
                    rejection_message_vi="Không đủ dữ liệu hợp lệ để đưa ra khuyến cáo sàng lọc. Vui lòng chọn ảnh khác.",
                ).model_dump(),
            )

        quality_gate.audit_details["detection_provenance"] = {
            side: {
                "roi_landmarks": landmarks.landmark_source,
                "iris": iris_source,
                "margin": "MEDIAPIPE_SPLINE_GRADIENT" if margin.is_gradient_refined else "MEDIAPIPE_SPLINE",
                "reference": "CORNEAL_LIGHT_REFLEX_CV",
                "measurement_eligible": True,
                "confidence_kind": "HEURISTIC_SCORE_NOT_PROBABILITY",
            }
            for side, iris_source, margin in (
                ("OD", landmarks.iris_source_od, margin_od),
                ("OS", landmarks.iris_source_os, margin_os),
            )
        }

        # 12. Cấu trúc payload chuẩn tương thích 100% với Frontend Canvas
        session_id = str(uuid.uuid4())
        current_time = datetime.now(timezone.utc).isoformat()

        upper_pts_od = getattr(margin_od, "spline_curve_points", None) or getattr(margin_od, "upper_eyelid_contour", [])
        lower_pts_od = (landmarks.lower_eyelid_od if landmarks and landmarks.lower_eyelid_od else None) or getattr(margin_od, "lower_eyelid_contour", None)
        upper_pts_os = getattr(margin_os, "spline_curve_points", None) or getattr(margin_os, "upper_eyelid_contour", [])
        lower_pts_os = (landmarks.lower_eyelid_os if landmarks and landmarks.lower_eyelid_os else None) or getattr(margin_os, "lower_eyelid_contour", None)

        # Đảm bảo đường viền mi trên và mi dưới có đủ mật độ điểm (>= 10 điểm) cho Canvas Frontend vẽ mượt mà (G5)
        if upper_pts_od and len(upper_pts_od) < 10:
            try:
                upper_pts_od = EyelidSplineInterpolator(upper_pts_od).generate_dense_curve(num_points=30)
            except Exception:
                pass
        if upper_pts_os and len(upper_pts_os) < 10:
            try:
                upper_pts_os = EyelidSplineInterpolator(upper_pts_os).generate_dense_curve(num_points=30)
            except Exception:
                pass
        if lower_pts_od and len(lower_pts_od) < 10:
            try:
                lower_pts_od = EyelidSplineInterpolator(lower_pts_od).generate_dense_curve(num_points=30)
            except Exception:
                pass
        if lower_pts_os and len(lower_pts_os) < 10:
            try:
                lower_pts_os = EyelidSplineInterpolator(lower_pts_os).generate_dense_curve(num_points=30)
            except Exception:
                pass

        payload = MeasurementPayload(
            session_id=session_id,
            timestamp=current_time,
            image_quality_audit=ImageQualityAudit(
                passed=True,
                rejection_reason=None,
                pose=quality_gate.pose or PoseAudit(yaw=0.0, pitch=0.0, roll=0.0),
                sharpness_score=quality_gate.sharpness_score or 100.0,
                mean_illumination=quality_gate.mean_illumination or 120.0,
                audit_details=quality_gate.audit_details,
            ),
            scale_reference=ScaleReference(
                method="HVID_WTW_POPULATION_AVERAGE",
                assumed_corneal_diameter_mm=settings.ASSUMED_CORNEAL_DIAMETER_MM,
                hvid_pixels=EyeFloatPair(
                    right_eye=round(landmarks.hvid_od_px, 2),
                    left_eye=round(landmarks.hvid_os_px, 2),
                ),
                scale_factor_mm_per_px=EyeFloatPair(
                    right_eye=round(landmarks.scale_factor_od, 4),
                    left_eye=round(landmarks.scale_factor_os, 4),
                ),
            ),
            measurements=measurements_container,
            bilateral_comparison=bilateral_comparison,
            triage_result=triage_result,
            annotated_overlay_coordinates=AnnotatedOverlayContainer(
                right_eye=EyeAnnotationPoints(
                    corneal_reflex=(
                        [reflex_od.reflex_point[0], reflex_od.reflex_point[1]]
                        if (not is_occluded_od and reflex_od.status == ReflexDetectionStatus.SUCCESS)
                        else None
                    ),
                    pupil_center=None if is_occluded_od else [
                        reflex_od.reflex_point[0] if fallback_type_od == "PUPIL_DETECTOR" else landmarks.iris_center_od[0],
                        reflex_od.reflex_point[1] if fallback_type_od == "PUPIL_DETECTOR" else landmarks.iris_center_od[1],
                    ],
                    iris_limbus_contour=[
                        [landmarks.limbus_horizontal_od[0][0], landmarks.limbus_horizontal_od[0][1]],
                        [landmarks.limbus_horizontal_od[1][0], landmarks.limbus_horizontal_od[1][1]],
                    ],
                    upper_eyelid_contour=[[pt[0], pt[1]] for pt in upper_pts_od],
                    lower_eyelid_contour=[[pt[0], pt[1]] for pt in lower_pts_od] if lower_pts_od else None,
                ),
                left_eye=EyeAnnotationPoints(
                    corneal_reflex=(
                        [reflex_os.reflex_point[0], reflex_os.reflex_point[1]]
                        if (not is_occluded_os and reflex_os.status == ReflexDetectionStatus.SUCCESS)
                        else None
                    ),
                    pupil_center=None if is_occluded_os else [
                        reflex_os.reflex_point[0] if fallback_type_os == "PUPIL_DETECTOR" else landmarks.iris_center_os[0],
                        reflex_os.reflex_point[1] if fallback_type_os == "PUPIL_DETECTOR" else landmarks.iris_center_os[1],
                    ],
                    iris_limbus_contour=[
                        [landmarks.limbus_horizontal_os[0][0], landmarks.limbus_horizontal_os[0][1]],
                        [landmarks.limbus_horizontal_os[1][0], landmarks.limbus_horizontal_os[1][1]],
                    ],
                    upper_eyelid_contour=[[pt[0], pt[1]] for pt in upper_pts_os],
                    lower_eyelid_contour=[[pt[0], pt[1]] for pt in lower_pts_os] if lower_pts_os else None,
                ),
            ),
        )

        return payload
    finally:
        # G2: Giải phóng triệt để các biến ảnh khỏi RAM
        purge_image_data(contents, image_bgr, locals().get("image_gray", None))
