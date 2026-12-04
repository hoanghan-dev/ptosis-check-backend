"""
Endpoint HTTP tiếp nhận ảnh và kích hoạt đường ống sàng lọc Học sâu 7 chặng:
Image Input -> Preprocessing -> Deep Learning Inference -> Geometric Measurement
-> Confidence & Validation -> Clinical Decision -> API Response.

Tuân thủ G2: Xử lý hoàn toàn trong RAM (In-Memory Zero-Retention).
Tuân thủ G4: Tuyệt đối không sử dụng từ ngữ thuộc danh mục cấm.
Tuân thủ G5: Tương thích 100% hợp đồng MeasurementPayload với Frontend Canvas.
"""

from typing import Optional
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from app.core.config import settings
from app.core.memory_guard import purge_image_data
from app.schemas.measurement import MeasurementPayload
from app.services.preprocessing_service import PreprocessingRejectedError
from app.services.screening_pipeline import execute_screening_pipeline
from app.utils.image_orientation import decode_and_orient_image

router = APIRouter()


def _decode_and_run_pipeline(contents: bytes, is_eye_crop: bool) -> MeasurementPayload:
    """Thực thi đồng bộ trên threadpool để không chặn event loop bất đồng bộ của FastAPI."""
    image_bgr, orientation_meta = decode_and_orient_image(contents)
    if image_bgr is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Không thể giải mã dữ liệu ảnh.",
        )

    try:
        return execute_screening_pipeline(
            image_bgr=image_bgr,
            orientation_meta=orientation_meta,
            is_explicit_eye_crop=is_eye_crop,
        )
    except PreprocessingRejectedError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=exc.rejection.model_dump(),
        ) from exc
    finally:
        purge_image_data(image_bgr)


@router.post(
    "/analyze",
    response_model=MeasurementPayload,
    status_code=status.HTTP_200_OK,
    summary="Phân tích ảnh vùng mắt bằng mô hình Học sâu phục vụ sàng lọc hình thái mi mắt",
)
async def analyze_eye_image(
    file: UploadFile = File(..., description="Tệp ảnh nhị phân (JPEG, PNG, WebP)"),
    image_type: Optional[str] = Form(
        default=None,
        description="Loại ảnh: 'fullface' (ảnh toàn mặt) hoặc 'eye_crop' (ảnh crop cận cảnh 2 mắt)",
    ),
) -> MeasurementPayload:
    # CHẶNG 1: IMAGE INPUT (Đọc luồng byte trực tiếp vào RAM & kiểm tra dung lượng)
    contents = await file.read()
    if not contents:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Tệp ảnh tải lên trống hoặc không hợp lệ.",
        )

    raw_image_type = (image_type or "").strip().lower()
    is_explicit_fullface = raw_image_type == "fullface"
    is_eye_crop = raw_image_type == "eye_crop"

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

    return await run_in_threadpool(_decode_and_run_pipeline, contents, is_eye_crop)
