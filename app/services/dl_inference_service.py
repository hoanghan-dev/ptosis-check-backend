"""
Dịch vụ Điều phối Suy luận Học sâu Song phương (Chặng 3: Deep Learning Inference).
Thực thi chuỗi mô hình PyTorch trên hai hộp bao mắt OD và OS đã được chuẩn hóa:
1. IrisCoordNet (iris_convnextv2_v2.pt) -> 4 điểm cực mống mắt & thang đo HVID.
2. EyelidCurveUNet (eyelid_convnextv2_v2.pt) -> mặt nạ khe mi & đường cong bờ mi trên/dưới.
3. LocalizerFCN (reflex_localizer.pt & pupil_direct.pt) -> phản quang Purkinje I & tâm đồng tử.

Tuân thủ G2: Xử lý 100% trong RAM.
Tuân thủ G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

import copy
from dataclasses import dataclass
from typing import Optional, Tuple
import numpy as np

from app.ml.eyelid_infer import EyelidSegmentationResult, infer_eyelid_segmentation
from app.ml.iris_infer import IrisGeometryResult, infer_iris_geometry
from app.ml.reflex_infer import ReflexModelResult, infer_reflex_and_pupil


@dataclass
class BilateralDLInferenceOutput:
    """Kết quả suy luận Học sâu đồng thời cho hai mắt OD và OS."""

    bbox_od: Tuple[int, int, int, int]
    bbox_os: Tuple[int, int, int, int]
    iris_od: Optional[IrisGeometryResult]
    iris_os: Optional[IrisGeometryResult]
    eyelid_od: Optional[EyelidSegmentationResult]
    eyelid_os: Optional[EyelidSegmentationResult]
    reflex_od: Optional[ReflexModelResult]
    reflex_os: Optional[ReflexModelResult]


def run_bilateral_dl_inference(
    image_bgr: np.ndarray,
    bbox_od: Tuple[int, int, int, int],
    bbox_os: Tuple[int, int, int, int],
) -> BilateralDLInferenceOutput:
    """
    Thực thi tuần tự chuỗi mô hình học sâu cho cả hai mắt phải (OD) và mắt trái (OS).
    """
    # 1. Định vị 4 cực mống mắt bằng mạng IrisCoordNet
    iris_od = infer_iris_geometry(image_bgr, bbox_od, eye_side="OD")
    iris_os = infer_iris_geometry(image_bgr, bbox_os, eye_side="OS")

    if iris_od is None or iris_os is None:
        return BilateralDLInferenceOutput(
            bbox_od=bbox_od,
            bbox_os=bbox_os,
            iris_od=iris_od,
            iris_os=iris_os,
            eyelid_od=None,
            eyelid_os=None,
            reflex_od=None,
            reflex_os=None,
        )

    # 2. Phân đoạn khe mở mi & bờ mi trên/dưới bằng mạng EyelidCurveUNet
    eyelid_od = infer_eyelid_segmentation(
        image_bgr=image_bgr,
        bbox=bbox_od,
        x_ref=iris_od.iris_center[0],
        y_ref=iris_od.iris_center[1],
        eye_side="OD",
    )
    eyelid_os = infer_eyelid_segmentation(
        image_bgr=image_bgr,
        bbox=bbox_os,
        x_ref=iris_os.iris_center[0],
        y_ref=iris_os.iris_center[1],
        eye_side="OS",
    )

    if eyelid_od is None or eyelid_os is None:
        return BilateralDLInferenceOutput(
            bbox_od=bbox_od,
            bbox_os=bbox_os,
            iris_od=iris_od,
            iris_os=iris_os,
            eyelid_od=eyelid_od,
            eyelid_os=eyelid_os,
            reflex_od=None,
            reflex_os=None,
        )

    # 3. Định vị phản quang Purkinje I & đồng tử bằng cặp mạng LocalizerFCN
    iris_od_for_reflex = copy.copy(iris_od)
    iris_os_for_reflex = copy.copy(iris_os)
    if eyelid_od.pfh_px < 0.75 * eyelid_os.pfh_px and iris_od.hvid_px < iris_os.hvid_px:
        iris_od_for_reflex.hvid_px = max(iris_od.hvid_px, iris_os.hvid_px * 1.15)
    if eyelid_os.pfh_px < 0.75 * eyelid_od.pfh_px and iris_os.hvid_px < iris_od.hvid_px:
        iris_os_for_reflex.hvid_px = max(iris_os.hvid_px, iris_od.hvid_px * 1.15)

    reflex_od = infer_reflex_and_pupil(
        image_bgr=image_bgr,
        bbox=bbox_od,
        iris_geom=iris_od_for_reflex,
        eyelid_seg=eyelid_od,
        eye_side="OD",
    )
    reflex_os = infer_reflex_and_pupil(
        image_bgr=image_bgr,
        bbox=bbox_os,
        iris_geom=iris_os_for_reflex,
        eyelid_seg=eyelid_os,
        eye_side="OS",
    )

    return BilateralDLInferenceOutput(
        bbox_od=bbox_od,
        bbox_os=bbox_os,
        iris_od=iris_od,
        iris_os=iris_os,
        eyelid_od=eyelid_od,
        eyelid_os=eyelid_os,
        reflex_od=reflex_od,
        reflex_os=reflex_os,
    )
