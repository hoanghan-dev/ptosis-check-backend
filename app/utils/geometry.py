"""
Các hàm tiện ích hình học phẳng và ước lượng tư thế đầu 3D (Geometry Utilities).
Phục vụ tiền xử lý góc chụp và tính toán khoảng cách Euclidean.
Tuân thủ tuyệt đối G4: Không dùng từ ngữ thuộc danh mục cấm.
"""

import math
from typing import Any, Tuple, Union
import cv2
import numpy as np

# Mô hình 3D chuẩn của khuôn mặt (hệ tọa độ camera OpenCV) phục vụ kiểm định góc đầu ở chặng Preprocessing
FACE_MODEL_3D = np.array(
    [
        (0.0, 0.0, 0.0),          # Đỉnh mũi (Mốc 1)
        (0.0, 330.0, 65.0),       # Cằm (Mốc 152)
        (-225.0, -170.0, 135.0),  # Đuôi mắt phải (Mốc 33)
        (225.0, -170.0, 135.0),   # Đuôi mắt trái (Mốc 263)
        (-150.0, 150.0, 125.0),   # Khóe miệng phải (Mốc 61)
        (150.0, 150.0, 125.0),    # Khóe miệng trái (Mốc 291)
    ],
    dtype=np.float64,
)

POSE_LANDMARK_INDICES = (1, 152, 33, 263, 61, 291)


def euclidean_distance(
    p1: Union[Tuple[float, float], np.ndarray, list],
    p2: Union[Tuple[float, float], np.ndarray, list],
) -> float:
    """Tính khoảng cách Euclidean giữa hai điểm 2D: ||p1 - p2||_2."""
    return math.hypot(float(p2[0]) - float(p1[0]), float(p2[1]) - float(p1[1]))


def normalized_to_pixel(
    landmark: Any,
    image_width: int,
    image_height: int,
) -> Tuple[float, float]:
    """Quy đổi tọa độ chuẩn hóa [0.0, 1.0] sang tọa độ pixel [x, y]."""
    return (float(landmark.x) * float(image_width), float(landmark.y) * float(image_height))


def estimate_head_pose_3d(
    landmarks_px: np.ndarray,
    image_width: int,
    image_height: int,
) -> Tuple[float, float, float]:
    """
    Ước lượng các góc tư thế đầu 3D (pitch, yaw, roll) theo độ bằng thuật toán solvePnP.
    Chỉ sử dụng cho cổng kiểm soát chất lượng hình ảnh đầu vào (Chặng 2: Preprocessing).
    """
    focal_length = float(image_width)
    center_x = float(image_width) / 2.0
    center_y = float(image_height) / 2.0
    camera_matrix = np.array(
        [
            [focal_length, 0.0, center_x],
            [0.0, focal_length, center_y],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    image_points = np.array([landmarks_px[idx] for idx in POSE_LANDMARK_INDICES], dtype=np.float64)

    success, rotation_vector, translation_vector = cv2.solvePnP(
        FACE_MODEL_3D,
        image_points,
        camera_matrix,
        dist_coeffs,
        flags=cv2.SOLVEPNP_EPNP,
    )

    if success and translation_vector[2, 0] > 0:
        success, rotation_vector, translation_vector = cv2.solvePnP(
            FACE_MODEL_3D,
            image_points,
            camera_matrix,
            dist_coeffs,
            rvec=rotation_vector,
            tvec=translation_vector,
            useExtrinsicGuess=True,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

    if not success or translation_vector[2, 0] <= 0:
        raise ValueError("Không thể ước lượng tư thế 3D từ mốc khuôn mặt.")

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)
    return float(angles[0]), float(angles[1]), float(angles[2])
