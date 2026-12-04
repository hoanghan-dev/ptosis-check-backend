"""
Bộ Quản lý Tài nguyên Mô hình Tập trung (Thread-Safe Model Registry).
Quản lý vòng đời nạp 1 lần (Singleton), kiểm tra cờ metadata trọng số,
và làm nóng (warmup) toàn bộ mô hình học sâu trên CPU khi khởi chạy ứng dụng:
1. eye_crop_seed.pt   -> EyeCropSeedLocalizer
2. iris_convnextv2_v2.pt -> IrisCoordNet (ConvNeXtV2-Atto 256x256, v2.0.0)
3. eyelid_convnextv2_v2.pt -> EyelidCurveUNet (ConvNeXtV2-Atto + SCSE UNet 256x256, v2.0.0)
4. reflex_localizer.pt -> LocalizerFCN(in_channels=5)
5. pupil_direct.pt    -> LocalizerFCN(in_channels=6)
6. haarcascade_eye_tree_eyeglasses.xml -> OpenCV CascadeClassifier (dùng cho Preprocessing)
7. MediaPipe FaceMesh -> 1 singleton dùng chung duy nhất cho Preprocessing (xoay ảnh, QC tư thế đầu, cung mày)

Tuân thủ G2: Không lưu dữ liệu người dùng ra đĩa.
Tuân thủ G4: Tuyệt đối không dùng từ ngữ thuộc danh mục cấm.
"""

import logging
from pathlib import Path
import threading
from typing import Any, Callable, Dict, Optional, Tuple
import cv2
import torch
import torch.nn as nn

from app.core.config import settings
from app.ml.architectures import (
    EyeCropSeedLocalizer,
    EyelidCurveUNet,
    IrisCoordNet,
    LocalizerFCN,
)

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Quản lý tập trung và an toàn luồng cho các mô hình học sâu và bộ tiền xử lý."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._models: Dict[str, Optional[nn.Module]] = {}
        self._metadata: Dict[str, Dict[str, Any]] = {}
        self._haar_cascade: Optional[cv2.CascadeClassifier] = None
        self._haar_loaded: bool = False
        self._face_mesh_instances: Dict[float, Any] = {}
        self._face_mesh_errors: Dict[float, Optional[str]] = {}

    def _load_pytorch_checkpoint(
        self,
        key: str,
        filename: str,
        builder: Callable[[], nn.Module],
    ) -> Optional[nn.Module]:
        if key in self._models and self._models[key] is not None:
            return self._models[key]

        with self._lock:
            if key in self._models and self._models[key] is not None:
                return self._models[key]

            weights_path = settings.WEIGHTS_DIR / filename
            if not weights_path.exists():
                self._metadata[key] = {"filename": filename, "loaded": False, "reason": "FILE_MISSING"}
                return None

            try:
                checkpoint = torch.load(
                    weights_path,
                    map_location=settings.TORCH_DEVICE,
                    weights_only=False,
                )
                is_research = bool(
                    isinstance(checkpoint, dict)
                    and (checkpoint.get("research_only") is True or checkpoint.get("proposal_only") is True)
                )
                if is_research and not settings.ALLOW_RESEARCH_WEIGHTS:
                    self._metadata[key] = {
                        "filename": filename,
                        "loaded": False,
                        "research_or_proposal_flag": True,
                        "reason": "RESEARCH_WEIGHTS_BLOCKED_BY_CONFIG",
                    }
                    return None

                raw_sd = (
                    checkpoint["state_dict"]
                    if isinstance(checkpoint, dict) and "state_dict" in checkpoint
                    else checkpoint
                )
                state_dict = {
                    k: (v.float() if torch.is_floating_point(v) else v)
                    for k, v in raw_sd.items()
                }
                model = builder()
                model.load_state_dict(state_dict)
                model.to(settings.TORCH_DEVICE)
                model.eval()

                self._models[key] = model
                self._metadata[key] = {
                    "filename": filename,
                    "loaded": True,
                    "architecture": (
                        checkpoint.get("architecture", model.__class__.__name__)
                        if isinstance(checkpoint, dict)
                        else model.__class__.__name__
                    ),
                    "version": checkpoint.get("version") if isinstance(checkpoint, dict) else None,
                    "trained_dataset": checkpoint.get("trained_dataset") if isinstance(checkpoint, dict) else None,
                    "research_or_proposal_flag": is_research,
                }
                return model
            except Exception as exc:
                logger.exception("Không thể nạp trọng số %s: %s", filename, exc)
                self._metadata[key] = {"filename": filename, "loaded": False, "reason": str(exc)}
                return None

    def get_eye_crop_seed_model(self) -> Optional[EyeCropSeedLocalizer]:
        model = self._load_pytorch_checkpoint(
            "eye_crop_seed",
            "eye_crop_seed.pt",
            lambda: EyeCropSeedLocalizer(targets=2),
        )
        return model  # type: ignore[return-value]

    def get_iris_model(self) -> Optional[IrisCoordNet]:
        model = self._load_pytorch_checkpoint(
            "iris_convnextv2",
            settings.IRIS_WEIGHTS_FILENAME,
            IrisCoordNet,
        )
        return model  # type: ignore[return-value]

    def get_eyelid_model(self) -> Optional[EyelidCurveUNet]:
        model = self._load_pytorch_checkpoint(
            "eyelid_convnextv2",
            settings.EYELID_WEIGHTS_FILENAME,
            EyelidCurveUNet,
        )
        return model  # type: ignore[return-value]

    def get_reflex_model(self) -> Optional[LocalizerFCN]:
        model = self._load_pytorch_checkpoint(
            "reflex_localizer",
            "reflex_localizer.pt",
            lambda: LocalizerFCN(in_channels=5, targets=2),
        )
        return model  # type: ignore[return-value]

    def get_pupil_model(self) -> Optional[LocalizerFCN]:
        model = self._load_pytorch_checkpoint(
            "pupil_direct",
            "pupil_direct.pt",
            lambda: LocalizerFCN(in_channels=6, targets=2),
        )
        return model  # type: ignore[return-value]

    def get_haar_eye_cascade(self) -> Optional[cv2.CascadeClassifier]:
        if self._haar_loaded:
            return self._haar_cascade

        with self._lock:
            if self._haar_loaded:
                return self._haar_cascade

            weights_cascade = settings.WEIGHTS_DIR / "haarcascade_eye_tree_eyeglasses.xml"
            if weights_cascade.exists():
                classifier = cv2.CascadeClassifier(str(weights_cascade))
                if not classifier.empty():
                    self._haar_cascade = classifier
                    self._haar_loaded = True
                    return self._haar_cascade

            cv2_data = getattr(cv2, "data", None)
            if cv2_data and hasattr(cv2_data, "haarcascades"):
                fallback_path = Path(cv2.data.haarcascades) / "haarcascade_eye_tree_eyeglasses.xml"
                if fallback_path.exists():
                    classifier = cv2.CascadeClassifier(str(fallback_path))
                    if not classifier.empty():
                        self._haar_cascade = classifier
                        self._haar_loaded = True
                        return self._haar_cascade

            self._haar_loaded = True
            return None

    def get_face_mesh(self, min_detection_confidence: float = 0.5) -> Tuple[Any, Optional[str]]:
        conf_key = round(float(min_detection_confidence), 2)
        if conf_key in self._face_mesh_instances:
            return self._face_mesh_instances[conf_key], self._face_mesh_errors.get(conf_key)

        with self._lock:
            if conf_key in self._face_mesh_instances:
                return self._face_mesh_instances[conf_key], self._face_mesh_errors.get(conf_key)
            try:
                import mediapipe as mp
                mesh = mp.solutions.face_mesh.FaceMesh(
                    static_image_mode=True,
                    max_num_faces=1,
                    refine_landmarks=True,
                    min_detection_confidence=conf_key,
                )
                self._face_mesh_instances[conf_key] = mesh
                self._face_mesh_errors[conf_key] = None
            except Exception as exc:
                self._face_mesh_instances[conf_key] = None
                self._face_mesh_errors[conf_key] = str(exc)
            return self._face_mesh_instances[conf_key], self._face_mesh_errors.get(conf_key)

    def get_checkpoint_metadata(self) -> Dict[str, Dict[str, Any]]:
        with self._lock:
            return {k: dict(v) for k, v in self._metadata.items()}

    def warmup_all_models(self) -> Dict[str, bool]:
        """Nạp trước và chạy thử 1 lượt dummy tensor trên CPU để loại bỏ độ trễ cold-start."""
        status_map: Dict[str, bool] = {}
        device = settings.TORCH_DEVICE

        with torch.inference_mode():
            seed_model = self.get_eye_crop_seed_model()
            if seed_model is not None:
                seed_model(torch.zeros((1, 3, 192, 192), dtype=torch.float32, device=device))
            status_map["eye_crop_seed"] = seed_model is not None

            iris_model = self.get_iris_model()
            if iris_model is not None:
                iris_model(torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device))
            status_map["iris_convnextv2"] = iris_model is not None

            eyelid_model = self.get_eyelid_model()
            if eyelid_model is not None:
                eyelid_model(torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device))
            status_map["eyelid_convnextv2"] = eyelid_model is not None

            reflex_model = self.get_reflex_model()
            if reflex_model is not None:
                reflex_model(torch.zeros((1, 3, 256, 256), dtype=torch.float32, device=device))
            status_map["reflex_localizer"] = reflex_model is not None

            pupil_model = self.get_pupil_model()
            if pupil_model is not None:
                pupil_model(torch.zeros((1, 4, 256, 256), dtype=torch.float32, device=device))
            status_map["pupil_direct"] = pupil_model is not None

        status_map["haar_cascade"] = self.get_haar_eye_cascade() is not None
        mesh, _ = self.get_face_mesh(0.5)
        status_map["preprocessing_face_mesh"] = mesh is not None
        return status_map

    def reset_for_testing(self) -> None:
        """Hỗ trợ kiểm thử đơn vị làm mới bộ nhớ đệm mô hình."""
        with self._lock:
            self._models.clear()
            self._metadata.clear()


model_registry = ModelRegistry()
