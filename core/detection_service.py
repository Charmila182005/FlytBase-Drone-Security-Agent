"""Lazy-loaded YOLO object detection service configured for 6GB GPUs or CPU."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2

from config import CONFIG


class DetectionServiceError(RuntimeError):
    """Raised when YOLO model loading, download, or inference fails."""


@dataclass(frozen=True)
class DetectionRecord:
    """Validated object detection produced for a single extracted frame."""

    frame_id: str
    video_id: str
    class_name: str
    confidence: float
    bbox_x1: float
    bbox_y1: float
    bbox_x2: float
    bbox_y2: float
    model_name: str

    def __post_init__(self) -> None:
        validate_detection_record(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize detection fields into a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class FrameDetectionResult:
    """Result bundle for object detection on one video frame."""

    frame_id: str
    video_id: str
    image_path: Path
    annotated_path: Path
    detections: tuple[DetectionRecord, ...]
    device_used: str
    model_name: str


def validate_detection_record(record: DetectionRecord) -> None:
    """Validate detection fields, confidence bounds, and bounding box coordinates."""
    if not record.frame_id or not record.frame_id.strip():
        raise ValueError("frame_id must be a non-empty string.")
    if not record.video_id or not record.video_id.strip():
        raise ValueError("video_id must be a non-empty string.")
    if not record.class_name or not record.class_name.strip():
        raise ValueError("class_name must be a non-empty string.")
    if not record.model_name or not record.model_name.strip():
        raise ValueError("model_name must be a non-empty string.")
    if not (0.0 <= record.confidence <= 1.0):
        raise ValueError(f"confidence must be within [0.0, 1.0]: {record.confidence}")
    if record.bbox_x1 > record.bbox_x2 or record.bbox_y1 > record.bbox_y2:
        raise ValueError(
            "Invalid bounding box coordinates: "
            f"({record.bbox_x1}, {record.bbox_y1}, {record.bbox_x2}, {record.bbox_y2})."
        )


def resolve_inference_device(preferred_device: str = CONFIG.device) -> str:
    """Resolve compute device ('cuda' or 'cpu') using torch.cuda.is_available()."""
    normalized = (preferred_device or "auto").strip().lower()
    if normalized == "cpu":
        return "cpu"

    try:
        import torch
    except ImportError as exc:
        if normalized.startswith("cuda"):
            raise DetectionServiceError(
                "PyTorch is required for CUDA inference but could not be imported."
            ) from exc
        return "cpu"

    cuda_available = bool(torch.cuda.is_available())
    if normalized == "auto":
        return "cuda" if cuda_available else "cpu"
    if normalized.startswith("cuda"):
        if not cuda_available:
            raise DetectionServiceError(
                f"Device '{preferred_device}' requested, but CUDA is not available."
            )
        return normalized
    raise ValueError(
        f"Unsupported device setting '{preferred_device}'. Use 'auto', 'cpu', or 'cuda'."
    )


def _to_python_list(value: Any) -> list[Any]:
    """Convert tensors, numpy arrays, or sequences into plain Python lists."""
    if value is None:
        return []
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "tolist"):
        return list(value.tolist())
    return list(value)


def _default_yolo_loader(model_name: str) -> Any:
    """Import Ultralytics lazily and instantiate the requested YOLO model."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise DetectionServiceError(
            "ultralytics package is not installed or failed to import."
        ) from exc

    try:
        return YOLO(model_name)
    except Exception as exc:
        raise DetectionServiceError(
            f"Failed to load or download YOLO model '{model_name}': {exc}. "
            "Check network access or local model weights path."
        ) from exc


def annotate_frame_image(
    image_path: Path | str,
    detections: Sequence[DetectionRecord],
    output_path: Path | str,
) -> Path:
    """Draw bounding boxes and labels onto a copy of the frame and save it."""
    src_path = Path(image_path)
    dst_path = Path(output_path)

    image = cv2.imread(str(src_path))
    if image is None or image.size == 0:
        raise DetectionServiceError(
            f"Unable to read frame image for annotation: '{src_path}'."
        )

    img_h, img_w = image.shape[:2]
    for det in detections:
        x1 = max(0, min(img_w - 1, int(round(det.bbox_x1))))
        y1 = max(0, min(img_h - 1, int(round(det.bbox_y1))))
        x2 = max(0, min(img_w - 1, int(round(det.bbox_x2))))
        y2 = max(0, min(img_h - 1, int(round(det.bbox_y2))))

        color = (0, 200, 255) if det.class_name == "person" else (60, 220, 120)
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

        label = f"{det.class_name} {det.confidence:.2f}"
        (text_w, text_h), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        text_y = max(text_h + 6, y1)
        cv2.rectangle(
            image,
            (x1, text_y - text_h - 6),
            (min(img_w - 1, x1 + text_w + 6), text_y + baseline - 2),
            color,
            -1,
        )
        cv2.putText(
            image,
            label,
            (x1 + 3, text_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(dst_path), image, [int(cv2.IMWRITE_JPEG_QUALITY), 90]):
        raise DetectionServiceError(
            f"Failed to save annotated frame image to '{dst_path}'."
        )
    return dst_path


class DetectionService:
    """Lazy-loaded Ultralytics YOLO detection service with conservative GPU settings."""

    def __init__(
        self,
        model_name: str = CONFIG.yolo_model_name,
        confidence_threshold: float = CONFIG.yolo_confidence_threshold,
        image_size: int = CONFIG.yolo_image_size,
        max_detections: int = CONFIG.yolo_max_detections,
        target_classes: Sequence[str] | None = CONFIG.yolo_target_classes,
        preferred_device: str = CONFIG.device,
        model_loader: Callable[[str], Any] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if not (0.0 < confidence_threshold <= 1.0):
            raise ValueError("confidence_threshold must be within (0.0, 1.0].")
        if image_size <= 0:
            raise ValueError("image_size must be a positive integer.")
        if max_detections <= 0:
            raise ValueError("max_detections must be a positive integer.")

        self.model_name = model_name.strip()
        self.confidence_threshold = float(confidence_threshold)
        self.image_size = int(image_size)
        self.max_detections = int(max_detections)
        self.target_classes: tuple[str, ...] | None = (
            tuple(c.strip().lower() for c in target_classes if c.strip())
            if target_classes is not None
            else None
        )
        self.preferred_device = preferred_device
        self._model_loader = model_loader or _default_yolo_loader
        self._model: Any | None = None
        self._resolved_device: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the underlying YOLO model has been loaded."""
        return self._model is not None

    @property
    def device(self) -> str:
        """Return the resolved inference device ('cuda' or 'cpu')."""
        if self._resolved_device is None:
            self._resolved_device = resolve_inference_device(self.preferred_device)
        return self._resolved_device

    def ensure_loaded(self) -> Any:
        """Lazily load and cache the YOLO model on first use."""
        if self._model is None:
            _ = self.device  # Validate device availability before loading weights.
            self._model = self._model_loader(self.model_name)
        return self._model

    def detect_frame(
        self,
        image_path: Path | str,
        frame_id: str,
        video_id: str,
        annotated_output_dir: Path | str | None = None,
        confidence_threshold: float | None = None,
    ) -> FrameDetectionResult:
        """Run YOLO object detection on a single saved frame and write annotated output."""
        src_path = Path(image_path)
        if not src_path.exists() or not src_path.is_file():
            raise DetectionServiceError(f"Frame image does not exist: '{src_path}'.")

        conf = (
            self.confidence_threshold
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        if not (0.0 < conf <= 1.0):
            raise ValueError("confidence_threshold must be within (0.0, 1.0].")

        model = self.ensure_loaded()
        device = self.device

        try:
            results = model.predict(
                source=str(src_path),
                conf=conf,
                imgsz=self.image_size,
                max_det=self.max_detections,
                device=device,
                verbose=False,
            )
        except Exception as exc:
            raise DetectionServiceError(
                f"YOLO inference failed for frame '{frame_id}': {exc}"
            ) from exc

        detections = self._parse_results(
            results=results,
            model=model,
            frame_id=frame_id,
            video_id=video_id,
            min_confidence=conf,
        )

        out_dir = (
            Path(annotated_output_dir)
            if annotated_output_dir is not None
            else CONFIG.annotated_frames_dir / video_id
        )
        annotated_path = annotate_frame_image(
            image_path=src_path,
            detections=detections,
            output_path=out_dir / f"{frame_id}_annotated.jpg",
        )

        return FrameDetectionResult(
            frame_id=frame_id,
            video_id=video_id,
            image_path=src_path,
            annotated_path=annotated_path,
            detections=tuple(detections),
            device_used=device,
            model_name=self.model_name,
        )

    def _parse_results(
        self,
        results: Any,
        model: Any,
        frame_id: str,
        video_id: str,
        min_confidence: float,
    ) -> list[DetectionRecord]:
        """Extract validated DetectionRecords from Ultralytics prediction results."""
        if not results:
            return []

        first_result = results[0]
        boxes = getattr(first_result, "boxes", None)
        if boxes is None:
            return []

        xyxy_list = _to_python_list(getattr(boxes, "xyxy", None))
        conf_list = _to_python_list(getattr(boxes, "conf", None))
        cls_list = _to_python_list(getattr(boxes, "cls", None))

        names_map = getattr(first_result, "names", None) or getattr(model, "names", {}) or {}
        detections: list[DetectionRecord] = []

        for coords, conf_val, cls_val in zip(xyxy_list, conf_list, cls_list):
            confidence = round(float(conf_val), 4)
            if confidence < min_confidence:
                continue

            cls_idx = int(cls_val)
            raw_name = (
                names_map.get(cls_idx, str(cls_idx))
                if isinstance(names_map, dict)
                else str(cls_idx)
            )
            class_name = str(raw_name).strip().lower()

            if self.target_classes is not None and class_name not in self.target_classes:
                continue

            x1, y1, x2, y2 = (round(float(v), 2) for v in coords[:4])
            detections.append(
                DetectionRecord(
                    frame_id=frame_id,
                    video_id=video_id,
                    class_name=class_name,
                    confidence=confidence,
                    bbox_x1=x1,
                    bbox_y1=y1,
                    bbox_x2=x2,
                    bbox_y2=y2,
                    model_name=self.model_name,
                )
            )

        return detections
