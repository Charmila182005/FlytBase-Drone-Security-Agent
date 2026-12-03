"""Unit tests for the lazy-loaded YOLO object detection service (mocked)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pytest

from core.detection_service import (
    DetectionRecord,
    DetectionService,
    DetectionServiceError,
    resolve_inference_device,
)


@dataclass
class _FakeBoxes:
    xyxy: list[list[float]]
    conf: list[float]
    cls: list[int]


@dataclass
class _FakeResult:
    boxes: _FakeBoxes
    names: dict[int, str]


class _FakeYOLOModel:
    """Lightweight mock mimicking Ultralytics YOLO `.predict()` and `.names`."""

    def __init__(self, fail_on_predict: bool = False) -> None:
        self.names = {0: "person", 2: "car", 16: "dog"}
        self.predict_calls: list[dict[str, Any]] = []
        self.fail_on_predict = fail_on_predict

    def predict(self, **kwargs: Any) -> list[_FakeResult]:
        self.predict_calls.append(kwargs)
        if self.fail_on_predict:
            raise RuntimeError("Simulated CUDA OOM during inference")
        return [
            _FakeResult(
                boxes=_FakeBoxes(
                    xyxy=[
                        [10.0, 20.0, 100.0, 200.0],
                        [120.0, 40.0, 280.0, 180.0],
                        [30.0, 30.0, 80.0, 80.0],
                        [15.0, 15.0, 50.0, 50.0],
                    ],
                    conf=[0.91, 0.76, 0.88, 0.20],  # Last entry below threshold
                    cls=[0, 2, 16, 0],  # 16='dog' filtered out by target_classes
                ),
                names=self.names,
            )
        ]


def _write_test_frame(path: Path) -> Path:
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    assert cv2.imwrite(str(path), image)
    return path


def test_detection_service_loads_lazily_and_reuses_model(tmp_path: Path) -> None:
    frame_a = _write_test_frame(tmp_path / "frame_a.jpg")
    frame_b = _write_test_frame(tmp_path / "frame_b.jpg")
    fake_model = _FakeYOLOModel()
    load_count = 0

    def fake_loader(model_name: str) -> _FakeYOLOModel:
        nonlocal load_count
        load_count += 1
        assert model_name == "yolov8n.pt"
        return fake_model

    service = DetectionService(
        model_name="yolov8n.pt",
        confidence_threshold=0.35,
        preferred_device="cpu",
        model_loader=fake_loader,
    )

    assert not service.is_loaded
    assert load_count == 0

    res_a = service.detect_frame(
        image_path=frame_a,
        frame_id="vid1_frame_000000",
        video_id="vid1",
        annotated_output_dir=tmp_path / "annotated",
    )
    assert service.is_loaded
    assert load_count == 1
    assert res_a.device_used == "cpu"
    assert res_a.annotated_path.exists()
    assert len(res_a.detections) == 2  # 'person' and 'car'; 'dog' and low-conf excluded
    assert [d.class_name for d in res_a.detections] == ["person", "car"]
    assert res_a.detections[0].confidence == pytest.approx(0.91)

    # Second detection call reuses already-loaded model
    service.detect_frame(
        image_path=frame_b,
        frame_id="vid1_frame_000001",
        video_id="vid1",
        annotated_output_dir=tmp_path / "annotated",
    )
    assert load_count == 1
    assert len(fake_model.predict_calls) == 2
    assert fake_model.predict_calls[0]["imgsz"] == 640
    assert fake_model.predict_calls[0]["max_det"] == 50


def test_detection_service_handles_load_and_inference_failures(tmp_path: Path) -> None:
    frame = _write_test_frame(tmp_path / "frame.jpg")

    def failing_loader(model_name: str) -> Any:
        raise DetectionServiceError(f"Offline: unable to download {model_name}")

    failing_service = DetectionService(
        preferred_device="cpu",
        model_loader=failing_loader,
    )
    with pytest.raises(DetectionServiceError, match="Offline"):
        failing_service.detect_frame(frame, frame_id="f1", video_id="v1")

    oom_service = DetectionService(
        preferred_device="cpu",
        model_loader=lambda _: _FakeYOLOModel(fail_on_predict=True),
    )
    with pytest.raises(DetectionServiceError, match="inference failed"):
        oom_service.detect_frame(
            frame,
            frame_id="f1",
            video_id="v1",
            annotated_output_dir=tmp_path / "ann",
        )

    with pytest.raises(DetectionServiceError, match="does not exist"):
        oom_service.detect_frame(tmp_path / "missing.jpg", frame_id="f2", video_id="v1")


def test_resolve_inference_device_respects_cuda_availability(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_inference_device("auto") == "cuda"
    assert resolve_inference_device("cuda") == "cuda"
    assert resolve_inference_device("cpu") == "cpu"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_inference_device("auto") == "cpu"
    with pytest.raises(DetectionServiceError):
        resolve_inference_device("cuda")


def test_detection_record_validation() -> None:
    valid = DetectionRecord(
        frame_id="f1",
        video_id="v1",
        class_name="person",
        confidence=0.85,
        bbox_x1=10.0,
        bbox_y1=15.0,
        bbox_x2=110.0,
        bbox_y2=215.0,
        model_name="yolov8n.pt",
    )
    assert valid.to_dict()["class_name"] == "person"

    with pytest.raises(ValueError):
        DetectionRecord(
            frame_id="f1",
            video_id="v1",
            class_name="person",
            confidence=1.2,
            bbox_x1=0.0,
            bbox_y1=0.0,
            bbox_x2=10.0,
            bbox_y2=10.0,
            model_name="yolov8n.pt",
        )

    with pytest.raises(ValueError):
        DetectionRecord(
            frame_id="f1",
            video_id="v1",
            class_name="car",
            confidence=0.7,
            bbox_x1=50.0,
            bbox_y1=10.0,
            bbox_x2=20.0,  # x1 > x2
            bbox_y2=40.0,
            model_name="yolov8n.pt",
        )
