"""Unit tests for the lazy-loaded BLIP image captioning service (mocked)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from PIL import Image

from core.captioning_service import (
    BackgroundCaptionWorker,
    CaptionBatchResult,
    CaptionRecord,
    CaptioningService,
    CaptioningServiceError,
    _default_blip_loader,
    select_frames_for_captioning,
)
from core.video_processor import ExtractedFrame, VideoMetadata
from database.db_manager import (
    get_captioned_frame_ids,
    get_captions_by_video,
    initialize_database,
    insert_caption_records,
    insert_frame_records,
    insert_video_record,
)


class _FakeProcessor:
    """Lightweight mock mimicking Hugging Face BlipProcessor."""

    def __init__(self, decoded_text: str = "a person walking past a parked car") -> None:
        self.decoded_text = decoded_text
        self.calls: int = 0

    def __call__(self, images: Any, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        assert isinstance(images, Image.Image)
        assert return_tensors == "pt"
        self.calls += 1
        return {"pixel_values": torch.zeros((1, 3, 8, 8), dtype=torch.float32)}

    def decode(self, token_ids: Any, skip_special_tokens: bool = True) -> str:
        assert skip_special_tokens is True
        return self.decoded_text


class _FakeBlipModel:
    """Lightweight mock mimicking BlipForConditionalGeneration."""

    def __init__(self, fail_on_generate: bool = False, empty_decode: bool = False) -> None:
        self.dtype = torch.float32
        self.fail_on_generate = fail_on_generate
        self.empty_decode = empty_decode
        self.generate_calls: list[dict[str, Any]] = []

    def generate(self, **kwargs: Any) -> torch.Tensor:
        self.generate_calls.append(kwargs)
        if self.fail_on_generate:
            raise RuntimeError("Simulated BLIP inference failure")
        return torch.tensor([[101, 102, 103]])


def _write_sample_image(path: Path) -> Path:
    img = Image.new("RGB", (320, 240), color=(30, 80, 140))
    img.save(path, format="JPEG")
    return path


def test_captioning_service_loads_lazily_and_reuses_model(tmp_path: Path) -> None:
    frame_a = _write_sample_image(tmp_path / "f_a.jpg")
    frame_b = _write_sample_image(tmp_path / "f_b.jpg")
    processor = _FakeProcessor("a drone view of a perimeter road")
    model = _FakeBlipModel()
    load_count = 0

    def fake_loader(model_name: str, device: str) -> tuple[Any, Any]:
        nonlocal load_count
        load_count += 1
        assert model_name == "Salesforce/blip-image-captioning-base"
        assert device == "cpu"
        return processor, model

    service = CaptioningService(
        model_name="Salesforce/blip-image-captioning-base",
        max_new_tokens=40,
        preferred_device="cpu",
        model_loader=fake_loader,
    )

    assert not service.is_loaded
    assert load_count == 0

    record = service.caption_frame(
        {
            "frame_id": "vid1_frame_000000",
            "video_id": "vid1",
            "timestamp_sec": 0.0,
            "captured_at": "2026-12-01T18:00:00Z",
            "image_path": str(frame_a),
        }
    )
    assert service.is_loaded
    assert load_count == 1
    assert isinstance(record, CaptionRecord)
    assert record.caption_text == "a drone view of a perimeter road"
    assert record.model_name == "Salesforce/blip-image-captioning-base"

    # Second call reuses the already-loaded processor & model
    second_caption = service.caption_image(frame_b)
    assert second_caption == "a drone view of a perimeter road"
    assert load_count == 1
    assert len(model.generate_calls) == 2
    assert model.generate_calls[0]["max_new_tokens"] == 40
    assert model.generate_calls[0]["num_beams"] == 1


def test_captioning_supports_numpy_and_pil_inputs() -> None:
    processor = _FakeProcessor("a parked truck near a warehouse")
    model = _FakeBlipModel()
    service = CaptioningService(
        preferred_device="cpu",
        model_loader=lambda *_: (processor, model),
    )

    bgr_array = np.zeros((120, 160, 3), dtype=np.uint8)
    assert service.caption_image(bgr_array) == "a parked truck near a warehouse"

    pil_img = Image.new("RGB", (100, 100), color=(200, 200, 200))
    assert service.caption_image(pil_img) == "a parked truck near a warehouse"


def test_captioning_handles_invalid_images_and_errors(tmp_path: Path) -> None:
    processor = _FakeProcessor("unused")
    model = _FakeBlipModel()
    service = CaptioningService(
        preferred_device="cpu",
        model_loader=lambda *_: (processor, model),
    )

    with pytest.raises(CaptioningServiceError, match="does not exist"):
        service.caption_image(tmp_path / "missing.jpg")

    corrupt = tmp_path / "corrupt.jpg"
    corrupt.write_bytes(b"not-an-image")
    with pytest.raises(CaptioningServiceError, match="Unable to decode"):
        service.caption_image(corrupt)

    with pytest.raises(CaptioningServiceError, match="empty or invalid"):
        service.caption_image(np.array([], dtype=np.uint8))

    # Model load/download error
    offline_service = CaptioningService(
        preferred_device="cpu",
        model_loader=lambda m, d: (_ for _ in ()).throw(
            CaptioningServiceError(f"Offline: cannot download {m} for {d}")
        ),
    )
    valid_img = _write_sample_image(tmp_path / "valid.jpg")
    with pytest.raises(CaptioningServiceError, match="Offline"):
        offline_service.caption_image(valid_img)

    # Inference error
    failing_inf_service = CaptioningService(
        preferred_device="cpu",
        model_loader=lambda *_: (_FakeProcessor(), _FakeBlipModel(fail_on_generate=True)),
    )
    with pytest.raises(CaptioningServiceError, match="caption generation failed"):
        failing_inf_service.caption_image(valid_img)

    # Empty caption is rejected rather than fabricated
    empty_cap_service = CaptioningService(
        preferred_device="cpu",
        model_loader=lambda *_: (_FakeProcessor("   "), _FakeBlipModel()),
    )
    with pytest.raises(CaptioningServiceError, match="empty caption"):
        empty_cap_service.caption_image(valid_img)


def test_captioning_device_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    cuda_service = CaptioningService(
        preferred_device="auto",
        model_loader=lambda *_: (_FakeProcessor(), _FakeBlipModel()),
    )
    assert cuda_service.device == "cuda"

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    cpu_service = CaptioningService(
        preferred_device="auto",
        model_loader=lambda *_: (_FakeProcessor(), _FakeBlipModel()),
    )
    assert cpu_service.device == "cpu"

    explicit_cuda = CaptioningService(
        preferred_device="cuda",
        model_loader=lambda *_: (_FakeProcessor(), _FakeBlipModel()),
    )
    with pytest.raises(CaptioningServiceError, match="CUDA is not available"):
        _ = explicit_cuda.device


def test_select_frames_for_captioning_sampling_dedup_and_cap() -> None:
    frames = [{"frame_id": f"f_{i}", "frame_number": i} for i in range(10)]

    # Sample every 2nd frame -> [0, 2, 4, 6, 8], skip f_2, cap at 3 -> [0, 4, 6]
    selected = select_frames_for_captioning(
        frames=frames,
        sample_step=2,
        max_frames=3,
        existing_captioned_ids={"f_2"},
        regenerate=False,
    )
    assert [f["frame_id"] for f in selected] == ["f_0", "f_4", "f_6"]

    # When regenerate=True, f_2 is included
    regen = select_frames_for_captioning(
        frames=frames,
        sample_step=2,
        max_frames=3,
        existing_captioned_ids={"f_2"},
        regenerate=True,
    )
    assert [f["frame_id"] for f in regen] == ["f_0", "f_2", "f_4"]

    # Explicit frame selection overrides sample_step
    manual = select_frames_for_captioning(
        frames=frames,
        sample_step=5,
        max_frames=5,
        selected_frame_ids=["f_3", "f_7"],
        existing_captioned_ids=set(),
        regenerate=False,
    )
    assert [f["frame_id"] for f in manual] == ["f_3", "f_7"]


def test_captioning_auto_cuda_fallback_to_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    frame_img = _write_sample_image(tmp_path / "fallback.jpg")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    seen_devices: list[str] = []

    def flaky_cuda_loader(model_name: str, device: str) -> tuple[Any, Any]:
        seen_devices.append(device)
        if device == "cuda":
            raise CaptioningServiceError("Simulated CUDA OOM during model load")
        return _FakeProcessor("cpu fallback caption"), _FakeBlipModel()

    service = CaptioningService(
        preferred_device="auto",
        model_loader=flaky_cuda_loader,
    )
    caption = service.caption_image(frame_img)

    assert seen_devices == ["cuda", "cpu"]
    assert service.device == "cpu"
    assert caption == "cpu fallback caption"


def test_default_blip_loader_uses_local_cache_first_and_handles_download_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sys
    import types

    calls: list[dict[str, Any]] = []

    class _FakeModelObj:
        def to(self, **kwargs: Any) -> "_FakeModelObj":
            calls.append({"to": kwargs})
            return self

        def eval(self) -> None:
            calls.append({"eval": True})

    class _FakeProcCls:
        @staticmethod
        def from_pretrained(model_name: str, **kwargs: Any) -> str:
            calls.append({"proc": model_name, "kwargs": kwargs})
            if not kwargs.get("local_files_only"):
                raise RuntimeError("Hub offline")
            return "cached-processor"

    class _FakeModelCls:
        @staticmethod
        def from_pretrained(model_name: str, **kwargs: Any) -> _FakeModelObj:
            calls.append({"model": model_name, "kwargs": kwargs})
            return _FakeModelObj()

    fake_transformers = types.SimpleNamespace(
        BlipProcessor=_FakeProcCls,
        BlipForConditionalGeneration=_FakeModelCls,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)

    proc, _ = _default_blip_loader("Salesforce/blip-image-captioning-base", "cpu")
    assert proc == "cached-processor"
    assert calls[0]["kwargs"] == {"local_files_only": True}
    assert calls[1]["kwargs"] == {"local_files_only": True}

    # Now simulate cache miss AND offline download error
    class _FailingProcCls:
        @staticmethod
        def from_pretrained(model_name: str, **kwargs: Any) -> str:
            raise OSError("Model weights unavailable offline")

    fake_failing = types.SimpleNamespace(
        BlipProcessor=_FailingProcCls,
        BlipForConditionalGeneration=_FakeModelCls,
    )
    monkeypatch.setitem(sys.modules, "transformers", fake_failing)

    with pytest.raises(CaptioningServiceError, match="Failed to load or download BLIP model"):
        _default_blip_loader("Salesforce/blip-image-captioning-base", "cpu")


def test_batch_captioning_sqlite_persistence_dedup_regeneration_and_partial_errors(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "batch_captions.db"
    initialize_database(db_path)

    video = VideoMetadata(
        video_id="vid_batch_1",
        filename="lot_patrol.mp4",
        file_path=tmp_path / "lot_patrol.mp4",
        fps=10.0,
        total_frames=30,
        duration_sec=3.0,
        sample_interval_sec=1.0,
        width=640,
        height=360,
    )
    insert_video_record(video, extracted_frame_count=3, status="PROCESSED", db_path=db_path)

    img0 = _write_sample_image(tmp_path / "f0.jpg")
    img2 = _write_sample_image(tmp_path / "f2.jpg")
    missing_img1 = tmp_path / "f1_missing.jpg"

    extracted = [
        ExtractedFrame(
            frame_id="vid_batch_1_frame_000000",
            video_id="vid_batch_1",
            frame_number=0,
            timestamp_sec=0.0,
            captured_at="2026-12-02T12:00:00Z",
            image_path=img0,
            width=640,
            height=360,
        ),
        ExtractedFrame(
            frame_id="vid_batch_1_frame_000010",
            video_id="vid_batch_1",
            frame_number=10,
            timestamp_sec=1.0,
            captured_at="2026-12-02T12:00:01Z",
            image_path=missing_img1,
            width=640,
            height=360,
        ),
        ExtractedFrame(
            frame_id="vid_batch_1_frame_000020",
            video_id="vid_batch_1",
            frame_number=20,
            timestamp_sec=2.0,
            captured_at="2026-12-02T12:00:02Z",
            image_path=img2,
            width=640,
            height=360,
        ),
    ]
    insert_frame_records(extracted, db_path=db_path)

    model_name = "Salesforce/blip-image-captioning-base"
    processor = _FakeProcessor("security perimeter view with vehicle")
    service = CaptioningService(
        model_name=model_name,
        preferred_device="cpu",
        model_loader=lambda *_: (processor, _FakeBlipModel()),
    )

    frame_dicts = [f.to_dict() for f in extracted]
    progress_events: list[int] = []
    batch_res = service.caption_frames(
        frame_dicts,
        on_progress=lambda idx, total, frame: progress_events.append(idx),
        on_record=lambda rec: insert_caption_records(
            [rec], replace_existing=False, db_path=db_path
        ),
    )

    assert isinstance(batch_res, CaptionBatchResult)
    assert progress_events == [1, 2, 3]
    assert len(batch_res.records) == 2
    assert len(batch_res.failures) == 1
    assert batch_res.failures[0][0] == "vid_batch_1_frame_000010"

    # Verify SQLite persistence and missing frame is never fabricated
    persisted = get_captions_by_video("vid_batch_1", db_path=db_path)
    assert [row["frame_id"] for row in persisted] == [
        "vid_batch_1_frame_000000",
        "vid_batch_1_frame_000020",
    ]
    assert [row["timestamp_sec"] for row in persisted] == [0.0, 2.0]

    # Duplicate prevention skips already-captioned frames unless regenerate=True
    existing_ids = get_captioned_frame_ids("vid_batch_1", model_name, db_path=db_path)
    queued_no_regen = select_frames_for_captioning(
        frame_dicts,
        sample_step=1,
        max_frames=10,
        existing_captioned_ids=existing_ids,
        regenerate=False,
    )
    assert [f["frame_id"] for f in queued_no_regen] == ["vid_batch_1_frame_000010"]

    # Explicit regeneration includes previously captioned frames and updates text in place
    processor.decoded_text = "updated scene caption after regeneration"
    queued_regen = select_frames_for_captioning(
        [frame_dicts[0]],
        sample_step=1,
        max_frames=10,
        existing_captioned_ids=existing_ids,
        regenerate=True,
    )
    regen_res = service.caption_frames(
        queued_regen,
        on_record=lambda rec: insert_caption_records(
            [rec], replace_existing=True, db_path=db_path
        ),
    )
    assert len(regen_res.records) == 1
    updated = get_captions_by_video("vid_batch_1", db_path=db_path)
    assert len(updated) == 2
    assert updated[0]["caption_text"] == "updated scene caption after regeneration"


def test_caption_frames_empty_list_does_not_load_model() -> None:
    called = False

    def fail_if_called(model_name: str, device: str) -> tuple[Any, Any]:
        nonlocal called
        called = True
        return _FakeProcessor(), _FakeBlipModel()

    service = CaptioningService(preferred_device="cpu", model_loader=fail_if_called)
    empty_res = service.caption_frames([])

    assert empty_res.records == ()
    assert empty_res.failures == ()
    assert not service.is_loaded
    assert called is False


def test_background_caption_worker_startup_dedup_and_error_handling(tmp_path: Path) -> None:
    import time

    db_path = tmp_path / "bg_worker.db"
    initialize_database(db_path)

    video = VideoMetadata(
        video_id="vid_bg_1",
        filename="patrol_bg.mp4",
        file_path=tmp_path / "patrol_bg.mp4",
        fps=10.0,
        total_frames=20,
        duration_sec=2.0,
        sample_interval_sec=1.0,
        width=640,
        height=360,
    )
    insert_video_record(video, extracted_frame_count=2, status="PROCESSED", db_path=db_path)
    img0 = _write_sample_image(tmp_path / "bg0.jpg")
    missing_img1 = tmp_path / "bg1_missing.jpg"

    frames = [
        ExtractedFrame(
            frame_id="vid_bg_1_frame_000000",
            video_id="vid_bg_1",
            frame_number=0,
            timestamp_sec=0.0,
            captured_at="2026-12-03T00:00:00Z",
            image_path=img0,
            width=640,
            height=360,
        ),
        ExtractedFrame(
            frame_id="vid_bg_1_frame_000010",
            video_id="vid_bg_1",
            frame_number=10,
            timestamp_sec=1.0,
            captured_at="2026-12-03T00:00:01Z",
            image_path=missing_img1,
            width=640,
            height=360,
        ),
    ]
    insert_frame_records(frames, db_path=db_path)

    load_count = 0
    processor = _FakeProcessor("background worker scene caption")

    def counting_loader(model_name: str, device: str) -> tuple[Any, Any]:
        nonlocal load_count
        load_count += 1
        return processor, _FakeBlipModel()

    service = CaptioningService(preferred_device="cpu", model_loader=counting_loader)
    worker = BackgroundCaptionWorker(caption_service=service, db_path=db_path)
    worker.start()
    worker.start()  # Idempotent: must not start duplicate worker or reload model

    for _ in range(30):
        if worker.get_status()["state"] == "ready":
            break
        time.sleep(0.05)

    assert load_count == 1
    assert worker.get_status()["state"] == "ready"

    frame_dicts = [f.to_dict() for f in frames]
    added = worker.enqueue_frames("vid_bg_1", frame_dicts, regenerate=False)
    assert added == 2

    for _ in range(40):
        st_snap = worker.get_status()
        if st_snap["queued_count"] == 0 and st_snap["state"] == "ready":
            break
        time.sleep(0.05)

    snap = worker.get_status()
    assert snap["completed_count"] == 1
    assert snap["saved_count"] == 1
    assert snap["failed_count"] == 1
    assert "vid_bg_1_frame_000010" in str(snap["last_error"])

    # Duplicate prevention skips already-captioned frame_000000 unless regenerate=True
    re_added = worker.enqueue_frames("vid_bg_1", [frame_dicts[0]], regenerate=False)
    assert re_added == 0

    persisted = get_captions_by_video("vid_bg_1", db_path=db_path)
    assert len(persisted) == 1
    assert persisted[0]["caption_text"] == "background worker scene caption"
    worker.stop()


def test_background_caption_worker_handles_model_load_failure(tmp_path: Path) -> None:
    import time

    db_path = tmp_path / "bg_fail.db"
    initialize_database(db_path)

    def failing_loader(model_name: str, device: str) -> tuple[Any, Any]:
        raise CaptioningServiceError("Offline: BLIP weights missing")

    service = CaptioningService(preferred_device="cpu", model_loader=failing_loader)
    worker = BackgroundCaptionWorker(caption_service=service, db_path=db_path)
    worker.start()

    for _ in range(30):
        if worker.get_status()["state"] == "error":
            break
        time.sleep(0.05)

    snap = worker.get_status()
    assert snap["state"] == "error"
    assert "Offline" in str(snap["last_error"])
    worker.stop()
