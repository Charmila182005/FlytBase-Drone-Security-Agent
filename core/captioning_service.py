"""Lazy-loaded BLIP image captioning service for patrol frame scene summaries."""

from __future__ import annotations

import queue
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, UnidentifiedImageError

from config import CONFIG
from core.detection_service import DetectionServiceError, resolve_inference_device


class CaptioningServiceError(RuntimeError):
    """Raised when BLIP model loading, image decoding, or inference fails."""


@dataclass(frozen=True)
class CaptionRecord:
    """Validated natural-language scene caption generated for an extracted frame."""

    frame_id: str
    video_id: str
    timestamp_sec: float
    captured_at: str
    caption_text: str
    model_name: str

    def __post_init__(self) -> None:
        validate_caption_record(self)

    def to_dict(self) -> dict[str, Any]:
        """Serialize caption fields into a plain dictionary."""
        return asdict(self)


def validate_caption_record(record: CaptionRecord) -> None:
    """Validate required fields and numeric constraints for a CaptionRecord."""
    if not record.frame_id or not record.frame_id.strip():
        raise ValueError("frame_id must be a non-empty string.")
    if not record.video_id or not record.video_id.strip():
        raise ValueError("video_id must be a non-empty string.")
    if record.timestamp_sec < 0.0:
        raise ValueError(f"timestamp_sec must be non-negative: {record.timestamp_sec}")
    if not record.captured_at or not record.captured_at.strip():
        raise ValueError("captured_at must be a non-empty timestamp string.")
    if not record.caption_text or not record.caption_text.strip():
        raise ValueError("caption_text must be a non-empty string.")
    if not record.model_name or not record.model_name.strip():
        raise ValueError("model_name must be a non-empty string.")


def _load_rgb_pil_image(
    image_source: Path | str | Image.Image | np.ndarray,
) -> Image.Image:
    """Validate and convert an image path, PIL Image, or numpy array into RGB PIL Image."""
    if isinstance(image_source, Image.Image):
        if image_source.width <= 0 or image_source.height <= 0:
            raise CaptioningServiceError("Provided PIL Image has invalid dimensions.")
        return image_source.convert("RGB")

    if isinstance(image_source, np.ndarray):
        if image_source.size == 0 or image_source.ndim not in (2, 3):
            raise CaptioningServiceError("Provided numpy frame array is empty or invalid.")
        if image_source.ndim == 2:
            return Image.fromarray(image_source).convert("RGB")
        if image_source.shape[2] == 3:
            # OpenCV frames are BGR by default; convert channel order to RGB.
            rgb_array = image_source[:, :, ::-1]
            return Image.fromarray(rgb_array.astype(np.uint8, copy=False), mode="RGB")
        if image_source.shape[2] == 4:
            rgba_array = image_source[:, :, [2, 1, 0, 3]]
            return Image.fromarray(rgba_array.astype(np.uint8, copy=False), mode="RGBA").convert("RGB")
        raise CaptioningServiceError(
            f"Unsupported channel count for numpy frame: {image_source.shape[2]}."
        )

    if isinstance(image_source, (Path, str)):
        path = Path(image_source)
        if not path.exists() or not path.is_file():
            raise CaptioningServiceError(f"Frame image does not exist: '{path}'.")
        try:
            with Image.open(path) as img:
                return img.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise CaptioningServiceError(
                f"Unable to decode image '{path}': {exc}"
            ) from exc

    raise CaptioningServiceError(
        f"Unsupported image source type: {type(image_source).__name__}."
    )


@dataclass(frozen=True)
class CaptionBatchResult:
    """Summary of a batch BLIP captioning run across multiple extracted frames."""

    records: tuple[CaptionRecord, ...]
    failures: tuple[tuple[str, str], ...]
    device_used: str


def _default_blip_loader(model_name: str, device: str) -> tuple[Any, Any]:
    """Lazily import Transformers & PyTorch and load BLIP processor and model."""
    try:
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor
    except (ImportError, OSError) as exc:
        raise CaptioningServiceError(
            "transformers and torch are required for BLIP image captioning."
        ) from exc

    try:
        try:
            # Prefer cached local model files first to avoid network timeouts when offline.
            processor = BlipProcessor.from_pretrained(model_name, local_files_only=True)
            model = BlipForConditionalGeneration.from_pretrained(
                model_name, local_files_only=True
            )
        except Exception:
            processor = BlipProcessor.from_pretrained(model_name)
            model = BlipForConditionalGeneration.from_pretrained(model_name)

        if device.startswith("cuda"):
            model = model.to(device=device, dtype=torch.float16)
        else:
            model = model.to(device=device)
        model.eval()
        return processor, model
    except Exception as exc:
        raise CaptioningServiceError(
            f"Failed to load or download BLIP model '{model_name}' on device '{device}': {exc}. "
            "Verify network connectivity, PyTorch/CUDA runtime, or local Hugging Face cache."
        ) from exc


def select_frames_for_captioning(
    frames: Sequence[Mapping[str, Any]],
    sample_step: int = 1,
    max_frames: int = 10,
    selected_frame_ids: Sequence[str] | None = None,
    existing_captioned_ids: set[str] | None = None,
    regenerate: bool = False,
) -> list[dict[str, Any]]:
    """Select a bounded subset of extracted frames for BLIP caption generation."""
    if sample_step <= 0:
        raise ValueError("sample_step must be a positive integer.")
    if max_frames <= 0:
        raise ValueError("max_frames must be a positive integer.")

    if selected_frame_ids:
        wanted = set(selected_frame_ids)
        candidates = [dict(f) for f in frames if str(f["frame_id"]) in wanted]
    else:
        candidates = [dict(f) for f in frames[::sample_step]]

    already_done = existing_captioned_ids or set()
    if not regenerate and already_done:
        candidates = [f for f in candidates if str(f["frame_id"]) not in already_done]

    return candidates[:max_frames]


class CaptioningService:
    """Lazy-loaded Hugging Face BLIP captioning service tuned for 6GB GPUs or CPU."""

    def __init__(
        self,
        model_name: str = CONFIG.blip_model_name,
        max_new_tokens: int = CONFIG.blip_max_new_tokens,
        preferred_device: str = CONFIG.device,
        model_loader: Callable[[str, str], tuple[Any, Any]] | None = None,
    ) -> None:
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer.")

        self.model_name = model_name.strip()
        self.max_new_tokens = int(max_new_tokens)
        self.preferred_device = preferred_device
        self._model_loader = model_loader or _default_blip_loader
        self._processor: Any | None = None
        self._model: Any | None = None
        self._resolved_device: str | None = None

    @property
    def is_loaded(self) -> bool:
        """Return True once the BLIP processor and model have been loaded."""
        return self._processor is not None and self._model is not None

    @property
    def device(self) -> str:
        """Return the resolved inference device ('cuda' or 'cpu')."""
        if self._resolved_device is None:
            try:
                self._resolved_device = resolve_inference_device(self.preferred_device)
            except (DetectionServiceError, OSError) as exc:
                raise CaptioningServiceError(str(exc)) from exc
        return self._resolved_device

    def ensure_loaded(self) -> tuple[Any, Any]:
        """Lazily load and cache the BLIP processor and model on first use."""
        if not self.is_loaded:
            device = self.device
            auto_mode = (self.preferred_device or "auto").strip().lower() == "auto"
            try:
                self._processor, self._model = self._model_loader(self.model_name, device)
            except Exception as cuda_exc:
                if auto_mode and device.startswith("cuda"):
                    self._resolved_device = "cpu"
                    try:
                        self._processor, self._model = self._model_loader(
                            self.model_name, "cpu"
                        )
                    except CaptioningServiceError:
                        raise
                    except Exception as cpu_exc:
                        raise CaptioningServiceError(
                            f"Failed to load BLIP on CUDA ({cuda_exc}) and CPU ({cpu_exc})."
                        ) from cpu_exc
                elif isinstance(cuda_exc, CaptioningServiceError):
                    raise
                else:
                    raise CaptioningServiceError(
                        f"Failed to load BLIP model '{self.model_name}': {cuda_exc}"
                    ) from cuda_exc
        return self._processor, self._model

    def caption_image(
        self,
        image_source: Path | str | Image.Image | np.ndarray,
    ) -> str:
        """Generate a natural-language caption for a single image/frame."""
        rgb_image = _load_rgb_pil_image(image_source)
        processor, model = self.ensure_loaded()
        device = self.device

        try:
            import torch
        except (ImportError, OSError) as exc:
            raise CaptioningServiceError(
                "PyTorch is required for BLIP caption generation."
            ) from exc

        inputs: Any = None
        outputs: Any = None
        try:
            raw_inputs = processor(images=rgb_image, return_tensors="pt")
            model_dtype = getattr(model, "dtype", None)
            if isinstance(raw_inputs, Mapping):
                prepared: dict[str, Any] = {}
                for key, val in raw_inputs.items():
                    if hasattr(val, "to"):
                        if (
                            device.startswith("cuda")
                            and model_dtype == torch.float16
                            and hasattr(val, "is_floating_point")
                            and val.is_floating_point()
                        ):
                            prepared[key] = val.to(device=device, dtype=torch.float16)
                        else:
                            prepared[key] = val.to(device=device)
                    else:
                        prepared[key] = val
                inputs = prepared
            else:
                inputs = raw_inputs

            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=self.max_new_tokens,
                    num_beams=1,
                )

            if outputs is None or len(outputs) == 0:
                raise CaptioningServiceError("BLIP model returned no output tokens.")

            caption = str(processor.decode(outputs[0], skip_special_tokens=True)).strip()
            if not caption:
                raise CaptioningServiceError("BLIP model generated an empty caption.")
            return caption
        except CaptioningServiceError:
            raise
        except Exception as exc:
            raise CaptioningServiceError(
                f"BLIP caption generation failed: {exc}"
            ) from exc
        finally:
            del inputs, outputs
            if device.startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def caption_frame(self, frame: Mapping[str, Any]) -> CaptionRecord:
        """Generate and return a validated CaptionRecord for an extracted frame mapping."""
        required = ("frame_id", "video_id", "timestamp_sec", "captured_at", "image_path")
        missing = [key for key in required if key not in frame]
        if missing:
            raise ValueError(f"Frame metadata missing required fields: {missing}")

        caption_text = self.caption_image(Path(str(frame["image_path"])))
        return CaptionRecord(
            frame_id=str(frame["frame_id"]),
            video_id=str(frame["video_id"]),
            timestamp_sec=float(frame["timestamp_sec"]),
            captured_at=str(frame["captured_at"]),
            caption_text=caption_text,
            model_name=self.model_name,
        )

    def caption_frames(
        self,
        frames: Sequence[Mapping[str, Any]],
        on_progress: Callable[[int, int, Mapping[str, Any]], None] | None = None,
        on_record: Callable[[CaptionRecord], None] | None = None,
    ) -> CaptionBatchResult:
        """Generate BLIP captions for a batch of frames, isolating per-frame failures."""
        if not frames:
            return CaptionBatchResult(
                records=(),
                failures=(),
                device_used=self._resolved_device or "unloaded",
            )

        self.ensure_loaded()
        records: list[CaptionRecord] = []
        failures: list[tuple[str, str]] = []
        total = len(frames)

        for idx, frame in enumerate(frames, start=1):
            if on_progress is not None:
                on_progress(idx, total, frame)
            frame_id = str(frame.get("frame_id", f"frame_{idx}"))
            try:
                record = self.caption_frame(frame)
                if on_record is not None:
                    on_record(record)
                records.append(record)
            except (CaptioningServiceError, ValueError, OSError) as exc:
                failures.append((frame_id, str(exc)))

        return CaptionBatchResult(
            records=tuple(records),
            failures=tuple(failures),
            device_used=self.device,
        )


class BackgroundCaptionWorker:
    """Thread-safe singleton background worker for eager BLIP startup & auto-captioning."""

    def __init__(
        self,
        caption_service: CaptioningService | None = None,
        db_path: Path | str = CONFIG.db_path,
    ) -> None:
        self.caption_service = caption_service or CaptioningService()
        self.db_path = Path(db_path)
        self._queue: queue.Queue[tuple[dict[str, Any], bool]] = queue.Queue()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._in_flight_ids: set[str] = set()

        self._state: str = "loading"
        self._device_used: str = "pending"
        self._queued_count: int = 0
        self._completed_count: int = 0
        self._saved_count: int = 0
        self._failed_count: int = 0
        self._active_frame_id: str | None = None
        self._last_error: str | None = None

    def start(self) -> None:
        """Start the single background daemon thread idempotently."""
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop_event.clear()
            self._thread = threading.Thread(
                target=self._run_loop,
                name="blip-caption-worker",
                daemon=True,
            )
            self._thread.start()

    def stop(self, timeout: float = 2.0) -> None:
        """Signal the background worker to stop and wait briefly."""
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _run_loop(self) -> None:
        from database.db_manager import DatabaseError, insert_caption_records

        try:
            self.caption_service.ensure_loaded()
            with self._lock:
                self._device_used = self.caption_service.device
                self._state = "ready"
                self._last_error = None
        except (CaptioningServiceError, ValueError, OSError) as exc:
            with self._lock:
                self._state = "error"
                self._device_used = "unavailable"
                self._last_error = str(exc)

        while not self._stop_event.is_set():
            try:
                frame, regenerate = self._queue.get(timeout=0.35)
            except queue.Empty:
                continue

            frame_id = str(frame.get("frame_id", ""))
            with self._lock:
                self._state = "processing"
                self._active_frame_id = frame_id

            try:
                record = self.caption_service.caption_frame(frame)
                saved = insert_caption_records(
                    [record],
                    replace_existing=regenerate,
                    db_path=self.db_path,
                )
                with self._lock:
                    self._completed_count += 1
                    self._saved_count += saved
                    self._last_error = None
            except (CaptioningServiceError, DatabaseError, ValueError, OSError) as exc:
                with self._lock:
                    self._failed_count += 1
                    self._last_error = f"{frame_id}: {exc}"
            finally:
                with self._lock:
                    self._in_flight_ids.discard(frame_id)
                    self._queued_count = max(0, self._queued_count - 1)
                    self._active_frame_id = None
                    if self._queued_count == 0 and self._state == "processing":
                        self._state = "ready" if self.caption_service.is_loaded else "error"
                self._queue.task_done()

    def enqueue_frames(
        self,
        video_id: str,
        frames: Sequence[Mapping[str, Any]],
        regenerate: bool = False,
    ) -> int:
        """Queue uncaptioned frames for background BLIP inference without duplicates."""
        if not frames:
            return 0
        from database.db_manager import get_captioned_frame_ids

        already_captioned = (
            set()
            if regenerate
            else get_captioned_frame_ids(
                video_id, self.caption_service.model_name, db_path=self.db_path
            )
        )

        added = 0
        with self._lock:
            for frame in frames:
                fid = str(frame.get("frame_id", ""))
                if not fid:
                    continue
                if not regenerate and fid in already_captioned:
                    continue
                if fid in self._in_flight_ids:
                    continue
                self._in_flight_ids.add(fid)
                self._queue.put((dict(frame), regenerate))
                self._queued_count += 1
                added += 1
        return added

    def get_status(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of BLIP model & background worker status."""
        with self._lock:
            return {
                "state": self._state,
                "is_loaded": self.caption_service.is_loaded,
                "model_name": self.caption_service.model_name,
                "device": self._device_used,
                "queued_count": self._queued_count,
                "completed_count": self._completed_count,
                "saved_count": self._saved_count,
                "failed_count": self._failed_count,
                "active_frame_id": self._active_frame_id,
                "last_error": self._last_error,
            }
