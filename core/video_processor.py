"""Video ingestion and streaming frame extraction using OpenCV."""

from __future__ import annotations

import math
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Sequence

import cv2
import numpy as np

from config import CONFIG


class VideoProcessingError(RuntimeError):
    """Raised when a video file cannot be validated, opened, or decoded."""


@dataclass(frozen=True)
class VideoMetadata:
    """Metadata describing an ingested video file."""

    video_id: str
    filename: str
    file_path: Path
    fps: float
    total_frames: int
    duration_sec: float
    sample_interval_sec: float
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize video metadata for persistence or UI display."""
        data = asdict(self)
        data["file_path"] = str(self.file_path)
        return data


@dataclass(frozen=True)
class ExtractedFrame:
    """Metadata for a single extracted and persisted video frame."""

    frame_id: str
    video_id: str
    frame_number: int
    timestamp_sec: float
    captured_at: str
    image_path: Path
    width: int
    height: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize extracted frame metadata for persistence or UI display."""
        data = asdict(self)
        data["image_path"] = str(self.image_path)
        return data


def _format_utc_iso(dt: datetime) -> str:
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def generate_video_id(prefix: str = "vid") -> str:
    """Generate a unique identifier for an ingested video."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    short_uid = uuid.uuid4().hex[:8]
    return f"{prefix}_{stamp}_{short_uid}"


def validate_video_extension(
    filename: str,
    allowed_extensions: Sequence[str] = CONFIG.supported_video_extensions,
) -> str:
    """Validate that a filename has a supported video extension and return it lowercase."""
    if not filename or not filename.strip():
        raise VideoProcessingError("Video filename must not be empty.")
    ext = Path(filename).suffix.lower()
    normalized_allowed = tuple(e.lower() for e in allowed_extensions)
    if ext not in normalized_allowed:
        raise VideoProcessingError(
            f"Unsupported video format '{ext or '<none>'}'. "
            f"Supported formats: {', '.join(normalized_allowed)}."
        )
    return ext


def save_uploaded_video(
    filename: str,
    data: bytes,
    output_dir: Path | str | None = None,
    video_id: str | None = None,
) -> tuple[str, Path]:
    """Validate and save uploaded video bytes into the project data directory."""
    ext = validate_video_extension(filename)
    if not data:
        raise VideoProcessingError("Uploaded video file is empty.")

    resolved_id = video_id or generate_video_id()
    safe_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(filename).stem).strip("_") or "video"
    target_dir = Path(output_dir) if output_dir is not None else CONFIG.uploaded_videos_dir
    target_dir.mkdir(parents=True, exist_ok=True)

    target_path = target_dir / f"{resolved_id}_{safe_stem[:40]}{ext}"
    target_path.write_bytes(data)
    return resolved_id, target_path


def resize_frame_if_needed(
    frame: np.ndarray,
    max_width: int = CONFIG.max_frame_width,
    max_height: int = CONFIG.max_frame_height,
) -> np.ndarray:
    """Downscale a frame preserving aspect ratio if it exceeds max dimensions."""
    if max_width <= 0 or max_height <= 0:
        raise ValueError("max_width and max_height must be positive integers.")

    height, width = frame.shape[:2]
    if width <= max_width and height <= max_height:
        return frame

    scale = min(max_width / float(width), max_height / float(height))
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    return cv2.resize(frame, (new_width, new_height), interpolation=cv2.INTER_AREA)


def inspect_video(
    video_path: Path | str,
    sample_interval_sec: float | None = None,
    video_id: str | None = None,
) -> VideoMetadata:
    """Validate a video file with OpenCV and extract stream metadata."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        raise VideoProcessingError(f"Video file does not exist: '{path}'.")

    validate_video_extension(path.name)
    interval = (
        CONFIG.frame_sample_interval_sec
        if sample_interval_sec is None
        else float(sample_interval_sec)
    )
    if interval <= 0:
        raise ValueError("sample_interval_sec must be greater than 0.")

    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise VideoProcessingError(f"Unable to open video file: '{path}'.")

        raw_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = raw_fps if (raw_fps > 0.0 and not math.isnan(raw_fps)) else 30.0
        reported_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise VideoProcessingError(
                f"Video '{path.name}' contains no readable frames."
            )

        height, width = first_frame.shape[:2]
        total_frames = max(reported_total, 1)
        duration_sec = round(total_frames / fps, 3)

        return VideoMetadata(
            video_id=video_id or generate_video_id(),
            filename=path.name,
            file_path=path,
            fps=round(fps, 3),
            total_frames=total_frames,
            duration_sec=duration_sec,
            sample_interval_sec=interval,
            width=int(width),
            height=int(height),
        )
    finally:
        cap.release()


def iter_extracted_frames(
    video_path: Path | str,
    video_id: str | None = None,
    sample_interval_sec: float | None = None,
    output_dir: Path | str | None = None,
    max_width: int = CONFIG.max_frame_width,
    max_height: int = CONFIG.max_frame_height,
    start_time: datetime | None = None,
) -> Iterator[ExtractedFrame]:
    """Stream frames from a video at `sample_interval_sec` and save them to disk.

    Reads sequentially and writes each sampled frame directly to disk so all video
    frames are never held in memory simultaneously.
    """
    metadata = inspect_video(
        video_path=video_path,
        sample_interval_sec=sample_interval_sec,
        video_id=video_id,
    )
    resolved_output_dir = (
        Path(output_dir)
        if output_dir is not None
        else CONFIG.extracted_frames_dir / metadata.video_id
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    frame_step = max(1, int(round(metadata.fps * metadata.sample_interval_sec)))
    base_time = start_time or datetime.now(timezone.utc)

    cap = cv2.VideoCapture(str(metadata.file_path))
    extracted_count = 0
    frame_index = 0
    try:
        if not cap.isOpened():
            raise VideoProcessingError(
                f"Unable to open video file for extraction: '{metadata.file_path}'."
            )

        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            if frame_index % frame_step == 0:
                processed = resize_frame_if_needed(
                    frame, max_width=max_width, max_height=max_height
                )
                out_height, out_width = processed.shape[:2]
                frame_id = f"{metadata.video_id}_frame_{frame_index:06d}"
                image_path = resolved_output_dir / f"{frame_id}.jpg"

                saved = cv2.imwrite(
                    str(image_path),
                    processed,
                    [int(cv2.IMWRITE_JPEG_QUALITY), 90],
                )
                if not saved:
                    raise VideoProcessingError(
                        f"Failed to write extracted frame to '{image_path}'."
                    )

                timestamp_sec = round(frame_index / metadata.fps, 3)
                captured_at = _format_utc_iso(
                    base_time + timedelta(seconds=timestamp_sec)
                )
                extracted_count += 1
                yield ExtractedFrame(
                    frame_id=frame_id,
                    video_id=metadata.video_id,
                    frame_number=frame_index,
                    timestamp_sec=timestamp_sec,
                    captured_at=captured_at,
                    image_path=image_path,
                    width=int(out_width),
                    height=int(out_height),
                )

            frame_index += 1
    finally:
        cap.release()

    if extracted_count == 0:
        raise VideoProcessingError(
            f"No frames could be extracted from '{metadata.file_path.name}'."
        )


def extract_frames(
    video_path: Path | str,
    video_id: str | None = None,
    sample_interval_sec: float | None = None,
    output_dir: Path | str | None = None,
    max_width: int = CONFIG.max_frame_width,
    max_height: int = CONFIG.max_frame_height,
    start_time: datetime | None = None,
) -> tuple[VideoMetadata, list[ExtractedFrame]]:
    """Inspect a video and extract sampled frames to disk."""
    metadata = inspect_video(
        video_path=video_path,
        sample_interval_sec=sample_interval_sec,
        video_id=video_id,
    )
    frames = list(
        iter_extracted_frames(
            video_path=metadata.file_path,
            video_id=metadata.video_id,
            sample_interval_sec=metadata.sample_interval_sec,
            output_dir=output_dir,
            max_width=max_width,
            max_height=max_height,
            start_time=start_time,
        )
    )
    return metadata, frames
