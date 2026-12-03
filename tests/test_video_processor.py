"""Unit tests for OpenCV video ingestion and streaming frame extraction."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest

from core.video_processor import (
    VideoProcessingError,
    extract_frames,
    inspect_video,
    iter_extracted_frames,
    resize_frame_if_needed,
    save_uploaded_video,
    validate_video_extension,
)


def _create_synthetic_video(
    path: Path,
    fps: float = 10.0,
    num_frames: int = 30,
    width: int = 320,
    height: int = 240,
) -> Path:
    """Create a small synthetic video file in `path` using OpenCV."""
    fourcc_candidates = ("MJPG", "XVID") if path.suffix.lower() == ".avi" else ("mp4v", "avc1")
    for fourcc_name in fourcc_candidates:
        writer = cv2.VideoWriter(
            str(path),
            cv2.VideoWriter_fourcc(*fourcc_name),
            fps,
            (width, height),
        )
        if writer.isOpened():
            try:
                for idx in range(num_frames):
                    frame = np.zeros((height, width, 3), dtype=np.uint8)
                    frame[:, :, 1] = (idx * 7) % 255
                    cv2.putText(
                        frame,
                        f"F{idx}",
                        (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1.0,
                        (255, 255, 255),
                        2,
                    )
                    writer.write(frame)
            finally:
                writer.release()
            if path.exists() and path.stat().st_size > 0:
                return path
    raise RuntimeError(f"Unable to initialize OpenCV VideoWriter for '{path}'.")


def test_validate_video_extension_and_save_uploaded_video(tmp_path: Path) -> None:
    assert validate_video_extension("patrol_clip.MP4") == ".mp4"
    assert validate_video_extension("patrol_clip.avi") == ".avi"
    assert validate_video_extension("patrol_clip.mov") == ".mov"

    with pytest.raises(VideoProcessingError):
        validate_video_extension("notes.txt")
    with pytest.raises(VideoProcessingError):
        validate_video_extension("")

    with pytest.raises(VideoProcessingError):
        save_uploaded_video("empty.mp4", b"", output_dir=tmp_path)

    video_id, saved_path = save_uploaded_video(
        "north gate patrol.mp4",
        b"synthetic-bytes",
        output_dir=tmp_path,
    )
    assert video_id.startswith("vid_")
    assert saved_path.exists()
    assert saved_path.read_bytes() == b"synthetic-bytes"


def test_resize_frame_if_needed_preserves_aspect_ratio() -> None:
    large = np.zeros((1080, 1920, 3), dtype=np.uint8)
    resized = resize_frame_if_needed(large, max_width=960, max_height=540)
    assert resized.shape[:2] == (540, 960)

    small = np.zeros((240, 320, 3), dtype=np.uint8)
    unchanged = resize_frame_if_needed(small, max_width=960, max_height=540)
    assert unchanged.shape[:2] == (240, 320)


def test_extract_frames_at_interval_and_resize(tmp_path: Path) -> None:
    video_path = _create_synthetic_video(
        tmp_path / "patrol.avi",
        fps=10.0,
        num_frames=30,
        width=1280,
        height=720,
    )

    metadata, frames = extract_frames(
        video_path=video_path,
        video_id="vid_test_001",
        sample_interval_sec=1.0,
        output_dir=tmp_path / "frames",
        max_width=640,
        max_height=360,
        start_time=datetime(2026, 12, 1, 18, 0, 0, tzinfo=timezone.utc),
    )

    assert metadata.video_id == "vid_test_001"
    assert metadata.fps == 10.0
    assert metadata.total_frames == 30
    assert len(frames) == 3  # Frames 0, 10, 20 at 10 fps and 1.0s interval

    frame_numbers = [f.frame_number for f in frames]
    assert frame_numbers == [0, 10, 20]
    assert [f.timestamp_sec for f in frames] == [0.0, 1.0, 2.0]
    assert len({f.frame_id for f in frames}) == 3

    for frame in frames:
        assert frame.image_path.exists()
        assert frame.width == 640
        assert frame.height == 360


def test_iter_extracted_frames_streams_sequentially(tmp_path: Path) -> None:
    video_path = _create_synthetic_video(
        tmp_path / "stream.avi",
        fps=5.0,
        num_frames=10,
        width=320,
        height=240,
    )

    gen = iter_extracted_frames(
        video_path=video_path,
        sample_interval_sec=1.0,
        output_dir=tmp_path / "stream_frames",
    )
    first = next(gen)
    assert first.frame_number == 0
    assert first.image_path.exists()
    remaining = list(gen)
    assert len(remaining) == 1
    assert remaining[0].frame_number == 5


def test_invalid_and_unreadable_video_handling(tmp_path: Path) -> None:
    with pytest.raises(VideoProcessingError):
        inspect_video(tmp_path / "missing.mp4")

    bad_ext = tmp_path / "invalid.mkv"
    bad_ext.write_bytes(b"not-a-supported-ext")
    with pytest.raises(VideoProcessingError):
        inspect_video(bad_ext)

    corrupt_mp4 = tmp_path / "corrupt.mp4"
    corrupt_mp4.write_bytes(b"corrupt-non-video-content")
    with pytest.raises(VideoProcessingError):
        inspect_video(corrupt_mp4)
