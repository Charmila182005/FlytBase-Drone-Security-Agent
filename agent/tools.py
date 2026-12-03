"""LangChain tools for querying the FlytBase drone security database."""

import json
from typing import Any

from langchain_core.tools import tool

from database.db_manager import (
    DatabaseError,
    get_alert_summary,
    get_alerts,
    get_captions_by_frame,
    get_detections_by_frame,
    get_detection_count_by_video,
    get_detection_summary_by_video,
    get_frame_record,
    get_latest_status_per_drone,
    get_recent_telemetry,
    get_telemetry_by_drone,
    get_telemetry_count,
    list_video_records,
    search_frames,
)

NO_CAPTION_MESSAGE = "No VLM caption available for this frame"


def _serialize(data: Any) -> str:
    """Convert database results into JSON suitable for an LLM."""
    return json.dumps(data, indent=2, default=str)


@tool
def get_security_overview() -> str:
    """Get an overall security overview including videos, detections, alerts and telemetry."""
    videos = list_video_records(limit=100)
    detection_total = sum(
        get_detection_count_by_video(video["video_id"])
        for video in videos
    )

    overview = {
        "video_count": len(videos),
        "videos": videos,
        "total_detections": detection_total,
        "telemetry_record_count": get_telemetry_count(),
        "alert_summary": get_alert_summary(),
        "telemetry_note": (
            "Telemetry records are simulated data, not live drone telemetry."
        ),
    }
    return _serialize(overview)


@tool
def get_security_alerts(
    severity: str = "",
    limit: int = 20,
) -> str:
    """Retrieve recent security alerts. Optionally filter by HIGH, MEDIUM or LOW severity."""
    if limit < 1 or limit > 100:
        return "Error: limit must be between 1 and 100."

    normalized_severity = severity.strip().upper() or None
    if normalized_severity and normalized_severity not in {
        "HIGH", "MEDIUM", "LOW"
    }:
        return "Error: severity must be HIGH, MEDIUM, LOW, or empty."

    try:
        alerts = get_alerts(
            limit=limit,
            severity=normalized_severity,
        )
        return _serialize(alerts)
    except ValueError as exc:
        return f"Database query error: {exc}"


@tool
def get_video_detection_summary(video_id: str) -> str:
    """Get object detection counts by class and the exact total for a video ID."""
    if not video_id.strip():
        return "Error: video_id is required."

    try:
        summary = get_detection_summary_by_video(video_id)
        total = get_detection_count_by_video(video_id)
        return _serialize({
            "video_id": video_id,
            "total_detections": total,
            "detections_by_class": summary,
        })
    except ValueError as exc:
        return f"Database query error: {exc}"


@tool
def get_drone_telemetry(drone_id: str, limit: int = 20) -> str:
    """Retrieve recent telemetry records for a specific drone ID."""
    if not drone_id.strip():
        return "Error: drone_id is required."
    if limit < 1 or limit > 100:
        return "Error: limit must be between 1 and 100."

    records = get_telemetry_by_drone(drone_id, limit=limit)
    return _serialize({
        "drone_id": drone_id,
        "records": records,
        "is_simulated_data": True,
    })


@tool
def get_latest_drone_status() -> str:
    """Get the latest simulated telemetry status for every drone."""
    records = get_latest_status_per_drone()
    return _serialize({
        "drone_statuses": records,
        "is_simulated_data": True,
    })


@tool
def get_frame_analysis(frame_id: str) -> str:
    """Get frame metadata, YOLO detections, and any stored BLIP scene caption for a frame ID."""
    cleaned_frame_id = frame_id.strip()
    if not cleaned_frame_id:
        return "Error: frame_id is required."

    try:
        frame_record = get_frame_record(cleaned_frame_id)
        detections = get_detections_by_frame(cleaned_frame_id)
        captions = get_captions_by_frame(cleaned_frame_id)
    except (ValueError, DatabaseError) as exc:
        return f"Database query error: {exc}"

    detected_objects = [
        {
            "class_name": d.get("class_name"),
            "confidence": d.get("confidence"),
            "bbox": [
                d.get("bbox_x1"),
                d.get("bbox_y1"),
                d.get("bbox_x2"),
                d.get("bbox_y2"),
            ],
        }
        for d in detections
    ]

    latest_caption = captions[0] if captions else None
    caption_text = (
        str(latest_caption["caption_text"])
        if latest_caption and latest_caption.get("caption_text")
        else NO_CAPTION_MESSAGE
    )
    caption_model = latest_caption.get("model_name") if latest_caption else None

    video_id = (
        frame_record.get("video_id")
        if frame_record is not None
        else (detections[0].get("video_id") if detections else None)
    )

    return _serialize({
        "frame_id": cleaned_frame_id,
        "found": frame_record is not None,
        "video_id": video_id,
        "frame_number": frame_record.get("frame_number") if frame_record else None,
        "timestamp_sec": frame_record.get("timestamp_sec") if frame_record else None,
        "captured_at": frame_record.get("captured_at") if frame_record else None,
        "image_path": frame_record.get("image_path") if frame_record else None,
        "annotated_path": frame_record.get("annotated_path") if frame_record else None,
        "detected_objects": detected_objects,
        "detections": detections,
        "caption": caption_text,
        "caption_model": caption_model,
        "saved_captions": captions,
    })


@tool
def search_video_frames(
    video_id: str,
    object_name: str = "",
    start_time: float | None = None,
    end_time: float | None = None,
    limit: int = 20,
) -> str:
    """Search video frames by detected object name and/or timestamp range (seconds).

    Returns matching frame timestamps, matched objects, confidence scores, and any stored BLIP captions.
    """
    cleaned_video_id = video_id.strip()
    if not cleaned_video_id:
        return "Error: video_id is required."
    if limit < 1 or limit > 100:
        return "Error: limit must be between 1 and 100."

    cleaned_object = object_name.strip() or None

    try:
        rows = search_frames(
            video_id=cleaned_video_id,
            object_name=cleaned_object,
            start_time=start_time,
            end_time=end_time,
            limit=limit,
        )
        structured_results: list[dict[str, Any]] = []
        for row in rows:
            frame_id = str(row["frame_id"])
            captions = get_captions_by_frame(frame_id)
            latest_caption = captions[0] if captions else None
            caption_text = (
                str(latest_caption["caption_text"])
                if latest_caption and latest_caption.get("caption_text")
                else NO_CAPTION_MESSAGE
            )
            caption_model = latest_caption.get("model_name") if latest_caption else None
            structured_results.append({
                "frame_id": frame_id,
                "frame_number": row.get("frame_number"),
                "timestamp_sec": row.get("timestamp_sec"),
                "captured_at": row.get("captured_at"),
                "matched_object": row.get("class_name"),
                "confidence": row.get("confidence"),
                "bbox": [
                    row.get("bbox_x1"),
                    row.get("bbox_y1"),
                    row.get("bbox_x2"),
                    row.get("bbox_y2"),
                ],
                "image_path": row.get("image_path"),
                "caption": caption_text,
                "caption_model": caption_model,
            })

        return _serialize({
            "video_id": cleaned_video_id,
            "filters": {
                "object_name": cleaned_object,
                "start_time": start_time,
                "end_time": end_time,
                "limit": limit,
            },
            "result_count": len(structured_results),
            "frames": structured_results,
        })
    except (ValueError, DatabaseError) as exc:
        return f"Database query error: {exc}"


ANALYST_TOOLS = [
    get_security_overview,
    get_security_alerts,
    get_video_detection_summary,
    get_drone_telemetry,
    get_latest_drone_status,
    get_frame_analysis,
    search_video_frames,
]
