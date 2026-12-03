import json
from pathlib import Path

import pytest
from pydantic import ValidationError

import agent.analyst as analyst_module
import agent.tools as analyst_tools
from core.captioning_service import CaptionRecord
from core.detection_service import DetectionRecord
from core.video_processor import ExtractedFrame
from database.db_manager import (
    initialize_database,
    insert_caption_records,
    insert_detection_records,
    insert_frame_records,
    insert_video_record,
)


def test_all_analyst_tools_are_registered():
    expected = {
        "get_security_overview",
        "get_security_alerts",
        "get_video_detection_summary",
        "get_drone_telemetry",
        "get_latest_drone_status",
        "get_frame_analysis",
        "search_video_frames",
    }

    actual = {tool.name for tool in analyst_tools.ANALYST_TOOLS}
    assert actual == expected


def test_security_overview_returns_database_summary(monkeypatch):
    monkeypatch.setattr(
        analyst_tools,
        "list_video_records",
        lambda limit: [{"video_id": "video-test"}],
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_detection_count_by_video",
        lambda video_id: 25,
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_telemetry_count",
        lambda: 6,
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_alert_summary",
        lambda: {"total": 3, "HIGH": 1, "MEDIUM": 1, "LOW": 1},
    )

    result = json.loads(analyst_tools.get_security_overview.invoke({}))

    assert result["video_count"] == 1
    assert result["total_detections"] == 25
    assert result["telemetry_record_count"] == 6
    assert result["alert_summary"]["total"] == 3
    assert "simulated" in result["telemetry_note"].lower()


def test_security_alerts_rejects_invalid_severity():
    result = analyst_tools.get_security_alerts.invoke(
        {"severity": "CRITICAL", "limit": 5}
    )
    assert "Error" in result


def test_security_alerts_rejects_invalid_limit():
    result = analyst_tools.get_security_alerts.invoke({"limit": 101})
    assert "Error" in result


def test_video_summary_requires_video_id():
    with pytest.raises(ValidationError):
        analyst_tools.get_video_detection_summary.invoke({})


def test_frame_analysis_requires_frame_id():
    with pytest.raises(ValidationError):
        analyst_tools.get_frame_analysis.invoke({})


def test_get_frame_analysis_returns_metadata_detections_and_caption(monkeypatch):
    monkeypatch.setattr(
        analyst_tools,
        "get_frame_record",
        lambda frame_id: {
            "frame_id": frame_id,
            "video_id": "vid_01",
            "frame_number": 30,
            "timestamp_sec": 10.0,
            "captured_at": "2026-12-02T10:00:10Z",
            "image_path": "data/extracted_frames/vid_01/f30.jpg",
            "annotated_path": "data/annotated_frames/vid_01/f30_annotated.jpg",
        },
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_detections_by_frame",
        lambda frame_id: [
            {
                "class_name": "person",
                "confidence": 0.91,
                "bbox_x1": 10.0,
                "bbox_y1": 20.0,
                "bbox_x2": 100.0,
                "bbox_y2": 220.0,
            }
        ],
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_captions_by_frame",
        lambda frame_id: [
            {
                "caption_text": "a person walking near a parked truck",
                "model_name": "Salesforce/blip-image-captioning-base",
            }
        ],
    )

    result = json.loads(
        analyst_tools.get_frame_analysis.invoke({"frame_id": "vid_01_frame_000030"})
    )

    assert result["found"] is True
    assert result["video_id"] == "vid_01"
    assert result["frame_number"] == 30
    assert result["timestamp_sec"] == 10.0
    assert result["image_path"] == "data/extracted_frames/vid_01/f30.jpg"
    assert result["detected_objects"][0]["class_name"] == "person"
    assert result["detected_objects"][0]["confidence"] == pytest.approx(0.91)
    assert result["caption"] == "a person walking near a parked truck"
    assert result["caption_model"] == "Salesforce/blip-image-captioning-base"


def test_get_frame_analysis_reports_missing_caption_gracefully(monkeypatch):
    monkeypatch.setattr(
        analyst_tools,
        "get_frame_record",
        lambda frame_id: {
            "frame_id": frame_id,
            "video_id": "vid_01",
            "frame_number": 5,
            "timestamp_sec": 5.0,
            "captured_at": "2026-12-02T10:00:05Z",
            "image_path": "data/extracted_frames/vid_01/f5.jpg",
            "annotated_path": None,
        },
    )
    monkeypatch.setattr(analyst_tools, "get_detections_by_frame", lambda frame_id: [])
    monkeypatch.setattr(analyst_tools, "get_captions_by_frame", lambda frame_id: [])

    result = json.loads(
        analyst_tools.get_frame_analysis.invoke({"frame_id": "vid_01_frame_000005"})
    )

    assert result["found"] is True
    assert result["caption"] == "No VLM caption available for this frame"
    assert result["caption_model"] is None
    assert result["detected_objects"] == []


def test_search_video_frames_integration_with_captions_and_filters(
    tmp_path: Path, monkeypatch
):
    db_path = tmp_path / "agent_search.db"
    initialize_database(db_path)

    insert_video_record(
        {
            "video_id": "vid_agent_1",
            "filename": "patrol.mp4",
            "file_path": str(tmp_path / "patrol.mp4"),
            "fps": 10.0,
            "total_frames": 250,
            "duration_sec": 25.0,
            "sample_interval_sec": 1.0,
        },
        db_path=db_path,
    )
    insert_frame_records(
        [
            ExtractedFrame(
                frame_id="vid_agent_1_f10",
                video_id="vid_agent_1",
                frame_number=100,
                timestamp_sec=10.0,
                captured_at="2026-12-02T10:00:10Z",
                image_path=tmp_path / "f10.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_agent_1_f15",
                video_id="vid_agent_1",
                frame_number=150,
                timestamp_sec=15.0,
                captured_at="2026-12-02T10:00:15Z",
                image_path=tmp_path / "f15.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_agent_1_f22",
                video_id="vid_agent_1",
                frame_number=220,
                timestamp_sec=22.0,
                captured_at="2026-12-02T10:00:22Z",
                image_path=tmp_path / "f22.jpg",
                width=640,
                height=360,
            ),
        ],
        db_path=db_path,
    )
    insert_detection_records(
        [
            DetectionRecord(
                frame_id="vid_agent_1_f10",
                video_id="vid_agent_1",
                class_name="person",
                confidence=0.89,
                bbox_x1=10.0,
                bbox_y1=10.0,
                bbox_x2=80.0,
                bbox_y2=190.0,
                model_name="yolov8n.pt",
            ),
            DetectionRecord(
                frame_id="vid_agent_1_f15",
                video_id="vid_agent_1",
                class_name="person",
                confidence=0.84,
                bbox_x1=30.0,
                bbox_y1=15.0,
                bbox_x2=95.0,
                bbox_y2=200.0,
                model_name="yolov8n.pt",
            ),
            DetectionRecord(
                frame_id="vid_agent_1_f22",
                video_id="vid_agent_1",
                class_name="car",
                confidence=0.92,
                bbox_x1=100.0,
                bbox_y1=80.0,
                bbox_x2=300.0,
                bbox_y2=220.0,
                model_name="yolov8n.pt",
            ),
        ],
        db_path=db_path,
    )
    insert_caption_records(
        [
            CaptionRecord(
                frame_id="vid_agent_1_f10",
                video_id="vid_agent_1",
                timestamp_sec=10.0,
                captured_at="2026-12-02T10:00:10Z",
                caption_text="a person crossing the warehouse gate",
                model_name="Salesforce/blip-image-captioning-base",
            )
        ],
        db_path=db_path,
    )

    import database.db_manager as db_mod

    monkeypatch.setattr(
        analyst_tools,
        "search_frames",
        lambda **kwargs: db_mod.search_frames(**kwargs, db_path=db_path),
    )
    monkeypatch.setattr(
        analyst_tools,
        "get_captions_by_frame",
        lambda frame_id: db_mod.get_captions_by_frame(frame_id, db_path=db_path),
    )

    result = json.loads(
        analyst_tools.search_video_frames.invoke(
            {
                "video_id": "vid_agent_1",
                "object_name": "person",
                "start_time": 10.0,
                "end_time": 20.0,
                "limit": 10,
            }
        )
    )

    assert result["video_id"] == "vid_agent_1"
    assert result["result_count"] == 2
    assert [f["frame_id"] for f in result["frames"]] == [
        "vid_agent_1_f10",
        "vid_agent_1_f15",
    ]
    assert result["frames"][0]["caption"] == "a person crossing the warehouse gate"
    assert result["frames"][0]["confidence"] == pytest.approx(0.89)
    assert result["frames"][1]["caption"] == "No VLM caption available for this frame"


def test_search_video_frames_validation_and_prompt_guidance():
    assert "Error" in analyst_tools.search_video_frames.invoke({"video_id": "  "})
    assert "Error" in analyst_tools.search_video_frames.invoke(
        {"video_id": "vid_1", "limit": 0}
    )
    assert "Error" in analyst_tools.search_video_frames.invoke(
        {"video_id": "vid_1", "limit": 101}
    )
    assert "Database query error" in analyst_tools.search_video_frames.invoke(
        {"video_id": "vid_1", "start_time": 20.0, "end_time": 10.0}
    )

    assert "search_video_frames" in analyst_module.SYSTEM_PROMPT
    assert "get_frame_analysis" in analyst_module.SYSTEM_PROMPT
    assert "No VLM caption available for this frame" in analyst_module.SYSTEM_PROMPT


def test_quota_error_detection_and_sqlite_fallback(monkeypatch):
    from types import SimpleNamespace

    assert analyst_module.is_llm_quota_or_auth_error(
        RuntimeError("Error code: 429 - You have no credits remaining.")
    )
    assert not analyst_module.is_llm_quota_or_auth_error(RuntimeError("Random network glitch"))

    monkeypatch.setattr(
        analyst_module,
        "get_security_overview",
        SimpleNamespace(
            invoke=lambda _: json.dumps(
                {
                    "video_count": 1,
                    "videos": [{"video_id": "vid_01"}],
                    "alert_summary": {"HIGH": 2, "MEDIUM": 1, "LOW": 0},
                }
            )
        ),
    )
    monkeypatch.setattr(
        analyst_module,
        "get_video_detection_summary",
        SimpleNamespace(
            invoke=lambda _: json.dumps(
                {"video_id": "vid_01", "total_detections": 15, "detections_by_class": {"person": 11, "car": 4}}
            )
        ),
    )

    res_count = analyst_module.resolve_analyst_fallback(
        "How many people were detected?", reason="OpenAI 429 / No Credits"
    )
    assert res_count["handled"] is True
    assert "11" in res_count["answer"]
    assert "get_video_detection_summary" in res_count["tools_used"]

    # Open-ended LLM reasoning prompt must NOT fabricate an answer
    res_llm_only = analyst_module.resolve_analyst_fallback(
        "Why did the intruder enter the warehouse?", reason="OpenAI 429 / No Credits"
    )
    assert res_llm_only["handled"] is False
    assert "unavailable" in res_llm_only["answer"].lower()
    assert res_llm_only["tools_used"] == []


def test_append_chat_turn_once_prevents_duplicate_reruns():
    import app

    history: list[dict[str, object]] = []
    first = app._append_chat_turn_once(
        history,
        question="How many people were detected?",
        answer="11 person detections.",
        mode="SQLite Fallback",
        tools_used=["get_video_detection_summary"],
    )
    duplicate = app._append_chat_turn_once(
        history,
        question="How many people were detected?",
        answer="11 person detections.",
        mode="SQLite Fallback",
        tools_used=["get_video_detection_summary"],
    )
    assert first is True
    assert duplicate is False
    assert len(history) == 2
    assert history[0]["role"] == "user"
    assert history[1]["role"] == "assistant"


def test_ask_analyst_forwards_recent_chat_history():
    captured: dict[str, object] = {}

    class _FakeMsg:
        content = "Follow-up answer with context."

    class _FakeAgent:
        def invoke(self, payload):
            captured["payload"] = payload
            return {"messages": [_FakeMsg()]}

    prior = [
        {"role": "user", "content": "How many people were detected?"},
        {"role": "assistant", "content": "584 person detections."},
    ]
    reply = analyst_module.ask_analyst(
        _FakeAgent(),
        "Show me the first one.",
        chat_history=prior,
    )
    assert reply == "Follow-up answer with context."
    sent = captured["payload"]["messages"]
    assert len(sent) == 3
    assert sent[0]["content"] == "How many people were detected?"
    assert sent[2]["content"] == "Show me the first one."
