"""Unit tests for the SQLite telemetry database manager."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import pytest

from core.alert_engine import AlertRecord
from core.captioning_service import CaptionRecord
from core.detection_service import DetectionRecord
from core.telemetry_simulator import TelemetryRecord, simulate_telemetry
from core.video_processor import ExtractedFrame, VideoMetadata
from database.db_manager import (
    DatabaseError,
    DatabaseManager,
    get_alert_summary,
    get_alerts,
    get_captioned_frame_ids,
    get_captions_by_frame,
    get_captions_by_video,
    get_detection_count_by_video,
    get_detection_summary_by_video,
    get_detections_by_frame,
    get_detections_by_video,
    get_frames_by_video,
    get_latest_status_per_drone,
    get_recent_frames,
    get_recent_telemetry,
    get_telemetry_by_drone,
    get_telemetry_count,
    get_video_record,
    initialize_database,
    insert_alert_records,
    insert_caption_records,
    insert_detection_records,
    insert_frame_records,
    insert_telemetry_record,
    insert_telemetry_records,
    insert_video_record,
    list_video_records,
    search_frames,
    update_frame_annotation,
    update_video_status,
)


def test_initialize_database_creates_schema_and_indexes(tmp_path: Path) -> None:
    db_path = tmp_path / "nested" / "test_telemetry.db"
    created_path = initialize_database(db_path)

    assert created_path == db_path
    assert db_path.exists()

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "telemetry" in tables

        columns = {
            row[1]: row[5]  # name -> pk flag
            for row in conn.execute("PRAGMA table_info(telemetry);").fetchall()
        }
        expected_columns = {
            "id",
            "drone_id",
            "timestamp",
            "latitude",
            "longitude",
            "altitude_m",
            "speed_mps",
            "battery_percent",
            "heading_degrees",
            "flight_status",
            "is_simulated",
            "created_at",
        }
        assert expected_columns.issubset(columns.keys())
        assert columns["id"] == 1  # Primary key

        indexes = {
            row[1]
            for row in conn.execute("PRAGMA index_list(telemetry);").fetchall()
        }
        assert {
            "idx_telemetry_timestamp",
            "idx_telemetry_drone_timestamp",
            "idx_telemetry_flight_status",
        }.issubset(indexes)
    finally:
        conn.close()


def test_insert_and_retrieve_recent_telemetry(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    initialize_database(db_path)

    start = datetime(2026, 12, 1, 14, 0, 0, tzinfo=timezone.utc)
    records = simulate_telemetry(steps=4, start_time=start, step_seconds=5, seed=10)

    inserted_count = insert_telemetry_records(records, db_path=db_path)
    assert inserted_count == len(records)
    assert get_telemetry_count(db_path=db_path) == len(records)

    recent = get_recent_telemetry(limit=3, db_path=db_path)
    assert len(recent) == 3
    # Ordered newest timestamp first
    assert recent[0]["timestamp"] >= recent[1]["timestamp"] >= recent[2]["timestamp"]
    assert all(row["is_simulated"] is True for row in recent)


def test_insert_single_dict_and_filter_by_drone_id(tmp_path: Path) -> None:
    db_path = tmp_path / "single.db"
    manager = DatabaseManager(db_path)
    manager.initialize()

    row_id = insert_telemetry_record(
        {
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T15:00:00Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 42.5,
            "speed_mps": 8.2,
            "battery_percent": 88.0,
            "heading_degrees": 135.0,
            "flight_status": "PATROLLING",
        },
        db_path=db_path,
    )
    assert row_id == 1

    insert_telemetry_record(
        TelemetryRecord(
            drone_id="DRONE-BRAVO-02",
            timestamp="2026-12-01T15:00:02Z",
            latitude=37.423,
            longitude=-122.083,
            altitude_m=38.0,
            speed_mps=0.0,
            battery_percent=79.5,
            heading_degrees=270.0,
            flight_status="HOVERING",
        ),
        db_path=db_path,
    )

    alpha_rows = get_telemetry_by_drone("DRONE-ALPHA-01", limit=10, db_path=db_path)
    assert len(alpha_rows) == 1
    assert alpha_rows[0]["drone_id"] == "DRONE-ALPHA-01"
    assert alpha_rows[0]["flight_status"] == "PATROLLING"

    bravo_rows = get_telemetry_by_drone("DRONE-BRAVO-02", limit=10, db_path=db_path)
    assert len(bravo_rows) == 1
    assert bravo_rows[0]["flight_status"] == "HOVERING"

    assert get_telemetry_count(drone_id="DRONE-ALPHA-01", db_path=db_path) == 1
    assert manager.list_drone_ids() == ["DRONE-ALPHA-01", "DRONE-BRAVO-02"]


def test_latest_status_per_drone_returns_most_recent_snapshot(tmp_path: Path) -> None:
    db_path = tmp_path / "latest.db"
    initialize_database(db_path)

    start = datetime(2026, 12, 1, 16, 0, 0, tzinfo=timezone.utc)
    records = simulate_telemetry(steps=3, start_time=start, step_seconds=5, seed=55)
    insert_telemetry_records(records, db_path=db_path)

    latest = get_latest_status_per_drone(db_path=db_path)
    assert len(latest) == 2
    expected_ts = "2026-12-01T16:00:10Z"
    assert all(item["timestamp"] == expected_ts for item in latest)


def test_database_error_and_input_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "errors.db"
    initialize_database(db_path)

    with pytest.raises(ValueError):
        get_recent_telemetry(limit=0, db_path=db_path)

    with pytest.raises(ValueError):
        get_telemetry_by_drone("   ", db_path=db_path)

    with pytest.raises(ValueError):
        insert_telemetry_record({"drone_id": "DRONE-1"}, db_path=db_path)

    with pytest.raises(ValueError):
        insert_telemetry_record(
            {
                "drone_id": "DRONE-1",
                "timestamp": "2026-12-01T16:00:00Z",
                "latitude": 37.42,
                "longitude": -122.08,
                "altitude_m": -5.0,
                "speed_mps": 5.0,
                "battery_percent": 90.0,
                "heading_degrees": 45.0,
                "flight_status": "PATROLLING",
            },
            db_path=db_path,
        )

    # Pointing to a directory instead of a file should raise DatabaseError
    dir_path = tmp_path / "not_a_file"
    dir_path.mkdir()
    with pytest.raises(DatabaseError):
        initialize_database(dir_path)


def test_video_frame_and_detection_tables_and_persistence(tmp_path: Path) -> None:
    db_path = tmp_path / "vision.db"
    initialize_database(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert {"telemetry", "videos", "frames", "detections"}.issubset(tables)
    finally:
        conn.close()

    video = VideoMetadata(
        video_id="vid_db_01",
        filename="gate_patrol.mp4",
        file_path=tmp_path / "gate_patrol.mp4",
        fps=10.0,
        total_frames=20,
        duration_sec=2.0,
        sample_interval_sec=1.0,
        width=640,
        height=360,
    )
    assert insert_video_record(video, status="PROCESSING", db_path=db_path) == "vid_db_01"

    frames = [
        ExtractedFrame(
            frame_id="vid_db_01_frame_000000",
            video_id="vid_db_01",
            frame_number=0,
            timestamp_sec=0.0,
            captured_at="2026-12-01T18:00:00Z",
            image_path=tmp_path / "f0.jpg",
            width=640,
            height=360,
        ),
        ExtractedFrame(
            frame_id="vid_db_01_frame_000010",
            video_id="vid_db_01",
            frame_number=10,
            timestamp_sec=1.0,
            captured_at="2026-12-01T18:00:01Z",
            image_path=tmp_path / "f10.jpg",
            width=640,
            height=360,
        ),
    ]
    inserted_ids = insert_frame_records(frames, db_path=db_path)
    assert inserted_ids == ["vid_db_01_frame_000000", "vid_db_01_frame_000010"]

    annotated_f0 = tmp_path / "f0_ann.jpg"
    update_frame_annotation("vid_db_01_frame_000000", annotated_f0, db_path=db_path)

    detections = [
        DetectionRecord(
            frame_id="vid_db_01_frame_000000",
            video_id="vid_db_01",
            class_name="person",
            confidence=0.92,
            bbox_x1=12.0,
            bbox_y1=18.0,
            bbox_x2=90.0,
            bbox_y2=190.0,
            model_name="yolov8n.pt",
        ),
        DetectionRecord(
            frame_id="vid_db_01_frame_000010",
            video_id="vid_db_01",
            class_name="car",
            confidence=0.84,
            bbox_x1=100.0,
            bbox_y1=80.0,
            bbox_x2=320.0,
            bbox_y2=220.0,
            model_name="yolov8n.pt",
        ),
    ]
    assert insert_detection_records(detections, db_path=db_path) == 2
    update_video_status("vid_db_01", status="PROCESSED", extracted_frame_count=2, db_path=db_path)

    stored_video = get_video_record("vid_db_01", db_path=db_path)
    assert stored_video is not None
    assert stored_video["status"] == "PROCESSED"
    assert stored_video["extracted_frame_count"] == 2
    assert len(list_video_records(db_path=db_path)) == 1

    stored_frames = get_frames_by_video("vid_db_01", db_path=db_path)
    assert len(stored_frames) == 2
    assert stored_frames[0]["annotated_path"] == str(annotated_f0)
    assert len(get_recent_frames(limit=5, db_path=db_path)) == 2

    frame0_dets = get_detections_by_frame("vid_db_01_frame_000000", db_path=db_path)
    assert len(frame0_dets) == 1
    assert frame0_dets[0]["class_name"] == "person"

    video_dets = get_detections_by_video("vid_db_01", db_path=db_path)
    assert len(video_dets) == 2
    assert get_detection_count_by_video("vid_db_01", db_path=db_path) == 2
    assert get_detection_summary_by_video("vid_db_01", db_path=db_path) == {
        "car": 1,
        "person": 1,
    }


def test_frame_captions_persistence_dedup_and_regeneration(tmp_path: Path) -> None:
    db_path = tmp_path / "captions.db"
    initialize_database(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "frame_captions" in tables
    finally:
        conn.close()

    video = VideoMetadata(
        video_id="vid_cap_01",
        filename="perimeter.mp4",
        file_path=tmp_path / "perimeter.mp4",
        fps=10.0,
        total_frames=20,
        duration_sec=2.0,
        sample_interval_sec=1.0,
        width=640,
        height=360,
    )
    insert_video_record(video, extracted_frame_count=2, status="PROCESSED", db_path=db_path)
    insert_frame_records(
        [
            ExtractedFrame(
                frame_id="vid_cap_01_frame_000000",
                video_id="vid_cap_01",
                frame_number=0,
                timestamp_sec=0.0,
                captured_at="2026-12-01T19:00:00Z",
                image_path=tmp_path / "c0.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_cap_01_frame_000010",
                video_id="vid_cap_01",
                frame_number=10,
                timestamp_sec=1.0,
                captured_at="2026-12-01T19:00:01Z",
                image_path=tmp_path / "c10.jpg",
                width=640,
                height=360,
            ),
        ],
        db_path=db_path,
    )

    cap0 = CaptionRecord(
        frame_id="vid_cap_01_frame_000000",
        video_id="vid_cap_01",
        timestamp_sec=0.0,
        captured_at="2026-12-01T19:00:00Z",
        caption_text="a person near a parked vehicle",
        model_name="Salesforce/blip-image-captioning-base",
    )
    assert insert_caption_records([cap0], db_path=db_path) == 1

    # Duplicate insert with replace_existing=False is ignored (no duplicates)
    duplicate_cap0 = CaptionRecord(
        frame_id="vid_cap_01_frame_000000",
        video_id="vid_cap_01",
        timestamp_sec=0.0,
        captured_at="2026-12-01T19:00:00Z",
        caption_text="duplicate should be ignored",
        model_name="Salesforce/blip-image-captioning-base",
    )
    assert insert_caption_records([duplicate_cap0], replace_existing=False, db_path=db_path) == 0

    by_frame = get_captions_by_frame("vid_cap_01_frame_000000", db_path=db_path)
    assert len(by_frame) == 1
    assert by_frame[0]["caption_text"] == "a person near a parked vehicle"

    # Explicit regeneration replaces existing caption without creating duplicates
    regen_cap0 = CaptionRecord(
        frame_id="vid_cap_01_frame_000000",
        video_id="vid_cap_01",
        timestamp_sec=0.0,
        captured_at="2026-12-01T19:00:00Z",
        caption_text="updated caption after regeneration",
        model_name="Salesforce/blip-image-captioning-base",
    )
    assert insert_caption_records([regen_cap0], replace_existing=True, db_path=db_path) == 1

    by_video = get_captions_by_video("vid_cap_01", db_path=db_path)
    assert len(by_video) == 1
    assert by_video[0]["caption_text"] == "updated caption after regeneration"
    assert get_captioned_frame_ids(
        "vid_cap_01", "Salesforce/blip-image-captioning-base", db_path=db_path
    ) == {"vid_cap_01_frame_000000"}


def test_detection_count_by_video_is_uncapped(tmp_path: Path) -> None:
    db_path = tmp_path / "counts.db"
    initialize_database(db_path)

    insert_video_record(
        {
            "video_id": "vid_cnt_01",
            "filename": "busy.mp4",
            "file_path": str(tmp_path / "busy.mp4"),
            "fps": 10.0,
            "total_frames": 10,
            "duration_sec": 1.0,
            "sample_interval_sec": 1.0,
        },
        db_path=db_path,
    )
    insert_frame_records(
        [
            {
                "frame_id": "vid_cnt_01_frame_000000",
                "video_id": "vid_cnt_01",
                "frame_number": 0,
                "timestamp_sec": 0.0,
                "captured_at": "2026-12-01T19:00:00Z",
                "image_path": str(tmp_path / "busy0.jpg"),
                "width": 320,
                "height": 240,
            }
        ],
        db_path=db_path,
    )

    dets = [
        DetectionRecord(
            frame_id="vid_cnt_01_frame_000000",
            video_id="vid_cnt_01",
            class_name="person",
            confidence=0.8,
            bbox_x1=1.0,
            bbox_y1=1.0,
            bbox_x2=10.0,
            bbox_y2=10.0,
            model_name="yolov8n.pt",
        )
        for _ in range(12)
    ]
    insert_detection_records(dets, db_path=db_path)

    # Even if display list is capped at limit=5, exact total count remains 12
    assert len(get_detections_by_video("vid_cnt_01", limit=5, db_path=db_path)) == 5
    assert get_detection_count_by_video("vid_cnt_01", db_path=db_path) == 12


def test_alerts_table_persistence_filtering_and_dedup(tmp_path: Path) -> None:
    db_path = tmp_path / "alerts.db"
    initialize_database(db_path)

    conn = sqlite3.connect(str(db_path))
    try:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table';"
            ).fetchall()
        }
        assert "alerts" in tables
    finally:
        conn.close()

    insert_video_record(
        {
            "video_id": "vid_alt_01",
            "filename": "lot_patrol.mp4",
            "file_path": str(tmp_path / "lot_patrol.mp4"),
            "fps": 10.0,
            "total_frames": 20,
            "duration_sec": 2.0,
            "sample_interval_sec": 1.0,
        },
        db_path=db_path,
    )
    insert_frame_records(
        [
            ExtractedFrame(
                frame_id="vid_alt_01_frame_000000",
                video_id="vid_alt_01",
                frame_number=0,
                timestamp_sec=0.0,
                captured_at="2026-12-01T20:00:00Z",
                image_path=tmp_path / "a0.jpg",
                width=640,
                height=360,
            )
        ],
        db_path=db_path,
    )
    telem_id = insert_telemetry_record(
        {
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T20:00:05Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 25.0,
            "speed_mps": 7.0,
            "battery_percent": 20.0,
            "heading_degrees": 90.0,
            "flight_status": "RETURNING",
        },
        db_path=db_path,
    )

    vision_alert = AlertRecord(
        alert_id="alt_vis_1",
        rule_name="multiple_people_detected",
        severity="HIGH",
        source_type="VISION",
        reason="2 people detected in monitored area.",
        event_timestamp="2026-12-01T20:00:00Z",
        dedup_key="multiple_people_detected:vid_alt_01_frame_000000",
        video_id="vid_alt_01",
        frame_id="vid_alt_01_frame_000000",
        timestamp_sec=0.0,
        details={"person_count": 2},
    )
    telem_alert = AlertRecord(
        alert_id="alt_tel_1",
        rule_name="low_drone_battery",
        severity="MEDIUM",
        source_type="TELEMETRY",
        reason="Simulated drone DRONE-ALPHA-01 battery low at 20.0%.",
        event_timestamp="2026-12-01T20:00:05Z",
        dedup_key=f"low_drone_battery:telemetry:{telem_id}",
        telemetry_id=telem_id,
        drone_id="DRONE-ALPHA-01",
        is_simulated_telemetry=True,
        details={"battery_percent": 20.0},
    )

    assert insert_alert_records([vision_alert, telem_alert], db_path=db_path) == 2
    # Duplicate dedup_key is ignored
    assert insert_alert_records([vision_alert], db_path=db_path) == 0

    summary = get_alert_summary(db_path=db_path)
    assert summary == {"total": 2, "HIGH": 1, "MEDIUM": 1, "LOW": 0}

    high_alerts = get_alerts(severity="HIGH", db_path=db_path)
    assert len(high_alerts) == 1
    assert high_alerts[0]["video_filename"] == "lot_patrol.mp4"
    assert high_alerts[0]["frame_number"] == 0
    assert high_alerts[0]["details"] == {"person_count": 2}

    telem_alerts = get_alerts(source_type="TELEMETRY", drone_id="DRONE-ALPHA-01", db_path=db_path)
    assert len(telem_alerts) == 1
    assert telem_alerts[0]["is_simulated_telemetry"] is True


def test_search_frames_object_timestamp_dedup_and_validation(tmp_path: Path) -> None:
    db_path = tmp_path / "search_frames.db"
    initialize_database(db_path)

    for vid in ("vid_s1", "vid_s2"):
        insert_video_record(
            {
                "video_id": vid,
                "filename": f"{vid}.mp4",
                "file_path": str(tmp_path / f"{vid}.mp4"),
                "fps": 10.0,
                "total_frames": 100,
                "duration_sec": 10.0,
                "sample_interval_sec": 1.0,
            },
            db_path=db_path,
        )

    insert_frame_records(
        [
            ExtractedFrame(
                frame_id="vid_s1_f0",
                video_id="vid_s1",
                frame_number=0,
                timestamp_sec=0.0,
                captured_at="2026-12-02T10:00:00Z",
                image_path=tmp_path / "s1_f0.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_s1_f2",
                video_id="vid_s1",
                frame_number=20,
                timestamp_sec=2.0,
                captured_at="2026-12-02T10:00:02Z",
                image_path=tmp_path / "s1_f2.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_s1_f5",
                video_id="vid_s1",
                frame_number=50,
                timestamp_sec=5.0,
                captured_at="2026-12-02T10:00:05Z",
                image_path=tmp_path / "s1_f5.jpg",
                width=640,
                height=360,
            ),
            ExtractedFrame(
                frame_id="vid_s2_f0",
                video_id="vid_s2",
                frame_number=0,
                timestamp_sec=0.0,
                captured_at="2026-12-02T10:00:00Z",
                image_path=tmp_path / "s2_f0.jpg",
                width=640,
                height=360,
            ),
        ],
        db_path=db_path,
    )

    insert_detection_records(
        [
            # Multiple matching 'person' detections on vid_s1_f0 -> must return frame once (conf 0.91)
            DetectionRecord(
                frame_id="vid_s1_f0",
                video_id="vid_s1",
                class_name="person",
                confidence=0.72,
                bbox_x1=10.0,
                bbox_y1=10.0,
                bbox_x2=50.0,
                bbox_y2=100.0,
                model_name="yolov8n.pt",
            ),
            DetectionRecord(
                frame_id="vid_s1_f0",
                video_id="vid_s1",
                class_name="person",
                confidence=0.91,
                bbox_x1=120.0,
                bbox_y1=20.0,
                bbox_x2=200.0,
                bbox_y2=180.0,
                model_name="yolov8n.pt",
            ),
            DetectionRecord(
                frame_id="vid_s1_f2",
                video_id="vid_s1",
                class_name="truck",
                confidence=0.85,
                bbox_x1=50.0,
                bbox_y1=60.0,
                bbox_x2=300.0,
                bbox_y2=220.0,
                model_name="yolov8n.pt",
            ),
            DetectionRecord(
                frame_id="vid_s1_f5",
                video_id="vid_s1",
                class_name="person",
                confidence=0.80,
                bbox_x1=30.0,
                bbox_y1=40.0,
                bbox_x2=90.0,
                bbox_y2=160.0,
                model_name="yolov8n.pt",
            ),
            # Other video detection should never appear when searching vid_s1
            DetectionRecord(
                frame_id="vid_s2_f0",
                video_id="vid_s2",
                class_name="person",
                confidence=0.95,
                bbox_x1=1.0,
                bbox_y1=1.0,
                bbox_x2=20.0,
                bbox_y2=40.0,
                model_name="yolov8n.pt",
            ),
        ],
        db_path=db_path,
    )

    # 1. Search by object name & deduplicate multiple matches in the same frame
    person_hits = search_frames("vid_s1", object_name="person", db_path=db_path)
    assert [r["frame_id"] for r in person_hits] == ["vid_s1_f0", "vid_s1_f5"]
    assert person_hits[0]["confidence"] == pytest.approx(0.91)
    assert person_hits[0]["bbox_x1"] == pytest.approx(120.0)
    assert person_hits[0]["class_name"] == "person"
    assert person_hits[0]["width"] == 640

    # 2. Case-insensitive partial matching
    partial_hits = DatabaseManager(db_path).search_frames("vid_s1", object_name="TRUC")
    assert len(partial_hits) == 1
    assert partial_hits[0]["frame_id"] == "vid_s1_f2"
    assert partial_hits[0]["class_name"] == "truck"

    # 3. Timestamp filtering without object filter (also tests limit)
    ts_hits = search_frames("vid_s1", start_time=1.0, end_time=5.0, db_path=db_path)
    assert [r["frame_id"] for r in ts_hits] == ["vid_s1_f2", "vid_s1_f5"]
    limited = search_frames("vid_s1", start_time=0.0, end_time=5.0, limit=1, db_path=db_path)
    assert [r["frame_id"] for r in limited] == ["vid_s1_f0"]

    # 4. Combined object and timestamp filtering
    combo_hits = search_frames(
        "vid_s1",
        object_name="PERS",
        start_time=2.5,
        end_time=6.0,
        db_path=db_path,
    )
    assert [r["frame_id"] for r in combo_hits] == ["vid_s1_f5"]

    # 5. No matching results (including SQL LIKE wildcard characters treated literally)
    assert search_frames("vid_s1", object_name="helicopter", db_path=db_path) == []
    assert search_frames("vid_s1", object_name="%", db_path=db_path) == []
    assert search_frames("vid_s1", start_time=10.0, end_time=20.0, db_path=db_path) == []

    # 6. Invalid inputs rejected
    with pytest.raises(ValueError):
        search_frames("   ", db_path=db_path)
    with pytest.raises(ValueError):
        search_frames("vid_s1", start_time=5.0, end_time=2.0, db_path=db_path)
    with pytest.raises(ValueError):
        search_frames("vid_s1", start_time=-1.0, db_path=db_path)
    with pytest.raises(ValueError):
        search_frames("vid_s1", end_time=-0.5, db_path=db_path)
    with pytest.raises(ValueError):
        search_frames("vid_s1", limit=0, db_path=db_path)
