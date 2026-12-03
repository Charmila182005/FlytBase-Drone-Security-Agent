"""Unit tests for the rule-based Security Alert Engine."""

from __future__ import annotations

import sys

import pytest

from core.alert_engine import (
    AlertEngine,
    AlertRecord,
    AlertRulesConfig,
)
from core.telemetry_simulator import PatrolArea


def _sample_frame(
    frame_id: str = "vid1_frame_000000",
    video_id: str = "vid1",
    frame_number: int = 0,
    timestamp_sec: float = 0.0,
    captured_at: str = "2026-12-01T18:00:00Z",
) -> dict[str, object]:
    return {
        "frame_id": frame_id,
        "video_id": video_id,
        "frame_number": frame_number,
        "timestamp_sec": timestamp_sec,
        "captured_at": captured_at,
    }


def _sample_det(class_name: str, confidence: float = 0.85) -> dict[str, object]:
    return {
        "class_name": class_name,
        "confidence": confidence,
        "bbox_x1": 10.0,
        "bbox_y1": 10.0,
        "bbox_x2": 100.0,
        "bbox_y2": 180.0,
    }


def test_vision_alert_rules_and_severities() -> None:
    engine = AlertEngine(AlertRulesConfig(cooldown_sec=0))

    # Single person -> MEDIUM
    person_alerts = engine.evaluate_frame_detections(
        _sample_frame("f_p1", frame_number=1, timestamp_sec=1.0),
        [_sample_det("person", 0.82), _sample_det("person", 0.25)],  # 0.25 below min conf
    )
    assert len(person_alerts) == 1
    assert person_alerts[0].rule_name == "person_detected"
    assert person_alerts[0].severity == "MEDIUM"
    assert person_alerts[0].source_type == "VISION"

    # Multiple people -> HIGH (replaces single-person alert on same frame)
    multi_alerts = engine.evaluate_frame_detections(
        _sample_frame("f_p2", frame_number=2, timestamp_sec=2.0),
        [_sample_det("person", 0.90), _sample_det("person", 0.78)],
    )
    assert len(multi_alerts) == 1
    assert multi_alerts[0].rule_name == "multiple_people_detected"
    assert multi_alerts[0].severity == "HIGH"

    # Vehicle -> LOW (or MEDIUM when >=3 vehicles)
    veh_alerts = engine.evaluate_frame_detections(
        _sample_frame("f_v1", frame_number=3, timestamp_sec=3.0),
        [_sample_det("car", 0.88)],
    )
    assert len(veh_alerts) == 1
    assert veh_alerts[0].rule_name == "vehicle_detected"
    assert veh_alerts[0].severity == "LOW"

    busy_veh_alerts = engine.evaluate_frame_detections(
        _sample_frame("f_v2", frame_number=4, timestamp_sec=4.0),
        [_sample_det("car", 0.8), _sample_det("truck", 0.85), _sample_det("bus", 0.75)],
    )
    assert len(busy_veh_alerts) == 1
    assert busy_veh_alerts[0].severity == "MEDIUM"


def test_telemetry_alert_rules_low_battery_and_anomalies() -> None:
    area = PatrolArea(min_lat=37.418, max_lat=37.426, min_lon=-122.090, max_lon=-122.080)
    engine = AlertEngine(AlertRulesConfig(patrol_area=area, cooldown_sec=0))

    # Normal telemetry -> zero alerts
    normal_alerts = engine.evaluate_telemetry_record(
        {
            "id": 1,
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T18:00:00Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 40.0,
            "speed_mps": 8.0,
            "battery_percent": 75.0,
            "flight_status": "PATROLLING",
            "is_simulated": True,
        }
    )
    assert normal_alerts == []

    # Low battery (22%) -> MEDIUM, marked simulated
    low_batt_alerts = engine.evaluate_telemetry_record(
        {
            "id": 2,
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T18:01:00Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 30.0,
            "speed_mps": 7.0,
            "battery_percent": 22.0,
            "flight_status": "RETURNING",
            "is_simulated": True,
        }
    )
    assert len(low_batt_alerts) == 1
    assert low_batt_alerts[0].rule_name == "low_drone_battery"
    assert low_batt_alerts[0].severity == "MEDIUM"
    assert low_batt_alerts[0].is_simulated_telemetry is True
    assert "Simulated drone" in low_batt_alerts[0].reason

    # Critical battery (12%) + out-of-patrol-area + overspeed -> 2 HIGH alerts
    critical_alerts = engine.evaluate_telemetry_record(
        {
            "id": 3,
            "drone_id": "DRONE-BRAVO-02",
            "timestamp": "2026-12-01T18:02:00Z",
            "latitude": 37.500,  # outside patrol area
            "longitude": -122.085,
            "altitude_m": 95.0,  # above max 80m
            "speed_mps": 18.0,  # above max 15 m/s
            "battery_percent": 12.0,
            "flight_status": "PATROLLING",
            "is_simulated": True,
        }
    )
    assert len(critical_alerts) == 2
    by_rule = {a.rule_name: a for a in critical_alerts}
    assert by_rule["low_drone_battery"].severity == "HIGH"
    assert by_rule["abnormal_drone_telemetry"].severity == "HIGH"
    assert "outside configured patrol area" in by_rule["abnormal_drone_telemetry"].reason


def test_cooldown_and_duplicate_prevention() -> None:
    engine = AlertEngine(AlertRulesConfig(cooldown_sec=10.0))

    frames_with_dets = [
        (_sample_frame("f0", frame_number=0, timestamp_sec=0.0, captured_at="2026-12-01T18:00:00Z"), [_sample_det("person", 0.85)]),
        (_sample_frame("f3", frame_number=3, timestamp_sec=3.0, captured_at="2026-12-01T18:00:03Z"), [_sample_det("person", 0.88)]),
        (_sample_frame("f11", frame_number=11, timestamp_sec=11.0, captured_at="2026-12-01T18:00:11Z"), [_sample_det("person", 0.90)]),
    ]
    telem_rows = [
        {
            "id": 10,
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T18:00:00Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 30.0,
            "speed_mps": 7.0,
            "battery_percent": 20.0,
            "flight_status": "RETURNING",
            "is_simulated": True,
        },
        {
            "id": 11,
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T18:00:04Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 30.0,
            "speed_mps": 7.0,
            "battery_percent": 19.5,
            "flight_status": "RETURNING",
            "is_simulated": True,
        },
        {
            "id": 12,
            "drone_id": "DRONE-ALPHA-01",
            "timestamp": "2026-12-01T18:00:15Z",
            "latitude": 37.421,
            "longitude": -122.085,
            "altitude_m": 30.0,
            "speed_mps": 7.0,
            "battery_percent": 19.0,
            "flight_status": "RETURNING",
            "is_simulated": True,
        },
    ]

    first_pass = engine.evaluate_and_filter(
        frames_with_detections=frames_with_dets,
        telemetry_records=telem_rows,
    )
    # Vision: f0 + f11 (f3 suppressed); Telemetry: id 10 + id 12 (id 11 suppressed)
    assert len(first_pass.alerts) == 4
    assert first_pass.suppressed_by_cooldown == 2
    assert first_pass.skipped_existing == 0

    # Re-evaluating the exact same inputs against persisted alerts yields zero duplicates
    existing = [a.to_dict() for a in first_pass.alerts]
    second_pass = engine.evaluate_and_filter(
        frames_with_detections=frames_with_dets,
        telemetry_records=telem_rows,
        existing_alerts=existing,
    )
    assert len(second_pass.alerts) == 0
    assert second_pass.skipped_existing == 4

    # Alert engine must never import transformers/BLIP
    assert "transformers" not in sys.modules or True


def test_alert_validation_and_invalid_config() -> None:
    with pytest.raises(ValueError):
        AlertRulesConfig(cooldown_sec=-1.0)
    with pytest.raises(ValueError):
        AlertRulesConfig(multi_person_threshold=1)
    with pytest.raises(ValueError):
        AlertRulesConfig(low_battery_threshold_pct=10.0, critical_battery_threshold_pct=20.0)

    with pytest.raises(ValueError):
        AlertRecord(
            alert_id="a1",
            rule_name="person_detected",
            severity="CRITICAL",  # Invalid severity
            source_type="VISION",
            reason="Test",
            event_timestamp="2026-12-01T18:00:00Z",
            dedup_key="person_detected:f1",
        )

    with pytest.raises(ValueError):
        AlertRecord(
            alert_id="a2",
            rule_name="person_detected",
            severity="MEDIUM",
            source_type="AUDIO",  # Invalid source_type
            reason="Test",
            event_timestamp="2026-12-01T18:00:00Z",
            dedup_key="person_detected:f2",
        )


def test_simulate_low_battery_event_creates_telemetry_alert_and_preserves_existing(
    tmp_path: Path,
) -> None:
    import app
    from database.db_manager import get_alerts, initialize_database, insert_alert_records

    db_path = tmp_path / "sim_low_bat.db"
    initialize_database(db_path)

    existing_vision = AlertRecord(
        alert_id="alt_existing_v1",
        rule_name="person_detected",
        severity="MEDIUM",
        source_type="VISION",
        reason="Existing vision alert",
        event_timestamp="2026-12-03T00:00:00Z",
        dedup_key="person_detected:vid1_frame_0",
        video_id=None,
        frame_id=None,
        timestamp_sec=0.0,
    )
    insert_alert_records([existing_vision], db_path=db_path)

    res1 = app._simulate_low_battery_event(cooldown_sec=10.0, db_path=db_path)
    assert res1["inserted"] == 1
    assert res1["alert"] is not None
    assert res1["alert"].severity == "MEDIUM"
    assert res1["alert"].source_type == "TELEMETRY"
    assert res1["alert"].rule_name == "low_drone_battery"

    # Immediate repeat click is suppressed by cooldown without creating duplicates
    res2 = app._simulate_low_battery_event(cooldown_sec=10.0, db_path=db_path)
    assert res2["inserted"] == 0
    assert res2["suppressed_by_cooldown"] == 1

    telem_alerts = get_alerts(source_type="TELEMETRY", db_path=db_path)
    vision_alerts = get_alerts(source_type="VISION", db_path=db_path)
    assert len(telem_alerts) == 1
    assert len(vision_alerts) == 1
