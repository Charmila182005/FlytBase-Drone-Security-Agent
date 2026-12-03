"""Unit tests for the simulated drone telemetry generator."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest

from core.telemetry_simulator import (
    VALID_FLIGHT_STATUSES,
    PatrolArea,
    TelemetryRecord,
    TelemetrySimulator,
    simulate_telemetry,
)


def test_simulator_defaults_generate_at_least_two_drones() -> None:
    simulator = TelemetrySimulator(seed=42)
    assert len(simulator.drone_ids) >= 2

    records = simulator.step(datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc))
    assert len(records) == len(simulator.drone_ids)
    assert len({r.drone_id for r in records}) >= 2


def test_generated_telemetry_fields_and_ranges() -> None:
    area = PatrolArea(min_lat=37.418, max_lat=37.426, min_lon=-122.090, max_lon=-122.080)
    start = datetime(2026, 12, 1, 12, 0, 0, tzinfo=timezone.utc)
    records = simulate_telemetry(steps=15, patrol_area=area, step_seconds=2, start_time=start, seed=7)

    assert len(records) == 30  # 15 steps * 2 default drones

    for record in records:
        assert isinstance(record, TelemetryRecord)
        assert record.drone_id
        assert record.timestamp.endswith("Z")
        assert area.contains(record.latitude, record.longitude)
        assert record.altitude_m >= 0.0
        assert record.speed_mps >= 0.0
        assert 0.0 <= record.battery_percent <= 100.0
        assert 0.0 <= record.heading_degrees < 360.0
        assert record.flight_status in VALID_FLIGHT_STATUSES


def test_gps_stays_within_custom_patrol_area_over_long_run() -> None:
    tight_area = PatrolArea(
        min_lat=28.5000,
        max_lat=28.5020,
        min_lon=77.2000,
        max_lon=77.2020,
    )
    simulator = TelemetrySimulator(
        patrol_area=tight_area,
        drone_ids=("UAV-1", "UAV-2", "UAV-3"),
        step_seconds=5,
        seed=99,
    )

    records = simulator.generate_batch(
        steps=120,
        start_time=datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc),
    )
    assert len(records) == 360
    for record in records:
        assert tight_area.contains(record.latitude, record.longitude)


def test_battery_drain_and_return_charging_lifecycle() -> None:
    simulator = TelemetrySimulator(seed=123, step_seconds=20)
    records = simulator.generate_batch(
        steps=60,
        start_time=datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc),
    )

    statuses = {r.flight_status for r in records}
    assert "PATROLLING" in statuses
    # With 20s steps over 60 ticks, drones drain below 25% and enter return/dock states.
    assert statuses.intersection({"RETURNING", "LANDED", "CHARGING"})

    latest = simulator.get_latest_states()
    assert set(latest.keys()) == set(simulator.drone_ids)


def test_deterministic_simulation_with_seed_and_start_time() -> None:
    start = datetime(2026, 12, 1, 9, 30, 0, tzinfo=timezone.utc)
    batch_a = simulate_telemetry(steps=5, start_time=start, seed=2026)
    batch_b = simulate_telemetry(steps=5, start_time=start, seed=2026)
    assert batch_a == batch_b


@pytest.mark.parametrize(
    "kwargs",
    [
        {"min_lat": 10.0, "max_lat": 10.0, "min_lon": 0.0, "max_lon": 1.0},
        {"min_lat": 12.0, "max_lat": 10.0, "min_lon": 0.0, "max_lon": 1.0},
        {"min_lat": -95.0, "max_lat": 10.0, "min_lon": 0.0, "max_lon": 1.0},
        {"min_lat": 0.0, "max_lat": 1.0, "min_lon": 10.0, "max_lon": 5.0},
    ],
)
def test_patrol_area_rejects_invalid_bounds(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError):
        PatrolArea(**kwargs)


def test_simulator_validates_inputs() -> None:
    with pytest.raises(ValueError):
        TelemetrySimulator(drone_ids=("ONLY-ONE",))

    with pytest.raises(ValueError):
        TelemetrySimulator(drone_ids=("DUP-1", "DUP-1"))

    with pytest.raises(ValueError):
        TelemetrySimulator(step_seconds=0)

    simulator = TelemetrySimulator(seed=1)
    with pytest.raises(ValueError):
        simulator.generate_batch(steps=0)
    with pytest.raises(ValueError):
        simulator.generate_batch(steps=2, step_seconds=-1)


def test_telemetry_record_validation() -> None:
    with pytest.raises(ValueError):
        TelemetryRecord(
            drone_id="DRONE-1",
            timestamp="2026-12-01T10:00:00Z",
            latitude=37.42,
            longitude=-122.08,
            altitude_m=30.0,
            speed_mps=5.0,
            battery_percent=105.0,
            heading_degrees=90.0,
            flight_status="PATROLLING",
        )


def test_consecutive_telemetry_steps_advance_timestamps_and_values(tmp_path) -> None:
    from datetime import datetime, timedelta, timezone
    from database.db_manager import get_telemetry_by_drone, initialize_database, insert_telemetry_records

    db_path = tmp_path / "live_telem.db"
    initialize_database(db_path)

    sim = TelemetrySimulator(seed=42)
    t0 = datetime(2026, 12, 3, 1, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=2)

    step1 = sim.step(current_time=t0)
    step2 = sim.step(current_time=t1)
    insert_telemetry_records(step1, db_path=db_path)
    insert_telemetry_records(step2, db_path=db_path)

    for drone_id in sim.drone_ids:
        rows = get_telemetry_by_drone(drone_id, limit=5, db_path=db_path)
        assert len(rows) == 2
        latest, previous = rows[0], rows[1]
        assert latest["timestamp"] > previous["timestamp"]
        assert latest["battery_percent"] < previous["battery_percent"]
        assert (
            latest["latitude"] != previous["latitude"]
            or latest["longitude"] != previous["longitude"]
            or latest["altitude_m"] != previous["altitude_m"]
            or latest["speed_mps"] != previous["speed_mps"]
        )

    with pytest.raises(ValueError):
        TelemetryRecord(
            drone_id="DRONE-1",
            timestamp="2026-12-01T10:00:00Z",
            latitude=37.42,
            longitude=-122.08,
            altitude_m=30.0,
            speed_mps=5.0,
            battery_percent=80.0,
            heading_degrees=360.0,
            flight_status="PATROLLING",
        )


def test_consecutive_telemetry_steps_advance_timestamps_and_values(tmp_path) -> None:
    from datetime import datetime, timedelta, timezone
    from database.db_manager import get_telemetry_by_drone, initialize_database, insert_telemetry_records

    db_path = tmp_path / "live_telem.db"
    initialize_database(db_path)

    sim = TelemetrySimulator(seed=42)
    t0 = datetime(2026, 12, 3, 1, 0, 0, tzinfo=timezone.utc)
    t1 = t0 + timedelta(seconds=2)

    step1 = sim.step(current_time=t0)
    step2 = sim.step(current_time=t1)
    insert_telemetry_records(step1, db_path=db_path)
    insert_telemetry_records(step2, db_path=db_path)

    for drone_id in sim.drone_ids:
        rows = get_telemetry_by_drone(drone_id, limit=5, db_path=db_path)
        assert len(rows) == 2
        latest, previous = rows[0], rows[1]
        assert latest["timestamp"] > previous["timestamp"]
        assert latest["battery_percent"] < previous["battery_percent"]
        assert (
            latest["latitude"] != previous["latitude"]
            or latest["longitude"] != previous["longitude"]
            or latest["altitude_m"] != previous["altitude_m"]
            or latest["speed_mps"] != previous["speed_mps"]
        )
