"""Simulated drone telemetry generator for perimeter security patrols.

IMPORTANT:
    All telemetry emitted by this module is **synthetic/simulated data** generated
    for development, testing, and demonstration purposes. It does not represent
    live UAV hardware or real FlytBase flight telemetry.

Simulation Assumptions:
    1. Patrol Geofence: Drones operate within a configurable WGS84 rectangular
       bounding box (`PatrolArea`, defaulting to an ~0.9 km x 0.9 km campus
       perimeter around 37.422 N, 122.085 W). Positions are strictly clamped
       and steered inward at geofence boundaries.
    2. Flight Envelope:
       - `PATROLLING`: Cruise altitude 25-60 m AGL, ground speed 4.5-11.5 m/s.
       - `HOVERING`: Altitude held at 20-60 m AGL, ground speed 0.0 m/s.
       - `RETURNING`: Return-to-home flight toward the patrol dock when battery
         drops to or below 25%, descending toward 15 m AGL.
       - `LANDED` / `CHARGING`: On dock at 0.0 m AGL and 0.0 m/s; battery
         recharges up to 90% before resuming patrol.
    3. Heading Convention: True-north bearing in degrees `[0.0, 360.0)`,
       increasing clockwise (0 = North, 90 = East, 180 = South, 270 = West).
    4. Coordinate Approximation: Short-range displacements use a local flat-earth
       approximation (111,320 m per degree of latitude; scaled by cos(latitude)
       for longitude), which is accurate over sub-kilometer patrol zones.
    5. Multi-Drone Fleet: At least two distinct drones are simulated concurrently
       with staggered initial locations, headings, altitudes, and battery states.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Sequence

from config import CONFIG

VALID_FLIGHT_STATUSES: tuple[str, ...] = (
    "PATROLLING",
    "HOVERING",
    "RETURNING",
    "LANDED",
    "CHARGING",
)

SIMULATION_ASSUMPTIONS: tuple[str, ...] = (
    "All telemetry is synthetically simulated; no live drone hardware is connected.",
    "Drones stay strictly inside the configured PatrolArea GPS bounding box.",
    "Cruising altitude is 25-60 m AGL; horizontal speed is 0.0 m/s when hovering/docked and 4.5-11.5 m/s in transit.",
    "Battery drains gradually while airborne, triggers RETURNING at <=25%, and recharges at dock until >=90%.",
    "At least two independent simulated drones are maintained with distinct starting states.",
)

_METERS_PER_DEG_LAT = 111_320.0


@dataclass(frozen=True)
class PatrolArea:
    """Configurable WGS84 bounding box defining the simulated patrol zone."""

    min_lat: float = CONFIG.patrol_min_lat
    max_lat: float = CONFIG.patrol_max_lat
    min_lon: float = CONFIG.patrol_min_lon
    max_lon: float = CONFIG.patrol_max_lon

    def __post_init__(self) -> None:
        if not (-90.0 <= self.min_lat <= 90.0 and -90.0 <= self.max_lat <= 90.0):
            raise ValueError("Latitude bounds must be within [-90.0, 90.0].")
        if not (-180.0 <= self.min_lon <= 180.0 and -180.0 <= self.max_lon <= 180.0):
            raise ValueError("Longitude bounds must be within [-180.0, 180.0].")
        if self.min_lat >= self.max_lat:
            raise ValueError(
                f"min_lat ({self.min_lat}) must be strictly less than max_lat ({self.max_lat})."
            )
        if self.min_lon >= self.max_lon:
            raise ValueError(
                f"min_lon ({self.min_lon}) must be strictly less than max_lon ({self.max_lon})."
            )

    @property
    def center(self) -> tuple[float, float]:
        """Return the (latitude, longitude) center of the patrol area."""
        return (
            (self.min_lat + self.max_lat) / 2.0,
            (self.min_lon + self.max_lon) / 2.0,
        )

    def contains(self, latitude: float, longitude: float) -> bool:
        """Return True if coordinates fall within the inclusive bounding box."""
        return (
            self.min_lat <= latitude <= self.max_lat
            and self.min_lon <= longitude <= self.max_lon
        )

    def clamp(self, latitude: float, longitude: float) -> tuple[float, float]:
        """Clamp coordinates to remain strictly within the patrol bounding box."""
        clamped_lat = min(max(latitude, self.min_lat), self.max_lat)
        clamped_lon = min(max(longitude, self.min_lon), self.max_lon)
        return clamped_lat, clamped_lon


@dataclass(frozen=True)
class TelemetryRecord:
    """Single timestamped telemetry packet for a simulated drone."""

    drone_id: str
    timestamp: str
    latitude: float
    longitude: float
    altitude_m: float
    speed_mps: float
    battery_percent: float
    heading_degrees: float
    flight_status: str

    def __post_init__(self) -> None:
        validate_telemetry_record(self)

    def to_dict(self) -> dict[str, Any]:
        """Convert the telemetry record into a plain dictionary."""
        return asdict(self)


def validate_telemetry_record(record: TelemetryRecord) -> None:
    """Validate field constraints for a TelemetryRecord."""
    if not record.drone_id or not record.drone_id.strip():
        raise ValueError("drone_id must be a non-empty string.")
    if not record.timestamp or not record.timestamp.strip():
        raise ValueError("timestamp must be a non-empty ISO-8601 string.")
    if not (-90.0 <= record.latitude <= 90.0):
        raise ValueError(f"latitude out of range: {record.latitude}")
    if not (-180.0 <= record.longitude <= 180.0):
        raise ValueError(f"longitude out of range: {record.longitude}")
    if record.altitude_m < 0.0:
        raise ValueError(f"altitude_m must be non-negative: {record.altitude_m}")
    if record.speed_mps < 0.0:
        raise ValueError(f"speed_mps must be non-negative: {record.speed_mps}")
    if not (0.0 <= record.battery_percent <= 100.0):
        raise ValueError(
            f"battery_percent must be within [0, 100]: {record.battery_percent}"
        )
    if not (0.0 <= record.heading_degrees < 360.0):
        raise ValueError(
            f"heading_degrees must be within [0, 360): {record.heading_degrees}"
        )
    if record.flight_status not in VALID_FLIGHT_STATUSES:
        raise ValueError(
            f"Invalid flight_status '{record.flight_status}'. "
            f"Expected one of {VALID_FLIGHT_STATUSES}."
        )


@dataclass
class _DroneInternalState:
    """Mutable internal kinematic and battery state for one simulated drone."""

    drone_id: str
    latitude: float
    longitude: float
    altitude_m: float
    speed_mps: float
    battery_percent: float
    heading_degrees: float
    flight_status: str
    home_lat: float
    home_lon: float
    hover_ticks_remaining: int = 0


def _normalize_heading(heading: float) -> float:
    """Normalize heading to [0.0, 360.0) after rounding to 2 decimal places."""
    rounded = round(heading % 360.0, 2)
    return 0.0 if rounded >= 360.0 else rounded


def _format_timestamp(dt: datetime) -> str:
    """Format a datetime as UTC ISO-8601 string with 'Z' suffix."""
    utc_dt = dt.astimezone(timezone.utc) if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _bearing_degrees(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Compute approximate local compass bearing from (lat1, lon1) to (lat2, lon2)."""
    d_north = (lat2 - lat1) * _METERS_PER_DEG_LAT
    cos_lat = max(math.cos(math.radians((lat1 + lat2) / 2.0)), 1e-6)
    d_east = (lon2 - lon1) * _METERS_PER_DEG_LAT * cos_lat
    if abs(d_north) < 1e-9 and abs(d_east) < 1e-9:
        return 0.0
    angle = math.degrees(math.atan2(d_east, d_north))
    return _normalize_heading(angle)


class TelemetrySimulator:
    """Generates realistic multi-drone simulated telemetry within a PatrolArea."""

    def __init__(
        self,
        patrol_area: PatrolArea | None = None,
        drone_ids: Sequence[str] | None = None,
        step_seconds: int | None = None,
        seed: int | None = None,
    ) -> None:
        self.patrol_area = patrol_area or PatrolArea()
        resolved_ids = list(drone_ids) if drone_ids is not None else list(CONFIG.simulated_drone_ids)

        cleaned_ids = [d.strip() for d in resolved_ids if d and d.strip()]
        if len(cleaned_ids) < 2:
            raise ValueError(
                "At least two unique non-empty drone_ids are required for multi-drone simulation."
            )
        if len(set(cleaned_ids)) != len(cleaned_ids):
            raise ValueError("drone_ids must be unique.")

        resolved_step = (
            CONFIG.telemetry_step_seconds if step_seconds is None else step_seconds
        )
        if resolved_step <= 0:
            raise ValueError("step_seconds must be a positive integer.")

        self.drone_ids: tuple[str, ...] = tuple(cleaned_ids)
        self.step_seconds: int = resolved_step
        self._rng = random.Random(seed)
        self._states: dict[str, _DroneInternalState] = self._initialize_states()
        self._last_records: dict[str, TelemetryRecord] = {}

    def _initialize_states(self) -> dict[str, _DroneInternalState]:
        """Initialize staggered patrol starting positions inside the patrol area."""
        lat_span = self.patrol_area.max_lat - self.patrol_area.min_lat
        lon_span = self.patrol_area.max_lon - self.patrol_area.min_lon
        total = len(self.drone_ids)
        states: dict[str, _DroneInternalState] = {}

        for idx, drone_id in enumerate(self.drone_ids):
            # Spread starting positions comfortably inside the interior (20%-80% of box).
            frac = 0.25 + (0.5 * idx / max(total - 1, 1))
            start_lat = self.patrol_area.min_lat + lat_span * frac
            start_lon = self.patrol_area.min_lon + lon_span * (1.0 - frac if idx % 2 else frac)
            home_lat = self.patrol_area.min_lat + lat_span * (0.15 + 0.1 * (idx % 2))
            home_lon = self.patrol_area.min_lon + lon_span * (0.15 + 0.1 * ((idx + 1) % 2))

            states[drone_id] = _DroneInternalState(
                drone_id=drone_id,
                latitude=round(start_lat, 6),
                longitude=round(start_lon, 6),
                altitude_m=round(35.0 + (idx % 3) * 8.0 + self._rng.uniform(-2.0, 2.0), 2),
                speed_mps=round(7.5 + self._rng.uniform(-1.0, 1.5), 2),
                battery_percent=round(max(45.0, 94.0 - idx * 11.0), 2),
                heading_degrees=_normalize_heading(45.0 + idx * 110.0),
                flight_status="PATROLLING",
                home_lat=home_lat,
                home_lon=home_lon,
            )
        return states

    def _advance_drone(
        self,
        state: _DroneInternalState,
        dt: datetime,
        step_seconds: int,
    ) -> TelemetryRecord:
        """Advance a single drone's kinematic and battery state by one tick."""
        if state.flight_status == "CHARGING":
            state.speed_mps = 0.0
            state.altitude_m = 0.0
            state.battery_percent = min(100.0, round(state.battery_percent + 2.5 * (step_seconds / 2.0), 2))
            if state.battery_percent >= 90.0:
                state.flight_status = "PATROLLING"
                state.altitude_m = 32.0
                state.speed_mps = 7.5
                center_lat, center_lon = self.patrol_area.center
                state.heading_degrees = _bearing_degrees(
                    state.latitude, state.longitude, center_lat, center_lon
                )

        elif state.flight_status == "LANDED":
            state.speed_mps = 0.0
            state.altitude_m = 0.0
            state.flight_status = "CHARGING"

        elif state.flight_status == "RETURNING":
            state.heading_degrees = _bearing_degrees(
                state.latitude, state.longitude, state.home_lat, state.home_lon
            )
            state.speed_mps = round(self._rng.uniform(7.5, 9.5), 2)
            state.altitude_m = max(12.0, round(state.altitude_m - 1.5, 2))
            self._move_drone(state, step_seconds)
            drain = 0.22 * (step_seconds / 2.0)
            state.battery_percent = max(0.0, round(state.battery_percent - drain, 2))

            dist_lat = abs(state.latitude - state.home_lat) * _METERS_PER_DEG_LAT
            dist_lon = abs(state.longitude - state.home_lon) * _METERS_PER_DEG_LAT
            if math.hypot(dist_lat, dist_lon) < 25.0 or state.battery_percent <= 12.0:
                state.latitude = round(state.home_lat, 6)
                state.longitude = round(state.home_lon, 6)
                state.altitude_m = 0.0
                state.speed_mps = 0.0
                state.flight_status = "LANDED"

        elif state.flight_status == "HOVERING":
            state.speed_mps = 0.0
            state.altitude_m = round(
                min(60.0, max(20.0, state.altitude_m + self._rng.uniform(-0.3, 0.3))), 2
            )
            drain = 0.14 * (step_seconds / 2.0)
            state.battery_percent = max(0.0, round(state.battery_percent - drain, 2))
            state.hover_ticks_remaining -= 1
            if state.battery_percent <= 25.0:
                state.flight_status = "RETURNING"
            elif state.hover_ticks_remaining <= 0:
                state.flight_status = "PATROLLING"
                state.speed_mps = round(self._rng.uniform(6.0, 9.5), 2)

        else:  # PATROLLING
            state.heading_degrees = _normalize_heading(
                state.heading_degrees + self._rng.uniform(-12.0, 12.0)
            )
            state.speed_mps = round(
                min(11.5, max(4.5, state.speed_mps + self._rng.uniform(-0.8, 0.8))), 2
            )
            state.altitude_m = round(
                min(60.0, max(25.0, state.altitude_m + self._rng.uniform(-1.0, 1.0))), 2
            )
            self._move_drone(state, step_seconds)
            drain = 0.25 * (step_seconds / 2.0)
            state.battery_percent = max(0.0, round(state.battery_percent - drain, 2))

            if state.battery_percent <= 25.0:
                state.flight_status = "RETURNING"
            elif self._rng.random() < 0.12:
                state.flight_status = "HOVERING"
                state.speed_mps = 0.0
                state.hover_ticks_remaining = self._rng.randint(1, 3)

        record = TelemetryRecord(
            drone_id=state.drone_id,
            timestamp=_format_timestamp(dt),
            latitude=round(state.latitude, 6),
            longitude=round(state.longitude, 6),
            altitude_m=round(state.altitude_m, 2),
            speed_mps=round(state.speed_mps, 2),
            battery_percent=round(state.battery_percent, 2),
            heading_degrees=_normalize_heading(state.heading_degrees),
            flight_status=state.flight_status,
        )
        self._last_records[state.drone_id] = record
        return record

    def _move_drone(self, state: _DroneInternalState, step_seconds: int) -> None:
        """Update latitude and longitude while staying within PatrolArea bounds."""
        distance_m = state.speed_mps * step_seconds
        heading_rad = math.radians(state.heading_degrees)
        d_north_m = distance_m * math.cos(heading_rad)
        d_east_m = distance_m * math.sin(heading_rad)

        cos_lat = max(math.cos(math.radians(state.latitude)), 1e-6)
        next_lat = state.latitude + (d_north_m / _METERS_PER_DEG_LAT)
        next_lon = state.longitude + (d_east_m / (_METERS_PER_DEG_LAT * cos_lat))

        if not self.patrol_area.contains(next_lat, next_lon):
            next_lat, next_lon = self.patrol_area.clamp(next_lat, next_lon)
            center_lat, center_lon = self.patrol_area.center
            inward_bearing = _bearing_degrees(next_lat, next_lon, center_lat, center_lon)
            state.heading_degrees = _normalize_heading(
                inward_bearing + self._rng.uniform(-25.0, 25.0)
            )

        state.latitude = next_lat
        state.longitude = next_lon

    def step(self, current_time: datetime | None = None) -> list[TelemetryRecord]:
        """Advance the simulation by one step and return one record per drone."""
        tick_time = current_time or datetime.now(timezone.utc)
        return [
            self._advance_drone(self._states[drone_id], tick_time, self.step_seconds)
            for drone_id in self.drone_ids
        ]

    def generate_batch(
        self,
        steps: int,
        start_time: datetime | None = None,
        step_seconds: int | None = None,
    ) -> list[TelemetryRecord]:
        """Generate `steps` sequential ticks of telemetry across all simulated drones."""
        if steps <= 0:
            raise ValueError("steps must be a positive integer.")

        interval = self.step_seconds if step_seconds is None else step_seconds
        if interval <= 0:
            raise ValueError("step_seconds must be a positive integer.")

        base_time = start_time or datetime.now(timezone.utc)
        records: list[TelemetryRecord] = []
        for idx in range(steps):
            tick_time = base_time + timedelta(seconds=idx * interval)
            for drone_id in self.drone_ids:
                records.append(
                    self._advance_drone(self._states[drone_id], tick_time, interval)
                )
        return records

    def get_latest_states(self) -> dict[str, TelemetryRecord]:
        """Return the most recently emitted TelemetryRecord per drone, if any."""
        return dict(self._last_records)


def simulate_telemetry(
    steps: int = 5,
    patrol_area: PatrolArea | None = None,
    drone_ids: Sequence[str] | None = None,
    start_time: datetime | None = None,
    step_seconds: int | None = None,
    seed: int | None = None,
) -> list[TelemetryRecord]:
    """Convenience function to generate a batch of simulated drone telemetry."""
    simulator = TelemetrySimulator(
        patrol_area=patrol_area,
        drone_ids=drone_ids,
        step_seconds=step_seconds,
        seed=seed,
    )
    return simulator.generate_batch(
        steps=steps,
        start_time=start_time,
        step_seconds=step_seconds,
    )
