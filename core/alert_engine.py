"""Rule-based security alert engine for YOLO detections and simulated telemetry.

Note:
    - Vision alerts are evaluated exclusively from actual stored YOLO detections.
    - Telemetry alerts are evaluated from simulated drone telemetry and are clearly
      marked as simulated (`is_simulated_telemetry=True`).
    - BLIP captioning is not imported or invoked during alert generation.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any

from config import CONFIG
from core.telemetry_simulator import PatrolArea

VALID_SEVERITIES: tuple[str, ...] = ("LOW", "MEDIUM", "HIGH")
VALID_SOURCE_TYPES: tuple[str, ...] = ("VISION", "TELEMETRY")

_SEVERITY_RANK: dict[str, int] = {"LOW": 1, "MEDIUM": 2, "HIGH": 3}


class AlertEngineError(RuntimeError):
    """Raised when security alert evaluation fails due to invalid state or data."""


@dataclass(frozen=True)
class AlertRulesConfig:
    """Configurable thresholds and cooldown settings for the security alert engine."""

    cooldown_sec: float = float(CONFIG.alert_cooldown_sec)
    person_min_confidence: float = CONFIG.alert_person_min_confidence
    vehicle_min_confidence: float = CONFIG.alert_vehicle_min_confidence
    multi_person_threshold: int = CONFIG.alert_multi_person_threshold
    vehicle_classes: tuple[str, ...] = CONFIG.alert_vehicle_classes
    low_battery_threshold_pct: float = CONFIG.alert_low_battery_threshold_pct
    critical_battery_threshold_pct: float = CONFIG.alert_critical_battery_threshold_pct
    abnormal_altitude_max_m: float = CONFIG.alert_abnormal_altitude_max_m
    abnormal_altitude_min_patrol_m: float = CONFIG.alert_abnormal_altitude_min_patrol_m
    abnormal_speed_max_mps: float = CONFIG.alert_abnormal_speed_max_mps
    patrol_area: PatrolArea = field(default_factory=PatrolArea)

    def __post_init__(self) -> None:
        if self.cooldown_sec < 0:
            raise ValueError("cooldown_sec must be non-negative.")
        if not (0.0 < self.person_min_confidence <= 1.0):
            raise ValueError("person_min_confidence must be within (0.0, 1.0].")
        if not (0.0 < self.vehicle_min_confidence <= 1.0):
            raise ValueError("vehicle_min_confidence must be within (0.0, 1.0].")
        if self.multi_person_threshold < 2:
            raise ValueError("multi_person_threshold must be at least 2.")
        if not (
            0.0
            <= self.critical_battery_threshold_pct
            <= self.low_battery_threshold_pct
            <= 100.0
        ):
            raise ValueError(
                "Battery thresholds must satisfy 0 <= critical <= low <= 100."
            )
        if self.abnormal_altitude_min_patrol_m < 0:
            raise ValueError("abnormal_altitude_min_patrol_m must be non-negative.")
        if self.abnormal_altitude_max_m <= self.abnormal_altitude_min_patrol_m:
            raise ValueError(
                "abnormal_altitude_max_m must exceed abnormal_altitude_min_patrol_m."
            )
        if self.abnormal_speed_max_mps <= 0:
            raise ValueError("abnormal_speed_max_mps must be positive.")


@dataclass(frozen=True)
class AlertRecord:
    """Validated security alert produced by the AlertEngine."""

    alert_id: str
    rule_name: str
    severity: str
    source_type: str
    reason: str
    event_timestamp: str
    dedup_key: str
    video_id: str | None = None
    frame_id: str | None = None
    telemetry_id: int | None = None
    drone_id: str | None = None
    timestamp_sec: float | None = None
    is_simulated_telemetry: bool = False
    details: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        validate_alert_record(self)

    def to_dict(self) -> dict[str, Any]:
        """Convert AlertRecord into a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class AlertEvaluationResult:
    """Summary of newly generated alerts and cooldown/duplicate suppressions."""

    alerts: tuple[AlertRecord, ...]
    suppressed_by_cooldown: int
    skipped_existing: int


def validate_alert_record(record: AlertRecord) -> None:
    """Validate required fields, severity, source type, and reference invariants."""
    if not record.alert_id or not record.alert_id.strip():
        raise ValueError("alert_id must be a non-empty string.")
    if not record.rule_name or not record.rule_name.strip():
        raise ValueError("rule_name must be a non-empty string.")
    if record.severity not in VALID_SEVERITIES:
        raise ValueError(
            f"Invalid severity '{record.severity}'. Expected one of {VALID_SEVERITIES}."
        )
    if record.source_type not in VALID_SOURCE_TYPES:
        raise ValueError(
            f"Invalid source_type '{record.source_type}'. "
            f"Expected one of {VALID_SOURCE_TYPES}."
        )
    if not record.reason or not record.reason.strip():
        raise ValueError("reason must be a non-empty string.")
    if not record.event_timestamp or not record.event_timestamp.strip():
        raise ValueError("event_timestamp must be a non-empty string.")
    if not record.dedup_key or not record.dedup_key.strip():
        raise ValueError("dedup_key must be a non-empty string.")
    if record.timestamp_sec is not None and record.timestamp_sec < 0.0:
        raise ValueError(
            f"timestamp_sec must be non-negative: {record.timestamp_sec}"
        )


def _generate_alert_id() -> str:
    return f"alt_{uuid.uuid4().hex[:12]}"


def _parse_iso_epoch_seconds(timestamp_str: str) -> float:
    """Parse an ISO-8601 UTC timestamp string into Unix epoch seconds."""
    cleaned = timestamp_str.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


class AlertEngine:
    """Evaluates YOLO detection and simulated telemetry rules with cooldown deduplication."""

    def __init__(self, rules: AlertRulesConfig | None = None) -> None:
        self.rules = rules or AlertRulesConfig()
        self._vehicle_set = {cls.strip().lower() for cls in self.rules.vehicle_classes}

    def evaluate_frame_detections(
        self,
        frame: Mapping[str, Any],
        detections: Sequence[Mapping[str, Any]],
    ) -> list[AlertRecord]:
        """Evaluate vision security rules for a single frame and its YOLO detections."""
        required_frame_keys = ("frame_id", "video_id", "timestamp_sec", "captured_at")
        missing = [k for k in required_frame_keys if k not in frame]
        if missing:
            raise ValueError(f"Frame missing required fields for alerting: {missing}")

        frame_id = str(frame["frame_id"])
        video_id = str(frame["video_id"])
        frame_number = int(frame.get("frame_number", 0))
        timestamp_sec = float(frame["timestamp_sec"])
        captured_at = str(frame["captured_at"])

        persons = [
            det
            for det in detections
            if str(det.get("class_name", "")).strip().lower() == "person"
            and float(det.get("confidence", 0.0)) >= self.rules.person_min_confidence
        ]
        vehicles = [
            det
            for det in detections
            if str(det.get("class_name", "")).strip().lower() in self._vehicle_set
            and float(det.get("confidence", 0.0)) >= self.rules.vehicle_min_confidence
        ]

        alerts: list[AlertRecord] = []

        if len(persons) >= self.rules.multi_person_threshold:
            max_conf = max(float(d["confidence"]) for d in persons)
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="multiple_people_detected",
                    severity="HIGH",
                    source_type="VISION",
                    reason=(
                        f"{len(persons)} people detected in monitored area "
                        f"(frame #{frame_number} at {timestamp_sec:.2f}s, "
                        f"max confidence {max_conf:.1%})."
                    ),
                    event_timestamp=captured_at,
                    dedup_key=f"multiple_people_detected:{frame_id}",
                    video_id=video_id,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    is_simulated_telemetry=False,
                    details={
                        "frame_number": frame_number,
                        "person_count": len(persons),
                        "max_confidence": round(max_conf, 4),
                    },
                )
            )
        elif len(persons) >= 1:
            max_conf = max(float(d["confidence"]) for d in persons)
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="person_detected",
                    severity="MEDIUM",
                    source_type="VISION",
                    reason=(
                        f"Person detected in monitored area "
                        f"(frame #{frame_number} at {timestamp_sec:.2f}s, "
                        f"confidence {max_conf:.1%})."
                    ),
                    event_timestamp=captured_at,
                    dedup_key=f"person_detected:{frame_id}",
                    video_id=video_id,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    is_simulated_telemetry=False,
                    details={
                        "frame_number": frame_number,
                        "person_count": len(persons),
                        "max_confidence": round(max_conf, 4),
                    },
                )
            )

        if vehicles:
            vehicle_counts: dict[str, int] = {}
            max_v_conf = 0.0
            for det in vehicles:
                cname = str(det["class_name"]).strip().lower()
                vehicle_counts[cname] = vehicle_counts.get(cname, 0) + 1
                max_v_conf = max(max_v_conf, float(det["confidence"]))

            classes_desc = ", ".join(
                f"{count} {name}" for name, count in sorted(vehicle_counts.items())
            )
            severity = "MEDIUM" if len(vehicles) >= 3 else "LOW"
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="vehicle_detected",
                    severity=severity,
                    source_type="VISION",
                    reason=(
                        f"Vehicle activity detected in monitored area ({classes_desc}; "
                        f"frame #{frame_number} at {timestamp_sec:.2f}s, "
                        f"max confidence {max_v_conf:.1%})."
                    ),
                    event_timestamp=captured_at,
                    dedup_key=f"vehicle_detected:{frame_id}",
                    video_id=video_id,
                    frame_id=frame_id,
                    timestamp_sec=timestamp_sec,
                    is_simulated_telemetry=False,
                    details={
                        "frame_number": frame_number,
                        "vehicle_counts": vehicle_counts,
                        "total_vehicles": len(vehicles),
                        "max_confidence": round(max_v_conf, 4),
                    },
                )
            )

        return alerts

    def evaluate_telemetry_record(
        self,
        telemetry: Mapping[str, Any],
    ) -> list[AlertRecord]:
        """Evaluate battery and telemetry anomaly rules for a single telemetry packet."""
        required_keys = (
            "drone_id",
            "timestamp",
            "latitude",
            "longitude",
            "altitude_m",
            "speed_mps",
            "battery_percent",
            "flight_status",
        )
        missing = [k for k in required_keys if k not in telemetry]
        if missing:
            raise ValueError(
                f"Telemetry record missing required fields for alerting: {missing}"
            )

        drone_id = str(telemetry["drone_id"])
        timestamp = str(telemetry["timestamp"])
        lat = float(telemetry["latitude"])
        lon = float(telemetry["longitude"])
        alt_m = float(telemetry["altitude_m"])
        speed_mps = float(telemetry["speed_mps"])
        battery_pct = float(telemetry["battery_percent"])
        flight_status = str(telemetry["flight_status"])
        raw_tid = telemetry.get("id")
        telemetry_id = int(raw_tid) if raw_tid is not None else None
        is_simulated = bool(telemetry.get("is_simulated", True))
        sim_label = "Simulated drone" if is_simulated else "Drone"

        identity_suffix = (
            f"telemetry:{telemetry_id}"
            if telemetry_id is not None
            else f"{drone_id}:{timestamp}"
        )

        alerts: list[AlertRecord] = []

        if battery_pct <= self.rules.critical_battery_threshold_pct:
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="low_drone_battery",
                    severity="HIGH",
                    source_type="TELEMETRY",
                    reason=(
                        f"{sim_label} {drone_id} battery critically low at "
                        f"{battery_pct:.1f}% (<= {self.rules.critical_battery_threshold_pct:.1f}%)."
                    ),
                    event_timestamp=timestamp,
                    dedup_key=f"low_drone_battery:{identity_suffix}",
                    telemetry_id=telemetry_id,
                    drone_id=drone_id,
                    is_simulated_telemetry=is_simulated,
                    details={
                        "battery_percent": battery_pct,
                        "flight_status": flight_status,
                    },
                )
            )
        elif battery_pct <= self.rules.low_battery_threshold_pct:
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="low_drone_battery",
                    severity="MEDIUM",
                    source_type="TELEMETRY",
                    reason=(
                        f"{sim_label} {drone_id} battery low at "
                        f"{battery_pct:.1f}% (<= {self.rules.low_battery_threshold_pct:.1f}%)."
                    ),
                    event_timestamp=timestamp,
                    dedup_key=f"low_drone_battery:{identity_suffix}",
                    telemetry_id=telemetry_id,
                    drone_id=drone_id,
                    is_simulated_telemetry=is_simulated,
                    details={
                        "battery_percent": battery_pct,
                        "flight_status": flight_status,
                    },
                )
            )

        anomalies: list[str] = []
        anomaly_severity = "MEDIUM"

        if not self.rules.patrol_area.contains(lat, lon):
            anomalies.append(
                f"GPS ({lat:.6f}, {lon:.6f}) outside configured patrol area"
            )
            anomaly_severity = "HIGH"

        if speed_mps > self.rules.abnormal_speed_max_mps:
            anomalies.append(
                f"excessive speed {speed_mps:.2f} m/s (> {self.rules.abnormal_speed_max_mps:.1f} m/s)"
            )

        if alt_m > self.rules.abnormal_altitude_max_m:
            anomalies.append(
                f"excessive altitude {alt_m:.2f} m (> {self.rules.abnormal_altitude_max_m:.1f} m)"
            )
        elif (
            flight_status in ("PATROLLING", "HOVERING")
            and alt_m < self.rules.abnormal_altitude_min_patrol_m
        ):
            anomalies.append(
                f"low airborne altitude {alt_m:.2f} m while {flight_status} "
                f"(< {self.rules.abnormal_altitude_min_patrol_m:.1f} m)"
            )

        if anomalies:
            alerts.append(
                AlertRecord(
                    alert_id=_generate_alert_id(),
                    rule_name="abnormal_drone_telemetry",
                    severity=anomaly_severity,
                    source_type="TELEMETRY",
                    reason=(
                        f"{sim_label} {drone_id} abnormal telemetry: "
                        + "; ".join(anomalies)
                        + "."
                    ),
                    event_timestamp=timestamp,
                    dedup_key=f"abnormal_drone_telemetry:{identity_suffix}",
                    telemetry_id=telemetry_id,
                    drone_id=drone_id,
                    is_simulated_telemetry=is_simulated,
                    details={
                        "anomalies": anomalies,
                        "altitude_m": alt_m,
                        "speed_mps": speed_mps,
                        "latitude": lat,
                        "longitude": lon,
                        "flight_status": flight_status,
                    },
                )
            )

        return alerts

    def evaluate_and_filter(
        self,
        frames_with_detections: Sequence[
            tuple[Mapping[str, Any], Sequence[Mapping[str, Any]]]
        ] = (),
        telemetry_records: Sequence[Mapping[str, Any]] = (),
        existing_alerts: Sequence[Mapping[str, Any]] = (),
    ) -> AlertEvaluationResult:
        """Evaluate vision and telemetry inputs while enforcing dedup and cooldowns."""
        seen_dedup_keys: set[str] = set()
        # Maps (rule_name, scope_id) -> list of triggered event times (seconds)
        triggered_times: dict[tuple[str, str], list[float]] = {}

        for existing in existing_alerts:
            dedup_key = existing.get("dedup_key")
            if dedup_key:
                seen_dedup_keys.add(str(dedup_key))

            rule_name = str(existing.get("rule_name", ""))
            source_type = str(existing.get("source_type", ""))
            scope_key, event_time = self._cooldown_key_and_time(
                rule_name=rule_name,
                source_type=source_type,
                video_id=existing.get("video_id"),
                drone_id=existing.get("drone_id"),
                timestamp_sec=existing.get("timestamp_sec"),
                event_timestamp=str(existing.get("event_timestamp", "")),
            )
            if scope_key is not None and event_time is not None:
                triggered_times.setdefault(scope_key, []).append(event_time)

        new_alerts: list[AlertRecord] = []
        suppressed_by_cooldown = 0
        skipped_existing = 0

        sorted_frames = sorted(
            frames_with_detections,
            key=lambda item: (
                str(item[0].get("video_id", "")),
                float(item[0].get("timestamp_sec", 0.0)),
                int(item[0].get("frame_number", 0)),
            ),
        )

        for frame, dets in sorted_frames:
            for candidate in self.evaluate_frame_detections(frame, dets):
                if candidate.dedup_key in seen_dedup_keys:
                    skipped_existing += 1
                    continue

                scope_key, event_time = self._cooldown_key_and_time(
                    rule_name=candidate.rule_name,
                    source_type=candidate.source_type,
                    video_id=candidate.video_id,
                    drone_id=candidate.drone_id,
                    timestamp_sec=candidate.timestamp_sec,
                    event_timestamp=candidate.event_timestamp,
                )

                if self._is_in_cooldown(triggered_times, scope_key, event_time):
                    suppressed_by_cooldown += 1
                    continue

                new_alerts.append(candidate)
                seen_dedup_keys.add(candidate.dedup_key)
                if scope_key is not None and event_time is not None:
                    triggered_times.setdefault(scope_key, []).append(event_time)
                    # Prevent lower-severity person_detected immediately after multi-person burst.
                    if candidate.rule_name == "multiple_people_detected":
                        person_scope = ("person_detected", scope_key[1])
                        triggered_times.setdefault(person_scope, []).append(event_time)

        sorted_telemetry = sorted(
            telemetry_records,
            key=lambda item: (
                str(item.get("drone_id", "")),
                str(item.get("timestamp", "")),
                int(item.get("id") or 0),
            ),
        )

        for telem in sorted_telemetry:
            for candidate in self.evaluate_telemetry_record(telem):
                if candidate.dedup_key in seen_dedup_keys:
                    skipped_existing += 1
                    continue

                scope_key, event_time = self._cooldown_key_and_time(
                    rule_name=candidate.rule_name,
                    source_type=candidate.source_type,
                    video_id=candidate.video_id,
                    drone_id=candidate.drone_id,
                    timestamp_sec=candidate.timestamp_sec,
                    event_timestamp=candidate.event_timestamp,
                )

                if self._is_in_cooldown(triggered_times, scope_key, event_time):
                    suppressed_by_cooldown += 1
                    continue

                new_alerts.append(candidate)
                seen_dedup_keys.add(candidate.dedup_key)
                if scope_key is not None and event_time is not None:
                    triggered_times.setdefault(scope_key, []).append(event_time)

        new_alerts.sort(
            key=lambda a: (a.event_timestamp, _SEVERITY_RANK[a.severity]),
            reverse=True,
        )
        return AlertEvaluationResult(
            alerts=tuple(new_alerts),
            suppressed_by_cooldown=suppressed_by_cooldown,
            skipped_existing=skipped_existing,
        )

    def _cooldown_key_and_time(
        self,
        rule_name: str,
        source_type: str,
        video_id: Any,
        drone_id: Any,
        timestamp_sec: Any,
        event_timestamp: str,
    ) -> tuple[tuple[str, str] | None, float | None]:
        if source_type == "VISION" and video_id:
            scope = (rule_name, f"video:{video_id}")
            if timestamp_sec is not None:
                return scope, float(timestamp_sec)
            if event_timestamp:
                return scope, _parse_iso_epoch_seconds(event_timestamp)
            return scope, None

        if source_type == "TELEMETRY" and drone_id:
            scope = (rule_name, f"drone:{drone_id}")
            if event_timestamp:
                return scope, _parse_iso_epoch_seconds(event_timestamp)
            return scope, None

        return None, None

    def _is_in_cooldown(
        self,
        triggered_times: dict[tuple[str, str], list[float]],
        scope_key: tuple[str, str] | None,
        event_time: float | None,
    ) -> bool:
        if (
            self.rules.cooldown_sec <= 0
            or scope_key is None
            or event_time is None
        ):
            return False
        prior_times = triggered_times.get(scope_key)
        if not prior_times:
            return False
        return any(
            abs(event_time - prev_t) < self.rules.cooldown_sec
            for prev_t in prior_times
        )
