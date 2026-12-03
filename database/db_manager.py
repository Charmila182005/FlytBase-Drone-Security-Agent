"""SQLite database management for simulated drone telemetry records.

Uses Python's built-in `sqlite3` module exclusively (no SQLAlchemy or pandas).
Database file location defaults to `CONFIG.db_path` from `config.py` and can be
overridden per call or per `DatabaseManager` instance.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from config import CONFIG
from core.alert_engine import (
    VALID_SEVERITIES,
    VALID_SOURCE_TYPES,
    AlertRecord,
    validate_alert_record,
)
from core.captioning_service import CaptionRecord, validate_caption_record
from core.detection_service import DetectionRecord, validate_detection_record
from core.telemetry_simulator import TelemetryRecord, validate_telemetry_record
from core.video_processor import ExtractedFrame, VideoMetadata


class DatabaseError(RuntimeError):
    """Raised when an underlying SQLite database operation fails."""


TELEMETRY_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS telemetry (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    drone_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    latitude REAL NOT NULL CHECK (latitude >= -90 AND latitude <= 90),
    longitude REAL NOT NULL CHECK (longitude >= -180 AND longitude <= 180),
    altitude_m REAL NOT NULL CHECK (altitude_m >= 0),
    speed_mps REAL NOT NULL CHECK (speed_mps >= 0),
    battery_percent REAL NOT NULL CHECK (battery_percent >= 0 AND battery_percent <= 100),
    heading_degrees REAL NOT NULL CHECK (heading_degrees >= 0 AND heading_degrees < 360),
    flight_status TEXT NOT NULL,
    is_simulated INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
"""

TELEMETRY_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry (timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_telemetry_drone_timestamp ON telemetry (drone_id, timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_telemetry_flight_status ON telemetry (flight_status);",
)

VIDEOS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_path TEXT NOT NULL,
    fps REAL NOT NULL CHECK (fps > 0),
    total_frames INTEGER NOT NULL CHECK (total_frames >= 0),
    duration_sec REAL NOT NULL CHECK (duration_sec >= 0),
    sample_interval_sec REAL NOT NULL CHECK (sample_interval_sec > 0),
    extracted_frame_count INTEGER NOT NULL DEFAULT 0 CHECK (extracted_frame_count >= 0),
    status TEXT NOT NULL DEFAULT 'INGESTED',
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);
"""

FRAMES_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS frames (
    frame_id TEXT PRIMARY KEY,
    video_id TEXT NOT NULL,
    frame_number INTEGER NOT NULL CHECK (frame_number >= 0),
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0),
    captured_at TEXT NOT NULL,
    image_path TEXT NOT NULL,
    annotated_path TEXT,
    width INTEGER NOT NULL CHECK (width > 0),
    height INTEGER NOT NULL CHECK (height > 0),
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE
);
"""

DETECTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS detections (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    class_name TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0 AND confidence <= 1),
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE,
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE
);
"""

VISION_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_videos_created_at ON videos (created_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_frames_video_id ON frames (video_id, frame_number ASC);",
    "CREATE INDEX IF NOT EXISTS idx_frames_captured_at ON frames (captured_at DESC);",
    "CREATE INDEX IF NOT EXISTS idx_detections_frame_id ON detections (frame_id);",
    "CREATE INDEX IF NOT EXISTS idx_detections_video_id ON detections (video_id);",
    "CREATE INDEX IF NOT EXISTS idx_detections_class_name ON detections (class_name);",
)

FRAME_CAPTIONS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS frame_captions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id TEXT NOT NULL,
    video_id TEXT NOT NULL,
    timestamp_sec REAL NOT NULL CHECK (timestamp_sec >= 0),
    captured_at TEXT NOT NULL,
    caption_text TEXT NOT NULL,
    model_name TEXT NOT NULL,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE,
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE,
    UNIQUE (frame_id, model_name)
);
"""

FRAME_CAPTIONS_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_frame_captions_frame_id ON frame_captions (frame_id);",
    "CREATE INDEX IF NOT EXISTS idx_frame_captions_video_id ON frame_captions (video_id, timestamp_sec ASC);",
    "CREATE INDEX IF NOT EXISTS idx_frame_captions_model ON frame_captions (model_name);",
)

ALERTS_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    rule_name TEXT NOT NULL,
    severity TEXT NOT NULL CHECK (severity IN ('LOW', 'MEDIUM', 'HIGH')),
    source_type TEXT NOT NULL CHECK (source_type IN ('VISION', 'TELEMETRY')),
    reason TEXT NOT NULL,
    video_id TEXT,
    frame_id TEXT,
    telemetry_id INTEGER,
    drone_id TEXT,
    event_timestamp TEXT NOT NULL,
    timestamp_sec REAL,
    dedup_key TEXT NOT NULL UNIQUE,
    is_simulated_telemetry INTEGER NOT NULL DEFAULT 0,
    details_json TEXT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    FOREIGN KEY (video_id) REFERENCES videos (video_id) ON DELETE CASCADE,
    FOREIGN KEY (frame_id) REFERENCES frames (frame_id) ON DELETE CASCADE,
    FOREIGN KEY (telemetry_id) REFERENCES telemetry (id) ON DELETE CASCADE
);
"""

ALERTS_INDEXES_SQL: tuple[str, ...] = (
    "CREATE INDEX IF NOT EXISTS idx_alerts_event_timestamp ON alerts (event_timestamp DESC);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts (severity);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_video_id ON alerts (video_id);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_drone_id ON alerts (drone_id);",
    "CREATE INDEX IF NOT EXISTS idx_alerts_rule_scope ON alerts (rule_name, video_id, drone_id, event_timestamp DESC);",
)

_INSERT_TELEMETRY_SQL = """
INSERT INTO telemetry (
    drone_id,
    timestamp,
    latitude,
    longitude,
    altitude_m,
    speed_mps,
    battery_percent,
    heading_degrees,
    flight_status,
    is_simulated
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""

_REQUIRED_FIELDS: tuple[str, ...] = (
    "drone_id",
    "timestamp",
    "latitude",
    "longitude",
    "altitude_m",
    "speed_mps",
    "battery_percent",
    "heading_degrees",
    "flight_status",
)


def _resolve_db_path(db_path: Path | str | None) -> Path:
    """Resolve the SQLite database path, defaulting to `CONFIG.db_path`."""
    if db_path is None:
        return CONFIG.db_path
    path = Path(db_path)
    if not str(path).strip():
        raise ValueError("db_path must not be empty.")
    return path


def _normalize_record(
    record: TelemetryRecord | Mapping[str, Any],
) -> tuple[TelemetryRecord, int]:
    """Validate and convert a TelemetryRecord or mapping into (TelemetryRecord, is_simulated)."""
    if isinstance(record, TelemetryRecord):
        return record, 1

    if not isinstance(record, Mapping):
        raise ValueError(
            "Telemetry record must be a TelemetryRecord instance or a mapping."
        )

    missing = [field for field in _REQUIRED_FIELDS if field not in record]
    if missing:
        raise ValueError(f"Telemetry record missing required fields: {missing}")

    validated = TelemetryRecord(
        drone_id=str(record["drone_id"]),
        timestamp=str(record["timestamp"]),
        latitude=float(record["latitude"]),
        longitude=float(record["longitude"]),
        altitude_m=float(record["altitude_m"]),
        speed_mps=float(record["speed_mps"]),
        battery_percent=float(record["battery_percent"]),
        heading_degrees=float(record["heading_degrees"]),
        flight_status=str(record["flight_status"]),
    )
    validate_telemetry_record(validated)
    is_simulated = 1 if bool(record.get("is_simulated", True)) else 0
    return validated, is_simulated


def _row_to_dict(row: sqlite3.Row) -> dict[str, Any]:
    """Convert a sqlite3.Row into a standard dictionary."""
    result = dict(row)
    if "is_simulated" in result:
        result["is_simulated"] = bool(result["is_simulated"])
    if "is_simulated_telemetry" in result:
        result["is_simulated_telemetry"] = bool(result["is_simulated_telemetry"])
    if "details_json" in result:
        raw_details = result.pop("details_json")
        if raw_details:
            try:
                result["details"] = json.loads(raw_details)
            except json.JSONDecodeError:
                result["details"] = {}
        else:
            result["details"] = {}
    return result


@contextmanager
def _get_connection(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a configured SQLite connection, commit/rollback on exit, and close it."""
    conn: sqlite3.Connection | None = None
    try:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        yield conn
        conn.commit()
    except sqlite3.Error as exc:
        if conn is not None:
            conn.rollback()
        raise DatabaseError(f"SQLite error at '{db_path}': {exc}") from exc
    except OSError as exc:
        raise DatabaseError(f"Filesystem error accessing '{db_path}': {exc}") from exc
    finally:
        if conn is not None:
            conn.close()


class DatabaseManager:
    """Manages SQLite persistence and queries for drone telemetry."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path: Path = _resolve_db_path(db_path)

    def initialize(self) -> Path:
        """Create telemetry, video, frame, detection, caption, and alert tables/indexes."""
        with _get_connection(self.db_path) as conn:
            conn.execute(TELEMETRY_TABLE_SQL)
            for index_sql in TELEMETRY_INDEXES_SQL:
                conn.execute(index_sql)
            conn.execute(VIDEOS_TABLE_SQL)
            conn.execute(FRAMES_TABLE_SQL)
            conn.execute(DETECTIONS_TABLE_SQL)
            for index_sql in VISION_INDEXES_SQL:
                conn.execute(index_sql)
            conn.execute(FRAME_CAPTIONS_TABLE_SQL)
            for index_sql in FRAME_CAPTIONS_INDEXES_SQL:
                conn.execute(index_sql)
            conn.execute(ALERTS_TABLE_SQL)
            for index_sql in ALERTS_INDEXES_SQL:
                conn.execute(index_sql)
        return self.db_path

    def insert_record(self, record: TelemetryRecord | Mapping[str, Any]) -> int:
        """Insert a single telemetry record and return its generated primary key ID."""
        validated, is_simulated = _normalize_record(record)
        with _get_connection(self.db_path) as conn:
            cursor = conn.execute(
                _INSERT_TELEMETRY_SQL,
                (
                    validated.drone_id,
                    validated.timestamp,
                    validated.latitude,
                    validated.longitude,
                    validated.altitude_m,
                    validated.speed_mps,
                    validated.battery_percent,
                    validated.heading_degrees,
                    validated.flight_status,
                    is_simulated,
                ),
            )
            if cursor.lastrowid is None:
                raise DatabaseError("Failed to retrieve lastrowid after telemetry insert.")
            return int(cursor.lastrowid)

    def insert_records(
        self, records: Sequence[TelemetryRecord | Mapping[str, Any]]
    ) -> int:
        """Insert multiple telemetry records in one transaction; return row count."""
        if not records:
            return 0

        params: list[tuple[Any, ...]] = []
        for item in records:
            validated, is_simulated = _normalize_record(item)
            params.append(
                (
                    validated.drone_id,
                    validated.timestamp,
                    validated.latitude,
                    validated.longitude,
                    validated.altitude_m,
                    validated.speed_mps,
                    validated.battery_percent,
                    validated.heading_degrees,
                    validated.flight_status,
                    is_simulated,
                )
            )

        with _get_connection(self.db_path) as conn:
            conn.executemany(_INSERT_TELEMETRY_SQL, params)
        return len(params)

    def get_recent(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve the most recent telemetry records ordered newest first."""
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")

        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, drone_id, timestamp, latitude, longitude, altitude_m,
                       speed_mps, battery_percent, heading_degrees, flight_status,
                       is_simulated, created_at
                FROM telemetry
                ORDER BY timestamp DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_by_drone(self, drone_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """Filter telemetry records by drone_id, ordered newest first."""
        if not drone_id or not drone_id.strip():
            raise ValueError("drone_id must be a non-empty string.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")

        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, drone_id, timestamp, latitude, longitude, altitude_m,
                       speed_mps, battery_percent, heading_degrees, flight_status,
                       is_simulated, created_at
                FROM telemetry
                WHERE drone_id = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?;
                """,
                (drone_id.strip(), limit),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_latest_status_per_drone(self) -> list[dict[str, Any]]:
        """Return the latest telemetry record for each drone present in the database."""
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.drone_id, t.timestamp, t.latitude, t.longitude,
                       t.altitude_m, t.speed_mps, t.battery_percent,
                       t.heading_degrees, t.flight_status, t.is_simulated, t.created_at
                FROM telemetry AS t
                INNER JOIN (
                    SELECT drone_id, MAX(id) AS latest_id
                    FROM telemetry
                    WHERE id IN (
                        SELECT t1.id
                        FROM telemetry AS t1
                        WHERE NOT EXISTS (
                            SELECT 1
                            FROM telemetry AS t2
                            WHERE t2.drone_id = t1.drone_id
                              AND (
                                  t2.timestamp > t1.timestamp
                                  OR (t2.timestamp = t1.timestamp AND t2.id > t1.id)
                              )
                        )
                    )
                    GROUP BY drone_id
                ) AS latest
                    ON t.id = latest.latest_id
                ORDER BY t.drone_id ASC;
                """
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_count(self, drone_id: str | None = None) -> int:
        """Count stored telemetry rows, optionally filtered by drone_id."""
        with _get_connection(self.db_path) as conn:
            if drone_id is not None:
                if not drone_id.strip():
                    raise ValueError("drone_id must be a non-empty string when provided.")
                row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM telemetry WHERE drone_id = ?;",
                    (drone_id.strip(),),
                ).fetchone()
            else:
                row = conn.execute("SELECT COUNT(*) AS cnt FROM telemetry;").fetchone()
        return int(row["cnt"]) if row is not None else 0

    def list_drone_ids(self) -> list[str]:
        """Return sorted distinct drone_id values stored in the database."""
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT DISTINCT drone_id FROM telemetry ORDER BY drone_id ASC;"
            ).fetchall()
        return [str(row["drone_id"]) for row in rows]

    # --- Video, Frame, and Object Detection Operations ---

    def insert_video(
        self,
        video: VideoMetadata | Mapping[str, Any],
        extracted_frame_count: int = 0,
        status: str = "INGESTED",
    ) -> str:
        """Insert a video metadata record and return its video_id."""
        if isinstance(video, VideoMetadata):
            payload = {
                "video_id": video.video_id,
                "filename": video.filename,
                "file_path": str(video.file_path),
                "fps": float(video.fps),
                "total_frames": int(video.total_frames),
                "duration_sec": float(video.duration_sec),
                "sample_interval_sec": float(video.sample_interval_sec),
            }
        elif isinstance(video, Mapping):
            payload = dict(video)
        else:
            raise ValueError("video must be a VideoMetadata instance or mapping.")

        required = (
            "video_id",
            "filename",
            "file_path",
            "fps",
            "total_frames",
            "duration_sec",
            "sample_interval_sec",
        )
        missing = [field for field in required if field not in payload]
        if missing:
            raise ValueError(f"Video record missing required fields: {missing}")

        if extracted_frame_count < 0:
            raise ValueError("extracted_frame_count must be non-negative.")

        with _get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO videos (
                    video_id, filename, file_path, fps, total_frames,
                    duration_sec, sample_interval_sec, extracted_frame_count, status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    str(payload["video_id"]),
                    str(payload["filename"]),
                    str(payload["file_path"]),
                    float(payload["fps"]),
                    int(payload["total_frames"]),
                    float(payload["duration_sec"]),
                    float(payload["sample_interval_sec"]),
                    int(extracted_frame_count),
                    str(status),
                ),
            )
        return str(payload["video_id"])

    def update_video_status(
        self,
        video_id: str,
        status: str,
        extracted_frame_count: int | None = None,
    ) -> None:
        """Update processing status (and optionally extracted frame count) for a video."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if extracted_frame_count is not None and extracted_frame_count < 0:
            raise ValueError("extracted_frame_count must be non-negative.")

        with _get_connection(self.db_path) as conn:
            if extracted_frame_count is None:
                conn.execute(
                    "UPDATE videos SET status = ? WHERE video_id = ?;",
                    (status, video_id.strip()),
                )
            else:
                conn.execute(
                    """
                    UPDATE videos
                    SET status = ?, extracted_frame_count = ?
                    WHERE video_id = ?;
                    """,
                    (status, int(extracted_frame_count), video_id.strip()),
                )

    def get_video(self, video_id: str) -> dict[str, Any] | None:
        """Retrieve a single video metadata record by video_id."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT video_id, filename, file_path, fps, total_frames, duration_sec,
                       sample_interval_sec, extracted_frame_count, status, created_at
                FROM videos
                WHERE video_id = ?;
                """,
                (video_id.strip(),),
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def list_videos(self, limit: int = 20) -> list[dict[str, Any]]:
        """List recent ingested videos ordered newest first."""
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT video_id, filename, file_path, fps, total_frames, duration_sec,
                       sample_interval_sec, extracted_frame_count, status, created_at
                FROM videos
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def insert_frame(
        self,
        frame: ExtractedFrame | Mapping[str, Any],
        annotated_path: Path | str | None = None,
    ) -> str:
        """Insert a single extracted frame record and return its frame_id."""
        return self.insert_frames([frame], annotated_paths={
            frame.frame_id if isinstance(frame, ExtractedFrame) else str(frame["frame_id"]): annotated_path
        } if annotated_path is not None else None)[0]

    def insert_frames(
        self,
        frames: Sequence[ExtractedFrame | Mapping[str, Any]],
        annotated_paths: Mapping[str, Path | str] | None = None,
    ) -> list[str]:
        """Insert extracted frame records in one transaction; return inserted frame_ids."""
        if not frames:
            return []

        params: list[tuple[Any, ...]] = []
        frame_ids: list[str] = []
        for item in frames:
            if isinstance(item, ExtractedFrame):
                frame_id = item.frame_id
                ann = (
                    str(annotated_paths[frame_id])
                    if annotated_paths and frame_id in annotated_paths
                    else None
                )
                params.append(
                    (
                        frame_id,
                        item.video_id,
                        int(item.frame_number),
                        float(item.timestamp_sec),
                        item.captured_at,
                        str(item.image_path),
                        ann,
                        int(item.width),
                        int(item.height),
                    )
                )
            elif isinstance(item, Mapping):
                required = (
                    "frame_id",
                    "video_id",
                    "frame_number",
                    "timestamp_sec",
                    "captured_at",
                    "image_path",
                    "width",
                    "height",
                )
                missing = [field for field in required if field not in item]
                if missing:
                    raise ValueError(f"Frame record missing required fields: {missing}")
                frame_id = str(item["frame_id"])
                ann_raw = (
                    annotated_paths[frame_id]
                    if annotated_paths and frame_id in annotated_paths
                    else item.get("annotated_path")
                )
                params.append(
                    (
                        frame_id,
                        str(item["video_id"]),
                        int(item["frame_number"]),
                        float(item["timestamp_sec"]),
                        str(item["captured_at"]),
                        str(item["image_path"]),
                        str(ann_raw) if ann_raw is not None else None,
                        int(item["width"]),
                        int(item["height"]),
                    )
                )
            else:
                raise ValueError("Frame item must be an ExtractedFrame or mapping.")
            frame_ids.append(frame_id)

        with _get_connection(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO frames (
                    frame_id, video_id, frame_number, timestamp_sec,
                    captured_at, image_path, annotated_path, width, height
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
        return frame_ids

    def update_frame_annotation(self, frame_id: str, annotated_path: Path | str) -> None:
        """Store the annotated image path for an existing frame."""
        if not frame_id or not frame_id.strip():
            raise ValueError("frame_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            conn.execute(
                "UPDATE frames SET annotated_path = ? WHERE frame_id = ?;",
                (str(annotated_path), frame_id.strip()),
            )

    def get_frames_by_video(
        self, video_id: str, limit: int = 200
    ) -> list[dict[str, Any]]:
        """Retrieve extracted frames for a video ordered by frame_number ascending."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT frame_id, video_id, frame_number, timestamp_sec, captured_at,
                       image_path, annotated_path, width, height, created_at
                FROM frames
                WHERE video_id = ?
                ORDER BY frame_number ASC
                LIMIT ?;
                """,
                (video_id.strip(), limit),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_frame(self, frame_id: str) -> dict[str, Any] | None:
        """Retrieve metadata for a single frame by frame_id."""
        if not frame_id or not frame_id.strip():
            raise ValueError("frame_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT frame_id, video_id, frame_number, timestamp_sec, captured_at,
                       image_path, annotated_path, width, height, created_at
                FROM frames
                WHERE frame_id = ?;
                """,
                (frame_id.strip(),),
            ).fetchone()
        return _row_to_dict(row) if row is not None else None

    def get_recent_frames(self, limit: int = 50) -> list[dict[str, Any]]:
        """Retrieve most recently extracted frames across all videos."""
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT frame_id, video_id, frame_number, timestamp_sec, captured_at,
                       image_path, annotated_path, width, height, created_at
                FROM frames
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def search_frames(
        self,
        video_id: str,
        object_name: str | None = None,
        start_time: float | None = None,
        end_time: float | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        """Search frames joined with detections by object name and timestamp range.

        Returns at most one row per matching frame (selecting the highest-confidence
        matching detection for that frame) ordered chronologically.
        """
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        if start_time is not None and start_time < 0.0:
            raise ValueError("start_time must be non-negative.")
        if end_time is not None and end_time < 0.0:
            raise ValueError("end_time must be non-negative.")
        if (
            start_time is not None
            and end_time is not None
            and float(start_time) > float(end_time)
        ):
            raise ValueError(
                f"Invalid time range: start_time ({start_time}) cannot exceed end_time ({end_time})."
            )

        clauses: list[str] = ["f.video_id = ?"]
        args: list[Any] = [video_id.strip()]

        if object_name is not None and object_name.strip():
            escaped = (
                object_name.strip()
                .lower()
                .replace("\\", "\\\\")
                .replace("%", "\\%")
                .replace("_", "\\_")
            )
            clauses.append("LOWER(d.class_name) LIKE ? ESCAPE '\\'")
            args.append(f"%{escaped}%")

        if start_time is not None:
            clauses.append("f.timestamp_sec >= ?")
            args.append(float(start_time))

        if end_time is not None:
            clauses.append("f.timestamp_sec <= ?")
            args.append(float(end_time))

        where_sql = " AND ".join(clauses)
        args.append(int(limit))

        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""
                WITH matched AS (
                    SELECT
                        f.frame_id,
                        f.video_id,
                        f.frame_number,
                        f.timestamp_sec,
                        f.captured_at,
                        f.image_path,
                        f.annotated_path,
                        f.width,
                        f.height,
                        f.created_at,
                        d.class_name,
                        d.confidence,
                        d.bbox_x1,
                        d.bbox_y1,
                        d.bbox_x2,
                        d.bbox_y2,
                        d.model_name,
                        ROW_NUMBER() OVER (
                            PARTITION BY f.frame_id
                            ORDER BY d.confidence DESC, d.id ASC
                        ) AS rn
                    FROM frames AS f
                    INNER JOIN detections AS d ON d.frame_id = f.frame_id
                    WHERE {where_sql}
                )
                SELECT
                    frame_id,
                    video_id,
                    frame_number,
                    timestamp_sec,
                    captured_at,
                    image_path,
                    annotated_path,
                    width,
                    height,
                    created_at,
                    class_name,
                    confidence,
                    bbox_x1,
                    bbox_y1,
                    bbox_x2,
                    bbox_y2,
                    model_name
                FROM matched
                WHERE rn = 1
                ORDER BY timestamp_sec ASC, frame_number ASC
                LIMIT ?;
                """,
                tuple(args),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def insert_detections(
        self, detections: Sequence[DetectionRecord | Mapping[str, Any]]
    ) -> int:
        """Insert object detection records in one transaction; return inserted count."""
        if not detections:
            return 0

        params: list[tuple[Any, ...]] = []
        for item in detections:
            if isinstance(item, DetectionRecord):
                det = item
            elif isinstance(item, Mapping):
                required = (
                    "frame_id",
                    "video_id",
                    "class_name",
                    "confidence",
                    "bbox_x1",
                    "bbox_y1",
                    "bbox_x2",
                    "bbox_y2",
                    "model_name",
                )
                missing = [field for field in required if field not in item]
                if missing:
                    raise ValueError(f"Detection missing required fields: {missing}")
                det = DetectionRecord(
                    frame_id=str(item["frame_id"]),
                    video_id=str(item["video_id"]),
                    class_name=str(item["class_name"]),
                    confidence=float(item["confidence"]),
                    bbox_x1=float(item["bbox_x1"]),
                    bbox_y1=float(item["bbox_y1"]),
                    bbox_x2=float(item["bbox_x2"]),
                    bbox_y2=float(item["bbox_y2"]),
                    model_name=str(item["model_name"]),
                )
            else:
                raise ValueError(
                    "Detection item must be a DetectionRecord instance or mapping."
                )

            validate_detection_record(det)
            params.append(
                (
                    det.frame_id,
                    det.video_id,
                    det.class_name,
                    det.confidence,
                    det.bbox_x1,
                    det.bbox_y1,
                    det.bbox_x2,
                    det.bbox_y2,
                    det.model_name,
                )
            )

        with _get_connection(self.db_path) as conn:
            conn.executemany(
                """
                INSERT INTO detections (
                    frame_id, video_id, class_name, confidence,
                    bbox_x1, bbox_y1, bbox_x2, bbox_y2, model_name
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                params,
            )
        return len(params)

    def get_detections_by_frame(self, frame_id: str) -> list[dict[str, Any]]:
        """Retrieve all detections associated with a specific frame_id."""
        if not frame_id or not frame_id.strip():
            raise ValueError("frame_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, frame_id, video_id, class_name, confidence,
                       bbox_x1, bbox_y1, bbox_x2, bbox_y2, model_name, created_at
                FROM detections
                WHERE frame_id = ?
                ORDER BY confidence DESC, id ASC;
                """,
                (frame_id.strip(),),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_detections_by_video(
        self, video_id: str, limit: int = 500
    ) -> list[dict[str, Any]]:
        """Retrieve detections for a video joined with frame metadata."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT d.id, d.frame_id, d.video_id, f.frame_number, f.timestamp_sec,
                       d.class_name, d.confidence, d.bbox_x1, d.bbox_y1,
                       d.bbox_x2, d.bbox_y2, d.model_name, d.created_at
                FROM detections AS d
                INNER JOIN frames AS f ON d.frame_id = f.frame_id
                WHERE d.video_id = ?
                ORDER BY f.frame_number ASC, d.confidence DESC
                LIMIT ?;
                """,
                (video_id.strip(), limit),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_detection_summary_by_video(self, video_id: str) -> dict[str, int]:
        """Return per-class detection counts for a processed video."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT class_name, COUNT(*) AS cnt
                FROM detections
                WHERE video_id = ?
                GROUP BY class_name
                ORDER BY cnt DESC, class_name ASC;
                """,
                (video_id.strip(),),
            ).fetchall()
        return {str(row["class_name"]): int(row["cnt"]) for row in rows}

    def get_detection_count_by_video(self, video_id: str) -> int:
        """Return the exact total number of stored detections for a video."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM detections WHERE video_id = ?;",
                (video_id.strip(),),
            ).fetchone()
        return int(row["cnt"]) if row is not None else 0

    # --- BLIP Frame Caption Operations ---

    def insert_captions(
        self,
        captions: Sequence[CaptionRecord | Mapping[str, Any]],
        replace_existing: bool = False,
    ) -> int:
        """Insert frame captions, ignoring or replacing existing (frame_id, model_name) pairs."""
        if not captions:
            return 0

        params: list[tuple[Any, ...]] = []
        for item in captions:
            if isinstance(item, CaptionRecord):
                cap = item
            elif isinstance(item, Mapping):
                required = (
                    "frame_id",
                    "video_id",
                    "timestamp_sec",
                    "captured_at",
                    "caption_text",
                    "model_name",
                )
                missing = [field for field in required if field not in item]
                if missing:
                    raise ValueError(f"Caption missing required fields: {missing}")
                cap = CaptionRecord(
                    frame_id=str(item["frame_id"]),
                    video_id=str(item["video_id"]),
                    timestamp_sec=float(item["timestamp_sec"]),
                    captured_at=str(item["captured_at"]),
                    caption_text=str(item["caption_text"]),
                    model_name=str(item["model_name"]),
                )
            else:
                raise ValueError(
                    "Caption item must be a CaptionRecord instance or mapping."
                )

            validate_caption_record(cap)
            params.append(
                (
                    cap.frame_id,
                    cap.video_id,
                    cap.timestamp_sec,
                    cap.captured_at,
                    cap.caption_text,
                    cap.model_name,
                )
            )

        if replace_existing:
            sql = """
            INSERT INTO frame_captions (
                frame_id, video_id, timestamp_sec, captured_at, caption_text, model_name
            ) VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(frame_id, model_name) DO UPDATE SET
                timestamp_sec = excluded.timestamp_sec,
                captured_at = excluded.captured_at,
                caption_text = excluded.caption_text,
                created_at = strftime('%Y-%m-%dT%H:%M:%SZ', 'now');
            """
        else:
            sql = """
            INSERT OR IGNORE INTO frame_captions (
                frame_id, video_id, timestamp_sec, captured_at, caption_text, model_name
            ) VALUES (?, ?, ?, ?, ?, ?);
            """

        affected = 0
        with _get_connection(self.db_path) as conn:
            for row_params in params:
                cursor = conn.execute(sql, row_params)
                if cursor.rowcount > 0:
                    affected += cursor.rowcount
        return affected

    def insert_caption(
        self,
        caption: CaptionRecord | Mapping[str, Any],
        replace_existing: bool = False,
    ) -> int:
        """Insert a single frame caption; returns 1 if inserted/updated, 0 if skipped."""
        return self.insert_captions([caption], replace_existing=replace_existing)

    def get_captions_by_frame(self, frame_id: str) -> list[dict[str, Any]]:
        """Retrieve all stored captions for a specific frame_id."""
        if not frame_id or not frame_id.strip():
            raise ValueError("frame_id must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT id, frame_id, video_id, timestamp_sec, captured_at,
                       caption_text, model_name, created_at
                FROM frame_captions
                WHERE frame_id = ?
                ORDER BY created_at DESC, id DESC;
                """,
                (frame_id.strip(),),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_captions_by_video(
        self,
        video_id: str,
        model_name: str | None = None,
        limit: int = 200,
    ) -> list[dict[str, Any]]:
        """Retrieve stored captions for a video joined with frame image paths."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")

        with _get_connection(self.db_path) as conn:
            if model_name is not None and model_name.strip():
                rows = conn.execute(
                    """
                    SELECT c.id, c.frame_id, c.video_id, f.frame_number,
                           c.timestamp_sec, c.captured_at, c.caption_text,
                           c.model_name, f.image_path, c.created_at
                    FROM frame_captions AS c
                    INNER JOIN frames AS f ON c.frame_id = f.frame_id
                    WHERE c.video_id = ? AND c.model_name = ?
                    ORDER BY f.frame_number ASC, c.id ASC
                    LIMIT ?;
                    """,
                    (video_id.strip(), model_name.strip(), limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT c.id, c.frame_id, c.video_id, f.frame_number,
                           c.timestamp_sec, c.captured_at, c.caption_text,
                           c.model_name, f.image_path, c.created_at
                    FROM frame_captions AS c
                    INNER JOIN frames AS f ON c.frame_id = f.frame_id
                    WHERE c.video_id = ?
                    ORDER BY f.frame_number ASC, c.id ASC
                    LIMIT ?;
                    """,
                    (video_id.strip(), limit),
                ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_captioned_frame_ids(
        self,
        video_id: str,
        model_name: str,
    ) -> set[str]:
        """Return frame_ids that already have captions for (video_id, model_name)."""
        if not video_id or not video_id.strip():
            raise ValueError("video_id must be a non-empty string.")
        if not model_name or not model_name.strip():
            raise ValueError("model_name must be a non-empty string.")
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT frame_id
                FROM frame_captions
                WHERE video_id = ? AND model_name = ?;
                """,
                (video_id.strip(), model_name.strip()),
            ).fetchall()
        return {str(row["frame_id"]) for row in rows}

    # --- Security Alert Operations ---

    def insert_alerts(
        self,
        alerts: Sequence[AlertRecord | Mapping[str, Any]],
    ) -> int:
        """Insert security alerts, ignoring duplicates via unique dedup_key."""
        if not alerts:
            return 0

        params: list[tuple[Any, ...]] = []
        for item in alerts:
            if isinstance(item, AlertRecord):
                alert = item
            elif isinstance(item, Mapping):
                required = (
                    "alert_id",
                    "rule_name",
                    "severity",
                    "source_type",
                    "reason",
                    "event_timestamp",
                    "dedup_key",
                )
                missing = [field for field in required if field not in item]
                if missing:
                    raise ValueError(f"Alert missing required fields: {missing}")
                raw_tid = item.get("telemetry_id")
                raw_ts = item.get("timestamp_sec")
                raw_details = item.get("details")
                alert = AlertRecord(
                    alert_id=str(item["alert_id"]),
                    rule_name=str(item["rule_name"]),
                    severity=str(item["severity"]),
                    source_type=str(item["source_type"]),
                    reason=str(item["reason"]),
                    event_timestamp=str(item["event_timestamp"]),
                    dedup_key=str(item["dedup_key"]),
                    video_id=str(item["video_id"]) if item.get("video_id") is not None else None,
                    frame_id=str(item["frame_id"]) if item.get("frame_id") is not None else None,
                    telemetry_id=int(raw_tid) if raw_tid is not None else None,
                    drone_id=str(item["drone_id"]) if item.get("drone_id") is not None else None,
                    timestamp_sec=float(raw_ts) if raw_ts is not None else None,
                    is_simulated_telemetry=bool(item.get("is_simulated_telemetry", False)),
                    details=dict(raw_details) if isinstance(raw_details, Mapping) else {},
                )
            else:
                raise ValueError(
                    "Alert item must be an AlertRecord instance or mapping."
                )

            validate_alert_record(alert)
            params.append(
                (
                    alert.alert_id,
                    alert.rule_name,
                    alert.severity,
                    alert.source_type,
                    alert.reason,
                    alert.video_id,
                    alert.frame_id,
                    alert.telemetry_id,
                    alert.drone_id,
                    alert.event_timestamp,
                    alert.timestamp_sec,
                    alert.dedup_key,
                    1 if alert.is_simulated_telemetry else 0,
                    json.dumps(alert.details, sort_keys=True),
                )
            )

        sql = """
        INSERT OR IGNORE INTO alerts (
            alert_id, rule_name, severity, source_type, reason,
            video_id, frame_id, telemetry_id, drone_id,
            event_timestamp, timestamp_sec, dedup_key,
            is_simulated_telemetry, details_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """
        inserted = 0
        with _get_connection(self.db_path) as conn:
            for row_params in params:
                cursor = conn.execute(sql, row_params)
                if cursor.rowcount > 0:
                    inserted += cursor.rowcount
        return inserted

    def insert_alert(self, alert: AlertRecord | Mapping[str, Any]) -> int:
        """Insert a single security alert; returns 1 if inserted or 0 if duplicate."""
        return self.insert_alerts([alert])

    def get_alerts(
        self,
        limit: int = 100,
        severity: str | None = None,
        source_type: str | None = None,
        video_id: str | None = None,
        drone_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Retrieve stored security alerts with optional filters, newest first."""
        if limit <= 0:
            raise ValueError("limit must be a positive integer.")

        clauses: list[str] = []
        args: list[Any] = []

        if severity is not None and severity.strip():
            norm_sev = severity.strip().upper()
            if norm_sev not in VALID_SEVERITIES:
                raise ValueError(
                    f"Invalid severity filter '{severity}'. Expected one of {VALID_SEVERITIES}."
                )
            clauses.append("a.severity = ?")
            args.append(norm_sev)

        if source_type is not None and source_type.strip():
            norm_src = source_type.strip().upper()
            if norm_src not in VALID_SOURCE_TYPES:
                raise ValueError(
                    f"Invalid source_type filter '{source_type}'. Expected one of {VALID_SOURCE_TYPES}."
                )
            clauses.append("a.source_type = ?")
            args.append(norm_src)

        if video_id is not None and video_id.strip():
            clauses.append("a.video_id = ?")
            args.append(video_id.strip())

        if drone_id is not None and drone_id.strip():
            clauses.append("a.drone_id = ?")
            args.append(drone_id.strip())

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        args.append(limit)

        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                f"""
                SELECT a.alert_id, a.rule_name, a.severity, a.source_type, a.reason,
                       a.video_id, a.frame_id, a.telemetry_id, a.drone_id,
                       a.event_timestamp, a.timestamp_sec, a.dedup_key,
                       a.is_simulated_telemetry, a.details_json, a.created_at,
                       v.filename AS video_filename,
                       f.frame_number AS frame_number,
                       f.image_path AS frame_image_path,
                       f.annotated_path AS frame_annotated_path
                FROM alerts AS a
                LEFT JOIN videos AS v ON a.video_id = v.video_id
                LEFT JOIN frames AS f ON a.frame_id = f.frame_id
                {where_sql}
                ORDER BY a.event_timestamp DESC, a.rowid DESC
                LIMIT ?;
                """,
                tuple(args),
            ).fetchall()
        return [_row_to_dict(row) for row in rows]

    def get_alert_summary(self) -> dict[str, int]:
        """Return total and per-severity alert counts stored in SQLite."""
        summary = {"total": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        with _get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT severity, COUNT(*) AS cnt FROM alerts GROUP BY severity;"
            ).fetchall()
        for row in rows:
            sev = str(row["severity"])
            cnt = int(row["cnt"])
            if sev in summary:
                summary[sev] = cnt
            summary["total"] += cnt
        return summary


def initialize_database(db_path: Path | str | None = None) -> Path:
    """Initialize the SQLite telemetry database schema and indexes."""
    return DatabaseManager(db_path).initialize()


def insert_telemetry_record(
    record: TelemetryRecord | Mapping[str, Any],
    db_path: Path | str | None = None,
) -> int:
    """Insert a single telemetry record into the SQLite database."""
    return DatabaseManager(db_path).insert_record(record)


def insert_telemetry_records(
    records: Sequence[TelemetryRecord | Mapping[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """Insert a sequence of telemetry records into the SQLite database."""
    return DatabaseManager(db_path).insert_records(records)


def get_recent_telemetry(
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the most recent telemetry records from the SQLite database."""
    return DatabaseManager(db_path).get_recent(limit=limit)


def get_telemetry_by_drone(
    drone_id: str,
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve telemetry records filtered by drone_id from the SQLite database."""
    return DatabaseManager(db_path).get_by_drone(drone_id=drone_id, limit=limit)


def get_latest_status_per_drone(
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve the latest telemetry snapshot for each simulated drone."""
    return DatabaseManager(db_path).get_latest_status_per_drone()


def get_telemetry_count(
    drone_id: str | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Return total stored telemetry count or count for a specific drone_id."""
    return DatabaseManager(db_path).get_count(drone_id=drone_id)


def insert_video_record(
    video: VideoMetadata | Mapping[str, Any],
    extracted_frame_count: int = 0,
    status: str = "INGESTED",
    db_path: Path | str | None = None,
) -> str:
    """Insert a video metadata record into SQLite."""
    return DatabaseManager(db_path).insert_video(
        video=video,
        extracted_frame_count=extracted_frame_count,
        status=status,
    )


def update_video_status(
    video_id: str,
    status: str,
    extracted_frame_count: int | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Update status and extracted frame count for a video."""
    DatabaseManager(db_path).update_video_status(
        video_id=video_id,
        status=status,
        extracted_frame_count=extracted_frame_count,
    )


def get_video_record(
    video_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Retrieve a video metadata record by video_id."""
    return DatabaseManager(db_path).get_video(video_id)


def list_video_records(
    limit: int = 20,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """List ingested video records ordered newest first."""
    return DatabaseManager(db_path).list_videos(limit=limit)


def insert_frame_records(
    frames: Sequence[ExtractedFrame | Mapping[str, Any]],
    annotated_paths: Mapping[str, Path | str] | None = None,
    db_path: Path | str | None = None,
) -> list[str]:
    """Insert extracted frame records into SQLite."""
    return DatabaseManager(db_path).insert_frames(
        frames=frames,
        annotated_paths=annotated_paths,
    )


def update_frame_annotation(
    frame_id: str,
    annotated_path: Path | str,
    db_path: Path | str | None = None,
) -> None:
    """Store annotated image path for an extracted frame."""
    DatabaseManager(db_path).update_frame_annotation(
        frame_id=frame_id,
        annotated_path=annotated_path,
    )


def get_frames_by_video(
    video_id: str,
    limit: int = 200,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve extracted frames for a given video_id."""
    return DatabaseManager(db_path).get_frames_by_video(video_id=video_id, limit=limit)


def get_frame_record(
    frame_id: str,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Retrieve metadata for a single frame by frame_id."""
    return DatabaseManager(db_path).get_frame(frame_id)


def get_recent_frames(
    limit: int = 50,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve recently extracted frames across all videos."""
    return DatabaseManager(db_path).get_recent_frames(limit=limit)


def search_frames(
    video_id: str,
    object_name: str | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    limit: int = 100,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Search frames joined with detections by object name and timestamp range."""
    return DatabaseManager(db_path).search_frames(
        video_id=video_id,
        object_name=object_name,
        start_time=start_time,
        end_time=end_time,
        limit=limit,
    )


def insert_detection_records(
    detections: Sequence[DetectionRecord | Mapping[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """Insert object detection records into SQLite."""
    return DatabaseManager(db_path).insert_detections(detections)


def get_detections_by_frame(
    frame_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve object detections for a specific frame_id."""
    return DatabaseManager(db_path).get_detections_by_frame(frame_id)


def get_detections_by_video(
    video_id: str,
    limit: int = 500,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve object detections for a specific video_id."""
    return DatabaseManager(db_path).get_detections_by_video(video_id=video_id, limit=limit)


def get_detection_summary_by_video(
    video_id: str,
    db_path: Path | str | None = None,
) -> dict[str, int]:
    """Return per-class detection counts for a video_id."""
    return DatabaseManager(db_path).get_detection_summary_by_video(video_id)


def get_detection_count_by_video(
    video_id: str,
    db_path: Path | str | None = None,
) -> int:
    """Return the exact total number of stored detections for a video_id."""
    return DatabaseManager(db_path).get_detection_count_by_video(video_id)


def insert_caption_records(
    captions: Sequence[CaptionRecord | Mapping[str, Any]],
    replace_existing: bool = False,
    db_path: Path | str | None = None,
) -> int:
    """Insert frame caption records into SQLite."""
    return DatabaseManager(db_path).insert_captions(
        captions=captions,
        replace_existing=replace_existing,
    )


def get_captions_by_frame(
    frame_id: str,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored captions for a specific frame_id."""
    return DatabaseManager(db_path).get_captions_by_frame(frame_id)


def get_captions_by_video(
    video_id: str,
    model_name: str | None = None,
    limit: int = 200,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored captions for a specific video_id."""
    return DatabaseManager(db_path).get_captions_by_video(
        video_id=video_id,
        model_name=model_name,
        limit=limit,
    )


def get_captioned_frame_ids(
    video_id: str,
    model_name: str,
    db_path: Path | str | None = None,
) -> set[str]:
    """Return frame_ids that already have captions for a video and model."""
    return DatabaseManager(db_path).get_captioned_frame_ids(
        video_id=video_id,
        model_name=model_name,
    )


def insert_alert_records(
    alerts: Sequence[AlertRecord | Mapping[str, Any]],
    db_path: Path | str | None = None,
) -> int:
    """Insert security alert records into SQLite, ignoring duplicates."""
    return DatabaseManager(db_path).insert_alerts(alerts)


def get_alerts(
    limit: int = 100,
    severity: str | None = None,
    source_type: str | None = None,
    video_id: str | None = None,
    drone_id: str | None = None,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Retrieve stored security alerts from SQLite with optional filters."""
    return DatabaseManager(db_path).get_alerts(
        limit=limit,
        severity=severity,
        source_type=source_type,
        video_id=video_id,
        drone_id=drone_id,
    )


def get_alert_summary(db_path: Path | str | None = None) -> dict[str, int]:
    """Return total and per-severity alert counts from SQLite."""
    return DatabaseManager(db_path).get_alert_summary()
