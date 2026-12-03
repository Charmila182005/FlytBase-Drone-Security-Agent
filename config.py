"""Centralized configuration for the FlytBase Drone Security Analyst Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get_float(env_var: str, default: float) -> float:
    raw = os.getenv(env_var)
    if raw is None or raw.strip() == "":
        return default
    return float(raw)


def _get_int(env_var: str, default: int) -> int:
    raw = os.getenv(env_var)
    if raw is None or raw.strip() == "":
        return default
    return int(raw)


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_absolute():
        return path
    return BASE_DIR / path


@dataclass(frozen=True)
class AppConfig:
    """Application paths, model identifiers, and runtime settings."""

    app_title: str = "FlytBase Drone Security Analyst Agent"
    app_subtitle: str = "Automated Drone Telemetry, Vision Analysis & Security Intelligence"

    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    sample_frames_dir: Path = BASE_DIR / "data" / "sample_frames"
    sample_telemetry_dir: Path = BASE_DIR / "data" / "sample_telemetry"
    uploaded_videos_dir: Path = BASE_DIR / "data" / "uploaded_videos"
    extracted_frames_dir: Path = BASE_DIR / "data" / "extracted_frames"
    annotated_frames_dir: Path = BASE_DIR / "data" / "annotated_frames"
    assets_dir: Path = BASE_DIR / "assets"
    db_path: Path = _resolve_path(os.getenv("DB_PATH", "database/drone_security.db"))

    # Simulated patrol area bounding box (WGS84 decimal degrees)
    # Default covers an ~0.9 km x 0.9 km perimeter site for safe simulation.
    patrol_min_lat: float = _get_float("PATROL_MIN_LAT", 37.4180)
    patrol_max_lat: float = _get_float("PATROL_MAX_LAT", 37.4260)
    patrol_min_lon: float = _get_float("PATROL_MIN_LON", -122.0900)
    patrol_max_lon: float = _get_float("PATROL_MAX_LON", -122.0800)
    telemetry_step_seconds: int = _get_int("TELEMETRY_STEP_SECONDS", 2)
    simulated_drone_ids: tuple[str, ...] = ("DRONE-ALPHA-01", "DRONE-BRAVO-02")

    # Vision model identifiers (models are loaded lazily when requested)
    yolo_model_name: str = os.getenv("YOLO_MODEL_NAME", "yolov8n.pt")
    yolo_confidence_threshold: float = _get_float("YOLO_CONFIDENCE_THRESHOLD", 0.35)
    yolo_image_size: int = _get_int("YOLO_IMAGE_SIZE", 640)
    yolo_max_detections: int = _get_int("YOLO_MAX_DETECTIONS", 50)
    yolo_target_classes: tuple[str, ...] = (
        "person",
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
    )
    blip_model_name: str = os.getenv(
        "BLIP_MODEL_NAME", "Salesforce/blip-image-captioning-base"
    )
    blip_max_new_tokens: int = _get_int("BLIP_MAX_NEW_TOKENS", 40)
    blip_default_sample_step: int = _get_int("BLIP_DEFAULT_SAMPLE_STEP", 3)
    blip_default_max_frames: int = _get_int("BLIP_DEFAULT_MAX_FRAMES", 10)
    device: str = os.getenv("DEVICE", "auto")

    # Frame ingestion & alert settings
    frame_sample_interval_sec: float = _get_float("FRAME_SAMPLE_INTERVAL_SEC", 1.0)
    max_frame_width: int = _get_int("MAX_FRAME_WIDTH", 960)
    max_frame_height: int = _get_int("MAX_FRAME_HEIGHT", 540)
    supported_video_extensions: tuple[str, ...] = (".mp4", ".avi", ".mov")
    alert_cooldown_sec: int = _get_int("ALERT_COOLDOWN_SEC", 10)
    alert_person_min_confidence: float = _get_float("ALERT_PERSON_MIN_CONFIDENCE", 0.50)
    alert_vehicle_min_confidence: float = _get_float("ALERT_VEHICLE_MIN_CONFIDENCE", 0.50)
    alert_multi_person_threshold: int = _get_int("ALERT_MULTI_PERSON_THRESHOLD", 2)
    alert_vehicle_classes: tuple[str, ...] = (
        "bicycle",
        "car",
        "motorcycle",
        "bus",
        "truck",
    )
    alert_low_battery_threshold_pct: float = _get_float(
        "ALERT_LOW_BATTERY_THRESHOLD_PCT", 25.0
    )
    alert_critical_battery_threshold_pct: float = _get_float(
        "ALERT_CRITICAL_BATTERY_THRESHOLD_PCT", 15.0
    )
    alert_abnormal_altitude_max_m: float = _get_float(
        "ALERT_ABNORMAL_ALTITUDE_MAX_M", 80.0
    )
    alert_abnormal_altitude_min_patrol_m: float = _get_float(
        "ALERT_ABNORMAL_ALTITUDE_MIN_PATROL_M", 10.0
    )
    alert_abnormal_speed_max_mps: float = _get_float(
        "ALERT_ABNORMAL_SPEED_MAX_MPS", 15.0
    )

    # LangChain / LLM settings
    llm_provider: str = os.getenv("LLM_PROVIDER", "openai")
    llm_model_name: str = os.getenv("LLM_MODEL_NAME", "gpt-4o-mini")
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")

    log_level: str = os.getenv("LOG_LEVEL", "INFO")


CONFIG = AppConfig()
