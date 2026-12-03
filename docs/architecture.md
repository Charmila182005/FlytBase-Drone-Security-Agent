# System Architecture — FlytBase Drone Security Analyst Agent

## End-to-End Architecture Flowchart

```mermaid
flowchart TD
    %% Inputs
    SimInput["Simulated Drone Fleet<br/>(DRONE-ALPHA-01, DRONE-BRAVO-02)"] -->|"2s Pulse (_emit_telemetry_step_if_due)"| TelemSim["TelemetrySimulator<br/>(core/telemetry_simulator.py)"]
    VideoInput["Uploaded Patrol Video<br/>(.mp4, .avi, .mov)"] -->|"save_uploaded_video / inspect_video"| VideoProc["OpenCV Video Processor<br/>(core/video_processor.py)"]

    %% Processing & Indexing
    TelemSim -->|"insert_telemetry_records"| SQLiteDB[("SQLite Database<br/>database/drone_security.db<br/>telemetry, videos, frames,<br/>detections, frame_captions, alerts")]

    VideoProc -->|"iter_extracted_frames +<br/>insert_frame_records"| SQLiteDB
    VideoProc -->|"Extracted Frame"| YOLO["YOLOv8 DetectionService<br/>(core/detection_service.py)"]
    YOLO -->|"Annotated Frame +<br/>insert_detection_records"| SQLiteDB
    VideoProc -->|"auto-enqueued frames"| BLIP["BLIP BackgroundCaptionWorker<br/>(core/captioning_service.py)"]
    BLIP -->|"insert_caption_records"| SQLiteDB

    %% Alert Engine
    SQLiteDB -->|"Detections + Simulated Telemetry"| AlertEng["AlertEngine<br/>(core/alert_engine.py)"]
    SimLowBat["Simulate Low-Battery Event<br/>(battery_percent = 22.0)"] -->|"insert_telemetry_records"| SQLiteDB
    SimLowBat -->|"evaluate_and_filter"| AlertEng
    AlertEng -->|"Cooldown Dedup +<br/>insert_alert_records"| SQLiteDB

    %% AI Analyst & Tools
    SQLiteDB <-->|"7 SQLite Tools (ANALYST_TOOLS)<br/>(agent/tools.py)"| Agent["LangChain Agent & Fallback<br/>(agent/analyst.py)"]
    Operator["Security Operator"] <-->|"Queries / Responses"| Dashboard["Streamlit Command Centre<br/>(app.py · Port 8506)"]
    Dashboard <-->|"Read/Write via db_manager.py"| SQLiteDB
    Dashboard <-->|"ask_analyst / resolve_analyst_fallback"| Agent
```

---

## Component Overview

1. **Telemetry Simulation (`core/telemetry_simulator.py`)**
   - `TelemetrySimulator` generates synthetic GPS coordinates, altitude, speed, heading, flight status (`PATROLLING`, `HOVERING`, `RETURNING`, `CHARGING`), and gradual battery drain within `PatrolArea`.
   - `app.py` (`_emit_telemetry_step_if_due`) rate-limits updates to one step per ~2 seconds using a shared `@st.cache_resource` simulator and `threading.Lock()`, preventing duplicate records on Streamlit reruns.
2. **Video Processing & Frame Indexing (`core/video_processor.py`)**
   - Validates uploaded `.mp4`, `.avi`, and `.mov` files, extracts frames at `sample_interval_sec` using OpenCV, resizes frames within `MAX_FRAME_WIDTH` × `MAX_FRAME_HEIGHT`, and indexes metadata (`frame_id`, `video_id`, `frame_number`, `timestamp_sec`, `captured_at`, `image_path`) in SQLite.
3. **YOLOv8 Object Detection (`core/detection_service.py`)**
   - `DetectionService` lazily loads `yolov8n.pt` on first video processing request (CUDA with CPU fallback), detects target classes (`person`, `bicycle`, `car`, `motorcycle`, `bus`, `truck`), saves annotated images, and persists bounding boxes and confidence scores to `detections`.
4. **BLIP Scene Captioning (`core/captioning_service.py`)**
   - `BackgroundCaptionWorker` initializes `Salesforce/blip-image-captioning-base` once at application startup (`@st.cache_resource` in `app.py`) using local Hugging Face cache first and CUDA-to-CPU fallback.
   - Newly processed video frames are automatically queued for non-blocking background captioning, skipping already-captioned frames unless regeneration is requested, and persisted to `frame_captions`.
5. **Security Alert Engine (`core/alert_engine.py`)**
   - `AlertEngine` evaluates stored YOLO detections (`person_detected`, `multiple_people_detected`, `vehicle_detected`) and simulated telemetry (`low_drone_battery`, `abnormal_drone_telemetry`) with `HIGH`, `MEDIUM`, and `LOW` severities and cooldown deduplication (`dedup_key`).
6. **SQLite Persistence (`database/db_manager.py`)**
   - Manages `telemetry`, `videos`, `frames`, `detections`, `frame_captions`, and `alerts` tables via Python's built-in `sqlite3` (no SQLAlchemy or pandas).
   - Provides `search_frames()` for object-class and timestamp-range queries.
7. **LangChain AI Analyst (`agent/tools.py`, `agent/analyst.py`)**
   - Exposes 7 SQLite-backed `@tool` functions (`ANALYST_TOOLS`) to `create_security_agent()`.
   - When `OPENAI_API_KEY` is missing or returns `429` (quota exhausted), `resolve_analyst_fallback()` answers deterministic SQLite queries directly via the registered tools without fabricating LLM responses.
8. **Streamlit Command Centre (`app.py`)**
   - Renders 7 navigation sections (`Command Overview`, `Fleet Monitoring`, `Live Video Intelligence`, `Frame Search`, `Security Alerts`, `Scene Captions`, `AI Security Analyst`) with Plotly maps, polar radar, gauges, timelines, and evidence galleries on port `8506`.
