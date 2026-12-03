# QA & Testing Report — FlytBase Drone Security Analyst Agent

## 1. Automated Test Suite Summary

**Command Executed:**
```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_agent_tools.py tests/test_database.py tests/test_alert_engine.py tests/test_telemetry.py tests/test_video_processor.py tests/test_captioning_service.py -v
```

**Verified Result:** **55 passed in 18.38s** (exit code `0`) across all six test modules.

| Test Module | Count | Scope Verified |
| :--- | :---: | :--- |
| `tests/test_agent_tools.py` | 12 | All 7 `ANALYST_TOOLS` registered, `get_frame_analysis`, `search_video_frames`, `429` fallback, `_append_chat_turn_once` duplicate prevention |
| `tests/test_database.py` | 10 | SQLite schema, telemetry CRUD, video/frame/detection persistence, caption dedup/regeneration, alerts filtering, `search_frames()` |
| `tests/test_alert_engine.py` | 5 | Vision & telemetry alert rules, `HIGH`/`MEDIUM`/`LOW` severities, cooldown deduplication, `_simulate_low_battery_event()` |
| `tests/test_telemetry.py` | 12 | Multi-drone defaults, `PatrolArea` bounds, battery drain/charging lifecycle, consecutive timestamp & value progression |
| `tests/test_video_processor.py` | 5 | Video extension validation, frame extraction, aspect-ratio resizing, invalid/unreadable video handling |
| `tests/test_captioning_service.py` | 11 | Mocked BLIP VLM, cache-first loading, CUDA-to-CPU fallback, `BackgroundCaptionWorker` startup/dedup/error handling |

---

## 2. Test Scenarios Matrix (Normal, Boundary & Emergency)

| Area | Scenario Type | Expected Result | Verified Status |
| :--- | :--- | :--- | :--- |
| **Video Upload & Processing** | Normal (`.mp4` extraction) | Frames extracted at interval, resized, saved to `videos`/`frames` | Automated (`test_extract_frames_at_interval_and_resize`) |
| **Video Upload & Processing** | Boundary / Error (invalid file) | Raises `VideoProcessingError` cleanly without crashing | Automated (`test_invalid_and_unreadable_video_handling`) |
| **Object Detection (YOLOv8)** | Normal (frame inference) | Bounding boxes & confidences persisted to `detections` | Manual / Live DB (`675` detections stored); unit tests mocked |
| **Frame Indexing & Search** | Normal (object + `10–20s`) | Returns matching frames with captions & confidences | Automated (`test_search_frames_object_timestamp_dedup_and_validation`) + Live DB |
| **Frame Search** | Boundary (`min > max` timestamp) | Blocks invalid range with error message in UI | Automated (`test_search_video_frames_validation_and_prompt_guidance`) + UI guard |
| **Simulated Telemetry** | Normal (2s pulse) | Consecutive steps advance UTC timestamps, GPS, and decrease battery | Automated (`test_consecutive_telemetry_steps_advance_timestamps_and_values`) |
| **Low-Battery Alert** | Emergency (`battery = 22.0%`) | Persists `TelemetryRecord`, triggers `MEDIUM` `low_drone_battery` (`TELEMETRY`) | Automated (`test_simulate_low_battery_event_creates_telemetry_alert_and_preserves_existing`) |
| **Alert Cooldown & Dedup** | Boundary (repeat evaluation) | Suppresses duplicate alerts within cooldown window | Automated (`test_cooldown_and_duplicate_prevention`) |
| **BLIP Scene Captions** | Normal (startup + background) | Loads once at startup, skips already-captioned frames unless `regenerate=True` | Automated (`test_background_caption_worker_startup_dedup_and_error_handling`) + Live CUDA/CPU check |
| **BLIP Scene Captions** | Error (offline / missing image) | Sets `state="error"` or increments `failed_count` without fake captions | Automated (`test_background_caption_worker_handles_model_load_failure`) |
| **AI Security Analyst** | Normal / Emergency (`429` quota) | Deduplicates chat turns; forwards `chat_history` for follow-ups; falls back to SQLite tools or reports LLM unavailable | Automated (`test_quota_error_detection_and_sqlite_fallback`, `test_append_chat_turn_once_prevents_duplicate_reruns`, `test_ask_analyst_forwards_recent_chat_history`) |

---

## 3. Automated vs. Manual Dashboard Verification

- **Automated (`pytest`):** All 55 unit and integration tests run offline using temporary SQLite databases (`tmp_path`) and mocked BLIP/LLM boundaries where appropriate.
- **Manual / Live Environment Verification:**
  - Verified `http://localhost:8506` startup, dark aerospace UI across all 7 tabs, SQLite persistence (`database/drone_security.db`), and live cached BLIP inference on `cuda` and `cpu` against an extracted frame.
  - Interactive browser click-throughs (e.g., uploading a new video or clicking **Simulate Low-Battery Event** in the live UI) are performed manually by the operator in the browser at `http://localhost:8506`.
