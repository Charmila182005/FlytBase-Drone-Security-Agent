# AI-Assisted Development Evidence

## Overview
This project was developed with AI-assisted engineering support using **Antigravity (Google Deepmind AI Coding Assistant)** alongside developer review, debugging, and validation.

## AI-Assisted Components
- **Vision & VLM Services (`core/detection_service.py`, `core/captioning_service.py`):** Structured lazy/startup model loading, CUDA-to-CPU fallback, `BackgroundCaptionWorker` queue/threading, and error isolation.
- **Alert Engine & Telemetry (`core/alert_engine.py`, `core/telemetry_simulator.py`):** Rule evaluation (`person_detected`, `multiple_people_detected`, `vehicle_detected`, `low_drone_battery`, `abnormal_drone_telemetry`), cooldown deduplication, and 2-second rate-limited telemetry updates.
- **LangChain Agent & Fallback (`agent/tools.py`, `agent/analyst.py`):** 7 SQLite-backed `@tool` functions, multi-turn `chat_history` forwarding, `429` quota detection, and deterministic `resolve_analyst_fallback()`.
- **Streamlit Command Centre (`app.py`, `.streamlit/config.toml`):** Dark aerospace UI/UX, Plotly maps/radar/gauges/timelines, Frame Search, Security Alerts, Scene Captions, and AI Operations Console.
- **Automated Tests (`tests/`):** Unit and integration tests with mocked VLM/LLM boundaries and temporary SQLite databases.

## Developer Review, Debugging & Validation
- **Hugging Face Offline Cache Fix:** Identified that `from_pretrained()` stalled on network retries when offline; updated `_default_blip_loader()` to try `local_files_only=True` first.
- **Frame Search Timestamp Fix:** Fixed `quick_obj` searches in `app.py` so `person`, `car`, and `bicycle` quick-search buttons respect `Min/Max Timestamp (sec)` and reject `min > max`.
- **AI Analyst Chat State & `429` Handling:** Fixed duplicate chat message rendering on Streamlit reruns (`_append_chat_turn_once`) and prevented repeated failed OpenAI `429` retries.
- **Telemetry Alert Testing:** Verified `TELEMETRY` alert generation by adding **Simulate Low-Battery Event** (`battery_percent=22.0`) routed through `AlertEngine`.

## Workflow Impact
- Accelerated iterative UI/UX refinement, Plotly chart integration, and comprehensive `pytest` coverage while keeping all business logic, SQLite schemas, and test assertions verified directly against the running environment.
