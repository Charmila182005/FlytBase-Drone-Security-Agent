# Feature Specification — FlytBase Drone Security Analyst Agent

## 1. Overview

The **FlytBase Drone Security Analyst Agent** is a modular Python system designed to automate perimeter surveillance analysis for autonomous drone patrols. It combines simulated drone flight telemetry, computer vision (object detection and scene captioning), structured historical storage, rule-based security alerting, and a conversational AI analyst inside an interactive Streamlit monitoring dashboard.

---

## 2. Intended Capabilities

1. **Drone Telemetry Monitoring (Simulated Telemetry)**
   - Ingests and tracks simulated flight telemetry streams (timestamp, GPS coordinates, altitude, battery level, speed, heading, and patrol zone).
   - Associates telemetry snapshots with captured video frames so every visual observation has spatial and operational context.

2. **Video Frame Ingestion and Processing**
   - Reads patrol video feeds or sample image sequences from local storage (`data/sample_frames/`) using OpenCV.
   - Extracts frames at configurable sampling intervals, normalizes image dimensions/color spaces, and attaches frame metadata (frame ID, source stream, timestamp).

3. **Object Detection Using YOLO**
   - Runs YOLO object detection (`ultralytics`) on ingested frames to identify security-relevant entities such as persons, vehicles, bicycles, bags, or other target classes with bounding boxes and confidence scores.

4. **Image Captioning Using BLIP**
   - Generates concise natural-language scene descriptions for key frames using a BLIP image-captioning model (`transformers`), capturing activity and environmental context beyond raw object labels (e.g., *"a person walking near a parked truck at night"*).

5. **Historical Frame Indexing and Search**
   - Stores frame metadata, telemetry snapshots, YOLO detections, BLIP captions, and alerts in a local SQLite database using Python's built-in `sqlite3` module.
   - Enables fast filtering and search by time range, patrol zone, detected object class, keyword in caption, or alert severity.

6. **Security Alert Generation**
   - Evaluates detections, scene captions, and telemetry context against configurable security rules (e.g., unauthorized person in a restricted zone, vehicle entry after hours, low-battery return-to-home conditions, or repeated detections with cooldown deduplication).
   - Logs structured alerts with severity levels and links back to the triggering frame.

7. **Natural-Language Questions Through an AI Agent**
   - Provides a LangChain-powered security analyst agent capable of answering operator questions in plain English (e.g., *"Were any people detected near the north gate in the last patrol?"* or *"Summarize all high-severity alerts from today."*).
   - Queries the SQLite frame index and alert records through structured tools so responses remain grounded in recorded evidence.

8. **Streamlit Monitoring Dashboard**
   - Offers a unified web interface for operators to inspect simulated telemetry, review annotated patrol frames, browse indexed history, triage security alerts, and chat with the AI Security Analyst.

---

## 3. Value to a Property Owner or Security Operator

- **Faster Threat Triage:** Instead of scrubbing through hours of raw drone patrol video, operators receive automated object detections, readable frame summaries, and prioritized alerts.
- **Contextual Situational Awareness:** Linking visual detections and BLIP captions with drone GPS, zone, and timestamp turns isolated frames into actionable patrol intelligence.
- **Searchable Audit Trail:** Historical indexing in SQLite preserves a structured record of patrol activity for incident investigations, shift handovers, and compliance reviews.
- **Accessible Natural-Language Investigation:** Non-technical operators and property owners can ask direct questions about patrol events without writing SQL queries or manually inspecting logs.

---

## 4. Key Functional Requirements

1. **FR-1: Synchronized Frame, Telemetry, and Vision Indexing**
   - For every ingested patrol frame, the system shall pair the frame with the closest simulated telemetry record, run YOLO object detection and BLIP captioning, and persist the resulting record (frame path, timestamp, telemetry snapshot, detected classes/confidences, and caption) in SQLite via `sqlite3`.

2. **FR-2: Rule-Based Security Alerting with Deduplication**
   - The alert engine shall evaluate each analyzed frame against configurable rules (target object classes, restricted zones, confidence thresholds) and generate a timestamped security alert while enforcing a configurable cooldown window to prevent duplicate alert flooding.

3. **FR-3: Evidence-Grounded Natural-Language Querying & Dashboard Review**
   - Operators shall be able to search historical frames and alerts via dashboard filters and ask natural-language questions through the LangChain agent, which must retrieve answers from stored SQLite records rather than fabricating observations.
