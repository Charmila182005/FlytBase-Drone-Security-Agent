"""FLYTBASE DRONE SECURITY COMMAND — Tactical Aviation & Surveillance Dashboard."""

from __future__ import annotations

import math
import os
import threading
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import plotly.graph_objects as go
import streamlit as st

from agent.analyst import (
    ask_analyst,
    create_security_agent,
    is_llm_quota_or_auth_error,
    resolve_analyst_fallback,
)
from agent.tools import ANALYST_TOOLS
from config import CONFIG
from core.alert_engine import AlertEngine, AlertEngineError, AlertRulesConfig
from core.captioning_service import (
    BackgroundCaptionWorker,
    CaptioningService,
    CaptioningServiceError,
    select_frames_for_captioning,
)
from core.detection_service import DetectionService, DetectionServiceError
from core.telemetry_simulator import SIMULATION_ASSUMPTIONS, TelemetryRecord, TelemetrySimulator
from core.video_processor import (
    VideoProcessingError,
    inspect_video,
    iter_extracted_frames,
    save_uploaded_video,
)
from database.db_manager import (
    DatabaseError,
    DatabaseManager,
    get_alert_summary,
    get_alerts,
    get_captioned_frame_ids,
    get_captions_by_frame,
    get_captions_by_video,
    get_detection_count_by_video,
    get_detection_summary_by_video,
    get_detections_by_frame,
    get_detections_by_video,
    get_frames_by_video,
    get_latest_status_per_drone,
    get_recent_telemetry,
    get_telemetry_by_drone,
    get_telemetry_count,
    get_video_record,
    initialize_database,
    insert_alert_records,
    insert_caption_records,
    insert_detection_records,
    insert_frame_records,
    insert_telemetry_records,
    insert_video_record,
    list_video_records,
    search_frames,
    update_frame_annotation,
    update_video_status,
)

NAV_SECTIONS: tuple[str, ...] = (
    "Command Overview",
    "Fleet Monitoring",
    "Live Video Intelligence",
    "Frame Search",
    "Security Alerts",
    "Scene Captions",
    "AI Security Analyst",
)

NAV_ICONS: dict[str, str] = {
    "Command Overview": "⌖",
    "Fleet Monitoring": "✈",
    "Live Video Intelligence": "◉",
    "Frame Search": "⌕",
    "Security Alerts": "▲",
    "Scene Captions": "◫",
    "AI Security Analyst": "✦",
}

EXAMPLE_ANALYST_QUESTIONS: tuple[str, ...] = (
    "How many people were detected?",
    "Show person detections between 10 and 20 seconds.",
    "What are the latest high-severity alerts?",
    "Summarise the security status of the drone fleet.",
    "Describe frame analysis for the first detected frame.",
)


def _inject_command_centre_css() -> None:
    """Apply military-grade dark aviation command-centre palette and glass panels."""
    st.markdown(
        """
        <style>
        /* Core Canvas & Overflow Guard */
        html, body, .stApp {
            background: radial-gradient(circle at 18% 0%, #0E1B31 0%, #070B14 55%, #05080F 100%);
            color: #F4F7FC;
            font-family: "Inter", "Segoe UI", system-ui, -apple-system, sans-serif;
            font-size: 14px;
            overflow-x: hidden;
        }
        /* Typography Hierarchy */
        h1 { font-size: 26px !important; color: #F4F7FC !important; font-weight: 700 !important; letter-spacing: -0.01em; }
        h2 { font-size: 21px !important; color: #F4F7FC !important; font-weight: 700 !important; }
        h3 { font-size: 18px !important; color: #F4F7FC !important; font-weight: 600 !important; }
        h4 { font-size: 15.5px !important; color: #F4F7FC !important; font-weight: 600 !important; }
        p, li, label { color: #F4F7FC; font-size: 14px; }
        [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
            color: #B8C5D8 !important;
            font-size: 12.5px !important;
        }
        [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
            color: #91A1B8 !important;
            font-size: 12px !important;
            font-weight: 600 !important;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        [data-testid="stMetricValue"] {
            color: #00D4FF !important;
            font-size: 23px !important;
            font-weight: 700 !important;
            font-variant-numeric: tabular-nums;
        }
        /* Chrome & Layout */
        header[data-testid="stHeader"] {
            background: transparent;
            height: 0.4rem;
        }
        section[data-testid="stSidebar"] { display: none; }
        .block-container {
            padding-top: 1.45rem !important;
            padding-bottom: 1.25rem !important;
            padding-left: 1.35rem !important;
            padding-right: 1.35rem !important;
            max-width: 100% !important;
        }
        /* Glass Panels & Metric Cards */
        div[data-testid="stMetric"] {
            background: linear-gradient(160deg, rgba(21, 34, 56, 0.88), rgba(11, 18, 32, 0.94));
            border: 1px solid rgba(38, 58, 84, 0.95);
            border-top: 2px solid rgba(0, 212, 255, 0.45);
            border-radius: 10px;
            padding: 11px 14px;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.30);
        }
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background: linear-gradient(180deg, rgba(16, 27, 45, 0.90), rgba(11, 18, 32, 0.92));
            border-color: rgba(38, 58, 84, 0.92);
            border-radius: 10px;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.28);
        }
        /* Buttons & Horizontal Nav */
        button[data-testid="stBaseButton-secondary"],
        button[data-testid="baseButton-secondary"],
        div[data-testid="stPopover"] button {
            background: rgba(11, 18, 32, 0.92) !important;
            color: #B8C5D8 !important;
            border: 1px solid #263A54 !important;
            border-radius: 8px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            letter-spacing: 0.01em;
            transition: border-color 0.16s ease, color 0.16s ease, background 0.16s ease, transform 0.12s ease;
        }
        button[data-testid="stBaseButton-secondary"]:hover,
        button[data-testid="baseButton-secondary"]:hover,
        div[data-testid="stPopover"] button:hover {
            color: #F4F7FC !important;
            border-color: rgba(0, 212, 255, 0.85) !important;
            background: linear-gradient(180deg, rgba(21, 34, 56, 0.96), rgba(15, 25, 43, 0.96)) !important;
        }
        button[data-testid="stBaseButton-primary"],
        button[data-testid="baseButton-primary"] {
            background: linear-gradient(180deg, rgba(0, 212, 255, 0.22), rgba(0, 150, 220, 0.10)) !important;
            color: #E8FAFF !important;
            border: 1px solid rgba(0, 212, 255, 0.85) !important;
            border-bottom: 3px solid #00D4FF !important;
            border-radius: 8px !important;
            font-size: 13px !important;
            font-weight: 700 !important;
            box-shadow: 0 4px 14px rgba(0, 212, 255, 0.18) !important;
        }
        /* Form Widgets, Uploader, Chat Footer & Banners */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div,
        div[data-testid="stNumberInput"] input,
        div[data-testid="stTextInput"] input,
        div[data-testid="stChatInput"] textarea {
            background-color: #0B1220 !important;
            color: #F4F7FC !important;
            border-color: #263A54 !important;
            font-size: 13.5px !important;
        }
        div[data-testid="stTextInput"] input::placeholder,
        div[data-testid="stNumberInput"] input::placeholder,
        div[data-testid="stChatInput"] textarea::placeholder {
            color: #91A1B8 !important;
        }
        div[data-testid="stFileUploaderDropzone"] {
            background-color: #0B1220 !important;
            border: 1px dashed #2E486B !important;
            color: #F4F7FC !important;
            border-radius: 8px !important;
        }
        div[data-testid="stFileUploaderDropzone"] * {
            color: #B8C5D8 !important;
        }
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div {
            background-color: #070B14 !important;
            border-top: 1px solid #263A54 !important;
        }
        div[data-testid="stAlert"],
        div[data-testid="stAlert"] > div {
            background-color: rgba(16, 27, 45, 0.94) !important;
            color: #F4F7FC !important;
            border: 1px solid #263A54 !important;
            border-left: 4px solid #00D4FF !important;
            border-radius: 8px !important;
        }
        div[data-testid="stAlert"] p,
        div[data-testid="stAlert"] span,
        div[data-testid="stAlert"] div {
            color: #F4F7FC !important;
            font-size: 13.5px !important;
        }
        div[data-testid="stExpander"] {
            background-color: rgba(11, 18, 32, 0.92) !important;
            border: 1px solid #263A54 !important;
            border-radius: 8px !important;
        }
        div[data-testid="stExpander"] summary,
        div[data-testid="stExpander"] summary p {
            color: #E2ECF8 !important;
            font-size: 13px !important;
            font-weight: 600 !important;
        }
        /* Tables & Code Badges */
        table {
            width: 100%;
            border-collapse: collapse;
            background-color: #0B1220 !important;
            color: #F4F7FC !important;
            font-size: 13px !important;
        }
        th {
            background-color: #152238 !important;
            color: #00D4FF !important;
            border-bottom: 1px solid #263A54 !important;
            padding: 9px 10px !important;
            text-align: left;
            font-size: 12px !important;
            letter-spacing: 0.04em;
            text-transform: uppercase;
        }
        td {
            border-bottom: 1px solid #1C2B42 !important;
            color: #F4F7FC !important;
            padding: 7px 10px !important;
        }
        code {
            background-color: #152238 !important;
            color: #7BE8FF !important;
            border: 1px solid #263A54 !important;
            border-radius: 4px !important;
            padding: 1px 6px !important;
            font-size: 12px !important;
        }
        /* Command Header & Status Pills */
        @keyframes pulse-green {
            0% { box-shadow: 0 0 0 0 rgba(32, 217, 154, 0.72); }
            70% { box-shadow: 0 0 0 7px rgba(32, 217, 154, 0); }
            100% { box-shadow: 0 0 0 0 rgba(32, 217, 154, 0); }
        }
        .pulse-dot {
            display: inline-block;
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: #20D99A;
            margin-right: 6px;
            animation: pulse-green 2.2s infinite;
        }
        .cmd-header-bar {
            background: linear-gradient(135deg, rgba(16, 28, 48, 0.96), rgba(9, 15, 28, 0.95));
            border: 1px solid rgba(38, 58, 84, 0.95);
            border-top: 2px solid #00D4FF;
            border-radius: 10px;
            padding: 10px 14px;
            margin-bottom: 10px;
            box-shadow: 0 6px 20px rgba(0, 0, 0, 0.35);
        }
        .top-brand {
            font-size: 19px;
            font-weight: 800;
            letter-spacing: 0.08em;
            color: #F4F7FC;
            margin: 0;
            line-height: 1.2;
        }
        .top-brand span { color: #00D4FF; }
        .top-sub {
            font-size: 12px;
            color: #91A1B8;
            letter-spacing: 0.03em;
            margin: 3px 0 0 0;
        }
        .top-meta {
            display: flex;
            flex-wrap: wrap;
            justify-content: flex-end;
            align-items: center;
            gap: 7px;
            font-size: 12px;
            padding-top: 2px;
        }
        .pill {
            display: inline-flex;
            align-items: center;
            padding: 4px 10px;
            border-radius: 999px;
            border: 1px solid #263A54;
            background-color: rgba(11, 18, 32, 0.92);
            color: #E2ECF8;
            font-weight: 600;
            white-space: nowrap;
        }
        .pill-online {
            color: #20D99A;
            border-color: rgba(32, 217, 154, 0.48);
            background-color: rgba(32, 217, 154, 0.08);
        }
        .pill-sim {
            color: #FFB020;
            border-color: rgba(255, 176, 32, 0.48);
            background-color: rgba(255, 176, 32, 0.08);
        }
        .pill-alert-high {
            color: #FF8090;
            border-color: rgba(255, 64, 87, 0.55);
            background-color: rgba(255, 64, 87, 0.12);
        }
        /* Tabs */
        div[data-baseweb="tab-list"] {
            gap: 8px;
            border-bottom: 1px solid #263A54 !important;
            margin-bottom: 8px;
        }
        button[data-baseweb="tab"] {
            background-color: transparent !important;
            color: #91A1B8 !important;
            border-radius: 6px 6px 0 0 !important;
            padding: 7px 14px !important;
            font-size: 13px !important;
            font-weight: 600 !important;
            transition: color 0.15s ease, background-color 0.15s ease;
        }
        button[data-baseweb="tab"]:hover {
            color: #F4F7FC !important;
            background-color: rgba(21, 34, 56, 0.55) !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            color: #00D4FF !important;
            border-bottom: 2px solid #00D4FF !important;
            background-color: rgba(0, 212, 255, 0.08) !important;
        }
        /* KPI Cards */
        .kpi-card {
            background: linear-gradient(160deg, rgba(21, 34, 56, 0.90), rgba(10, 17, 30, 0.96));
            border: 1px solid rgba(38, 58, 84, 0.95);
            border-top: 2px solid #00D4FF;
            border-radius: 8px;
            padding: 11px 14px;
            min-height: 86px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
            box-shadow: 0 3px 12px rgba(0, 0, 0, 0.26);
            margin-bottom: 10px;
            transition: border-color 0.18s ease, box-shadow 0.18s ease;
        }
        .kpi-card:hover {
            border-color: rgba(0, 212, 255, 0.55);
            box-shadow: 0 5px 18px rgba(0, 212, 255, 0.10);
        }
        .kpi-label {
            font-size: 11.5px;
            font-weight: 700;
            letter-spacing: 0.07em;
            text-transform: uppercase;
            color: #91A1B8;
            margin: 0;
        }
        .kpi-value {
            font-size: 25px;
            font-weight: 800;
            line-height: 1.15;
            font-variant-numeric: tabular-nums;
            margin: 4px 0 3px 0;
        }
        .kpi-sub {
            font-size: 11px;
            letter-spacing: 0.04em;
            color: #91A1B8;
            margin: 0;
        }
        .section-hdr {
            font-size: 12.5px;
            font-weight: 700;
            letter-spacing: 0.07em;
            color: #C7D6EA;
            text-transform: uppercase;
            border-left: 3px solid #00D4FF;
            padding-left: 8px;
            margin: 0 0 9px 0;
        }
        /* Badges */
        .badge {
            display: inline-block;
            padding: 2px 7px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            vertical-align: middle;
        }
        .badge-sim { background: rgba(0, 212, 255, 0.14); color: #00D4FF; border: 1px solid rgba(0, 212, 255, 0.45); }
        .badge-online { background: rgba(32, 217, 154, 0.14); color: #20D99A; border: 1px solid rgba(32, 217, 154, 0.45); }
        .badge-high { background: rgba(255, 64, 87, 0.18); color: #FF7588; border: 1px solid rgba(255, 64, 87, 0.55); }
        .badge-med { background: rgba(255, 176, 32, 0.16); color: #FFC65C; border: 1px solid rgba(255, 176, 32, 0.50); }
        .badge-low { background: rgba(0, 212, 255, 0.14); color: #6BE4FF; border: 1px solid rgba(0, 212, 255, 0.45); }
        /* Aircraft Cards */
        .drone-header-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 6px;
            flex-wrap: wrap;
            margin-bottom: 4px;
        }
        .drone-callsign {
            font-size: 14px;
            font-weight: 800;
            letter-spacing: 0.03em;
            color: #F4F7FC;
        }
        .drone-metrics-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 6px;
            margin: 8px 0;
        }
        .drone-metric-box {
            background-color: rgba(7, 11, 20, 0.72);
            border: 1px solid #22344D;
            border-radius: 6px;
            padding: 6px 8px;
        }
        .drone-metric-lbl {
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            color: #91A1B8;
            margin: 0;
        }
        .drone-metric-val {
            font-size: 14.5px;
            font-weight: 700;
            font-variant-numeric: tabular-nums;
            color: #F4F7FC;
            margin: 2px 0 0 0;
            white-space: nowrap;
        }
        .battery-track {
            width: 100%;
            height: 7px;
            background-color: #070B14;
            border: 1px solid #263A54;
            border-radius: 999px;
            overflow: hidden;
            margin: 5px 0 7px 0;
        }
        .battery-fill { height: 100%; border-radius: 999px; }
        /* Severity & Alerts */
        .sev-box {
            text-align: center;
            padding: 8px 6px;
            border-radius: 8px;
            border: 1px solid #263A54;
            background-color: #0B1220;
        }
        .sev-high { border-color: rgba(255, 64, 87, 0.55); background: linear-gradient(180deg, rgba(255, 64, 87, 0.16), rgba(255, 64, 87, 0.05)); }
        .sev-med { border-color: rgba(255, 176, 32, 0.55); background: linear-gradient(180deg, rgba(255, 176, 32, 0.15), rgba(255, 176, 32, 0.05)); }
        .sev-low { border-color: rgba(0, 212, 255, 0.50); background: linear-gradient(180deg, rgba(0, 212, 255, 0.14), rgba(0, 212, 255, 0.04)); }
        .alert-card {
            padding: 10px 12px;
            border-radius: 8px;
            background: linear-gradient(135deg, rgba(16, 27, 45, 0.92), rgba(10, 17, 30, 0.95));
            border: 1px solid #263A54;
            margin-bottom: 8px;
            word-wrap: break-word;
        }
        .alert-high { border-left: 4px solid #FF4057; background: linear-gradient(135deg, rgba(255, 64, 87, 0.08), rgba(11, 18, 32, 0.96)); }
        .alert-medium { border-left: 4px solid #FFB020; background: linear-gradient(135deg, rgba(255, 176, 32, 0.07), rgba(11, 18, 32, 0.96)); }
        .alert-low { border-left: 4px solid #00D4FF; background: linear-gradient(135deg, rgba(0, 212, 255, 0.06), rgba(11, 18, 32, 0.96)); }
        .sim-banner {
            padding: 10px 14px;
            border-radius: 8px;
            background-color: rgba(255, 176, 32, 0.10);
            border: 1px solid rgba(255, 176, 32, 0.45);
            border-left: 4px solid #FFB020;
            color: #F4F7FC;
            font-size: 13.5px;
            margin-bottom: 12px;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _battery_color(battery_pct: float) -> str:
    """Return green, amber, or red hex color for battery level."""
    if battery_pct >= 50.0:
        return "#20D99A"
    if battery_pct >= 25.0:
        return "#FFB020"
    return "#FF4057"


def _render_battery_bar(battery_pct: float) -> None:
    """Render a compact color-coded battery progress bar."""
    clamped = max(0.0, min(100.0, float(battery_pct)))
    color = _battery_color(clamped)
    st.markdown(
        f'<div class="battery-track">'
        f'<div class="battery-fill" style="width:{clamped:.1f}%;background-color:{color};"></div>'
        f"</div>",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner=False)
def _get_shared_telemetry_state() -> dict[str, Any]:
    """Return a process-wide simulator + lock so reruns never duplicate telemetry."""
    return {
        "simulator": TelemetrySimulator(),
        "lock": threading.Lock(),
        "last_emit_monotonic": 0.0,
    }


def _get_simulator() -> TelemetrySimulator:
    """Retrieve the shared simulated telemetry generator."""
    return _get_shared_telemetry_state()["simulator"]


def _emit_telemetry_step_if_due(min_interval_sec: float = 1.8) -> bool:
    """Emit and persist 1 simulated telemetry step at most once per interval."""
    state = _get_shared_telemetry_state()
    with state["lock"]:
        now = time.monotonic()
        if (now - float(state["last_emit_monotonic"])) < min_interval_sec:
            return False
        records = state["simulator"].step()
        insert_telemetry_records(records, db_path=CONFIG.db_path)
        state["last_emit_monotonic"] = now
        return True


def _get_detection_service(confidence_threshold: float) -> DetectionService:
    """Retrieve or initialize a cached lazy-loading DetectionService."""
    service = st.session_state.get("detection_service")
    if service is None:
        service = DetectionService(confidence_threshold=confidence_threshold)
        st.session_state["detection_service"] = service
    else:
        service.confidence_threshold = float(confidence_threshold)
    return service


@st.cache_resource(show_spinner=False)
def _get_caption_worker() -> BackgroundCaptionWorker:
    """Initialize a single shared BLIP model & background worker at startup."""
    worker = BackgroundCaptionWorker(
        caption_service=CaptioningService(),
        db_path=CONFIG.db_path,
    )
    worker.start()
    return worker


def _get_captioning_service() -> CaptioningService:
    """Return the shared startup-initialized CaptioningService."""
    return _get_caption_worker().caption_service


def _render_kpi_card(
    col: Any,
    label: str,
    value: Any,
    sublabel: str,
    accent_color: str = "#00D4FF",
    value_color: str = "#F4F7FC",
) -> None:
    """Render a consistent tactical KPI card inside a column."""
    col.markdown(
        f'<div class="kpi-card" style="border-top-color:{accent_color};">'
        f'<p class="kpi-label">{label}</p>'
        f'<p class="kpi-value" style="color:{value_color};">{value}</p>'
        f'<p class="kpi-sub">{sublabel}</p>'
        f"</div>",
        unsafe_allow_html=True,
    )


def _render_top_navigation(
    alert_summary: dict[str, int],
    active_aircraft_count: int,
    db_connected: bool,
) -> str:
    """Render compact command header and 7-tab horizontal navigation bar."""
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Command Overview"

    now_str = datetime.now().strftime("%H:%M:%S · %b %d, %Y")
    total_alerts = alert_summary.get("total", 0)
    high_alerts = alert_summary.get("HIGH", 0)
    alert_pill_cls = "pill pill-alert-high" if high_alerts else "pill"
    notif_label = f"▲ {high_alerts} HIGH / {total_alerts}" if high_alerts else f"🔔 {total_alerts} Alerts"
    conn_pill = (
        '<span class="pill pill-online"><span class="pulse-dot"></span>SYSTEM ONLINE</span>'
        if db_connected
        else '<span class="pill" style="color:#FF4057;border-color:#FF4057;">● DB DISCONNECTED</span>'
    )

    yolo_loaded = "detection_service" in st.session_state and st.session_state["detection_service"].is_loaded
    blip_status = _get_caption_worker().get_status()
    blip_state = str(blip_status["state"]).upper()
    blip_label = (
        f"PROCESSING ({blip_status['queued_count']})"
        if blip_state == "PROCESSING"
        else (f"READY ({str(blip_status['device']).upper()})" if blip_state == "READY" else blip_state)
    )
    ai_ready = bool(os.getenv("OPENAI_API_KEY"))

    with st.container():
        st.markdown('<div class="cmd-header-bar">', unsafe_allow_html=True)
        brand_col, meta_col, gear_col = st.columns([2.85, 3.35, 0.42])
        with brand_col:
            st.markdown(
                '<p class="top-brand">🛸 FLYTBASE <span>DRONE SECURITY COMMAND</span></p>'
                f'<p class="top-sub">AIRCRAFT: {active_aircraft_count} (SIM) · '
                f'SQLITE: {"CONNECTED" if db_connected else "ERROR"} · '
                f'YOLO: {"LOADED" if yolo_loaded else "LAZY"} · '
                f'BLIP: {blip_label}</p>',
                unsafe_allow_html=True,
            )
        with meta_col:
            st.markdown(
                f'<div class="top-meta">'
                f"{conn_pill}"
                f'<span class="pill pill-sim">SIMULATED TELEMETRY</span>'
                f'<span class="{alert_pill_cls}">{notif_label}</span>'
                f'<span class="pill">🕒 {now_str}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )
        with gear_col:
            with st.popover("⚙️", help="System & Model Settings"):
                st.markdown("**System & Model Configuration**")
                st.caption(f"Database: `sqlite3` (`{CONFIG.db_path.name}`)")
                st.caption(f"YOLO (`{CONFIG.yolo_model_name}`): {'🟢 Loaded' if yolo_loaded else '🟡 Ready (Lazy)'}")
                st.caption(f"BLIP (`{CONFIG.blip_model_name.split('/')[-1]}`): {'🟢 ' + blip_label if blip_status['is_loaded'] else '🟡 ' + blip_label}")
                st.caption(f"AI Analyst: {'🟢 Configured' if ai_ready else '🟠 Key Missing'}")
                st.caption("Telemetry: 🔵 Simulated Mode (No live UAV hardware)")
                st.caption(f"Alert Cooldown: `{CONFIG.alert_cooldown_sec}s`")
                st.toggle(
                    "Live Simulated Pulse (2s)",
                    value=True,
                    key="live_auto_refresh",
                    help="Emits 1 simulated telemetry tick every 2s on Overview / Fleet Monitoring.",
                )
        st.markdown("</div>", unsafe_allow_html=True)

    nav_cols = st.columns(len(NAV_SECTIONS))
    for col, section in zip(nav_cols, NAV_SECTIONS):
        is_active = st.session_state["active_page"] == section
        icon = NAV_ICONS.get(section, "")
        label = f"{icon} {section}".strip()
        if col.button(
            label,
            key=f"top_nav_{section}",
            type="primary" if is_active else "secondary",
            width="stretch",
        ):
            st.session_state["active_page"] = section
            st.rerun()
    return str(st.session_state["active_page"])


def _render_drone_status_cards(latest_statuses: list[dict[str, Any]], vertical: bool = False) -> None:
    """Render visually distinguishable tactical aircraft cards for each simulated drone."""
    if not latest_statuses:
        st.info("No simulated telemetry records in the database yet.")
        return

    drone_palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF")
    containers = [st.container() for _ in latest_statuses] if vertical else st.columns(len(latest_statuses))
    for idx, (parent, status) in enumerate(zip(containers, latest_statuses)):
        accent = drone_palette[idx % len(drone_palette)]
        flight_status = str(status.get("flight_status", "PATROLLING")).upper()
        status_color = "#20D99A" if flight_status == "PATROLLING" else ("#00D4FF" if flight_status == "HOVERING" else "#FFB020")
        with parent:
            with st.container(border=True):
                st.markdown(
                    f'<div class="drone-header-row" style="border-left:3px solid {accent};padding-left:8px;">'
                    f'<span class="drone-callsign" style="color:{accent};">✈ {status["drone_id"]}</span>'
                    f'<span class="badge" style="color:{status_color};border:1px solid {status_color};background:rgba(11,18,32,0.85);">'
                    f"{flight_status}</span>"
                    f"</div>"
                    f"<div style='font-size:11px;color:#91A1B8;margin-bottom:2px;'>"
                    f"<span style='color:{accent};'>●</span> SIMULATED LINK · HDG {status['heading_degrees']:.0f}°</div>",
                    unsafe_allow_html=True,
                )
                _render_battery_bar(float(status["battery_percent"]))
                st.markdown(
                    f"""
                    <div class="drone-metrics-grid">
                        <div class="drone-metric-box">
                            <p class="drone-metric-lbl">Battery</p>
                            <p class="drone-metric-val" style="color:{_battery_color(float(status['battery_percent']))};">{status['battery_percent']:.1f}%</p>
                        </div>
                        <div class="drone-metric-box">
                            <p class="drone-metric-lbl">Altitude</p>
                            <p class="drone-metric-val" style="color:{accent};">{status['altitude_m']:.1f} m</p>
                        </div>
                        <div class="drone-metric-box">
                            <p class="drone-metric-lbl">Speed</p>
                            <p class="drone-metric-val">{status['speed_mps']:.1f} m/s</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"GPS `{status['latitude']:.5f}, {status['longitude']:.5f}` · Updated `{status['timestamp']}`"
                )


def _render_operational_map(latest_statuses: list[dict[str, Any]]) -> None:
    """Render dark geographic operational map using MapLibre/Carto dark tiles."""
    fig = go.Figure()

    min_lon, max_lon = CONFIG.patrol_min_lon, CONFIG.patrol_max_lon
    min_lat, max_lat = CONFIG.patrol_min_lat, CONFIG.patrol_max_lat
    lon_span = max_lon - min_lon
    lat_span = max_lat - min_lat
    center_lat = (min_lat + max_lat) / 2.0
    center_lon = (min_lon + max_lon) / 2.0

    fig.add_trace(
        go.Scattermap(
            lat=[min_lat, min_lat, max_lat, max_lat, min_lat],
            lon=[min_lon, max_lon, max_lon, min_lon, min_lon],
            mode="lines",
            name="Patrol Boundary",
            line={"color": "#00D4FF", "width": 2.5},
        )
    )

    fig.add_trace(
        go.Scattermap(
            lat=[
                min_lat + 0.55 * lat_span,
                min_lat + 0.55 * lat_span,
                min_lat + 0.86 * lat_span,
                min_lat + 0.86 * lat_span,
                min_lat + 0.55 * lat_span,
            ],
            lon=[
                min_lon + 0.58 * lon_span,
                min_lon + 0.90 * lon_span,
                min_lon + 0.94 * lon_span,
                min_lon + 0.64 * lon_span,
                min_lon + 0.58 * lon_span,
            ],
            mode="lines",
            fill="toself",
            fillcolor="rgba(255, 64, 87, 0.24)",
            line={"color": "#FF4057", "width": 2.5},
            name="Restricted Zone (Demo)",
        )
    )
    fig.add_trace(
        go.Scattermap(
            lat=[
                min_lat + 0.28 * lat_span,
                min_lat + 0.28 * lat_span,
                min_lat + 0.48 * lat_span,
                min_lat + 0.48 * lat_span,
                min_lat + 0.28 * lat_span,
            ],
            lon=[
                min_lon + 0.60 * lon_span,
                min_lon + 0.88 * lon_span,
                min_lon + 0.90 * lon_span,
                min_lon + 0.62 * lon_span,
                min_lon + 0.60 * lon_span,
            ],
            mode="lines",
            fill="toself",
            fillcolor="rgba(255, 176, 32, 0.22)",
            line={"color": "#FFB020", "width": 2.5},
            name="Caution Zone (Demo)",
        )
    )

    palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF")
    for idx, status in enumerate(latest_statuses):
        drone_id = str(status["drone_id"])
        color = palette[idx % len(palette)]
        history = get_telemetry_by_drone(drone_id, limit=30, db_path=CONFIG.db_path)
        ordered = list(reversed(history))

        if len(ordered) > 1:
            fig.add_trace(
                go.Scattermap(
                    lat=[float(r["latitude"]) for r in ordered],
                    lon=[float(r["longitude"]) for r in ordered],
                    mode="lines+markers",
                    name=f"{drone_id} Trail",
                    line={"color": color, "width": 3.5},
                    marker={"size": 5, "color": color, "opacity": 0.75},
                )
            )

        label_pos = "top right" if idx % 2 == 0 else "bottom right"
        fig.add_trace(
            go.Scattermap(
                lat=[float(status["latitude"])],
                lon=[float(status["longitude"])],
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
                marker={"size": 24, "color": color, "opacity": 0.28},
            )
        )
        fig.add_trace(
            go.Scattermap(
                lat=[float(status["latitude"])],
                lon=[float(status["longitude"])],
                mode="markers+text",
                name=f"{drone_id} (Active)",
                text=[f" {drone_id} · {status['altitude_m']:.0f}m · {status['battery_percent']:.0f}%"],
                textposition=label_pos,
                textfont={"color": "#F4F7FC", "size": 12},
                marker={"size": 14, "color": color},
                hovertemplate=(
                    f"<b>{drone_id} (Simulated)</b><br>"
                    "Lat: %{lat:.6f}<br>Lon: %{lon:.6f}<br>"
                    f"Alt: {status['altitude_m']:.1f} m | Speed: {status['speed_mps']:.1f} m/s<br>"
                    f"Battery: {status['battery_percent']:.1f}%"
                    "<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title={
            "text": "OPERATIONAL AIRSPACE MAP · SIMULATED GPS TRACKS",
            "font": {"size": 13, "color": "#C7D6EA"},
            "x": 0.01,
        },
        map={
            "style": "carto-darkmatter",
            "center": {"lat": center_lat, "lon": center_lon},
            "zoom": 14.9,
        },
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        font={"color": "#F4F7FC", "size": 12},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "left",
            "x": 0,
            "font": {"size": 11, "color": "#E2ECF8"},
            "bgcolor": "rgba(11, 18, 32, 0.88)",
        },
        hoverlabel={"bgcolor": "#0B1220", "bordercolor": "#00D4FF", "font": {"color": "#F4F7FC", "size": 12}},
        height=595,
        margin={"l": 4, "r": 4, "t": 40, "b": 48},
    )
    st.plotly_chart(fig, width="stretch")


def _render_radar_plot(latest_statuses: list[dict[str, Any]]) -> None:
    """Render aerospace polar radar showing drone bearings & range from patrol center."""
    center_lat = (CONFIG.patrol_min_lat + CONFIG.patrol_max_lat) / 2.0
    center_lon = (CONFIG.patrol_min_lon + CONFIG.patrol_max_lon) / 2.0
    lat_m_per_deg = 111_320.0
    lon_m_per_deg = 111_320.0 * max(0.2, math.cos(math.radians(center_lat)))

    fig = go.Figure()
    # Restricted sector wedge (NE quadrant demo zone)
    fig.add_trace(
        go.Scatterpolar(
            r=[0, 480, 480, 0],
            theta=[25, 25, 78, 25],
            fill="toself",
            fillcolor="rgba(255, 64, 87, 0.18)",
            line={"color": "rgba(255, 64, 87, 0.7)", "width": 1.5},
            name="Restricted Sector",
            hoverinfo="skip",
        )
    )
    # Subtle radar sweep beam sector
    sweep_deg = (datetime.now().second * 6) % 360
    fig.add_trace(
        go.Scatterpolar(
            r=[0, 520, 520, 0],
            theta=[sweep_deg, sweep_deg, (sweep_deg + 28) % 360, sweep_deg],
            fill="toself",
            fillcolor="rgba(0, 212, 255, 0.09)",
            line={"color": "rgba(0, 212, 255, 0.32)", "width": 1},
            showlegend=False,
            hoverinfo="skip",
        )
    )

    palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF")
    max_r = 550.0
    for idx, status in enumerate(latest_statuses):
        dx = (float(status["longitude"]) - center_lon) * lon_m_per_deg
        dy = (float(status["latitude"]) - center_lat) * lat_m_per_deg
        dist_m = math.hypot(dx, dy)
        max_r = max(max_r, dist_m * 1.15)
        bearing_deg = (math.degrees(math.atan2(dx, dy)) + 360.0) % 360.0
        color = palette[idx % len(palette)]
        drone_id = str(status["drone_id"])

        # Vector from radar origin to aircraft
        fig.add_trace(
            go.Scatterpolar(
                r=[0, dist_m],
                theta=[bearing_deg, bearing_deg],
                mode="lines",
                line={"color": color, "width": 1.5, "dash": "dot"},
                showlegend=False,
                hoverinfo="skip",
            )
        )
        fig.add_trace(
            go.Scatterpolar(
                r=[dist_m],
                theta=[bearing_deg],
                mode="markers+text",
                name=drone_id,
                text=[drone_id.replace("DRONE-", "")],
                textposition="top center",
                textfont={"color": color, "size": 11},
                marker={"size": 12, "color": color, "line": {"color": "#070B14", "width": 1.5}},
                hovertemplate=(
                    f"<b>{drone_id} (Sim)</b><br>"
                    f"Range: {dist_m:.0f} m<br>"
                    f"Bearing: {bearing_deg:.0f}° | Hdg: {status['heading_degrees']:.0f}°<extra></extra>"
                ),
            )
        )

    fig.update_layout(
        title={"text": "AIRSPACE RADAR (SIM)", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.03},
        polar={
            "bgcolor": "#070B14",
            "radialaxis": {
                "range": [0, max_r],
                "gridcolor": "rgba(0, 212, 255, 0.20)",
                "tickfont": {"size": 9, "color": "#91A1B8"},
                "ticksuffix": "m",
            },
            "angularaxis": {
                "direction": "clockwise",
                "rotation": 90,
                "gridcolor": "rgba(0, 212, 255, 0.20)",
                "tickfont": {"size": 10, "color": "#91A1B8"},
                "tickvals": [0, 90, 180, 270],
                "ticktext": ["N", "E", "S", "W"],
            },
        },
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        font={"color": "#F4F7FC", "size": 11},
        showlegend=False,
        height=245,
        margin={"l": 26, "r": 26, "t": 34, "b": 18},
    )
    st.plotly_chart(fig, width="stretch")


def _render_incident_activity_timeline(
    alerts: list[dict[str, Any]],
    videos: list[dict[str, Any]],
    latest_statuses: list[dict[str, Any]],
) -> None:
    """Render an interactive Plotly incident & operational activity timeline."""
    fig = go.Figure()
    sev_y = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
    sev_colors = {"HIGH": "#FF4057", "MEDIUM": "#FFB020", "LOW": "#00D4FF"}

    for sev_name in ("HIGH", "MEDIUM", "LOW"):
        subset = [a for a in alerts if str(a.get("severity", "")).upper() == sev_name]
        if subset:
            fig.add_trace(
                go.Scatter(
                    x=[str(a["event_timestamp"]) for a in subset],
                    y=[sev_y[sev_name]] * len(subset),
                    mode="markers",
                    name=f"{sev_name} Alert",
                    marker={
                        "size": 12,
                        "color": sev_colors[sev_name],
                        "line": {"color": "#070B14", "width": 1.5},
                    },
                    text=[f"{a['rule_name']}: {a['reason']}" for a in subset],
                    hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
                )
            )

    if latest_statuses:
        fig.add_trace(
            go.Scatter(
                x=[str(d["timestamp"]) for d in latest_statuses],
                y=[0] * len(latest_statuses),
                mode="markers",
                name="Telemetry (Sim)",
                marker={"size": 10, "color": "#20D99A", "symbol": "diamond"},
                text=[f"{d['drone_id']} · {d['flight_status']}" for d in latest_statuses],
                hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
            )
        )

    fig.update_layout(
        title={"text": "INCIDENT & ACTIVITY TIMELINE", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"gridcolor": "#16243A", "showticklabels": True, "tickfont": {"size": 10}},
        yaxis={
            "gridcolor": "#16243A",
            "tickvals": [0, 1, 2, 3],
            "ticktext": ["TELEM", "LOW", "MED", "HIGH"],
            "range": [-0.5, 3.5],
        },
        legend={"orientation": "h", "y": 1.12, "x": 0, "font": {"size": 10}},
        height=230,
        margin={"l": 46, "r": 12, "t": 38, "b": 32},
    )
    st.plotly_chart(fig, width="stretch")


def _render_battery_horizontal_chart(latest_statuses: list[dict[str, Any]]) -> None:
    """Render compact horizontal battery gauge bar chart for simulated fleet."""
    if not latest_statuses:
        st.caption("No battery telemetry.")
        return
    drones = [str(d["drone_id"]) for d in latest_statuses]
    vals = [float(d["battery_percent"]) for d in latest_statuses]
    colors = [_battery_color(v) for v in vals]

    fig = go.Figure(
        go.Bar(
            x=vals,
            y=drones,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        title={"text": "FLEET BATTERY (SIM)", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"range": [0, 105], "gridcolor": "#16243A", "ticksuffix": "%"},
        yaxis={"autorange": "reversed"},
        height=175,
        margin={"l": 105, "r": 14, "t": 34, "b": 24},
    )
    st.plotly_chart(fig, width="stretch")


def _render_detection_donut(
    class_summary: dict[str, int],
    title: str = "OBJECT TYPES",
    height: int = 230,
) -> None:
    """Render a hollow donut chart for YOLO detected object classes."""
    if not class_summary:
        st.caption("No detections indexed.")
        return
    palette = ["#00D4FF", "#20D99A", "#258BFF", "#FFB020", "#FF4057", "#A78BFA"]
    labels = list(class_summary.keys())
    values = list(class_summary.values())
    total = sum(values)

    fig = go.Figure(
        go.Pie(
            labels=labels,
            values=values,
            hole=0.62,
            marker={"colors": palette[: len(labels)], "line": {"color": "#070B14", "width": 2}},
            textinfo="percent",
            textfont={"size": 11, "color": "#F4F7FC"},
            hovertemplate="<b>%{label}</b>: %{value} (%{percent})<extra></extra>",
        )
    )
    fig.update_layout(
        title={"text": title, "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.02},
        annotations=[
            {
                "text": f"<b>{total}</b>",
                "x": 0.5,
                "y": 0.5,
                "font": {"size": 18, "color": "#00D4FF"},
                "showarrow": False,
            }
        ],
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        font={"color": "#F4F7FC", "size": 11},
        legend={"orientation": "v", "x": 1.0, "y": 0.5, "font": {"size": 10.5}},
        height=height,
        margin={"l": 8, "r": 10, "t": 36, "b": 10},
    )
    st.plotly_chart(fig, width="stretch")


def _render_signal_bars(battery_pct: float, flight_status: str, accent: str) -> str:
    """Return compact HTML 5-bar simulated link signal indicator."""
    active_bars = 5 if flight_status == "PATROLLING" and battery_pct >= 30 else (4 if battery_pct >= 20 else 3)
    bars_html = []
    for idx in range(1, 6):
        h = 5 + idx * 3
        bg = accent if idx <= active_bars else "#263A54"
        bars_html.append(
            f"<span style='display:inline-block;width:3px;height:{h}px;background:{bg};"
            f"border-radius:1px;margin-right:2px;vertical-align:bottom;'></span>"
        )
    return (
        f"<span title='Simulated Link Strength' style='display:inline-flex;align-items:flex-end;gap:1px;'>"
        f"{''.join(bars_html)}</span>"
        f"<span style='font-size:10.5px;color:#91A1B8;margin-left:5px;'>SIM LINK</span>"
    )


def _render_drone_gauges_row(status: dict[str, Any], accent: str) -> None:
    """Render instrument-style Battery, Altitude, and Speed Plotly gauges."""
    bat = float(status["battery_percent"])
    alt = float(status["altitude_m"])
    spd = float(status["speed_mps"])

    g1, g2, g3 = st.columns(3)
    specs = [
        (
            g1,
            "Battery (%)",
            bat,
            100.0,
            _battery_color(bat),
            "%",
            [
                {"range": [0, CONFIG.alert_low_battery_threshold_pct], "color": "rgba(255, 64, 87, 0.20)"},
                {"range": [CONFIG.alert_low_battery_threshold_pct, 50], "color": "rgba(255, 176, 32, 0.16)"},
                {"range": [50, 100], "color": "rgba(32, 217, 154, 0.10)"},
            ],
            CONFIG.alert_low_battery_threshold_pct,
        ),
        (
            g2,
            "Altitude (m)",
            alt,
            100.0,
            accent,
            " m",
            [
                {"range": [0, CONFIG.alert_abnormal_altitude_max_m], "color": "rgba(0, 212, 255, 0.08)"},
                {"range": [CONFIG.alert_abnormal_altitude_max_m, 100], "color": "rgba(255, 176, 32, 0.20)"},
            ],
            CONFIG.alert_abnormal_altitude_max_m,
        ),
        (
            g3,
            "Speed (m/s)",
            spd,
            20.0,
            "#258BFF",
            " m/s",
            [
                {"range": [0, CONFIG.alert_abnormal_speed_max_mps], "color": "rgba(37, 139, 255, 0.08)"},
                {"range": [CONFIG.alert_abnormal_speed_max_mps, 20], "color": "rgba(255, 64, 87, 0.20)"},
            ],
            CONFIG.alert_abnormal_speed_max_mps,
        ),
    ]
    for col, title, val, max_val, bar_col, suffix, steps, thresh_val in specs:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=val,
                number={"suffix": suffix, "font": {"size": 17, "color": "#F4F7FC"}},
                title={"text": title, "font": {"size": 11, "color": "#91A1B8"}},
                gauge={
                    "axis": {"range": [0, max_val], "tickwidth": 1, "tickcolor": "#39557A", "tickfont": {"size": 9}},
                    "bar": {"color": bar_col, "thickness": 0.68},
                    "bgcolor": "#070B14",
                    "borderwidth": 1,
                    "bordercolor": "#263A54",
                    "steps": steps,
                    "threshold": {
                        "line": {"color": "#F4F7FC", "width": 2},
                        "thickness": 0.75,
                        "value": thresh_val,
                    },
                },
            )
        )
        fig.update_layout(
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            font={"color": "#F4F7FC"},
            height=160,
            margin={"l": 16, "r": 16, "t": 30, "b": 8},
        )
        col.plotly_chart(fig, width="stretch")


def _render_telemetry_line_charts(records: list[dict[str, Any]]) -> None:
    """Render Altitude/Speed and Battery time-series charts from simulated SQLite records."""
    if not records:
        return
    by_drone: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in reversed(records):
        by_drone[str(rec["drone_id"])].append(rec)

    palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF")
    c_left, c_right = st.columns(2)

    with c_left:
        fig_kin = go.Figure()
        for idx, (drone_id, rows) in enumerate(sorted(by_drone.items())):
            color = palette[idx % len(palette)]
            xs = [str(r["timestamp"]) for r in rows]
            fig_kin.add_trace(
                go.Scatter(
                    x=xs,
                    y=[float(r["altitude_m"]) for r in rows],
                    mode="lines+markers",
                    name=f"{drone_id} Alt (m)",
                    line={"color": color, "width": 2.2},
                    marker={"size": 5},
                )
            )
            fig_kin.add_trace(
                go.Scatter(
                    x=xs,
                    y=[float(r["speed_mps"]) for r in rows],
                    mode="lines",
                    name=f"{drone_id} Spd (m/s)",
                    line={"color": color, "width": 1.6, "dash": "dot"},
                )
            )
        fig_kin.update_layout(
            title={"text": "ALTITUDE & SPEED TELEMETRY (SIMULATED)", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            plot_bgcolor="#070B14",
            font={"color": "#F4F7FC", "size": 11},
            xaxis={"gridcolor": "#16243A", "tickfont": {"size": 9.5}},
            yaxis={"gridcolor": "#16243A"},
            legend={"orientation": "h", "y": 1.15, "font": {"size": 10}},
            height=265,
            margin={"l": 40, "r": 12, "t": 44, "b": 34},
        )
        st.plotly_chart(fig_kin, width="stretch")

    with c_right:
        fig_bat = go.Figure()
        for idx, (drone_id, rows) in enumerate(sorted(by_drone.items())):
            color = palette[idx % len(palette)]
            fig_bat.add_trace(
                go.Scatter(
                    x=[str(r["timestamp"]) for r in rows],
                    y=[float(r["battery_percent"]) for r in rows],
                    mode="lines+markers",
                    name=f"{drone_id} Battery",
                    line={"color": color, "width": 2.5},
                    marker={"size": 5},
                    fill="tozeroy",
                    fillcolor="rgba(0, 212, 255, 0.06)" if idx == 0 else "rgba(32, 217, 154, 0.06)",
                )
            )
        fig_bat.update_layout(
            title={"text": "BATTERY DISCHARGE CURVE (SIMULATED)", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            plot_bgcolor="#070B14",
            font={"color": "#F4F7FC", "size": 11},
            xaxis={"gridcolor": "#16243A", "tickfont": {"size": 9.5}},
            yaxis={"gridcolor": "#16243A", "range": [0, 105], "ticksuffix": "%"},
            legend={"orientation": "h", "y": 1.15, "font": {"size": 10}},
            height=265,
            margin={"l": 42, "r": 12, "t": 44, "b": 34},
        )
        st.plotly_chart(fig_bat, width="stretch")


def _render_frame_confidence_chart(frame_dets: list[dict[str, Any]]) -> None:
    """Render horizontal confidence bars for detections in the active video frame."""
    if not frame_dets:
        st.caption("No detections on current frame.")
        return
    labels = [f"{d['class_name']} #{i+1}" for i, d in enumerate(frame_dets[:10])]
    scores = [round(float(d["confidence"]) * 100.0, 1) for d in frame_dets[:10]]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=labels,
            orientation="h",
            marker_color="#20D99A",
            text=[f"{s:.1f}%" for s in scores],
            textposition="auto",
        )
    )
    fig.update_layout(
        title={"text": "ACTIVE FRAME CONFIDENCE", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"range": [0, 105], "gridcolor": "#16243A", "ticksuffix": "%"},
        yaxis={"autorange": "reversed"},
        height=205,
        margin={"l": 85, "r": 12, "t": 34, "b": 22},
    )
    st.plotly_chart(fig, width="stretch")


def _render_video_detection_timeline(
    detections: list[dict[str, Any]],
    frames: list[dict[str, Any]],
    active_timestamp_sec: float | None = None,
) -> None:
    """Render per-frame detection count across video timestamps, highlighting active frame."""
    if not frames:
        return
    counts_by_frame: dict[str, int] = defaultdict(int)
    for det in detections:
        counts_by_frame[str(det["frame_id"])] += 1

    ts = [float(f["timestamp_sec"]) for f in frames]
    counts = [counts_by_frame.get(str(f["frame_id"]), 0) for f in frames]
    bar_colors = [
        "#FFB020" if (active_timestamp_sec is not None and abs(t - active_timestamp_sec) < 0.01) else "#00D4FF"
        for t in ts
    ]

    fig = go.Figure(
        go.Bar(
            x=ts,
            y=counts,
            marker_color=bar_colors,
            hovertemplate="t = %{x:.2f}s<br>Detections: %{y}<extra></extra>",
        )
    )
    if active_timestamp_sec is not None:
        fig.add_vline(
            x=active_timestamp_sec,
            line_width=2,
            line_dash="dash",
            line_color="#FFB020",
        )
    fig.update_layout(
        title={"text": "FRAME-PROCESSING DETECTION TIMELINE", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        hoverlabel={"bgcolor": "#0B1220", "bordercolor": "#00D4FF", "font": {"color": "#F4F7FC", "size": 12}},
        xaxis={"title": "Video Timestamp (sec)", "gridcolor": "#16243A"},
        yaxis={"title": "Detections", "gridcolor": "#16243A"},
        height=245,
        margin={"l": 44, "r": 12, "t": 36, "b": 38},
    )
    st.plotly_chart(fig, width="stretch")


def _render_confidence_histogram(detections: list[dict[str, Any]]) -> None:
    """Render distribution histogram of YOLO detection confidence scores."""
    if not detections:
        return
    confs = [float(d["confidence"]) * 100.0 for d in detections]
    fig = go.Figure(
        go.Histogram(
            x=confs,
            nbinsx=12,
            marker_color="#258BFF",
            marker_line={"color": "#070B14", "width": 1},
        )
    )
    fig.update_layout(
        title={"text": "DETECTION CONFIDENCE DISTRIBUTION", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"title": "Confidence (%)", "gridcolor": "#16243A", "range": [0, 100]},
        yaxis={"title": "Count", "gridcolor": "#16243A"},
        height=245,
        margin={"l": 44, "r": 12, "t": 36, "b": 38},
    )
    st.plotly_chart(fig, width="stretch")


def _render_search_results_timeline(results: list[dict[str, Any]]) -> None:
    """Render visual timeline scatter plot for matching frames in Frame Search."""
    if not results:
        return
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in results:
        by_class[str(r["class_name"])].append(r)

    palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF", "#FF4057")
    fig = go.Figure()
    for idx, (cls_name, items) in enumerate(sorted(by_class.items())):
        fig.add_trace(
            go.Scatter(
                x=[float(i["timestamp_sec"]) for i in items],
                y=[float(i["confidence"]) * 100.0 for i in items],
                mode="markers",
                name=cls_name,
                marker={"size": 10, "color": palette[idx % len(palette)], "line": {"color": "#070B14", "width": 1}},
                text=[f"Frame #{i['frame_number']} ({i['timestamp_sec']:.2f}s)" for i in items],
                hovertemplate="<b>%{text}</b><br>Conf: %{y:.1f}%<extra></extra>",
            )
        )
    fig.update_layout(
        title={"text": "MATCHED FRAMES TIMELINE", "font": {"size": 12.5, "color": "#C7D6EA"}, "x": 0.01},
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"title": "Timestamp (sec)", "gridcolor": "#16243A"},
        yaxis={"title": "Confidence (%)", "range": [0, 105], "gridcolor": "#16243A"},
        legend={"orientation": "h", "y": 1.15, "font": {"size": 10}},
        height=220,
        margin={"l": 44, "r": 12, "t": 38, "b": 34},
    )
    st.plotly_chart(fig, width="stretch")


def _render_alert_charts(alerts: list[dict[str, Any]], summary: dict[str, int]) -> None:
    """Render Severity Donut, Incident Timeline, and Rule/Object Breakdown charts."""
    c_sev, c_time, c_rule = st.columns([1.0, 1.35, 1.15])

    with c_sev:
        fig_sev = go.Figure(
            go.Pie(
                labels=["HIGH", "MEDIUM", "LOW"],
                values=[summary["HIGH"], summary["MEDIUM"], summary["LOW"]],
                hole=0.62,
                marker={"colors": ["#FF4057", "#FFB020", "#00D4FF"], "line": {"color": "#070B14", "width": 2}},
                textinfo="value",
                textfont={"size": 12, "color": "#F4F7FC"},
            )
        )
        fig_sev.update_layout(
            title={"text": "SEVERITY DISTRIBUTION", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.02},
            annotations=[
                {"text": f"<b>{summary['total']}</b>", "x": 0.5, "y": 0.5, "font": {"size": 18, "color": "#F4F7FC"}, "showarrow": False}
            ],
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            font={"color": "#F4F7FC", "size": 11},
            legend={"orientation": "h", "y": -0.05, "font": {"size": 10}},
            height=240,
            margin={"l": 8, "r": 8, "t": 36, "b": 28},
        )
        st.plotly_chart(fig_sev, width="stretch")

    with c_time:
        fig_inc = go.Figure()
        sev_map = {"HIGH": (3, "#FF4057"), "MEDIUM": (2, "#FFB020"), "LOW": (1, "#00D4FF")}
        for sev_name, (y_val, col) in sev_map.items():
            sub = [a for a in alerts if str(a["severity"]).upper() == sev_name]
            if sub:
                fig_inc.add_trace(
                    go.Scatter(
                        x=[str(a["event_timestamp"]) for a in sub],
                        y=[y_val] * len(sub),
                        mode="markers",
                        name=sev_name,
                        marker={"size": 11, "color": col, "line": {"color": "#070B14", "width": 1.2}},
                        text=[f"{a['rule_name']}: {a['reason']}" for a in sub],
                        hovertemplate="<b>%{x}</b><br>%{text}<extra></extra>",
                    )
                )
        fig_inc.update_layout(
            title={"text": "INCIDENT TIMELINE", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.01},
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            plot_bgcolor="#070B14",
            font={"color": "#F4F7FC", "size": 11},
            xaxis={"gridcolor": "#16243A", "tickfont": {"size": 9.5}},
            yaxis={"gridcolor": "#16243A", "tickvals": [1, 2, 3], "ticktext": ["LOW", "MED", "HIGH"], "range": [0.5, 3.5]},
            legend={"orientation": "h", "y": 1.15, "font": {"size": 10}},
            height=240,
            margin={"l": 46, "r": 10, "t": 38, "b": 32},
        )
        st.plotly_chart(fig_inc, width="stretch")

    with c_rule:
        rule_counts: dict[str, int] = defaultdict(int)
        for a in alerts:
            rule_counts[str(a["rule_name"])] += 1
        sorted_rules = sorted(rule_counts.items(), key=lambda kv: kv[1], reverse=True)
        fig_rule = go.Figure(
            go.Bar(
                x=[v for _, v in sorted_rules],
                y=[k for k, _ in sorted_rules],
                orientation="h",
                marker_color="#00D4FF",
                text=[v for _, v in sorted_rules],
                textposition="auto",
            )
        )
        fig_rule.update_layout(
            title={"text": "INCIDENT BREAKDOWN BY RULE", "font": {"size": 12, "color": "#C7D6EA"}, "x": 0.01},
            paper_bgcolor="rgba(11, 18, 32, 0.0)",
            plot_bgcolor="#070B14",
            font={"color": "#F4F7FC", "size": 11},
            xaxis={"gridcolor": "#16243A"},
            yaxis={"autorange": "reversed", "tickfont": {"size": 10}},
            height=240,
            margin={"l": 125, "r": 12, "t": 36, "b": 28},
        )
        st.plotly_chart(fig_rule, width="stretch")


def _render_caption_coverage_bar(captioned_count: int, total_count: int) -> None:
    """Render a compact graphical progress bar for BLIP caption coverage."""
    remaining = max(0, total_count - captioned_count)
    pct = (captioned_count / total_count * 100.0) if total_count > 0 else 0.0
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=[captioned_count],
            y=["Coverage"],
            name=f"Captioned ({captioned_count})",
            orientation="h",
            marker_color="#20D99A",
            text=[f"{pct:.0f}% Captioned"],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            x=[remaining],
            y=["Coverage"],
            name=f"Remaining ({remaining})",
            orientation="h",
            marker_color="#1C2B42",
        )
    )
    fig.update_layout(
        barmode="stack",
        paper_bgcolor="rgba(11, 18, 32, 0.0)",
        plot_bgcolor="rgba(11, 18, 32, 0.0)",
        font={"color": "#F4F7FC", "size": 11},
        xaxis={"visible": False, "range": [0, max(1, total_count)]},
        yaxis={"visible": False},
        showlegend=True,
        legend={"orientation": "h", "y": 1.3, "x": 0, "font": {"size": 10}},
        height=75,
        margin={"l": 4, "r": 4, "t": 26, "b": 4},
    )
    st.plotly_chart(fig, width="stretch")


def _render_command_overview_page() -> None:
    """Render top KPIs, 3-column tactical overview, and 3 aligned bottom panels."""
    try:
        initialize_database(CONFIG.db_path)
        if get_telemetry_count(db_path=CONFIG.db_path) == 0:
            initial_records = _get_simulator().generate_batch(steps=5)
            insert_telemetry_records(initial_records, db_path=CONFIG.db_path)

        latest_statuses = get_latest_status_per_drone(db_path=CONFIG.db_path)
        videos = list_video_records(limit=100, db_path=CONFIG.db_path)
        alert_summary = get_alert_summary(db_path=CONFIG.db_path)
        recent_alerts = get_alerts(limit=5, db_path=CONFIG.db_path)

        total_frames = sum(int(v.get("extracted_frame_count") or 0) for v in videos)
        total_detections = sum(
            get_detection_count_by_video(v["video_id"], db_path=CONFIG.db_path)
            for v in videos
        )
    except DatabaseError as exc:
        st.error(f"Failed to load command overview: {exc}")
        return

    active_drones = sum(
        1
        for d in latest_statuses
        if str(d.get("flight_status", "")).upper() in {"PATROLLING", "HOVERING", "RETURNING"}
    )

    # Top Operational Metrics Row
    k1, k2, k3, k4, k5 = st.columns(5)
    _render_kpi_card(
        k1,
        "Active Aircraft",
        f"{active_drones}/{len(latest_statuses)}",
        "SIMULATED PATROL FLEET",
        accent_color="#00D4FF",
        value_color="#00D4FF",
    )
    _render_kpi_card(
        k2,
        "Total Video Frames",
        f"{total_frames:,}",
        f"{len(videos)} PROCESSED VIDEO(S)",
        accent_color="#258BFF",
        value_color="#F4F7FC",
    )
    _render_kpi_card(
        k3,
        "Detected Objects",
        f"{total_detections:,}",
        "YOLOV8 INDEXED DETECTIONS",
        accent_color="#00D4FF",
        value_color="#00D4FF",
    )
    high_count = int(alert_summary["HIGH"])
    _render_kpi_card(
        k4,
        "Critical Alerts (HIGH)",
        high_count,
        f"{alert_summary['total']} TOTAL ALERTS LOGGED",
        accent_color="#FF4057" if high_count else "#20D99A",
        value_color="#FF5C70" if high_count else "#20D99A",
    )
    _render_kpi_card(
        k5,
        "System Health",
        "ONLINE",
        "SQLITE + PIPELINE READY",
        accent_color="#20D99A",
        value_color="#20D99A",
    )

    # 3-Column Tactical Layout
    left_col, center_col, right_col = st.columns([1.02, 2.52, 1.02])

    with left_col:
        st.markdown(f'<p class="section-hdr">Live Fleet Status ({len(latest_statuses)})</p>', unsafe_allow_html=True)
        _render_drone_status_cards(latest_statuses, vertical=True)
        with st.container(border=True):
            _render_radar_plot(latest_statuses)

    with center_col:
        with st.container(border=True):
            _render_operational_map(latest_statuses)
            st.caption(
                "Simulated GPS trails (SQLite) · Restricted/Caution zones are demo overlays."
            )

    with right_col:
        st.markdown(
            f'<p class="section-hdr">Security Alerts ({alert_summary["total"]})</p>',
            unsafe_allow_html=True,
        )
        s1, s2, s3 = st.columns(3)
        s1.markdown(
            f'<div class="sev-box sev-high"><div style="font-size:11px;color:#FF4057;font-weight:700;">HIGH</div>'
            f'<div style="font-size:20px;font-weight:800;color:#F4F7FC;">{alert_summary["HIGH"]}</div></div>',
            unsafe_allow_html=True,
        )
        s2.markdown(
            f'<div class="sev-box sev-med"><div style="font-size:11px;color:#FFB020;font-weight:700;">MEDIUM</div>'
            f'<div style="font-size:20px;font-weight:800;color:#F4F7FC;">{alert_summary["MEDIUM"]}</div></div>',
            unsafe_allow_html=True,
        )
        s3.markdown(
            f'<div class="sev-box sev-low"><div style="font-size:11px;color:#00D4FF;font-weight:700;">LOW</div>'
            f'<div style="font-size:20px;font-weight:800;color:#F4F7FC;">{alert_summary["LOW"]}</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("")

        if not recent_alerts:
            st.info("No security alerts stored yet.")
        else:
            for alert in recent_alerts[:3]:
                sev = str(alert["severity"]).upper()
                css_cls = (
                    "alert-high"
                    if sev == "HIGH"
                    else ("alert-medium" if sev == "MEDIUM" else "alert-low")
                )
                badge_cls = "badge-high" if sev == "HIGH" else ("badge-med" if sev == "MEDIUM" else "badge-low")
                raw_frame_id = str(alert.get("frame_id") or "")
                short_frame = (
                    f"...{raw_frame_id[-12:]}" if len(raw_frame_id) > 16 else raw_frame_id
                )
                ref = (
                    f"Drone {alert['drone_id']} (Sim)"
                    if alert["source_type"] == "TELEMETRY"
                    else f"Frame {short_frame}"
                )
                st.markdown(
                    f'<div class="alert-card {css_cls}">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:6px;margin-bottom:4px;">'
                    f'<span class="badge {badge_cls}">{sev}</span>'
                    f"<span style='font-size:11.5px;color:#91A1B8;'>{alert['event_timestamp']}</span>"
                    f"</div>"
                    f"<div style='font-size:13px;font-weight:700;color:#F4F7FC;margin-bottom:2px;'>{alert['rule_name']}</div>"
                    f"<div style='font-size:12px;color:#C7D6EA;line-height:1.3;margin-bottom:3px;'>{alert['reason']}</div>"
                    f"<div style='font-size:11px;color:#91A1B8;'>{ref}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )
                preview_raw = alert.get("frame_annotated_path") or alert.get("frame_image_path")
                if raw_frame_id:
                    with st.expander("View Related Frame"):
                        st.caption(f"Frame ID: `{raw_frame_id}`")
                        if preview_raw and Path(preview_raw).exists():
                            st.image(str(preview_raw), width="stretch")
                        else:
                            st.caption("No frame preview image on disk.")

        with st.container(border=True):
            st.markdown('<p class="section-hdr">Pipeline Status</p>', unsafe_allow_html=True)
            yolo_loaded = "detection_service" in st.session_state and st.session_state["detection_service"].is_loaded
            blip_loaded = "captioning_service" in st.session_state and st.session_state["captioning_service"].is_loaded
            ai_ready = bool(os.getenv("OPENAI_API_KEY"))
            st.caption(
                f"SQLite 🟢 · YOLO {'🟢' if yolo_loaded else '🟡'} · "
                f"BLIP {'🟢' if blip_loaded else '🟡'} · AI {'🟢' if ai_ready else '🟠'}"
            )
            if st.button("Open Security Alerts →", key="overview_goto_alerts", width="stretch"):
                st.session_state["active_page"] = "Security Alerts"
                st.rerun()

    # Visual Bottom Row: Incident Timeline + Battery & Object Analytics
    bot_left, bot_right = st.columns([1.45, 1.55])
    with bot_left:
        with st.container(border=True):
            _render_incident_activity_timeline(recent_alerts, videos, latest_statuses)

    with bot_right:
        with st.container(border=True):
            b_sub, d_sub = st.columns([1.1, 1.0])
            with b_sub:
                _render_battery_horizontal_chart(latest_statuses)
            with d_sub:
                if videos:
                    class_sum = get_detection_summary_by_video(videos[0]["video_id"], db_path=CONFIG.db_path)
                    _render_detection_donut(class_sum, title="LATEST VIDEO DETECTIONS", height=205)
                else:
                    st.caption("No processed videos yet.")


def _render_recent_telemetry_records(records: list[dict[str, Any]]) -> None:
    """Render recent simulated telemetry records without using pandas."""
    if not records:
        st.info("No simulated telemetry records match the selected filter.")
        return

    header = (
        "| Drone ID (Simulated) | Timestamp | GPS Coordinates | Altitude | Speed | Battery | Heading | Flight Status |\n"
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | :--- |"
    )
    rows = [
        (
            f"| `{row['drone_id']}` "
            f"| `{row['timestamp']}` "
            f"| `{row['latitude']:.6f}, {row['longitude']:.6f}` "
            f"| {row['altitude_m']:.2f} m "
            f"| {row['speed_mps']:.2f} m/s "
            f"| {row['battery_percent']:.1f}% "
            f"| {row['heading_degrees']:.1f}° "
            f"| `{row['flight_status']}` |"
        )
        for row in records
    ]

    with st.container(border=True):
        st.markdown("\n".join([header, *rows]))

    with st.expander("Raw Simulated Telemetry Records (JSON)"):
        st.json(records)


def _render_telemetry_section() -> None:
    """Render Fleet Monitoring console with drone gauges, filters, and telemetry log."""
    st.markdown(
        '<div class="sim-banner"><strong>Simulated Telemetry Notice:</strong> '
        "All drone coordinates, speeds, battery readings, and flight statuses shown here "
        "are synthetically generated for simulation and testing. No live UAV hardware is connected.</div>",
        unsafe_allow_html=True,
    )

    try:
        initialize_database(CONFIG.db_path)
        if get_telemetry_count(db_path=CONFIG.db_path) == 0:
            initial_records = _get_simulator().generate_batch(steps=5)
            insert_telemetry_records(initial_records, db_path=CONFIG.db_path)
    except (DatabaseError, ValueError) as exc:
        st.error(f"Telemetry database error: {exc}")
        return

    ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([2, 2, 1, 1.5])
    with ctrl_col1:
        if st.button("Simulate Next 5 Patrol Steps", type="primary", width="stretch"):
            try:
                batch = _get_simulator().generate_batch(steps=5)
                inserted = insert_telemetry_records(batch, db_path=CONFIG.db_path)
                st.toast(f"Inserted {inserted} simulated telemetry records.")
            except (DatabaseError, ValueError) as exc:
                st.error(f"Failed to simulate telemetry: {exc}")

    db_manager = DatabaseManager(CONFIG.db_path)
    try:
        available_drones = db_manager.list_drone_ids()
        total_records = db_manager.get_count()
        latest_statuses = get_latest_status_per_drone(db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Unable to read simulated telemetry: {exc}")
        return

    with ctrl_col2:
        filter_options = ["All Simulated Drones", *available_drones]
        selected_drone = st.selectbox("Filter by Drone ID", options=filter_options)
    with ctrl_col3:
        record_limit = st.selectbox("Rows", options=[10, 25, 50, 100], index=1)
    with ctrl_col4:
        st.markdown("")
        st.caption(f"Stored Records: **{total_records}**")

    if latest_statuses:
        drone_palette = ("#00D4FF", "#20D99A", "#FFB020", "#258BFF")
        gauge_cols = st.columns(len(latest_statuses))
        for idx, (col, status) in enumerate(zip(gauge_cols, latest_statuses)):
            accent = drone_palette[idx % len(drone_palette)]
            flight_status = str(status.get("flight_status", "PATROLLING")).upper()
            status_color = "#20D99A" if flight_status == "PATROLLING" else ("#00D4FF" if flight_status == "HOVERING" else "#FFB020")
            sig_html = _render_signal_bars(float(status["battery_percent"]), flight_status, accent)
            with col:
                with st.container(border=True):
                    st.markdown(
                        f'<div class="drone-header-row" style="border-left:3px solid {accent};padding-left:8px;">'
                        f'<span class="drone-callsign" style="color:{accent};">✈ {status["drone_id"]}</span>'
                        f'<span style="display:flex;align-items:center;gap:8px;">{sig_html}'
                        f'<span class="badge" style="color:{status_color};border:1px solid {status_color};">'
                        f"{flight_status}</span></span>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    _render_drone_gauges_row(status, accent)
                    st.caption(
                        f"GPS `{status['latitude']:.5f}, {status['longitude']:.5f}` · "
                        f"Hdg `{status['heading_degrees']:.0f}°` · `{status['timestamp']}`"
                    )

    try:
        if selected_drone == "All Simulated Drones":
            records = get_recent_telemetry(limit=int(record_limit), db_path=CONFIG.db_path)
        else:
            records = get_telemetry_by_drone(
                drone_id=selected_drone,
                limit=int(record_limit),
                db_path=CONFIG.db_path,
            )
    except (DatabaseError, ValueError) as exc:
        st.error(f"Failed to query telemetry records: {exc}")
        return

    with st.container(border=True):
        _render_telemetry_line_charts(records)

    with st.expander("Telemetry History & Flight Log Table"):
        _render_recent_telemetry_records(records)

    with st.expander("Simulation Assumptions"):
        for assumption in SIMULATION_ASSUMPTIONS:
            st.markdown(f"- {assumption}")


def _process_uploaded_video(
    filename: str,
    file_bytes: bytes,
    sample_interval_sec: float,
    confidence_threshold: float,
) -> str | None:
    """Save an uploaded video, extract frames iteratively, run YOLO, and persist results."""
    progress_bar = st.progress(0.0, text="Validating and saving uploaded video...")
    status_text = st.empty()
    video_id: str | None = None

    try:
        initialize_database(CONFIG.db_path)
        video_id, saved_path = save_uploaded_video(filename=filename, data=file_bytes)
        metadata = inspect_video(
            video_path=saved_path,
            sample_interval_sec=sample_interval_sec,
            video_id=video_id,
        )
        insert_video_record(
            metadata,
            extracted_frame_count=0,
            status="PROCESSING",
            db_path=CONFIG.db_path,
        )

        frame_step = max(1, int(round(metadata.fps * sample_interval_sec)))
        estimated_samples = max(1, math.ceil(metadata.total_frames / frame_step))
        detection_service = _get_detection_service(confidence_threshold)

        processed_frames = 0
        total_detections = 0
        extracted_frame_dicts: list[dict[str, Any]] = []

        for frame in iter_extracted_frames(
            video_path=metadata.file_path,
            video_id=metadata.video_id,
            sample_interval_sec=sample_interval_sec,
        ):
            status_text.caption(
                f"Processing frame #{frame.frame_number} ({frame.timestamp_sec:.2f}s)..."
            )
            insert_frame_records([frame], db_path=CONFIG.db_path)
            extracted_frame_dicts.append(frame.to_dict())

            result = detection_service.detect_frame(
                image_path=frame.image_path,
                frame_id=frame.frame_id,
                video_id=frame.video_id,
                confidence_threshold=confidence_threshold,
            )
            update_frame_annotation(
                frame_id=frame.frame_id,
                annotated_path=result.annotated_path,
                db_path=CONFIG.db_path,
            )
            if result.detections:
                total_detections += insert_detection_records(
                    result.detections, db_path=CONFIG.db_path
                )

            processed_frames += 1
            progress_bar.progress(
                min(1.0, processed_frames / estimated_samples),
                text=f"Processed {processed_frames} frame(s) | Detections so far: {total_detections}",
            )

        update_video_status(
            video_id=metadata.video_id,
            status="PROCESSED",
            extracted_frame_count=processed_frames,
            db_path=CONFIG.db_path,
        )
        auto_queued = _get_caption_worker().enqueue_frames(
            metadata.video_id, extracted_frame_dicts, regenerate=False
        )
        progress_bar.progress(1.0, text="Video processing complete.")
        status_text.success(
            f"Processed '{metadata.filename}': {processed_frames} frame(s) extracted, "
            f"{total_detections} object detection(s) recorded, "
            f"{auto_queued} frame(s) queued for automatic BLIP captioning."
        )
        return metadata.video_id

    except (VideoProcessingError, DetectionServiceError, DatabaseError, ValueError) as exc:
        if video_id is not None:
            try:
                if get_video_record(video_id, db_path=CONFIG.db_path) is not None:
                    update_video_status(
                        video_id=video_id, status="FAILED", db_path=CONFIG.db_path
                    )
            except DatabaseError:
                pass
        progress_bar.empty()
        status_text.empty()
        st.error(f"Video analysis failed: {exc}")
        return None


def _render_detection_table(
    detections: list[dict[str, Any]],
    total_count: int | None = None,
) -> None:
    """Render detection records in a readable Markdown table without pandas."""
    if not detections:
        st.info("No target objects detected in this video.")
        return

    resolved_total = total_count if total_count is not None else len(detections)
    if len(detections) < resolved_total:
        st.caption(
            f"Showing first **{len(detections)}** of **{resolved_total}** stored "
            "detections (ordered by frame number)."
        )
    else:
        st.caption(f"Showing all **{resolved_total}** stored detections.")

    header = (
        "| Frame # | Timestamp | Class | Confidence | Bounding Box (x1, y1, x2, y2) | Model |\n"
        "| ---: | ---: | :--- | ---: | :--- | :--- |"
    )
    rows = [
        (
            f"| {det['frame_number']} "
            f"| {det['timestamp_sec']:.2f}s "
            f"| `{det['class_name']}` "
            f"| {det['confidence']:.2%} "
            f"| `({det['bbox_x1']:.1f}, {det['bbox_y1']:.1f}, {det['bbox_x2']:.1f}, {det['bbox_y2']:.1f})` "
            f"| `{det['model_name']}` |"
        )
        for det in detections
    ]
    with st.container(border=True):
        st.markdown("\n".join([header, *rows]))


def _render_class_distribution_chart(class_summary: dict[str, int]) -> None:
    """Render an object-class distribution bar chart using Plotly without pandas."""
    if not class_summary:
        return

    fig = go.Figure(
        data=[
            go.Bar(
                x=list(class_summary.values()),
                y=list(class_summary.keys()),
                orientation="h",
                marker_color="#00D4FF",
                text=list(class_summary.values()),
                textposition="auto",
            )
        ]
    )
    fig.update_layout(
        title="Object Distribution",
        paper_bgcolor="#101B2D",
        plot_bgcolor="#070B14",
        font={"color": "#F4F7FC", "size": 12},
        xaxis={"title": "Count", "gridcolor": "#1C2B42"},
        yaxis={"title": "", "autorange": "reversed", "gridcolor": "#1C2B42"},
        height=290,
        margin={"l": 80, "r": 20, "t": 42, "b": 38},
    )
    st.plotly_chart(fig, width="stretch")


def _render_video_analysis_section() -> None:
    """Render Live Video Intelligence surveillance wall."""
    st.caption(
        "Uploaded patrol footage & indexed frame playback (no live camera stream). "
        "Compare original extracted frames side-by-side with YOLOv8 bounding boxes."
    )

    uploaded_file = st.file_uploader(
        "Upload Patrol Video (MP4, AVI, MOV)",
        type=["mp4", "avi", "mov"],
    )

    opt_col1, opt_col2, opt_col3 = st.columns([2, 2, 2])
    with opt_col1:
        sample_interval_sec = st.number_input(
            "Frame Sample Interval (sec)",
            min_value=0.25,
            max_value=30.0,
            value=float(CONFIG.frame_sample_interval_sec),
            step=0.25,
        )
    with opt_col2:
        confidence_threshold = st.slider(
            "YOLO Confidence Threshold",
            min_value=0.10,
            max_value=0.95,
            value=float(CONFIG.yolo_confidence_threshold),
            step=0.05,
        )
    with opt_col3:
        st.markdown("")
        st.markdown("")
        process_clicked = st.button(
            "Process Uploaded Video",
            type="primary",
            disabled=uploaded_file is None,
            width="stretch",
        )

    if process_clicked and uploaded_file is not None:
        processed_id = _process_uploaded_video(
            filename=uploaded_file.name,
            file_bytes=uploaded_file.getvalue(),
            sample_interval_sec=float(sample_interval_sec),
            confidence_threshold=float(confidence_threshold),
        )
        if processed_id is not None:
            st.session_state["selected_video_id"] = processed_id

    try:
        initialize_database(CONFIG.db_path)
        videos = list_video_records(limit=20, db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Unable to read processed videos: {exc}")
        return

    if not videos:
        st.info("No videos processed yet. Upload a video and click 'Process Uploaded Video'.")
        return

    video_labels = {
        v["video_id"]: f"{v['filename']} ({v['video_id']}) — {v['status']}"
        for v in videos
    }
    video_ids = [v["video_id"] for v in videos]
    default_id = st.session_state.get("selected_video_id")
    default_index = video_ids.index(default_id) if default_id in video_ids else 0

    selected_video_id = st.selectbox(
        "Inspect Processed Video",
        options=video_ids,
        index=default_index,
        format_func=lambda vid: video_labels.get(vid, vid),
    )
    st.session_state["selected_video_id"] = selected_video_id
    selected_video = next((v for v in videos if v["video_id"] == selected_video_id), None)
    if selected_video is None:
        return

    try:
        frames = get_frames_by_video(selected_video_id, limit=200, db_path=CONFIG.db_path)
        total_detections_count = get_detection_count_by_video(
            selected_video_id, db_path=CONFIG.db_path
        )
        detections = get_detections_by_video(
            selected_video_id, limit=500, db_path=CONFIG.db_path
        )
        class_summary = get_detection_summary_by_video(
            selected_video_id, db_path=CONFIG.db_path
        )
        video_alerts = get_alerts(video_id=selected_video_id, limit=5, db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Failed to load video analysis results: {exc}")
        return

    stat1, stat2, stat3, stat4, stat5 = st.columns(5)
    _render_kpi_card(stat1, "Status", selected_video["status"], "PIPELINE STATE", accent_color="#20D99A", value_color="#20D99A")
    _render_kpi_card(stat2, "Extracted Frames", int(selected_video["extracted_frame_count"]), "INDEXED IN SQLITE", accent_color="#258BFF")
    _render_kpi_card(stat3, "Total Detections", total_detections_count, "YOLOV8 OBJECTS", accent_color="#00D4FF", value_color="#00D4FF")
    _render_kpi_card(stat4, "Duration", f"{selected_video['duration_sec']:.2f} s", "FOOTAGE LENGTH", accent_color="#00D4FF")
    _render_kpi_card(stat5, "Video FPS", f"{selected_video['fps']:.2f}", "FRAME RATE", accent_color="#258BFF")

    feed_col, sum_col = st.columns([2.0, 1.05])
    active_dets: list[dict[str, Any]] = []
    active_ts_sec: float | None = None
    with feed_col:
        with st.container(border=True):
            st.markdown('<p class="section-hdr">Surveillance Frame Preview & Bounding Boxes</p>', unsafe_allow_html=True)
            if frames:
                idx_key = f"vid_preview_idx_{selected_video_id}"
                if idx_key not in st.session_state:
                    st.session_state[idx_key] = 0

                b_prev, b_slide, b_next = st.columns([0.9, 4.2, 0.9])
                with b_prev:
                    if st.button("◀ Prev", key=f"prev_frame_{selected_video_id}", width="stretch"):
                        st.session_state[idx_key] = max(0, int(st.session_state[idx_key]) - 1)
                with b_next:
                    if st.button("Next ▶", key=f"next_frame_{selected_video_id}", width="stretch"):
                        st.session_state[idx_key] = min(len(frames) - 1, int(st.session_state[idx_key]) + 1)
                with b_slide:
                    preview_idx = st.slider(
                        "Timeline Frame Index",
                        min_value=0,
                        max_value=len(frames) - 1,
                        key=idx_key,
                        label_visibility="collapsed",
                    )

                active_frame = frames[int(preview_idx)]
                active_ts_sec = float(active_frame["timestamp_sec"])
                active_dets = get_detections_by_frame(active_frame["frame_id"], db_path=CONFIG.db_path)
                c_ann, c_orig = st.columns([1.25, 1.0])
                with c_ann:
                    ann_p = active_frame.get("annotated_path")
                    if ann_p and Path(ann_p).exists():
                        st.image(str(ann_p), caption="YOLOv8 Annotated Feed", width="stretch")
                with c_orig:
                    if Path(active_frame["image_path"]).exists():
                        st.image(str(active_frame["image_path"]), caption="Original Extracted Frame", width="stretch")

                badges = (
                    " · ".join(f"`{d['class_name']}` {d['confidence']:.0%}" for d in active_dets)
                    if active_dets
                    else "None"
                )
                st.caption(
                    f"Frame #{active_frame['frame_number']} (`{active_frame['timestamp_sec']:.2f}s`) · "
                    f"Objects ({len(active_dets)}): {badges}"
                )
            else:
                st.info("No extracted frames found for this video.")

    with sum_col:
        with st.container(border=True):
            if class_summary:
                _render_detection_donut(class_summary, title="OBJECT TYPES", height=220)
            else:
                st.info("No target objects detected.")

        with st.container(border=True):
            _render_frame_confidence_chart(active_dets)

        with st.container(border=True):
            st.markdown('<p class="section-hdr">Video Alerts</p>', unsafe_allow_html=True)
            if not video_alerts:
                st.caption("No alerts recorded for this video.")
            else:
                for va in video_alerts[:3]:
                    sev = str(va["severity"]).upper()
                    b_cls = "badge-high" if sev == "HIGH" else ("badge-med" if sev == "MEDIUM" else "badge-low")
                    st.markdown(
                        f"<span class='badge {b_cls}'>{sev}</span> "
                        f"<span style='font-size:12px;color:#E2ECF8;'>{va['rule_name']}</span> "
                        f"<span style='font-size:11px;color:#91A1B8;'>· {va['event_timestamp']}</span>",
                        unsafe_allow_html=True,
                    )

    t_col1, t_col2 = st.columns(2)
    with t_col1:
        with st.container(border=True):
            _render_video_detection_timeline(detections, frames, active_timestamp_sec=active_ts_sec)
    with t_col2:
        with st.container(border=True):
            _render_confidence_histogram(detections)

    tab_gal, tab_log, tab_bar = st.tabs(
        ["Extracted Frames Gallery", "Detection Log Table", "Class Counts Bar Chart"]
    )
    with tab_gal:
        if frames:
            for idx in range(0, min(len(frames), 20), 2):
                pair = frames[idx : idx + 2]
                gcols = st.columns(2)
                for col, frame in zip(gcols, pair):
                    frame_dets = get_detections_by_frame(frame["frame_id"], db_path=CONFIG.db_path)
                    with col:
                        with st.container(border=True):
                            st.caption(
                                f"**Frame #{frame['frame_number']}** · `{frame['timestamp_sec']:.2f}s` · "
                                f"Detections: **{len(frame_dets)}**"
                            )
                            img_col1, img_col2 = st.columns(2)
                            raw_path = Path(frame["image_path"])
                            with img_col1:
                                if raw_path.exists():
                                    st.image(str(raw_path), caption="Original", width="stretch")
                            ann_raw = frame.get("annotated_path")
                            with img_col2:
                                if ann_raw and Path(ann_raw).exists():
                                    st.image(str(ann_raw), caption="YOLO", width="stretch")
    with tab_log:
        _render_detection_table(detections, total_count=total_detections_count)
    with tab_bar:
        if class_summary:
            _render_class_distribution_chart(class_summary)


def _render_frame_search_page() -> None:
    """Render two-column Frame Search investigation workspace."""
    try:
        initialize_database(CONFIG.db_path)
        videos = list_video_records(limit=20, db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Unable to read processed videos: {exc}")
        return

    if not videos:
        st.info("No videos processed yet. Process a video in Live Video Intelligence first.")
        return

    video_labels = {
        v["video_id"]: f"{v['filename']} ({v['video_id']}) — {v['extracted_frame_count']} frames"
        for v in videos
    }
    video_ids = [v["video_id"] for v in videos]
    default_id = st.session_state.get("selected_video_id")
    default_index = video_ids.index(default_id) if default_id in video_ids else 0

    filter_col, results_col = st.columns([1.15, 2.55])

    with filter_col:
        with st.container(border=True):
            st.markdown('<p class="section-hdr">Search Filters</p>', unsafe_allow_html=True)
            selected_video_id = st.selectbox(
                "Processed Video",
                options=video_ids,
                index=default_index,
                format_func=lambda vid: video_labels.get(vid, vid),
                key="frame_search_video_select",
            )
            st.session_state["selected_video_id"] = selected_video_id

            object_name_input = st.text_input(
                "Object Class (optional)",
                placeholder="e.g., person, car, truck, bicycle",
                key="frame_search_object_name",
            )
            start_time_input = st.number_input(
                "Min Timestamp (sec)",
                min_value=0.0,
                value=None,
                step=0.5,
                placeholder="Unset",
                key="frame_search_start_time",
            )
            end_time_input = st.number_input(
                "Max Timestamp (sec)",
                min_value=0.0,
                value=None,
                step=0.5,
                placeholder="Unset",
                key="frame_search_end_time",
            )

            b1, b2 = st.columns(2)
            with b1:
                search_clicked = st.button(
                    "Search Frames",
                    type="primary",
                    key="search_indexed_frames_btn",
                    width="stretch",
                )
            with b2:
                if st.button("Clear Filters", type="secondary", key="clear_frame_search_btn", width="stretch"):
                    st.session_state.pop("frame_search_state", None)
                    st.rerun()

            st.caption("Quick Object Search:")
            q1, q2, q3 = st.columns(3)
            quick_obj: str | None = None
            if q1.button("person", key="quick_search_person", width="stretch"):
                quick_obj = "person"
            if q2.button("car", key="quick_search_car", width="stretch"):
                quick_obj = "car"
            if q3.button("bicycle", key="quick_search_bicycle", width="stretch"):
                quick_obj = "bicycle"

    if search_clicked or quick_obj is not None:
        cleaned_object = quick_obj if quick_obj is not None else (object_name_input.strip() or None)
        start_val = float(start_time_input) if start_time_input is not None else None
        end_val = float(end_time_input) if end_time_input is not None else None

        if start_val is not None and end_val is not None and start_val > end_val:
            st.session_state.pop("frame_search_state", None)
            with results_col:
                st.error("Minimum timestamp cannot exceed maximum timestamp.")
            return

        try:
            matched_frames = search_frames(
                video_id=selected_video_id,
                object_name=cleaned_object,
                start_time=start_val,
                end_time=end_val,
                limit=100,
                db_path=CONFIG.db_path,
            )
            st.session_state["frame_search_state"] = {
                "video_id": selected_video_id,
                "results": matched_frames,
                "object_name": cleaned_object,
                "start_time": start_val,
                "end_time": end_val,
            }
        except (DatabaseError, ValueError) as exc:
            st.session_state.pop("frame_search_state", None)
            with results_col:
                st.error(f"Invalid search filter or database error: {exc}")
            return

    with results_col:
        search_state = st.session_state.get("frame_search_state")
        if not search_state or search_state.get("video_id") != selected_video_id:
            with st.container(border=True):
                st.markdown("#### Frame Investigation Ready")
                st.markdown(
                    "Use the left filter panel to query indexed frames in SQLite by "
                    "YOLO object class (`person`, `car`, `truck`, `motorcycle`, `bicycle`) "
                    "and optional timestamp range (`start_time` to `end_time`)."
                )
                st.caption("Tip: Click one of the quick-search buttons (`person`, `car`, `bicycle`) on the left to inspect matching frames immediately.")
            return

        results: list[dict[str, Any]] = search_state.get("results", [])
        st.markdown(f"#### Matching Frames Found: {len(results)}")

        if not results:
            st.info(
                "No indexed frames match the specified object name or timestamp range "
                "for this video."
            )
            return

        with st.container(border=True):
            _render_search_results_timeline(results)

        for idx in range(0, len(results), 3):
            trio = results[idx : idx + 3]
            grid_cols = st.columns(3)
            for col, row in zip(grid_cols, trio):
                with col:
                    with st.container(border=True):
                        st.markdown(
                            f"**Frame #{row['frame_number']}** · `{row['timestamp_sec']:.2f}s` "
                            f"&nbsp;<span class='badge badge-sim'>{row['class_name']} {row['confidence']:.0%}</span>",
                            unsafe_allow_html=True,
                        )
                        c_orig, c_ann = st.columns(2)
                        raw_path = Path(row["image_path"])
                        with c_orig:
                            if raw_path.exists():
                                st.image(str(raw_path), caption="Original", width="stretch")
                        ann_raw = row.get("annotated_path")
                        with c_ann:
                            if ann_raw and Path(ann_raw).exists():
                                st.image(str(ann_raw), caption="Annotated", width="stretch")

                        with st.expander("Inspect Frame Details"):
                            st.caption(f"Frame ID: `{row['frame_id']}` | Video ID: `{row['video_id']}`")
                            st.caption(
                                f"BBox: `({row['bbox_x1']:.1f}, {row['bbox_y1']:.1f}, "
                                f"{row['bbox_x2']:.1f}, {row['bbox_y2']:.1f})`"
                            )
                            caps = get_captions_by_frame(row["frame_id"], db_path=CONFIG.db_path)
                            if caps:
                                st.markdown(f"**Stored Caption:** {caps[0]['caption_text']}")
                            else:
                                st.caption("No VLM caption stored for this frame.")


def _evaluate_and_persist_alerts(
    selected_video_id: str | None,
    cooldown_sec: float,
    include_vision: bool,
    include_telemetry: bool,
) -> None:
    """Evaluate stored YOLO detections and simulated telemetry and save new alerts."""
    try:
        initialize_database(CONFIG.db_path)
        frames_with_detections: list[tuple[dict[str, Any], list[dict[str, Any]]]] = []

        if include_vision:
            target_videos = (
                [selected_video_id]
                if selected_video_id
                else [v["video_id"] for v in list_video_records(limit=50, db_path=CONFIG.db_path)]
            )
            for vid in target_videos:
                frames = get_frames_by_video(vid, limit=1000, db_path=CONFIG.db_path)
                dets = get_detections_by_video(vid, limit=10000, db_path=CONFIG.db_path)
                dets_by_frame: dict[str, list[dict[str, Any]]] = defaultdict(list)
                for det in dets:
                    dets_by_frame[str(det["frame_id"])].append(det)
                for frame in frames:
                    frames_with_detections.append(
                        (frame, dets_by_frame.get(str(frame["frame_id"]), []))
                    )

        telemetry_records: list[dict[str, Any]] = (
            get_recent_telemetry(limit=500, db_path=CONFIG.db_path)
            if include_telemetry
            else []
        )
        existing_alerts = get_alerts(limit=5000, db_path=CONFIG.db_path)

        engine = AlertEngine(AlertRulesConfig(cooldown_sec=float(cooldown_sec)))
        eval_result = engine.evaluate_and_filter(
            frames_with_detections=frames_with_detections,
            telemetry_records=telemetry_records,
            existing_alerts=existing_alerts,
        )
        inserted = insert_alert_records(eval_result.alerts, db_path=CONFIG.db_path)

        st.success(
            f"Alert evaluation complete: **{inserted}** new alert(s) persisted, "
            f"**{eval_result.suppressed_by_cooldown}** suppressed by {cooldown_sec:.0f}s cooldown, "
            f"**{eval_result.skipped_existing}** already recorded."
        )
    except (AlertEngineError, DatabaseError, ValueError) as exc:
        st.error(f"Security alert evaluation failed: {exc}")


def _simulate_low_battery_event(
    cooldown_sec: float,
    db_path: Path | str = CONFIG.db_path,
) -> dict[str, Any]:
    """Persist one simulated low-battery telemetry record and evaluate via AlertEngine."""
    initialize_database(db_path)
    latest = get_latest_status_per_drone(db_path=db_path)
    if latest:
        base = latest[0]
        drone_id = str(base["drone_id"])
        lat = float(base["latitude"])
        lon = float(base["longitude"])
        alt_m = float(base["altitude_m"])
        speed_mps = float(base["speed_mps"])
        heading = float(base["heading_degrees"])
    else:
        drone_id = CONFIG.simulated_drone_ids[0]
        lat = (CONFIG.patrol_min_lat + CONFIG.patrol_max_lat) / 2.0
        lon = (CONFIG.patrol_min_lon + CONFIG.patrol_max_lon) / 2.0
        alt_m = 32.0
        speed_mps = 6.5
        heading = 90.0

    ts_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    record = TelemetryRecord(
        drone_id=drone_id,
        timestamp=ts_utc,
        latitude=lat,
        longitude=lon,
        altitude_m=alt_m,
        speed_mps=speed_mps,
        battery_percent=22.0,
        heading_degrees=heading,
        flight_status="RETURNING",
    )
    insert_telemetry_records([record], db_path=db_path)
    persisted_rows = get_telemetry_by_drone(drone_id, limit=1, db_path=db_path)
    existing_alerts = get_alerts(limit=5000, db_path=db_path)

    engine = AlertEngine(AlertRulesConfig(cooldown_sec=float(cooldown_sec)))
    eval_result = engine.evaluate_and_filter(
        frames_with_detections=[],
        telemetry_records=persisted_rows,
        existing_alerts=existing_alerts,
    )
    inserted = insert_alert_records(eval_result.alerts, db_path=db_path)
    return {
        "inserted": inserted,
        "suppressed_by_cooldown": eval_result.suppressed_by_cooldown,
        "skipped_existing": eval_result.skipped_existing,
        "drone_id": drone_id,
        "alert": eval_result.alerts[0] if eval_result.alerts else None,
    }


def _render_alerts_section() -> None:
    """Render Security Alerts incident management interface."""
    st.caption(
        "Evaluates stored YOLOv8 detections and simulated drone telemetry against "
        "configurable security rules with cooldown deduplication (BLIP is not loaded)."
    )

    try:
        initialize_database(CONFIG.db_path)
        videos = list_video_records(limit=20, db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Unable to access security alert storage: {exc}")
        return

    video_options = ["ALL_VIDEOS", *[v["video_id"] for v in videos]]
    video_labels = {"ALL_VIDEOS": "All Processed Videos"}
    for vid_row in videos:
        video_labels[vid_row["video_id"]] = (
            f"{vid_row['filename']} ({vid_row['video_id']})"
        )

    c1, c2, c3, c4 = st.columns([2, 1, 1.2, 1.8])
    with c1:
        target_video_choice = st.selectbox(
            "Vision Alert Scope",
            options=video_options,
            format_func=lambda key: video_labels.get(key, key),
            key="alert_target_video",
        )
    with c2:
        cooldown_sec = st.number_input(
            "Cooldown (sec)",
            min_value=0,
            max_value=300,
            value=int(CONFIG.alert_cooldown_sec),
            step=1,
            key="alert_cooldown_input",
        )
    with c3:
        include_vision = st.checkbox("YOLO Detections", value=True, key="alert_inc_vision")
        include_telemetry = st.checkbox(
            "Simulated Telemetry", value=True, key="alert_inc_telem"
        )
    with c4:
        st.markdown("")
        if st.button("Evaluate & Generate Alerts", type="primary", key="run_alerts_btn", width="stretch"):
            selected_vid = None if target_video_choice == "ALL_VIDEOS" else target_video_choice
            _evaluate_and_persist_alerts(
                selected_video_id=selected_vid,
                cooldown_sec=float(cooldown_sec),
                include_vision=include_vision,
                include_telemetry=include_telemetry,
            )
        if st.button("Simulate Low-Battery Event", type="secondary", key="sim_low_battery_btn", width="stretch"):
            try:
                sim_res = _simulate_low_battery_event(cooldown_sec=float(cooldown_sec), db_path=CONFIG.db_path)
                if sim_res["inserted"] > 0 and sim_res["alert"] is not None:
                    alt = sim_res["alert"]
                    st.success(
                        f"Generated [{alt.severity}] `{alt.rule_name}` alert (`{alt.alert_id}`) "
                        f"for `{sim_res['drone_id']}` at 22.0% battery: {alt.reason}"
                    )
                else:
                    st.info(
                        f"Simulated 22.0% battery telemetry saved for `{sim_res['drone_id']}`; "
                        f"alert suppressed by {cooldown_sec:.0f}s cooldown ({sim_res['suppressed_by_cooldown']} suppressed)."
                    )
            except (AlertEngineError, DatabaseError, ValueError) as exc:
                st.error(f"Failed to simulate low-battery event: {exc}")

    try:
        summary = get_alert_summary(db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Failed to read alert summary: {exc}")
        return

    m1, m2, m3, m4 = st.columns(4)
    _render_kpi_card(m1, "CRITICAL / HIGH", summary["HIGH"], "IMMEDIATE REVIEW", accent_color="#FF4057", value_color="#FF5C70")
    _render_kpi_card(m2, "MEDIUM", summary["MEDIUM"], "ELEVATED ACTIVITY", accent_color="#FFB020", value_color="#FFB020")
    _render_kpi_card(m3, "LOW", summary["LOW"], "ADVISORY EVENTS", accent_color="#00D4FF", value_color="#00D4FF")
    _render_kpi_card(m4, "TOTAL ALERTS", summary["total"], "SQLITE LOGGED", accent_color="#20D99A", value_color="#F4F7FC")

    f1, f2, f3, f4 = st.columns([1.4, 1.4, 2.2, 1])
    with f1:
        severity_filter = st.selectbox(
            "Severity Filter",
            options=["ALL", "HIGH", "MEDIUM", "LOW"],
            key="alert_filter_sev",
        )
    with f2:
        source_filter = st.selectbox(
            "Source Filter",
            options=["ALL", "VISION", "TELEMETRY"],
            key="alert_filter_src",
        )
    with f3:
        video_filter = st.selectbox(
            "Video Filter",
            options=video_options,
            format_func=lambda key: video_labels.get(key, key),
            key="alert_filter_video",
        )
    with f4:
        alert_limit = st.selectbox(
            "Max Alerts",
            options=[20, 50, 100, 200],
            index=1,
            key="alert_limit_select",
        )

    try:
        alerts = get_alerts(
            limit=int(alert_limit),
            severity=None if severity_filter == "ALL" else severity_filter,
            source_type=None if source_filter == "ALL" else source_filter,
            video_id=None if video_filter == "ALL_VIDEOS" else video_filter,
            db_path=CONFIG.db_path,
        )
    except (DatabaseError, ValueError) as exc:
        st.error(f"Failed to query security alerts: {exc}")
        return

    if not alerts:
        st.info(
            "No security alerts recorded matching the current filters. "
            "Click 'Evaluate & Generate Alerts' to evaluate detections and simulated telemetry."
        )
        return

    with st.container(border=True):
        _render_alert_charts(alerts, summary)

    severity_badges = {
        "HIGH": ("CRITICAL / HIGH", "badge-high"),
        "MEDIUM": ("MEDIUM", "badge-med"),
        "LOW": ("LOW", "badge-low"),
    }
    for alert in alerts:
        sev = str(alert["severity"]).upper()
        badge_label, badge_cls = severity_badges.get(sev, (sev, "badge-low"))
        css_cls = "alert-high" if sev == "HIGH" else ("alert-medium" if sev == "MEDIUM" else "alert-low")
        details = alert.get("details") if isinstance(alert.get("details"), dict) else {}
        max_conf = details.get("max_confidence")
        conf_str = f" · Confidence: {float(max_conf):.1%}" if max_conf is not None else ""
        source_note = "Simulated Telemetry" if alert["source_type"] == "TELEMETRY" else "YOLO Vision"
        preview_raw = alert.get("frame_annotated_path") or alert.get("frame_image_path")

        with st.container(border=True):
            if alert["source_type"] == "VISION" and preview_raw and Path(preview_raw).exists():
                ev_col, info_col = st.columns([0.75, 2.35])
                with ev_col:
                    st.image(str(preview_raw), caption=f"Frame #{alert.get('frame_number')}", width="stretch")
                with info_col:
                    st.markdown(
                        f'<div class="alert-card {css_cls}" style="margin-bottom:4px;">'
                        f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">'
                        f'<span><span class="badge {badge_cls}">{badge_label}</span> &nbsp;'
                        f"<strong style='font-size:14.5px;color:#F4F7FC;'>{alert['rule_name']}</strong></span>"
                        f"<span style='font-size:12px;color:#91A1B8;'>{source_note} · {alert['event_timestamp']}</span>"
                        f"</div>"
                        f"<div style='font-size:13.5px;color:#E2ECF8;margin-bottom:3px;'>{alert['reason']}</div>"
                        f"<div style='font-size:12px;color:#91A1B8;'>Frame #{alert.get('frame_number')} (`{alert.get('timestamp_sec', 0.0):.2f}s`){conf_str}</div>"
                        f"</div>",
                        unsafe_allow_html=True,
                    )
                    st.caption(f"Frame ID: `{alert.get('frame_id')}` | Video: `{alert.get('video_filename') or alert.get('video_id')}`")
            else:
                st.markdown(
                    f'<div class="alert-card {css_cls}" style="margin-bottom:2px;">'
                    f'<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:4px;">'
                    f'<span><span class="badge {badge_cls}">{badge_label}</span> &nbsp;'
                    f"<strong style='font-size:14.5px;color:#F4F7FC;'>{alert['rule_name']}</strong></span>"
                    f"<span style='font-size:12px;color:#91A1B8;'>{source_note} · {alert['event_timestamp']}</span>"
                    f"</div>"
                    f"<div style='font-size:13.5px;color:#E2ECF8;margin-bottom:3px;'>{alert['reason']}</div>"
                    f"<div style='font-size:12px;color:#91A1B8;'>Drone: {alert.get('drone_id') or 'N/A'}{conf_str}</div>"
                    f"</div>",
                    unsafe_allow_html=True,
                )


def _generate_captions_for_video(
    video_id: str,
    selected_frames: list[dict[str, Any]],
    regenerate: bool,
) -> None:
    """Enqueue frames onto the non-blocking background BLIP caption worker."""
    if not selected_frames:
        st.info(
            "All matching frames already have captions for this model "
            "(enable 'Regenerate existing captions' to overwrite)."
        )
        return

    worker = _get_caption_worker()
    added = worker.enqueue_frames(video_id, selected_frames, regenerate=regenerate)
    if added > 0:
        st.success(
            f"Queued **{added}** frame(s) for non-blocking background BLIP captioning "
            f"(`{worker.caption_service.model_name}`)."
        )
    else:
        st.info("Selected frames are already queued or captioned.")


def _render_captioning_section() -> None:
    """Render the startup-loaded BLIP Scene Captions view with live worker status."""
    worker_status = _get_caption_worker().get_status()
    w_state = str(worker_status["state"]).upper()
    w_device = str(worker_status["device"]).upper()
    if w_state == "ERROR":
        st.error(
            f"**BLIP VLM Error (`{worker_status['model_name']}`):** "
            f"{worker_status.get('last_error') or 'Model unavailable.'} "
            "No synthetic or placeholder captions are stored."
        )
    elif w_state == "LOADING":
        st.info(
            f"**BLIP Vision-Language Model (`{worker_status['model_name']}`):** "
            "Loading model & processor at startup in background... Dashboard remains responsive."
        )
    elif w_state == "PROCESSING":
        st.info(
            f"**BLIP Vision-Language Model (`{worker_status['model_name']}` · `{w_device}`):** "
            f"Processing background queue — **{worker_status['queued_count']}** remaining "
            f"(active: `{worker_status.get('active_frame_id')}`)."
        )
    else:
        st.success(
            f"**BLIP Vision-Language Model (`{worker_status['model_name']}` · `{w_device}`):** "
            f"Ready (loaded once at startup). Completed: **{worker_status['completed_count']}** | "
            f"Failed: **{worker_status['failed_count']}**."
        )

    try:
        initialize_database(CONFIG.db_path)
        videos = list_video_records(limit=20, db_path=CONFIG.db_path)
    except DatabaseError as exc:
        st.error(f"Unable to load processed videos for captioning: {exc}")
        return

    if not videos:
        st.info(
            "Process a video in Live Video Intelligence first to generate scene captions."
        )
        return

    video_labels = {
        v["video_id"]: f"{v['filename']} ({v['video_id']}) — {v['extracted_frame_count']} frames"
        for v in videos
    }
    video_ids = [v["video_id"] for v in videos]
    default_id = st.session_state.get("selected_video_id")
    default_index = video_ids.index(default_id) if default_id in video_ids else 0

    cap_video_id = st.selectbox(
        "Select Processed Video for Captioning",
        options=video_ids,
        index=default_index,
        format_func=lambda vid: video_labels.get(vid, vid),
        key="captioning_video_select",
    )

    try:
        all_frames = get_frames_by_video(cap_video_id, limit=500, db_path=CONFIG.db_path)
        existing_ids = get_captioned_frame_ids(
            cap_video_id, CONFIG.blip_model_name, db_path=CONFIG.db_path
        )
    except DatabaseError as exc:
        st.error(f"Unable to read extracted frames for captioning: {exc}")
        return

    if not all_frames:
        st.info("No extracted frames available for this video.")
        return

    c1, c2, c3 = st.columns(3)
    with c1:
        sample_step = st.number_input(
            "Caption Every Nth Frame",
            min_value=1,
            max_value=50,
            value=int(CONFIG.blip_default_sample_step),
            step=1,
            key="blip_sample_step",
        )
    with c2:
        max_frames = st.number_input(
            "Max Frames to Caption",
            min_value=1,
            max_value=100,
            value=int(CONFIG.blip_default_max_frames),
            step=1,
            key="blip_max_frames",
        )
    with c3:
        st.markdown("")
        regenerate = st.checkbox(
            "Regenerate existing captions",
            value=False,
            key="blip_regenerate",
        )

    frame_options = [str(f["frame_id"]) for f in all_frames]
    frame_labels = {
        str(f["frame_id"]): (
            f"Frame #{f['frame_number']} ({f['timestamp_sec']:.2f}s)"
            f"{' [Captioned]' if str(f['frame_id']) in existing_ids else ''}"
        )
        for f in all_frames
    }
    selected_frame_ids = st.multiselect(
        "Specific Frames (optional — leave blank to use sampling interval)",
        options=frame_options,
        format_func=lambda fid: frame_labels.get(fid, fid),
        key="blip_selected_frames",
    )

    target_frames = select_frames_for_captioning(
        frames=all_frames,
        sample_step=int(sample_step),
        max_frames=int(max_frames),
        selected_frame_ids=selected_frame_ids or None,
        existing_captioned_ids=existing_ids,
        regenerate=regenerate,
    )

    k1, k2, k3, k4 = st.columns(4)
    _render_kpi_card(k1, "Extracted Frames", len(all_frames), "VIDEO INDEX", accent_color="#258BFF")
    _render_kpi_card(k2, "BLIP Captioned", len(existing_ids), "ACTUAL VLM OUTPUT", accent_color="#20D99A", value_color="#20D99A")
    _render_kpi_card(k3, "Remaining", max(0, len(all_frames) - len(existing_ids)), "UNCAPTIONED", accent_color="#FFB020")
    _render_kpi_card(k4, "Queued Next Run", len(target_frames), "BATCH TARGET", accent_color="#00D4FF", value_color="#00D4FF")

    _render_caption_coverage_bar(len(existing_ids), len(all_frames))

    if st.button("Generate Captions", type="primary", key="generate_captions_btn"):
        _generate_captions_for_video(
            video_id=cap_video_id,
            selected_frames=target_frames,
            regenerate=regenerate,
        )

    run_report = st.session_state.get("captioning_run_report")
    if run_report and run_report.get("video_id") == cap_video_id:
        report_status = run_report.get("status")
        if report_status == "error":
            st.error(
                f"VLM Inference Unavailable / Failed (`{run_report.get('model_name')}`): "
                f"{run_report.get('error')} — No synthetic or placeholder captions were saved."
            )
        elif report_status == "partial":
            st.warning(
                f"Generated and saved {run_report.get('saved_count', 0)} actual BLIP caption(s) "
                f"on `{run_report.get('device_used')}`, while {len(run_report.get('failures', []))} frame(s) failed inference."
            )
            with st.expander("View Failed Frame Inference Details"):
                for failed_fid, err_msg in run_report.get("failures", []):
                    st.caption(f"- `{failed_fid}`: {err_msg}")
        elif report_status == "success":
            st.success(
                f"Actual BLIP inference completed on `{run_report.get('device_used')}`: "
                f"saved {run_report.get('saved_count', 0)} caption(s) to SQLite using "
                f"`{run_report.get('model_name')}`."
            )

    try:
        stored_captions = get_captions_by_video(
            cap_video_id, limit=200, db_path=CONFIG.db_path
        )
    except DatabaseError as exc:
        st.error(f"Failed to retrieve stored captions: {exc}")
        return

    st.markdown(f"### Visual Scene Captions Gallery ({len(stored_captions)})")
    if not stored_captions:
        st.info(
            "No BLIP VLM captions stored for this video yet. "
            "Click **Generate Captions** above to run actual BLIP inference on extracted frames."
        )
        return

    for idx in range(0, len(stored_captions), 3):
        trio = stored_captions[idx : idx + 3]
        grid_cols = st.columns(3)
        for col, cap in zip(grid_cols, trio):
            with col:
                with st.container(border=True):
                    img_path = Path(cap["image_path"])
                    if img_path.exists():
                        st.image(str(img_path), width="stretch")
                    else:
                        st.warning(f"Missing frame image: {img_path}")
                    st.markdown(
                        f"**Frame #{cap['frame_number']}** · `{cap['timestamp_sec']:.2f}s` "
                        f"&nbsp;<span class='badge badge-online'>CAPTIONED</span>",
                        unsafe_allow_html=True,
                    )
                    st.markdown(f"{cap['caption_text']}")
                    st.caption(f"`{cap['frame_id']}` · `{cap['model_name'].split('/')[-1]}`")


def _append_chat_turn_once(
    history: list[dict[str, Any]],
    question: str,
    answer: str,
    mode: str,
    tools_used: list[str] | None = None,
) -> bool:
    """Append a user+assistant turn once, preventing duplicate consecutive submissions."""
    cleaned_q = question.strip()
    if not cleaned_q:
        return False
    if len(history) >= 2 and history[-2].get("role") == "user" and history[-2].get("content") == cleaned_q:
        if history[-1].get("role") == "assistant" and history[-1].get("content") == answer:
            return False
    history.append({"role": "user", "content": cleaned_q})
    history.append(
        {
            "role": "assistant",
            "content": answer,
            "mode": mode,
            "tools_used": list(tools_used or []),
        }
    )
    return True


def _render_ai_analyst_section() -> None:
    """Render the LangChain-powered AI Operations Console with deduplicated state."""
    if "analyst_chat_history" not in st.session_state:
        st.session_state["analyst_chat_history"] = []
    if "analyst_llm_status" not in st.session_state:
        st.session_state["analyst_llm_status"] = "ready"
    if "analyst_last_tools" not in st.session_state:
        st.session_state["analyst_last_tools"] = []
    if "analyst_last_evidence" not in st.session_state:
        st.session_state["analyst_last_evidence"] = None

    llm_ready = bool(os.getenv("OPENAI_API_KEY"))
    if not llm_ready:
        st.session_state["analyst_llm_status"] = "missing_key"

    llm_status = str(st.session_state["analyst_llm_status"])
    if llm_status == "ready":
        status_pill = '<span class="badge badge-online">● LLM ONLINE</span>'
    elif llm_status == "quota_exhausted":
        status_pill = '<span class="badge badge-med">● LLM QUOTA EXHAUSTED (429) · SQLITE TOOL MODE</span>'
    else:
        status_pill = '<span class="badge badge-med">● LLM KEY MISSING · SQLITE TOOL MODE</span>'

    hdr_col, retry_col, clr_col = st.columns([3.4, 0.85, 0.85])
    with hdr_col:
        st.markdown(
            f'<div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;">'
            f'<span class="section-hdr" style="margin:0;">AI Security Analyst · Operations Console</span>'
            f"{status_pill}</div>",
            unsafe_allow_html=True,
        )
    with retry_col:
        if llm_ready and llm_status == "quota_exhausted":
            if st.button("Retry LLM", type="secondary", key="retry_llm_btn", width="stretch"):
                st.session_state["analyst_llm_status"] = "ready"
                st.session_state.pop("security_agent", None)
                st.rerun()
    with clr_col:
        if st.button("Clear Chat", type="secondary", key="clear_analyst_chat_btn", width="stretch"):
            st.session_state["analyst_chat_history"] = []
            st.session_state["analyst_last_tools"] = []
            st.session_state["analyst_last_evidence"] = None
            st.rerun()

    # Load live SQLite evidence counts
    try:
        vids = list_video_records(limit=50, db_path=CONFIG.db_path)
        alert_sum = get_alert_summary(db_path=CONFIG.db_path)
        telem_cnt = get_telemetry_count(db_path=CONFIG.db_path)
        det_cnt = sum(get_detection_count_by_video(v["video_id"], db_path=CONFIG.db_path) for v in vids)
    except DatabaseError:
        vids, alert_sum, telem_cnt, det_cnt = [], {"total": 0, "HIGH": 0}, 0, 0

    chat_col, info_col = st.columns([2.15, 1.05])

    with chat_col:
        short_labels = (
            "People Count",
            "Person (10–20s)",
            "High Alerts",
            "Fleet Status",
            "First Frame",
        )
        q_cols = st.columns(len(EXAMPLE_ANALYST_QUESTIONS))
        suggested_question: str | None = None
        for idx, (col, q_text, short_lbl) in enumerate(zip(q_cols, EXAMPLE_ANALYST_QUESTIONS, short_labels)):
            if col.button(short_lbl, key=f"example_q_{idx}", help=q_text, width="stretch"):
                suggested_question = q_text

        typed_question = st.chat_input("Ask about detections, alerts, frames, or simulated fleet...")
        submitted_question = suggested_question or typed_question

        if submitted_question and submitted_question.strip():
            q_clean = submitted_question.strip()
            answer_text = ""
            mode_label = "SQLite Tools"
            used_tools: list[str] = []
            evidence_payload: Any = None

            if llm_ready and st.session_state["analyst_llm_status"] == "ready":
                try:
                    if "security_agent" not in st.session_state:
                        st.session_state["security_agent"] = create_security_agent()
                    with st.spinner("Running LangChain AI Analyst..."):
                        answer_text = ask_analyst(
                            st.session_state["security_agent"],
                            q_clean,
                            chat_history=st.session_state["analyst_chat_history"],
                        )
                    mode_label = "LangChain LLM"
                except Exception as exc:
                    if is_llm_quota_or_auth_error(exc):
                        st.session_state["analyst_llm_status"] = "quota_exhausted"
                        fb = resolve_analyst_fallback(q_clean, reason="OpenAI 429 / No Credits")
                    else:
                        fb = resolve_analyst_fallback(q_clean, reason=f"LLM error: {exc}")
                    answer_text = fb["answer"]
                    used_tools = fb["tools_used"]
                    evidence_payload = fb["evidence"]
                    mode_label = "SQLite Fallback" if fb["handled"] else "LLM Unavailable"
            else:
                reason = "OpenAI 429 / No Credits" if llm_status == "quota_exhausted" else "API Key Missing"
                fb = resolve_analyst_fallback(q_clean, reason=reason)
                answer_text = fb["answer"]
                used_tools = fb["tools_used"]
                evidence_payload = fb["evidence"]
                mode_label = "SQLite Fallback" if fb["handled"] else "LLM Unavailable"

            if _append_chat_turn_once(
                st.session_state["analyst_chat_history"],
                question=q_clean,
                answer=answer_text,
                mode=mode_label,
                tools_used=used_tools,
            ):
                st.session_state["analyst_last_tools"] = used_tools
                st.session_state["analyst_last_evidence"] = evidence_payload
                st.rerun()

        # Unified single chat timeline (renders every turn exactly once)
        with st.container(border=True, height=360):
            history = st.session_state["analyst_chat_history"]
            if not history:
                with st.chat_message("assistant"):
                    st.markdown(
                        "Operations Console ready. Select a quick query above or type a question below."
                    )
            else:
                for msg in history:
                    with st.chat_message(msg["role"]):
                        if msg["role"] == "assistant":
                            mode_tag = msg.get("mode", "Analyst")
                            tools_tag = msg.get("tools_used") or []
                            pills = " ".join(f"`{t}`" for t in tools_tag)
                            st.caption(f"**{mode_tag}**{f' · Tools: {pills}' if pills else ''}")
                        st.markdown(msg["content"])

    with info_col:
        k_a, k_b = st.columns(2)
        _render_kpi_card(k_a, "Logged Alerts", alert_sum["total"], f"{alert_sum['HIGH']} HIGH", accent_color="#FF4057" if alert_sum["HIGH"] else "#20D99A")
        _render_kpi_card(k_b, "Detections", f"{det_cnt:,}", f"{len(vids)} VIDEO(S)", accent_color="#00D4FF")

        k_c, k_d = st.columns(2)
        _render_kpi_card(k_c, "Tools Ready", len(ANALYST_TOOLS), "LANGCHAIN SQLITE", accent_color="#258BFF")
        _render_kpi_card(k_d, "Telemetry", telem_cnt, "SIMULATED", accent_color="#20D99A")

        with st.container(border=True):
            st.markdown('<p class="section-hdr">Tool Execution Status</p>', unsafe_allow_html=True)
            last_tools = set(st.session_state.get("analyst_last_tools", []))
            for tool in ANALYST_TOOLS:
                executed = tool.name in last_tools
                badge = "<span class='badge badge-online'>EXECUTED</span>" if executed else "<span class='badge badge-sim'>READY</span>"
                st.markdown(
                    f"<div style='display:flex;justify-content:space-between;align-items:center;padding:3px 0;font-size:12px;'>"
                    f"<code>{tool.name}</code>{badge}</div>",
                    unsafe_allow_html=True,
                )

        if st.session_state.get("analyst_last_evidence") is not None:
            with st.expander("Latest SQLite Evidence Payload"):
                st.json(st.session_state["analyst_last_evidence"])


@st.fragment(run_every=2)
def _live_telemetry_pulse_fragment() -> None:
    """Refresh telemetry, detections, alerts, and BLIP caption status every 2 seconds."""
    emitted = False
    if st.session_state.get("live_auto_refresh", True) and st.session_state.get("active_page") in {
        "Command Overview",
        "Fleet Monitoring",
    }:
        try:
            emitted = _emit_telemetry_step_if_due(min_interval_sec=1.8)
        except (DatabaseError, ValueError):
            pass

    worker_status = _get_caption_worker().get_status()
    if emitted or worker_status["state"] in {"loading", "processing"}:
        st.rerun()


def main() -> None:
    """Render the FLYTBASE DRONE SECURITY COMMAND interface."""
    st.set_page_config(
        page_title="FLYTBASE — DRONE SECURITY COMMAND",
        page_icon="🛸",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    _inject_command_centre_css()

    db_connected = True
    try:
        initialize_database(CONFIG.db_path)
        _get_caption_worker()
        alert_summary = get_alert_summary(db_path=CONFIG.db_path)
        active_aircraft_count = len(get_latest_status_per_drone(db_path=CONFIG.db_path))
    except DatabaseError:
        db_connected = False
        alert_summary = {"total": 0, "HIGH": 0, "MEDIUM": 0, "LOW": 0}
        active_aircraft_count = 0

    selected_section = _render_top_navigation(
        alert_summary=alert_summary,
        active_aircraft_count=active_aircraft_count,
        db_connected=db_connected,
    )

    if selected_section == "Command Overview":
        _render_command_overview_page()
    elif selected_section == "Fleet Monitoring":
        _render_telemetry_section()
    elif selected_section == "Live Video Intelligence":
        _render_video_analysis_section()
    elif selected_section == "Frame Search":
        _render_frame_search_page()
    elif selected_section == "Security Alerts":
        _render_alerts_section()
    elif selected_section == "Scene Captions":
        _render_captioning_section()
    elif selected_section == "AI Security Analyst":
        _render_ai_analyst_section()

    _live_telemetry_pulse_fragment()


if __name__ == "__main__":
    main()
