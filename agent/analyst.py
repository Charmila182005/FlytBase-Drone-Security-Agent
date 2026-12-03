"""LangChain-powered FlytBase drone security analyst."""

import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from agent.tools import (
    ANALYST_TOOLS,
    get_frame_analysis,
    get_latest_drone_status,
    get_security_alerts,
    get_security_overview,
    get_video_detection_summary,
    search_video_frames,
)

load_dotenv()

SYSTEM_PROMPT = """
You are the FlytBase Drone Security Analyst Agent.

Your responsibilities:
1. Analyze drone security alerts, video detections, stored BLIP scene captions, and simulated telemetry.
2. Always use the available database tools to retrieve facts before answering:
   - Use `get_security_overview` to find available `video_id`s, alert counts, and overall statistics.
   - Use `get_video_detection_summary` to summarize detected object classes and totals in a video.
   - Use `search_video_frames` to search frames by object name (`object_name`) and/or timestamp range (`start_time`, `end_time` in seconds), e.g., objects around 10 seconds or people between 10 and 20 seconds, and to inspect frame captions alongside detections.
   - Use `get_frame_analysis` to inspect a specific `frame_id` for its frame number, timestamp, YOLO detections/confidences, image path, and stored BLIP scene caption.
   - Use `get_security_alerts`, `get_drone_telemetry`, and `get_latest_drone_status` for alert triage and telemetry questions.
3. Explain HIGH, MEDIUM, and LOW severity alerts clearly.
4. Identify suspicious activity and summarize evidence with exact timestamps, frame IDs, confidence scores, and captions when available.
5. Never invent detections, captions, alerts, drone IDs, or telemetry values.
6. Clearly distinguish simulated telemetry from live drone data.
7. If a frame reports "No VLM caption available for this frame" or stored captions are unavailable, state that explicitly and describe only the verified YOLO detections and metadata.
8. Give concise, practical security recommendations.
9. Base conclusions only on retrieved project data.
"""


def create_security_agent():
    """Create the LangChain agent when an OpenAI API key is configured."""
    api_key = os.getenv("OPENAI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OpenAI API key is missing. Add OPENAI_API_KEY to your .env file."
        )

    model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    llm = ChatOpenAI(
        model=model_name,
        temperature=0,
        api_key=api_key,
    )

    return create_agent(
        model=llm,
        tools=ANALYST_TOOLS,
        system_prompt=SYSTEM_PROMPT,
    )


def ask_analyst(
    agent,
    question: str,
    chat_history: list[dict[str, Any]] | None = None,
) -> str:
    """Submit a question (with optional recent chat history) and return the analyst's response."""
    if not question or not question.strip():
        raise ValueError("Please enter a question.")

    messages_payload: list[dict[str, str]] = []
    if chat_history:
        for msg in chat_history[-6:]:
            role = str(msg.get("role", "")).strip()
            content = str(msg.get("content", "")).strip()
            if role in {"user", "assistant"} and content:
                messages_payload.append({"role": role, "content": content})
    messages_payload.append({"role": "user", "content": question.strip()})

    result = agent.invoke({"messages": messages_payload})

    messages = result.get("messages", [])
    if not messages:
        return "The analyst did not return a response."

    return str(messages[-1].content)


def is_llm_quota_or_auth_error(exc: Exception) -> bool:
    """Return True when an exception indicates OpenAI quota, credit, or auth failure."""
    msg = str(exc).lower()
    markers = (
        "429",
        "insufficient_quota",
        "no credits remaining",
        "exceeded your current quota",
        "rate limit",
        "invalid_api_key",
        "401",
    )
    return any(marker in msg for marker in markers)


def _extract_time_range(text: str) -> tuple[float | None, float | None]:
    """Extract optional timestamp bounds (in seconds) from a user query."""
    between = re.search(
        r"between\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?\s*(?:and|to|-)\s*(\d+(?:\.\d+)?)",
        text,
    )
    if between:
        return float(between.group(1)), float(between.group(2))
    around = re.search(r"around\s+(\d+(?:\.\d+)?)\s*(?:s|sec|secs|seconds?)?", text)
    if around:
        center = float(around.group(1))
        return max(0.0, center - 2.0), center + 2.0
    return None, None


def resolve_analyst_fallback(question: str, reason: str = "LLM unavailable") -> dict[str, Any]:
    """Answer deterministic SQLite-backed queries via existing LangChain tools.

    Never fabricates LLM reasoning; returns ``handled=False`` when an LLM is required.
    """
    q = (question or "").strip()
    q_low = q.lower()
    if not q:
        return {"handled": False, "answer": "Please enter a question.", "tools_used": [], "evidence": None}

    # Explicit LLM-only reasoning prompts cannot be answered via SQLite lookups alone.
    llm_only_prefixes = ("why ", "explain why", "predict", "write a report", "draft ")
    if any(q_low.startswith(p) for p in llm_only_prefixes):
        return {
            "handled": False,
            "answer": (
                f"**LLM Service Unavailable ({reason})**\n\n"
                "This open-ended reasoning request requires an active LLM. "
                "You can still ask direct SQLite queries (detection counts, object/timestamp frame search, "
                "security alerts, fleet status, or frame analysis)."
            ),
            "tools_used": [],
            "evidence": None,
        }

    # 1. Frame analysis by explicit frame_id or "first detected frame"
    frame_match = re.search(r"(vid_[a-zA-Z0-9_]+_frame_\d+)", q)
    if frame_match or ("frame" in q_low and ("first" in q_low or "describe" in q_low or "analysis" in q_low)):
        tools_used = ["get_security_overview", "get_frame_analysis"]
        target_frame_id = frame_match.group(1) if frame_match else None
        if target_frame_id is None:
            overview = json.loads(get_security_overview.invoke({}))
            vids = overview.get("videos", [])
            if vids:
                search_raw = json.loads(
                    search_video_frames.invoke({"video_id": vids[0]["video_id"], "limit": 1})
                )
                tools_used.insert(1, "search_video_frames")
                matches = search_raw.get("frames", [])
                if matches:
                    target_frame_id = matches[0]["frame_id"]

        if not target_frame_id:
            return {
                "handled": True,
                "answer": f"**SQLite Tool Lookup ({reason})**\n\nNo indexed frames found in SQLite.",
                "tools_used": tools_used,
                "evidence": None,
            }

        analysis = json.loads(get_frame_analysis.invoke({"frame_id": target_frame_id}))
        if not analysis.get("found"):
            return {
                "handled": True,
                "answer": f"**SQLite Tool Lookup ({reason})**\n\nFrame `{target_frame_id}` was not found.",
                "tools_used": tools_used,
                "evidence": analysis,
            }
        dets = analysis.get("detected_objects", [])
        det_str = ", ".join(f"`{d['class_name']}` ({d['confidence']:.1%})" for d in dets) or "None"
        return {
            "handled": True,
            "answer": (
                f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                f"- **Frame:** `#{analysis['frame_number']}` (`{analysis['frame_id']}`) at `{analysis['timestamp_sec']:.2f}s`\n"
                f"- **YOLO Detections:** {det_str}\n"
                f"- **Stored BLIP Caption:** {analysis.get('caption')}"
            ),
            "tools_used": tools_used,
            "evidence": analysis,
        }

    # 2. Security alerts queries
    if "alert" in q_low or "severity" in q_low:
        sev = ""
        for candidate in ("HIGH", "MEDIUM", "LOW"):
            if candidate.lower() in q_low:
                sev = candidate
                break
        alerts = json.loads(
            get_security_alerts.invoke({"severity": sev, "limit": 10})
        )
        if not isinstance(alerts, list):
            alerts = []
        lines = [
            f"- **[{a['severity']}]** `{a['rule_name']}` ({a['event_timestamp']}) — {a['reason']}"
            for a in alerts[:5]
        ]
        body = "\n".join(lines) if lines else "No matching alerts recorded in SQLite."
        return {
            "handled": True,
            "answer": (
                f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                f"Found **{len(alerts)}** alert(s)"
                f"{f' with severity `{sev}`' if sev else ''}:\n\n{body}"
            ),
            "tools_used": ["get_security_alerts"],
            "evidence": alerts,
        }

    # 3. Drone fleet & telemetry status queries
    if any(k in q_low for k in ("fleet", "drone", "telemetry", "battery", "altitude")):
        overview = json.loads(get_security_overview.invoke({}))
        fleet = json.loads(get_latest_drone_status.invoke({}))
        drones = fleet.get("drone_statuses", [])
        lines = [
            f"- **{d['drone_id']}** (`{d['flight_status']}`): Battery `{d['battery_percent']:.1f}%`, "
            f"Alt `{d['altitude_m']:.1f} m`, Speed `{d['speed_mps']:.1f} m/s` *(Simulated)*"
            for d in drones
        ]
        alert_sum = overview.get("alert_summary", {})
        body = "\n".join(lines) if lines else "No simulated drone telemetry recorded."
        return {
            "handled": True,
            "answer": (
                f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                f"**Fleet Status (Simulated Telemetry):**\n{body}\n\n"
                f"**Alert Summary:** HIGH `{alert_sum.get('HIGH', 0)}`, "
                f"MEDIUM `{alert_sum.get('MEDIUM', 0)}`, LOW `{alert_sum.get('LOW', 0)}`"
            ),
            "tools_used": ["get_latest_drone_status", "get_security_overview"],
            "evidence": {"fleet": fleet, "overview": overview},
        }

    # 4. Object + timestamp frame search OR detection counts
    target_objects = ("person", "people", "car", "cars", "truck", "motorcycle", "bicycle", "bus")
    matched_obj = next((o for o in target_objects if o in q_low), None)
    norm_obj = {"people": "person", "cars": "car"}.get(matched_obj or "", matched_obj)
    start_t, end_t = _extract_time_range(q_low)

    if norm_obj or "detect" in q_low or "how many" in q_low or "overview" in q_low:
        overview = json.loads(get_security_overview.invoke({}))
        vids = overview.get("videos", [])
        if not vids:
            return {
                "handled": True,
                "answer": f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\nNo processed videos in SQLite.",
                "tools_used": ["get_security_overview"],
                "evidence": overview,
            }
        vid_id = vids[0]["video_id"]

        if start_t is not None or end_t is not None or ("show" in q_low and norm_obj):
            search_res = json.loads(
                search_video_frames.invoke(
                    {
                        "video_id": vid_id,
                        "object_name": norm_obj or "",
                        "start_time": start_t,
                        "end_time": end_t,
                        "limit": 10,
                    }
                )
            )
            matches = search_res.get("frames", [])
            lines = [
                f"- **Frame #{m['frame_number']}** (`{m['timestamp_sec']:.2f}s`): `{m['matched_object']}` "
                f"({m['confidence']:.1%}) — {m['caption']}"
                for m in matches[:5]
            ]
            body = "\n".join(lines) if lines else "No matching frames found for those filters."
            return {
                "handled": True,
                "answer": (
                    f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                    f"Matched **{search_res.get('result_count', 0)}** frame(s) in `{vid_id}`:\n\n{body}"
                ),
                "tools_used": ["get_security_overview", "search_video_frames"],
                "evidence": search_res,
            }

        summary = json.loads(get_video_detection_summary.invoke({"video_id": vid_id}))
        counts = summary.get("detections_by_class", {})
        if norm_obj:
            cls_cnt = counts.get(norm_obj, 0)
            ans = (
                f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                f"Video `{vid_id}` has **{cls_cnt}** `{norm_obj}` detection(s) "
                f"(out of **{summary.get('total_detections', 0)}** total detections)."
            )
        else:
            breakdown = ", ".join(f"`{k}`: {v}" for k, v in counts.items()) or "None"
            ans = (
                f"**SQLite Tool Result** *(LLM unavailable: {reason})*\n\n"
                f"Video `{vid_id}` detection summary (**{summary.get('total_detections', 0)}** total): {breakdown}"
            )
        return {
            "handled": True,
            "answer": ans,
            "tools_used": ["get_security_overview", "get_video_detection_summary"],
            "evidence": summary,
        }

    return {
        "handled": False,
        "answer": (
            f"**LLM Service Unavailable ({reason})**\n\n"
            "This question requires open-ended LLM synthesis, which is currently unavailable. "
            "No response was fabricated. Try a direct SQLite query such as detection counts, "
            "object/timestamp frame search, security alerts, or fleet status."
        ),
        "tools_used": [],
        "evidence": None,
    }
