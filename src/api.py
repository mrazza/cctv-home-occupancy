import asyncio
import glob
import hmac
import json
import logging
import os
import re
import subprocess
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime, timedelta
from typing import Any, Dict, List, Literal, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.datastructures import Headers, MutableHeaders

from src import __version__
from src.config import CONFIG
from src.database import (
    ClipDirIndex,
    DatabaseManager,
    _normalize_iso_for_query,
    build_clip_index,
    derive_clip_from_snapshot,
    resolve_clip_on_disk,
)
from src.events_bus import event_broadcaster
from src.pipeline import FrameRegistry
from src.preprocessing import enhance_low_light as apply_low_light_enhancement
from src.types import DatabaseEvent
from src.visualization import (
    calculate_arrow_endpoint,
    compute_dead_zone_lines,
    draw_corridor_zones,
    draw_tracked_person,
    draw_zonal_tripwire,
)

_mjpeg_lock = threading.Lock()
_mjpeg_viewers = 0
_mjpeg_shutdown_events: Set[Tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()
_streams_shutting_down = False


def signal_stream_shutdown() -> None:
    """Signals all active SSE and MJPEG streams to terminate immediately so uvicorn exits promptly."""
    global _streams_shutting_down
    with _mjpeg_lock:
        _streams_shutting_down = True
        mjpeg_waiters = list(_mjpeg_shutdown_events)
    event_broadcaster.signal_shutdown()
    for loop, ev in mjpeg_waiters:
        try:
            if not loop.is_closed():
                loop.call_soon_threadsafe(ev.set)
        except RuntimeError:
            pass


def reset_stream_shutdown() -> None:
    """Resets stream shutdown flags on server startup or between tests."""
    global _streams_shutting_down
    with _mjpeg_lock:
        _streams_shutting_down = False
    event_broadcaster.reset_shutdown()


@asynccontextmanager
async def _app_lifespan(_app: FastAPI):
    reset_stream_shutdown()
    try:
        yield
    finally:
        signal_stream_shutdown()


app = FastAPI(
    title="House Presence Monitoring API",
    description="API to query real-time occupancy and enter/exit events from local CCTV feed.",
    version=__version__,
    lifespan=_app_lifespan,
)
logger = logging.getLogger(__name__)

_SERVER_START_MONOTONIC = time.monotonic()

# Tunable constants for streaming endpoints (easy to override in tests)
SSE_HEARTBEAT_SECONDS = 8.0
SSE_KEEPALIVE_SECONDS = 15.0
MAX_MJPEG_VIEWERS = 4
_STORAGE_CACHE_TTL_SECONDS = 30.0

_storage_cache_lock = threading.Lock()
_storage_cache: Dict[Tuple[str, str, str], Tuple[float, Dict[str, float]]] = {}

_IMMUTABLE_HEADERS = {"Cache-Control": "public, max-age=86400, immutable"}
_NO_STORE_HEADERS = {"Cache-Control": "no-store"}
_NO_CACHE_HEADERS = {"Cache-Control": "no-cache"}


def _is_valid_token_headers(headers) -> bool:
    expected = CONFIG.api_token
    if not expected:
        return True
    provided: Optional[str] = None
    auth_header = headers.get("authorization")
    if auth_header:
        parts = auth_header.split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer":
            provided = parts[1].strip()
    if provided is None:
        api_key_header = headers.get("x-api-key")
        if api_key_header:
            provided = api_key_header.strip()
    return bool(provided) and hmac.compare_digest(provided, expected)


def _verify_token(request: Request) -> None:
    if not _is_valid_token_headers(request.headers):
        raise HTTPException(status_code=401, detail="Unauthorized")


class _ProtectedStaticFiles(StaticFiles):
    """StaticFiles mount that enforces API token auth (when configured for all routes) and immutable Cache-Control."""

    async def __call__(self, scope, receive, send):
        if scope.get("type") == "http" and CONFIG.api_token and CONFIG.api_auth_all_routes:
            if not _is_valid_token_headers(Headers(scope=scope)):
                response = JSONResponse(status_code=401, content={"detail": "Unauthorized"})
                await response(scope, receive, send)
                return

        async def send_with_cache(message):
            if message.get("type") == "http.response.start" and message.get("status") in (200, 206):
                headers = MutableHeaders(scope=message)
                headers["Cache-Control"] = _IMMUTABLE_HEADERS["Cache-Control"]
            await send(message)

        await super().__call__(scope, receive, send_with_cache)


# Initialize Database Manager
db_manager = DatabaseManager(CONFIG.db_path, clip_dir=CONFIG.diagnostic_clip_dir)

# Ensure snapshot directory exists
os.makedirs(CONFIG.snapshot_dir, exist_ok=True)
app.mount("/snapshots", _ProtectedStaticFiles(directory=CONFIG.snapshot_dir), name="snapshots")

# Mount diagnostic clips directory if enabled
if CONFIG.diagnostic_clip_enabled:
    os.makedirs(CONFIG.diagnostic_clip_dir, exist_ok=True)
    app.mount("/clips", _ProtectedStaticFiles(directory=CONFIG.diagnostic_clip_dir), name="clips")


def _require_mutating_auth(request: Request) -> None:
    if CONFIG.api_token:
        _verify_token(request)


def _require_read_auth(request: Request) -> None:
    if CONFIG.api_token and CONFIG.api_auth_all_routes:
        _verify_token(request)


def _safe_resolve_path(base_dir: str, filename: str) -> str:
    """Safely resolves filename inside base_dir, rejecting path traversal attempts."""
    if not filename or filename != os.path.basename(filename) or ".." in filename or "/" in filename or "\\" in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    base_real = os.path.realpath(base_dir)
    target_real = os.path.realpath(os.path.join(base_dir, filename))
    if os.path.commonpath([base_real, target_real]) != base_real:
        raise HTTPException(status_code=400, detail="Invalid filename")
    return target_real


def _serve_web_video(filepath: str, base_dir: str) -> FileResponse:
    """
    Serves a video file with on-demand atomic H.264 transcoding cached under
    `<base_dir>/.web_cache` (falling back to `/tmp/cctv_clips_cache`) for browser playback.
    """
    cache_dir = os.path.join(base_dir, ".web_cache")
    try:
        os.makedirs(cache_dir, exist_ok=True)
    except Exception:
        cache_dir = "/tmp/cctv_clips_cache"
        os.makedirs(cache_dir, exist_ok=True)

    clip_base = os.path.splitext(os.path.basename(filepath))[0]
    web_filepath = os.path.join(cache_dir, f"{clip_base}_h264.mp4")

    if not os.path.exists(web_filepath):
        tmp_filepath = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=cache_dir,
                prefix=f".{clip_base}_",
                suffix=".tmp.mp4",
                delete=False,
            ) as tmp_file:
                tmp_filepath = tmp_file.name
            cmd = [
                "ffmpeg", "-y", "-i", filepath,
                "-c:v", "libx264", "-preset", "ultrafast",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                tmp_filepath,
            ]
            res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if res.returncode == 0 and os.path.exists(tmp_filepath):
                os.replace(tmp_filepath, web_filepath)
                tmp_filepath = None
        except Exception:
            pass
        finally:
            if tmp_filepath and os.path.exists(tmp_filepath):
                try:
                    os.remove(tmp_filepath)
                except OSError:
                    pass

    if os.path.exists(web_filepath):
        return FileResponse(web_filepath, media_type="video/mp4", headers=_IMMUTABLE_HEADERS)

    media_type = "video/x-msvideo" if filepath.lower().endswith(".avi") else "video/mp4"
    return FileResponse(filepath, media_type=media_type, headers=_IMMUTABLE_HEADERS)


def _etag_matches(if_none_match: Optional[str], etag: str) -> bool:
    if not if_none_match:
        return False
    target = etag.strip()
    target_bare = target[2:].strip() if target.startswith("W/") else target
    for raw_tag in if_none_match.split(","):
        tag = raw_tag.strip()
        if tag == "*":
            return True
        tag_bare = tag[2:].strip() if tag.startswith("W/") else tag
        if tag_bare == target_bare:
            return True
    return False


def _dir_size_mb(path: str) -> float:
    if not path or not os.path.isdir(path):
        return 0.0
    total = 0
    for root, _, files in os.walk(path):
        for fname in files:
            try:
                total += os.path.getsize(os.path.join(root, fname))
            except OSError:
                pass
    return round(total / (1024 * 1024), 2)


def _get_storage_mb() -> Dict[str, float]:
    key = (CONFIG.snapshot_dir, CONFIG.diagnostic_clip_dir, CONFIG.near_miss_clip_dir)
    now = time.monotonic()
    with _storage_cache_lock:
        cached = _storage_cache.get(key)
        if cached is not None and (now - cached[0]) < _STORAGE_CACHE_TTL_SECONDS:
            return dict(cached[1])
    sizes = {
        "snapshots": _dir_size_mb(CONFIG.snapshot_dir),
        "clips": _dir_size_mb(CONFIG.diagnostic_clip_dir),
        "near_misses": _dir_size_mb(CONFIG.near_miss_clip_dir),
    }
    with _storage_cache_lock:
        _storage_cache[key] = (now, sizes)
    return dict(sizes)


def _parse_near_miss_timestamp(raw_ts: Optional[str]) -> Optional[datetime]:
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    s = raw_ts.strip()
    for fmt in ("%Y%m%d_%H%M%S_%f", "%Y%m%d_%H%M%S"):
        try:
            return datetime.strptime(s, fmt)
        except ValueError:
            pass
    try:
        cleaned = s[:-1] + "+00:00" if s.endswith("Z") else s
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except ValueError:
        return None


def _parse_db_timestamp(raw_ts: Optional[str]) -> Optional[datetime]:
    if not raw_ts or not isinstance(raw_ts, str):
        return None
    try:
        cleaned = raw_ts.strip()
        if cleaned.endswith("Z"):
            cleaned = cleaned[:-1] + "+00:00"
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is not None:
            dt = dt.astimezone().replace(tzinfo=None)
        return dt
    except ValueError:
        return None


class StatusResponse(BaseModel):
    is_someone_home: bool = Field(..., description="Whether anyone is currently inside the house")
    current_occupancy: int = Field(..., description="Estimated number of occupants inside")
    last_updated: str = Field(..., description="ISO Timestamp of the last state change")
    last_processed_frame: Optional[str] = Field(default=None, description="ISO Timestamp of the last processed frame from the camera stream")
    system_state: str = Field(..., description="Current system state: 'IDLE' (low-CPU OpenCV motion detection), 'ACTIVE' (full YOLO object detection), or 'OFFLINE' if pipeline is not running")
    current_session_id: Optional[str] = Field(default=None, description="UUID of the current active YOLO session")
    full_luminance: Optional[float] = Field(default=None, description="Latest full-frame average luminance (0-255)")
    roi_luminance: Optional[float] = Field(default=None, description="Latest doorway/ROI average luminance (0-255)")
    effective_fps: Optional[float] = Field(default=None, description="Latest smoothed pipeline processing FPS")
    active_tracks: Optional[int] = Field(default=None, description="Number of currently active tracked objects")
    moving_active_tracks: Optional[int] = Field(default=None, description="Number of currently moving active tracks (excludes stale buffer ghosts and stationary false positives)")
    last_motion_detected: Optional[bool] = Field(default=None, description="Whether fast-stage motion was detected on the latest processed frame")
    cooldown_counter: Optional[int] = Field(default=None, description="Remaining ACTIVE-to-IDLE cooldown frames")
    model_name: Optional[str] = Field(default=None, description="Configured YOLO model name")
    near_miss_count: Optional[int] = Field(default=None, description="Count of ROI tracks that expired without emitting an event in this session")
    state_changed_at: Optional[str] = Field(default=None, description="ISO Timestamp of the last IDLE <-> ACTIVE pipeline state transition")
    crossing_mode: Optional[str] = Field(default=None, description="Configured crossing engine mode ('dual_zone' or 'doorway_corridor')")
    tracker_point: Optional[str] = Field(default=None, description="Configured bounding box anchor point ('bottom_center', 'upper_torso', or 'centroid')")
    trigger_mode: Optional[str] = Field(default=None, description="Configured stream trigger mode ('continuous' or 'event')")
    daemon_version: Optional[str] = Field(default=None, description="Running daemon version")
    uptime_seconds: Optional[float] = Field(default=None, description="API server uptime in seconds")


class NearMissItem(BaseModel):
    tracker_id: Optional[int] = None
    frames_seen: Optional[int] = None
    origin_zone: Optional[int] = None
    last_side: Optional[int] = None
    max_conf: Optional[float] = None
    first_point: Optional[List[float]] = None
    last_point: Optional[List[float]] = None
    trajectory: Optional[List[List[float]]] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    luminance: Optional[float] = None
    roi_luminance: Optional[float] = None
    blur_metric: Optional[float] = None
    timestamp: Optional[str] = None
    clip_path: Optional[str] = None
    clip_filename: Optional[str] = None
    thumbnail_filename: Optional[str] = None
    rejection_reason: Optional[str] = None
    label: Optional[str] = None
    notes: Optional[str] = None
    meta_filename: str


class NearMissLabelRequest(BaseModel):
    label: Literal["true_enter", "true_leave", "porch_visit", "false_positive"]
    notes: Optional[str] = Field(default=None, max_length=500)


class EventLogItem(BaseModel):
    id: int
    event_type: str
    tracker_id: Optional[int]
    confidence: Optional[float]
    timestamp: str
    snapshot_path: Optional[str]
    session_id: Optional[str] = None
    luminance: Optional[float] = None
    blur_metric: Optional[float] = None
    roi_luminance: Optional[float] = None
    clip_path: Optional[str] = None
    has_clip: bool = False
    occupancy_before: Optional[int] = None
    occupancy_after: Optional[int] = None
    reason: Optional[str] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    first_point: Optional[List[float]] = None
    last_point: Optional[List[float]] = None
    trajectory: Optional[List[List[float]]] = None


class ResetRequest(BaseModel):
    is_someone_home: bool = Field(..., description="Corrected presence state")
    current_occupancy: int = Field(0, ge=0, description="Corrected occupancy count")
    reason: Optional[str] = Field(default=None, max_length=200, description="Optional audit reason for manual reset")


class AdjustRequest(BaseModel):
    delta: Literal[-1, 1] = Field(..., description="Atomic occupancy delta (+1 or -1)")
    reason: Optional[str] = Field(default=None, max_length=200, description="Optional audit reason for adjustment")


def _build_status_response() -> StatusResponse:
    state = db_manager.get_current_state()

    from src.pipeline import OrchestratorRegistry
    orchestrator = OrchestratorRegistry.get_instance()
    system_state = orchestrator.state if orchestrator is not None else "OFFLINE"
    current_session_id = orchestrator.object_tracker.session_id if orchestrator is not None else None

    full_lum = None
    roi_lum = None
    eff_fps = None
    active_tracks = None
    moving_active_tracks = None
    last_motion_detected = None
    cooldown_counter = None
    near_miss_count = None
    state_changed_at = None
    if orchestrator is not None:
        cand = getattr(orchestrator, "last_luminance", None)
        full_lum = float(cand) if isinstance(cand, (int, float)) else None
        cand = getattr(orchestrator, "last_roi_luminance", None)
        roi_lum = float(cand) if isinstance(cand, (int, float)) else None
        cand = getattr(orchestrator, "effective_fps", None)
        eff_fps = float(cand) if isinstance(cand, (int, float)) else None
        cand = getattr(orchestrator, "near_miss_count", None)
        near_miss_count = int(cand) if isinstance(cand, (int, float)) and not isinstance(cand, bool) else None
        cand = getattr(orchestrator, "state_changed_at", None)
        state_changed_at = cand if isinstance(cand, str) else None
        cand = getattr(orchestrator, "last_motion_detected", None)
        last_motion_detected = cand if isinstance(cand, bool) else None
        cand = getattr(orchestrator, "cooldown_counter", None)
        cooldown_counter = int(cand) if isinstance(cand, int) and not isinstance(cand, bool) else None
        moving_fn = getattr(orchestrator, "_get_moving_active_track_count", None)
        if callable(moving_fn):
            cand = moving_fn()
            if isinstance(cand, int) and not isinstance(cand, bool):
                moving_active_tracks = cand
        histories = getattr(getattr(orchestrator, "object_tracker", None), "track_histories", None)
        active_tracks = len(histories) if isinstance(histories, dict) else None

    return StatusResponse(
        is_someone_home=state.is_someone_home,
        current_occupancy=state.current_occupancy,
        last_updated=state.last_updated or "",
        last_processed_frame=FrameRegistry.get_last_timestamp_iso(),
        system_state=system_state,
        current_session_id=current_session_id,
        full_luminance=full_lum,
        roi_luminance=roi_lum,
        effective_fps=eff_fps,
        active_tracks=active_tracks,
        moving_active_tracks=moving_active_tracks,
        last_motion_detected=last_motion_detected,
        cooldown_counter=cooldown_counter,
        model_name=CONFIG.model_name,
        near_miss_count=near_miss_count,
        state_changed_at=state_changed_at,
        crossing_mode=CONFIG.crossing_mode,
        tracker_point=CONFIG.tracker_point,
        trigger_mode=CONFIG.trigger_mode,
        daemon_version=__version__,
        uptime_seconds=round(time.monotonic() - _SERVER_START_MONOTONIC, 2),
    )


def _event_to_log_item(
    e: DatabaseEvent,
    clip_index: Optional[ClipDirIndex] = None,
) -> EventLogItem:
    raw_clip = getattr(e, "clip_path", None)
    resolved_clip: Optional[str] = None
    if raw_clip:
        if os.path.isfile(raw_clip):
            resolved_clip = raw_clip
        else:
            # Exact-only fallback inside configured clip_dir so a deleted clip never matches a different one
            base_clip = os.path.basename(raw_clip)
            if clip_index is not None:
                resolved_clip = clip_index.resolve(base_clip, allow_prefix_match=False)
            else:
                resolved_clip = resolve_clip_on_disk(
                    CONFIG.diagnostic_clip_dir,
                    base_clip,
                    allow_prefix_match=False,
                )
    elif e.snapshot_path:
        if clip_index is not None:
            resolved_clip = clip_index.derive_from_snapshot(e.snapshot_path)
        else:
            resolved_clip = derive_clip_from_snapshot(CONFIG.diagnostic_clip_dir, e.snapshot_path)
        if resolved_clip and hasattr(db_manager, "update_event_clip_path"):
            try:
                db_manager.update_event_clip_path(e.id, resolved_clip)
            except Exception as exc:
                logger.debug(f"Failed to backfill clip_path for event {e.id}: {exc}")

    data = asdict(e)
    data["clip_path"] = resolved_clip
    data["has_clip"] = bool(resolved_clip)
    return EventLogItem(**data)


def _publish_mutation_sse(event_id: int) -> None:
    if event_broadcaster.subscriber_count() <= 0:
        return
    try:
        ev = db_manager.get_event_by_id(event_id)
        if ev is not None:
            event_broadcaster.publish("activity", _event_to_log_item(ev).model_dump())
        event_broadcaster.publish("status", _build_status_response().model_dump())
    except Exception as exc:
        logger.debug(f"Failed to publish SSE mutation event: {exc}")


def _load_near_miss_item(meta_path: str) -> Optional[NearMissItem]:
    nm_dir = os.path.dirname(meta_path)
    meta_filename = os.path.basename(meta_path)
    with open(meta_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        logger.warning(f"Skipping non-object near-miss metadata file: {meta_filename}")
        return None
    clip_path = data.get("clip_path")
    clip_filename = os.path.basename(clip_path) if isinstance(clip_path, str) and clip_path else None
    data["clip_filename"] = clip_filename
    data["meta_filename"] = meta_filename

    thumb = data.get("thumbnail_filename")
    if isinstance(thumb, str) and thumb:
        thumb_base = os.path.basename(thumb)
        data["thumbnail_filename"] = thumb_base if os.path.exists(os.path.join(nm_dir, thumb_base)) else None
    else:
        stem = os.path.splitext(meta_filename)[0]
        auto_jpg = f"{stem}.jpg"
        data["thumbnail_filename"] = auto_jpg if os.path.exists(os.path.join(nm_dir, auto_jpg)) else None

    if not data.get("rejection_reason"):
        data["rejection_reason"] = None
    return NearMissItem(**data)


def _render_frame_jpeg(
    frame: np.ndarray,
    draw_tripwire: bool = False,
    draw_roi: bool = False,
    enhance_low_light: bool = False,
    enhancement_method: Optional[str] = None,
    width: Optional[int] = None,
    height: Optional[int] = None,
) -> bytes:
    frame = frame.copy()

    if enhance_low_light:
        method = (enhancement_method or CONFIG.low_light_method).lower().strip()
        frame = apply_low_light_enhancement(
            frame,
            method=method,
            clip_limit=CONFIG.clahe_clip_limit,
            grid_size=CONFIG.clahe_grid_size,
            gamma=CONFIG.gamma_value,
            denoise_prefilter=CONFIG.low_light_denoise_prefilter,
        )

    if draw_tripwire:
        h, w, _ = frame.shape
        if CONFIG.crossing_mode == "doorway_corridor" and (CONFIG.approach_zone or CONFIG.doorway_zone):
            draw_corridor_zones(frame, CONFIG.approach_zone, CONFIG.doorway_zone, CONFIG.detection_roi)
        else:
            tx1, ty1 = int(CONFIG.tripwire_line[0][0] * w), int(CONFIG.tripwire_line[0][1] * h)
            tx2, ty2 = int(CONFIG.tripwire_line[1][0] * w), int(CONFIG.tripwire_line[1][1] * h)
            dead_zone_half_px = (CONFIG.tripwire_dead_zone_width * h) / 2.0
            draw_zonal_tripwire(frame, (tx1, ty1), (tx2, ty2), dead_zone_half_px)

    if draw_roi:
        h, w, _ = frame.shape
        if CONFIG.motion_roi is not None and len(CONFIG.motion_roi) >= 2:
            if len(CONFIG.motion_roi) == 2:
                rx1 = int(CONFIG.motion_roi[0][0] * w)
                ry1 = int(CONFIG.motion_roi[0][1] * h)
                rx2 = int(CONFIG.motion_roi[1][0] * w)
                ry2 = int(CONFIG.motion_roi[1][1] * h)
                x_min, x_max = sorted([rx1, rx2])
                y_min, y_max = sorted([ry1, ry2])
                overlay = frame.copy()
                cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (0, 255, 255), -1)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2, cv2.LINE_AA)
            else:
                pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in CONFIG.motion_roi], dtype=np.int32)
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], (0, 255, 255))
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                cv2.polylines(frame, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
        if CONFIG.detection_roi and len(CONFIG.detection_roi) == 4:
            dx1 = int(CONFIG.detection_roi[0] * w)
            dy1 = int(CONFIG.detection_roi[1] * h)
            dx2 = int(CONFIG.detection_roi[2] * w)
            dy2 = int(CONFIG.detection_roi[3] * h)
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(
                frame,
                "DETECTION ROI",
                (dx1 + 6, max(18, dy1 + 18)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )

    if width or height:
        h, w, _ = frame.shape
        target_w = width or int(w * (height / h))
        target_h = height or int(h * (width / w))
        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    ret, jpeg = cv2.imencode(".jpg", frame)
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to encode frame as JPEG.")
    return jpeg.tobytes()


def _format_sse(event: str, data: Dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _scale_polygon(poly: Optional[List[Any]], shape: Optional[Tuple[int, int]]) -> Optional[List[List[float]]]:
    if not poly:
        return None
    if shape is not None:
        h, w = shape
        return [[round(float(p[0]) * w), round(float(p[1]) * h)] for p in poly]
    return [[float(p[0]), float(p[1])] for p in poly]


def _bbox_to_polygon(bbox: Optional[List[float]], shape: Optional[Tuple[int, int]]) -> Optional[List[List[float]]]:
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = bbox
    corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return _scale_polygon(corners, shape)


def _motion_roi_to_polygon(roi: Optional[List[Any]], shape: Optional[Tuple[int, int]]) -> Optional[List[List[float]]]:
    if not roi or len(roi) < 2:
        return None
    if len(roi) == 2:
        x1, y1 = roi[0]
        x2, y2 = roi[1]
        x_min, x_max = sorted([x1, x2])
        y_min, y_max = sorted([y1, y2])
        corners = [(x_min, y_min), (x_max, y_min), (x_max, y_max), (x_min, y_max)]
        return _scale_polygon(corners, shape)
    return _scale_polygon(roi, shape)


@app.get("/health", tags=["Diagnostics"])
def get_health():
    """Lightweight unauthenticated liveness/readiness endpoint."""
    from src.pipeline import OrchestratorRegistry
    orchestrator = OrchestratorRegistry.get_instance()
    if orchestrator is None:
        ok = True
        camera_connected = False
    else:
        running = getattr(orchestrator, "running", True)
        ok = bool(running) if isinstance(running, bool) else True
        reader = getattr(orchestrator, "reader", None)
        camera_connected = bool(reader is not None and getattr(reader, "running", False) is True)
    payload = {
        "ok": ok,
        "camera_connected": camera_connected,
        "uptime_seconds": round(time.monotonic() - _SERVER_START_MONOTONIC, 2),
        "version": __version__,
    }
    return JSONResponse(status_code=200 if ok else 503, content=payload)


@app.get("/status", response_model=StatusResponse, tags=["State"], dependencies=[Depends(_require_read_auth)])
def get_status(response: Response):
    """Retrieves the current presence state of the household."""
    try:
        response.headers["Cache-Control"] = "no-store"
        return _build_status_response()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.get("/events", response_model=List[EventLogItem], tags=["State"], dependencies=[Depends(_require_read_auth)])
def get_events(
    response: Response,
    limit: int = Query(default=10, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    before_id: Optional[int] = Query(default=None, ge=1),
    event_type: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    since: Optional[str] = Query(default=None),
    until: Optional[str] = Query(default=None),
    low_light_only: bool = Query(default=False),
):
    """Retrieves presence transitions with optional filtering, offset, and cursor pagination."""
    parsed_types: Optional[List[str]] = None
    if event_type is not None:
        parsed_types = [t.strip().upper() for t in event_type.split(",") if t.strip()]
        if not parsed_types:
            raise HTTPException(status_code=422, detail="event_type filter must contain at least one type")

    if since is not None:
        try:
            _normalize_iso_for_query(since)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid 'since' ISO-8601 timestamp")

    if until is not None:
        try:
            _normalize_iso_for_query(until)
        except ValueError:
            raise HTTPException(status_code=422, detail="Invalid 'until' ISO-8601 timestamp")

    try:
        no_filters = (
            offset == 0
            and before_id is None
            and parsed_types is None
            and session_id is None
            and since is None
            and until is None
            and not low_light_only
        )
        if no_filters:
            events = db_manager.get_recent_events(limit=limit)
            total = db_manager.count_events()
        else:
            events, total = db_manager.query_events(
                limit=limit,
                offset=offset,
                before_id=before_id,
                event_types=parsed_types,
                session_id=session_id,
                since=since,
                until=until,
                low_light_only=low_light_only,
                low_light_threshold=CONFIG.low_light_threshold,
            )
        response.headers["X-Total-Count"] = str(total)
        needs_index = any(
            (not getattr(e, "clip_path", None) and e.snapshot_path)
            or (getattr(e, "clip_path", None) and not os.path.isfile(e.clip_path))
            for e in events
        )
        clip_index = build_clip_index(CONFIG.diagnostic_clip_dir) if needs_index else None
        return [_event_to_log_item(e, clip_index=clip_index) for e in events]
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.post("/reset", tags=["State"], dependencies=[Depends(_require_mutating_auth)])
def manual_reset(payload: ResetRequest):
    """
    Manually overrides/reconciles the household occupancy state.
    Contradictory payloads are normalized (is_someone_home=False forces occupancy=0;
    is_someone_home=True with occupancy=0 forces occupancy=1).
    """
    try:
        occ = max(0, payload.current_occupancy)
        is_home = payload.is_someone_home
        if not is_home:
            occ = 0
        elif occ == 0:
            occ = 1

        if payload.reason is None:
            event_id = db_manager.force_reset_state(
                is_someone_home=is_home,
                current_occupancy=occ,
            )
        else:
            event_id = db_manager.force_reset_state(
                is_someone_home=is_home,
                current_occupancy=occ,
                reason=payload.reason,
            )
        state = db_manager.get_current_state()
        _publish_mutation_sse(event_id)
        return {
            "status": "success",
            "message": "Presence state manually reset",
            "event_id": event_id,
            "occupancy_status": {
                "is_someone_home": state.is_someone_home,
                "current_occupancy": state.current_occupancy,
                "last_updated": state.last_updated,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.post("/adjust", tags=["State"], dependencies=[Depends(_require_mutating_auth)])
def adjust_occupancy(payload: AdjustRequest):
    """Atomically adjusts household occupancy by +1 or -1 (clamped at 0)."""
    try:
        event_id, state = db_manager.adjust_occupancy(
            delta=payload.delta,
            reason=payload.reason,
        )
        _publish_mutation_sse(event_id)
        return {
            "status": "success",
            "event_id": event_id,
            "occupancy_status": {
                "is_someone_home": state.is_someone_home,
                "current_occupancy": state.current_occupancy,
                "last_updated": state.last_updated,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.get("/stats", tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_stats(window: Literal["24h", "7d", "30d"] = Query(default="24h")):
    """Returns rolling occupancy analytics, step-chart segments, and hourly buckets."""
    delta_map = {
        "24h": timedelta(hours=24),
        "7d": timedelta(days=7),
        "30d": timedelta(days=30),
    }
    now = datetime.now()
    window_start = now - delta_map[window]

    try:
        events_asc, prior_event = db_manager.get_events_in_window(
            window_start.isoformat(), now.isoformat()
        )
        state = db_manager.get_current_state()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

    counts = {
        "enter": 0,
        "leave": 0,
        "porch_visit": 0,
        "inferred_enter": 0,
        "force_reset": 0,
        "near_miss": 0,
    }
    type_key_map = {
        "ENTER": "enter",
        "LEAVE": "leave",
        "PORCH_VISIT": "porch_visit",
        "INFERRED_ENTER": "inferred_enter",
        "FORCE_RESET": "force_reset",
    }

    confidences: List[float] = []
    low_light_event_count = 0
    hourly_map: Dict[str, Dict[str, Any]] = {}

    for ev in events_asc:
        key = type_key_map.get(ev.event_type)
        if key:
            counts[key] += 1
        if ev.confidence is not None:
            confidences.append(float(ev.confidence))
        lum_val = ev.roi_luminance if ev.roi_luminance is not None else ev.luminance
        if lum_val is not None and lum_val < CONFIG.low_light_threshold:
            low_light_event_count += 1
        ev_dt = _parse_db_timestamp(ev.timestamp)
        if ev_dt is not None and ev.event_type in ("ENTER", "LEAVE", "PORCH_VISIT"):
            hour_key = ev_dt.replace(minute=0, second=0, microsecond=0).isoformat()
            bucket = hourly_map.setdefault(
                hour_key, {"hour": hour_key, "enter": 0, "leave": 0, "porch_visit": 0}
            )
            bucket[type_key_map[ev.event_type]] += 1

    # Count near-miss JSON files within [window_start, now]
    nm_dir = CONFIG.near_miss_clip_dir
    if os.path.isdir(nm_dir):
        for meta_path in glob.glob(os.path.join(nm_dir, "*.json")):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if not isinstance(data, dict):
                    continue
                nm_dt = _parse_near_miss_timestamp(data.get("timestamp"))
                if nm_dt is not None and window_start <= nm_dt <= now:
                    counts["near_miss"] += 1
            except Exception:
                continue

    # Determine starting occupancy at window_start
    if prior_event is not None and prior_event.occupancy_after is not None:
        start_occ = max(0, int(prior_event.occupancy_after))
    elif events_asc and events_asc[0].occupancy_before is not None:
        start_occ = max(0, int(events_asc[0].occupancy_before))
    else:
        occ = max(0, int(state.current_occupancy))
        for ev in reversed(events_asc):
            if ev.event_type == "ENTER":
                occ = max(0, occ - 1)
            elif ev.event_type == "LEAVE":
                occ += 1
        start_occ = occ

    # Build step-chart segments across [window_start, now]
    segments: List[Dict[str, Any]] = []
    cur_start = window_start
    cur_occ = start_occ

    def _append_segment(seg_start: datetime, seg_end: datetime, occ_val: int) -> None:
        if seg_end < seg_start:
            return
        if segments and segments[-1]["occupancy"] == occ_val:
            segments[-1]["end"] = seg_end.isoformat()
        else:
            segments.append({
                "start": seg_start.isoformat(),
                "end": seg_end.isoformat(),
                "occupancy": occ_val,
                "is_someone_home": occ_val > 0,
            })

    for ev in events_asc:
        ev_dt = _parse_db_timestamp(ev.timestamp)
        if ev_dt is None:
            continue
        ev_dt = max(window_start, min(now, ev_dt))
        if ev.occupancy_after is not None:
            next_occ = max(0, int(ev.occupancy_after))
        elif ev.event_type == "ENTER":
            next_occ = cur_occ + 1
        elif ev.event_type == "LEAVE":
            next_occ = max(0, cur_occ - 1)
        else:
            next_occ = cur_occ
        if next_occ != cur_occ:
            _append_segment(cur_start, ev_dt, cur_occ)
            cur_start = ev_dt
            cur_occ = next_occ

    _append_segment(cur_start, now, cur_occ)

    occupied_seconds = 0.0
    vacant_seconds = 0.0
    peak_occupancy = cur_occ
    for seg in segments:
        s_dt = _parse_db_timestamp(seg["start"])
        e_dt = _parse_db_timestamp(seg["end"])
        dur = (e_dt - s_dt).total_seconds() if (s_dt and e_dt) else 0.0
        if seg["occupancy"] > 0:
            occupied_seconds += dur
        else:
            vacant_seconds += dur
        if seg["occupancy"] > peak_occupancy:
            peak_occupancy = seg["occupancy"]

    avg_conf = round(sum(confidences) / len(confidences), 4) if confidences else None
    hourly_buckets = [hourly_map[k] for k in sorted(hourly_map.keys())]

    return {
        "window": window,
        "generated_at": now.isoformat(),
        "counts": counts,
        "occupancy_summary": {
            "occupied_seconds": round(occupied_seconds, 2),
            "vacant_seconds": round(vacant_seconds, 2),
            "peak_occupancy": peak_occupancy,
            "average_confidence": avg_conf,
            "low_light_event_count": low_light_event_count,
        },
        "segments": segments,
        "hourly_buckets": hourly_buckets,
    }


@app.get("/config", tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_config():
    """Read-only geometry & non-sensitive runtime configuration introspection."""
    from src.pipeline import OrchestratorRegistry
    orchestrator = OrchestratorRegistry.get_instance()

    _, _, shape = FrameRegistry.get_meta()
    if shape is None and orchestrator is not None:
        tracker_shape = getattr(getattr(orchestrator, "object_tracker", None), "_last_frame_shape", None)
        if (
            isinstance(tracker_shape, tuple)
            and len(tracker_shape) == 2
            and all(isinstance(v, int) and v > 0 for v in tracker_shape)
        ):
            shape = tracker_shape

    coord_space = "pixel" if shape is not None else "normalized"
    camera_res = {"width": int(shape[1]), "height": int(shape[0])} if shape is not None else None

    reconnects = 0
    dropped = 0
    if orchestrator is not None:
        rc = getattr(orchestrator, "rtsp_reconnect_count", 0)
        df = getattr(orchestrator, "dropped_frames", 0)
        if isinstance(rc, (int, float)) and not isinstance(rc, bool):
            reconnects = int(rc)
        if isinstance(df, (int, float)) and not isinstance(df, bool):
            dropped = int(df)

    tripwire_geom = None
    if CONFIG.tripwire_line and (CONFIG.crossing_mode != "doorway_corridor" or not (CONFIG.approach_zone or CONFIG.doorway_zone)):
        tripwire_geom = _scale_polygon(CONFIG.tripwire_line, shape)

    return {
        "daemon_version": __version__,
        "uptime_seconds": round(time.monotonic() - _SERVER_START_MONOTONIC, 2),
        "crossing_mode": CONFIG.crossing_mode,
        "trigger_mode": CONFIG.trigger_mode,
        "tracker_point": CONFIG.tracker_point,
        "model_name": CONFIG.model_name,
        "camera_resolution": camera_res,
        "thresholds": {
            "confidence": CONFIG.tracker_confidence,
            "low_light_luminance": CONFIG.low_light_threshold,
            "min_track_frames": CONFIG.min_track_frames,
            "detection_containment_threshold": CONFIG.detection_containment_threshold,
        },
        "geometry": {
            "coordinate_space": coord_space,
            "detection_roi": _bbox_to_polygon(CONFIG.detection_roi, shape),
            "motion_roi": _motion_roi_to_polygon(CONFIG.motion_roi, shape),
            "doorway_zone": _scale_polygon(CONFIG.doorway_zone, shape),
            "approach_zone": _scale_polygon(CONFIG.approach_zone, shape),
            "tripwire_line": tripwire_geom,
        },
        "health": {
            "rtsp_reconnect_count": reconnects,
            "dropped_frames": dropped,
            "storage_mb": _get_storage_mb(),
        },
    }


@app.get("/snapshot/{filename}", tags=["Snapshots"], dependencies=[Depends(_require_read_auth)])
def get_snapshot(filename: str):
    """Serves a captured face/body crop snapshot directly."""
    filepath = _safe_resolve_path(CONFIG.snapshot_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(filepath, headers=_IMMUTABLE_HEADERS)


@app.get("/clip/{filename}", tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_clip(filename: str):
    """
    Serves a captured diagnostic video clip directly.
    Supports prefix matching to resolve microsecond drift and on-demand
    H.264 web transcoding for HTML5 video element compatibility.
    """
    # Validate filename and extension safely before resolving (exact or prefix match)
    _safe_resolve_path(CONFIG.diagnostic_clip_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    if filename.startswith(".") or ext not in {".mp4", ".avi"}:
        raise HTTPException(status_code=400, detail="Unsupported clip file type")
    filepath = resolve_clip_on_disk(CONFIG.diagnostic_clip_dir, filename, allow_prefix_match=True)
    if not filepath:
        raise HTTPException(status_code=404, detail="Clip not found")

    return _serve_web_video(filepath, CONFIG.diagnostic_clip_dir)


@app.get("/near_misses", response_model=List[NearMissItem], tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_near_misses(
    response: Response,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
):
    """Lists recorded near-miss diagnostic metadata items sorted newest-first with pagination."""
    nm_dir = CONFIG.near_miss_clip_dir
    if not os.path.isdir(nm_dir):
        response.headers["X-Total-Count"] = "0"
        return []

    items: List[NearMissItem] = []
    for meta_path in glob.glob(os.path.join(nm_dir, "*.json")):
        meta_filename = os.path.basename(meta_path)
        try:
            item = _load_near_miss_item(meta_path)
            if item is not None:
                items.append(item)
        except Exception as exc:
            logger.warning(f"Skipping malformed near-miss metadata file {meta_filename}: {exc}")

    items.sort(key=lambda item: (item.timestamp or "", item.meta_filename), reverse=True)
    response.headers["X-Total-Count"] = str(len(items))
    return items[offset : offset + limit]


@app.get("/near_miss/thumb/{thumbnail_filename}", tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_near_miss_thumbnail(thumbnail_filename: str):
    """Serves a near-miss JPEG thumbnail image."""
    filepath = _safe_resolve_path(CONFIG.near_miss_clip_dir, thumbnail_filename)
    ext = os.path.splitext(thumbnail_filename)[1].lower()
    if thumbnail_filename.startswith(".") or ext not in {".jpg", ".jpeg"}:
        raise HTTPException(status_code=400, detail="Unsupported thumbnail file type")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Near-miss thumbnail not found")
    return FileResponse(filepath, media_type="image/jpeg", headers=_IMMUTABLE_HEADERS)


@app.get("/near_miss/{filename}", tags=["Diagnostics"], dependencies=[Depends(_require_read_auth)])
def get_near_miss_file(filename: str):
    """Serves a near-miss diagnostic JSON metadata file or web-transcoded video clip."""
    filepath = _safe_resolve_path(CONFIG.near_miss_clip_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    if filename.startswith(".") or ext not in {".json", ".mp4", ".avi"}:
        raise HTTPException(status_code=400, detail="Unsupported near-miss file type")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Near-miss file not found")
    if ext == ".json":
        return FileResponse(filepath, media_type="application/json", headers=_NO_CACHE_HEADERS)
    return _serve_web_video(filepath, CONFIG.near_miss_clip_dir)


@app.post("/near_misses/{meta_filename}/label", response_model=NearMissItem, tags=["Diagnostics"], dependencies=[Depends(_require_mutating_auth)])
def label_near_miss(meta_filename: str, payload: NearMissLabelRequest):
    """Writes a ground-truth triage label into a near-miss metadata JSON file atomically."""
    nm_dir = CONFIG.near_miss_clip_dir
    filepath = _safe_resolve_path(nm_dir, meta_filename)
    if meta_filename.startswith(".") or os.path.splitext(meta_filename)[1].lower() != ".json":
        raise HTTPException(status_code=400, detail="Invalid metadata file type")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Near-miss metadata not found")

    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise HTTPException(status_code=400, detail="Malformed metadata file")
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to read metadata: {exc}")

    data["label"] = payload.label
    if payload.notes is not None:
        data["notes"] = payload.notes

    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=nm_dir,
            prefix=f".{meta_filename}.",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = tmp_file.name
            json.dump(data, tmp_file, indent=2)
        os.replace(tmp_path, filepath)
        tmp_path = None
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to write metadata: {exc}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    item = _load_near_miss_item(filepath)
    if item is None:
        raise HTTPException(status_code=500, detail="Failed to reload metadata")
    return item


@app.delete("/near_misses/{meta_filename}", tags=["Diagnostics"], dependencies=[Depends(_require_mutating_auth)])
def delete_near_miss(meta_filename: str):
    """Deletes a near-miss metadata JSON file along with its companion clip, thumbnail, and web cache."""
    nm_dir = CONFIG.near_miss_clip_dir
    filepath = _safe_resolve_path(nm_dir, meta_filename)
    if meta_filename.startswith(".") or os.path.splitext(meta_filename)[1].lower() != ".json":
        raise HTTPException(status_code=400, detail="Invalid metadata file type")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Near-miss metadata not found")

    stem = os.path.splitext(meta_filename)[0]
    candidates = {
        meta_filename,
        f"{stem}.mp4",
        f"{stem}.avi",
        f"{stem}.jpg",
        f"{stem}.jpeg",
    }
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            clip_path = data.get("clip_path")
            if isinstance(clip_path, str) and clip_path:
                candidates.add(os.path.basename(clip_path))
            thumb_name = data.get("thumbnail_filename")
            if isinstance(thumb_name, str) and thumb_name:
                candidates.add(os.path.basename(thumb_name))
    except Exception:
        pass

    for cand in candidates:
        try:
            target = _safe_resolve_path(nm_dir, cand)
            if os.path.isfile(target):
                os.remove(target)
        except HTTPException:
            continue
        except OSError as exc:
            logger.warning(f"Failed removing near-miss file {cand}: {exc}")

    # Remove cached H.264 transcode if present
    cache_dir = os.path.join(nm_dir, ".web_cache")
    if os.path.isdir(cache_dir):
        for cand_stem in {stem, *(os.path.splitext(c)[0] for c in candidates)}:
            cached_name = f"{cand_stem}_h264.mp4"
            try:
                cached_target = _safe_resolve_path(cache_dir, cached_name)
                if os.path.isfile(cached_target):
                    os.remove(cached_target)
            except (HTTPException, OSError):
                continue

    from src.pipeline import OrchestratorRegistry
    orchestrator = OrchestratorRegistry.get_instance()
    if orchestrator is not None:
        lock = getattr(orchestrator, "lock", None)
        if lock is not None and hasattr(lock, "__enter__"):
            with lock:
                cur_nm = getattr(orchestrator, "near_miss_count", None)
                if isinstance(cur_nm, int) and not isinstance(cur_nm, bool) and cur_nm > 0:
                    orchestrator.near_miss_count = cur_nm - 1
        else:
            cur_nm = getattr(orchestrator, "near_miss_count", None)
            if isinstance(cur_nm, int) and not isinstance(cur_nm, bool) and cur_nm > 0:
                orchestrator.near_miss_count = cur_nm - 1

    return {"status": "deleted", "meta_filename": meta_filename}


@app.get("/frame", tags=["Stream"], dependencies=[Depends(_require_read_auth)])
def get_current_frame(
    request: Request,
    draw_tripwire: bool = Query(default=False, description="Draw the tripwire line and inside direction vector on the frame"),
    draw_roi: bool = Query(default=False, description="Draw the motion detection Region of Interest (ROI) polygon/bounding box on the frame"),
    enhance_low_light: bool = Query(default=False, description="Apply low-light contrast enhancement (CLAHE/Gamma) to the returned frame"),
    enhancement_method: Optional[str] = Query(default=None, description="Optional override for low-light enhancement method ('clahe', 'gamma', 'both')"),
    width: Optional[int] = Query(default=None, ge=1, description="Optional target width for resizing"),
    height: Optional[int] = Query(default=None, ge=1, description="Optional target height for resizing"),
):
    """Retrieves the current real-time frame from the video stream with conditional ETag caching."""
    from src.pipeline import OrchestratorRegistry
    seq, ts_iso, _ = FrameRegistry.get_meta()
    eff_method = (enhancement_method or CONFIG.low_light_method).lower().strip() if enhance_low_light else "none"

    headers: Dict[str, str] = {"Cache-Control": "no-store"}
    if ts_iso:
        headers["X-Frame-Timestamp"] = ts_iso

    orchestrator = OrchestratorRegistry.get_instance()
    if orchestrator is not None:
        histories = getattr(getattr(orchestrator, "object_tracker", None), "track_histories", None)
        if isinstance(histories, dict):
            headers["X-Active-Tracks"] = str(len(histories))
        eff_fps = getattr(orchestrator, "effective_fps", None)
        if isinstance(eff_fps, (int, float)) and not isinstance(eff_fps, bool):
            headers["X-Effective-FPS"] = f"{float(eff_fps):.2f}"
        roi_lum = getattr(orchestrator, "last_roi_luminance", None)
        if isinstance(roi_lum, (int, float)) and not isinstance(roi_lum, bool):
            headers["X-ROI-Luminance"] = f"{float(roi_lum):.2f}"

    if seq > 0:
        etag = f'"{seq}-{int(draw_tripwire)}-{int(draw_roi)}-{int(enhance_low_light)}-{eff_method}-{width or 0}x{height or 0}"'
        headers["ETag"] = etag
        if _etag_matches(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers=headers)

    frame = FrameRegistry.get_frame()
    if frame is None:
        rtsp_url = CONFIG.rtsp_url
        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            raise HTTPException(status_code=503, detail="Camera stream is offline or unavailable.")
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise HTTPException(status_code=503, detail="Failed to retrieve frame from camera stream.")

    jpeg_bytes = _render_frame_jpeg(
        frame,
        draw_tripwire=draw_tripwire,
        draw_roi=draw_roi,
        enhance_low_light=enhance_low_light,
        enhancement_method=enhancement_method,
        width=width,
        height=height,
    )
    return Response(content=jpeg_bytes, media_type="image/jpeg", headers=headers)


@app.get("/stream/events", tags=["Stream"], dependencies=[Depends(_require_read_auth)])
async def stream_events(request: Request):
    """Server-Sent Events endpoint pushing real-time status, activity, and near-miss updates."""
    if _streams_shutting_down or event_broadcaster.is_shutting_down():
        raise HTTPException(status_code=503, detail="Server is shutting down")
    loop = asyncio.get_running_loop()
    queue = event_broadcaster.subscribe(loop)
    if queue is None:
        detail = (
            "Server is shutting down"
            if (_streams_shutting_down or event_broadcaster.is_shutting_down())
            else "Too many active SSE subscribers"
        )
        raise HTTPException(status_code=503, detail=detail)

    async def event_generator():
        last_heartbeat = time.monotonic()
        last_keepalive = time.monotonic()
        try:
            if _streams_shutting_down or event_broadcaster.is_shutting_down():
                return
            initial_status = await asyncio.to_thread(_build_status_response)
            yield _format_sse("status", initial_status.model_dump())
            while True:
                if _streams_shutting_down or event_broadcaster.is_shutting_down() or await request.is_disconnected():
                    break
                now = time.monotonic()
                rem_hb = SSE_HEARTBEAT_SECONDS - (now - last_heartbeat)
                rem_ka = SSE_KEEPALIVE_SECONDS - (now - last_keepalive)
                timeout = max(0.01, min(rem_hb, rem_ka))
                try:
                    item = await asyncio.wait_for(queue.get(), timeout=timeout)
                    if item is None:
                        break
                    event_name, data = item
                    yield _format_sse(event_name, data)
                    now = time.monotonic()
                    if event_name == "status":
                        last_heartbeat = now
                except asyncio.TimeoutError:
                    if _streams_shutting_down or event_broadcaster.is_shutting_down() or await request.is_disconnected():
                        break
                    now = time.monotonic()
                    if (now - last_heartbeat) >= SSE_HEARTBEAT_SECONDS:
                        hb_status = await asyncio.to_thread(_build_status_response)
                        yield _format_sse("status", hb_status.model_dump())
                        last_heartbeat = now
                    if (now - last_keepalive) >= SSE_KEEPALIVE_SECONDS:
                        yield ": keepalive\n\n"
                        last_keepalive = now
        except asyncio.CancelledError:
            pass
        finally:
            event_broadcaster.unsubscribe(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.get("/stream/mjpeg", tags=["Stream"], dependencies=[Depends(_require_read_auth)])
async def stream_mjpeg(
    request: Request,
    draw_tripwire: bool = Query(default=False),
    draw_roi: bool = Query(default=False),
    enhance_low_light: bool = Query(default=False),
    enhancement_method: Optional[str] = Query(default=None),
    width: Optional[int] = Query(default=None, ge=1),
    height: Optional[int] = Query(default=None, ge=1),
    fps: float = Query(default=5.0, gt=0.0, le=10.0),
):
    """Low-overhead MJPEG live video stream capped at 10 FPS and 4 concurrent viewers."""
    global _mjpeg_viewers
    loop = asyncio.get_running_loop()
    shutdown_ev = asyncio.Event()
    waiter = (loop, shutdown_ev)
    with _mjpeg_lock:
        if _streams_shutting_down or _mjpeg_viewers >= MAX_MJPEG_VIEWERS:
            raise HTTPException(status_code=503, detail="Too many active MJPEG viewers" if not _streams_shutting_down else "Server is shutting down")
        _mjpeg_viewers += 1
        _mjpeg_shutdown_events.add(waiter)

    interval = 1.0 / float(fps)

    async def mjpeg_generator():
        global _mjpeg_viewers
        last_seq = -1
        cached_jpeg: Optional[bytes] = None
        try:
            while True:
                if _streams_shutting_down or shutdown_ev.is_set() or await request.is_disconnected():
                    break
                frame, seq, _ = FrameRegistry.get_frame_with_meta()
                if frame is not None:
                    if seq == last_seq and seq > 0 and cached_jpeg is not None:
                        jpeg_bytes = cached_jpeg
                    else:
                        jpeg_bytes = await asyncio.to_thread(
                            _render_frame_jpeg,
                            frame,
                            draw_tripwire,
                            draw_roi,
                            enhance_low_light,
                            enhancement_method,
                            width,
                            height,
                        )
                        last_seq = seq
                        cached_jpeg = jpeg_bytes
                    header = (
                        f"--frame\r\n"
                        f"Content-Type: image/jpeg\r\n"
                        f"Content-Length: {len(jpeg_bytes)}\r\n\r\n"
                    ).encode("ascii")
                    yield header + jpeg_bytes + b"\r\n"
                try:
                    await asyncio.wait_for(shutdown_ev.wait(), timeout=interval)
                    break
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            with _mjpeg_lock:
                _mjpeg_shutdown_events.discard(waiter)
                _mjpeg_viewers = max(0, _mjpeg_viewers - 1)

    return StreamingResponse(
        mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
        headers={"Cache-Control": "no-store"},
    )


@app.post("/webhook/trigger_motion", tags=["Trigger"], dependencies=[Depends(_require_mutating_auth)])
def trigger_motion_event():
    """Endpoint for Scrypted/external webhooks to trigger on-demand stream processing upon motion detection."""
    if CONFIG.trigger_mode != "event":
        raise HTTPException(status_code=400, detail="System is not in on-demand 'event' trigger mode.")

    from src.pipeline import OrchestratorRegistry
    orchestrator = OrchestratorRegistry.get_instance()
    if orchestrator is None:
        raise HTTPException(status_code=503, detail="CCTV monitoring orchestrator is not running or initialized.")

    orchestrator.trigger_event_window(duration=CONFIG.event_stream_duration)
    return {
        "status": "success",
        "message": "On-demand stream processing triggered",
        "active_until": orchestrator.active_until,
    }
