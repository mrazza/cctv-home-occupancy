import os
import re
import glob
import json
import logging
import subprocess
import tempfile
import cv2
import numpy as np
from dataclasses import asdict
from fastapi import FastAPI, HTTPException, Query, Response
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any
from src.config import CONFIG
from src.database import DatabaseManager
from src.pipeline import FrameRegistry
from src.visualization import (
    calculate_arrow_endpoint,
    compute_dead_zone_lines,
    draw_zonal_tripwire,
    draw_corridor_zones,
    draw_tracked_person,
)
from src.preprocessing import enhance_low_light as apply_low_light_enhancement

app = FastAPI(
    title="House Presence Monitoring API",
    description="API to query real-time occupancy and enter/exit events from local CCTV feed.",
    version="0.1.0"
)
logger = logging.getLogger(__name__)

# Initialize Database Manager
db_manager = DatabaseManager(CONFIG.db_path)

# Ensure snapshot directory exists
os.makedirs(CONFIG.snapshot_dir, exist_ok=True)
# Mount snapshots as static files so they can be retrieved over HTTP/HTTPS by Mattermost
app.mount("/snapshots", StaticFiles(directory=CONFIG.snapshot_dir), name="snapshots")

# Mount diagnostic clips directory if enabled
if CONFIG.diagnostic_clip_enabled:
    os.makedirs(CONFIG.diagnostic_clip_dir, exist_ok=True)
    app.mount("/clips", StaticFiles(directory=CONFIG.diagnostic_clip_dir), name="clips")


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
        return FileResponse(web_filepath, media_type="video/mp4")

    media_type = "video/x-msvideo" if filepath.lower().endswith(".avi") else "video/mp4"
    return FileResponse(filepath, media_type=media_type)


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
    model_name: Optional[str] = Field(default=None, description="Configured YOLO model name")
    near_miss_count: Optional[int] = Field(default=None, description="Count of ROI tracks that expired without emitting an event in this session")
    state_changed_at: Optional[str] = Field(default=None, description="ISO Timestamp of the last IDLE <-> ACTIVE pipeline state transition")
    crossing_mode: Optional[str] = Field(default=None, description="Configured crossing engine mode ('dual_zone' or 'doorway_corridor')")
    tracker_point: Optional[str] = Field(default=None, description="Configured bounding box anchor point ('bottom_center', 'upper_torso', or 'centroid')")
    trigger_mode: Optional[str] = Field(default=None, description="Configured stream trigger mode ('continuous' or 'event')")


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
    meta_filename: str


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


class ResetRequest(BaseModel):
    is_someone_home: bool = Field(..., description="Corrected presence state")
    current_occupancy: int = Field(0, ge=0, description="Corrected occupancy count")


@app.get("/status", response_model=StatusResponse, tags=["State"])
def get_status():
    """Retrieves the current presence state of the household."""
    try:
        state = db_manager.get_current_state()
        
        from src.pipeline import OrchestratorRegistry
        orchestrator = OrchestratorRegistry.get_instance()
        system_state = orchestrator.state if orchestrator is not None else "OFFLINE"
        current_session_id = orchestrator.object_tracker.session_id if orchestrator is not None else None

        full_lum = None
        roi_lum = None
        eff_fps = None
        active_tracks = None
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
            model_name=CONFIG.model_name,
            near_miss_count=near_miss_count,
            state_changed_at=state_changed_at,
            crossing_mode=CONFIG.crossing_mode,
            tracker_point=CONFIG.tracker_point,
            trigger_mode=CONFIG.trigger_mode,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.get("/events", response_model=List[EventLogItem], tags=["State"])
def get_events(limit: int = Query(default=10, ge=1, le=100)):
    """Retrieves the list of recent presence transitions."""
    try:
        events = db_manager.get_recent_events(limit=limit)
        return [EventLogItem(**asdict(e)) for e in events]
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.post("/reset", tags=["State"])
def manual_reset(payload: ResetRequest):
    """
    Manually overrides/reconciles the household occupancy state.
    Use this if state tracking gets out of sync (e.g. multiple people crossing together).
    """
    try:
        event_id = db_manager.force_reset_state(
            is_someone_home=payload.is_someone_home,
            current_occupancy=payload.current_occupancy
        )
        return {
            "status": "success",
            "message": "Presence state manually reset",
            "event_id": event_id
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")


@app.get("/snapshot/{filename}", tags=["Snapshots"])
def get_snapshot(filename: str):
    """Serves a captured face/body crop snapshot directly."""
    filepath = _safe_resolve_path(CONFIG.snapshot_dir, filename)
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(filepath)


@app.get("/clip/{filename}", tags=["Diagnostics"])
def get_clip(filename: str):
    """
    Serves a captured diagnostic video clip directly.
    Supports prefix matching to resolve microsecond drift and on-demand
    H.264 web transcoding for HTML5 video element compatibility.
    """
    # 1. Resolve file path securely (exact or prefix match to resolve microsecond drift)
    filepath = _safe_resolve_path(CONFIG.diagnostic_clip_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    if filename.startswith(".") or ext not in {".mp4", ".avi"}:
        raise HTTPException(status_code=400, detail="Unsupported clip file type")
    if not os.path.exists(filepath):
        safe_name = os.path.basename(filename)
        base, raw_ext = os.path.splitext(safe_name)
        matches = []
        m = re.match(r"^(?P<head>.+)_(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<us>\d{6}))?$", base)
        if m:
            head = m.group("head")
            date_part = m.group("date")
            time_part = m.group("time")
            sec_prefix = f"{head}_{date_part}_{time_part}"
            matches = sorted(
                glob.glob(os.path.join(CONFIG.diagnostic_clip_dir, f"{glob.escape(sec_prefix)}*{glob.escape(raw_ext)}"))
            )
            if not matches:
                # Keeps event_type (including underscored types like 'porch_visit'), tracker ID, and YYYYMMDD date
                date_prefix = f"{head}_{date_part}_"
                matches = sorted(
                    glob.glob(os.path.join(CONFIG.diagnostic_clip_dir, f"{glob.escape(date_prefix)}*{glob.escape(raw_ext)}"))
                )
        if matches:
            filepath = matches[0]
        else:
            raise HTTPException(status_code=404, detail="Clip not found")

    # 2. Serve via shared H.264 web cache helper
    return _serve_web_video(filepath, CONFIG.diagnostic_clip_dir)


@app.get("/near_misses", response_model=List[NearMissItem], tags=["Diagnostics"])
def get_near_misses(limit: int = Query(default=20, ge=1, le=100)):
    """Lists recorded near-miss diagnostic metadata items sorted newest-first."""
    nm_dir = CONFIG.near_miss_clip_dir
    if not os.path.isdir(nm_dir):
        return []

    items: List[NearMissItem] = []
    for meta_path in glob.glob(os.path.join(nm_dir, "*.json")):
        meta_filename = os.path.basename(meta_path)
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, dict):
                logger.warning(f"Skipping non-object near-miss metadata file: {meta_filename}")
                continue
            clip_path = data.get("clip_path")
            clip_filename = os.path.basename(clip_path) if isinstance(clip_path, str) and clip_path else None
            data["clip_filename"] = clip_filename
            data["meta_filename"] = meta_filename
            items.append(NearMissItem(**data))
        except Exception as exc:
            logger.warning(f"Skipping malformed near-miss metadata file {meta_filename}: {exc}")

    items.sort(key=lambda item: (item.timestamp or "", item.meta_filename), reverse=True)
    return items[:limit]


@app.get("/near_miss/{filename}", tags=["Diagnostics"])
def get_near_miss_file(filename: str):
    """Serves a near-miss diagnostic JSON metadata file or web-transcoded video clip."""
    filepath = _safe_resolve_path(CONFIG.near_miss_clip_dir, filename)
    ext = os.path.splitext(filename)[1].lower()
    if filename.startswith(".") or ext not in {".json", ".mp4", ".avi"}:
        raise HTTPException(status_code=400, detail="Unsupported near-miss file type")
    if not os.path.exists(filepath):
        raise HTTPException(status_code=404, detail="Near-miss file not found")
    if ext == ".json":
        return FileResponse(filepath, media_type="application/json")
    return _serve_web_video(filepath, CONFIG.near_miss_clip_dir)


@app.get("/frame", tags=["Stream"])
def get_current_frame(
    draw_tripwire: bool = Query(default=False, description="Draw the tripwire line and inside direction vector on the frame"),
    draw_roi: bool = Query(default=False, description="Draw the motion detection Region of Interest (ROI) polygon/bounding box on the frame"),
    enhance_low_light: bool = Query(default=False, description="Apply low-light contrast enhancement (CLAHE/Gamma) to the returned frame"),
    enhancement_method: Optional[str] = Query(default=None, description="Optional override for low-light enhancement method ('clahe', 'gamma', 'both')"),
    width: Optional[int] = Query(default=None, ge=1, description="Optional target width for resizing"),
    height: Optional[int] = Query(default=None, ge=1, description="Optional target height for resizing")
):
    """
    Retrieves the current real-time frame from the video stream.

    Args:
        draw_tripwire: If True, overlay the tripwire line, start/end points, direction vector, and dead zone.
        draw_roi: If True, overlay the motion detection Region of Interest (ROI) boundary.
        width: Optional pixel width for resizing the response image.
        height: Optional pixel height for resizing the response image.

    Returns:
        FastAPI Response object containing JPEG-encoded image.
    """
    # 1. Fetch from shared frame registry
    frame = FrameRegistry.get_frame()
    
    # 2. Fallback if pipeline is not running
    if frame is None:
        rtsp_url = CONFIG.rtsp_url
        cap = cv2.VideoCapture(rtsp_url)
        if not cap.isOpened():
            raise HTTPException(status_code=503, detail="Camera stream is offline or unavailable.")
        ret, frame = cap.read()
        cap.release()
        if not ret or frame is None:
            raise HTTPException(status_code=503, detail="Failed to retrieve frame from camera stream.")

    frame = frame.copy()

    # 2b. Optional: Apply low-light contrast enhancement if requested
    if enhance_low_light:
        method = (enhancement_method or CONFIG.low_light_method).lower().strip()
        frame = apply_low_light_enhancement(
            frame,
            method=method,
            clip_limit=CONFIG.clahe_clip_limit,
            grid_size=CONFIG.clahe_grid_size,
            gamma=CONFIG.gamma_value,
            denoise_prefilter=CONFIG.low_light_denoise_prefilter
        )

    # 3. Optional: Draw Tripwire / Corridor Zones Overlay
    if draw_tripwire:
        h, w, _ = frame.shape
        if CONFIG.crossing_mode == "doorway_corridor" and (CONFIG.approach_zone or CONFIG.doorway_zone):
            draw_corridor_zones(frame, CONFIG.approach_zone, CONFIG.doorway_zone, CONFIG.detection_roi)
        else:
            tx1, ty1 = int(CONFIG.tripwire_line[0][0] * w), int(CONFIG.tripwire_line[0][1] * h)
            tx2, ty2 = int(CONFIG.tripwire_line[1][0] * w), int(CONFIG.tripwire_line[1][1] * h)
            pt_A = (tx1, ty1)
            pt_B = (tx2, ty2)
            dead_zone_half_px = (CONFIG.tripwire_dead_zone_width * h) / 2.0
            draw_zonal_tripwire(frame, pt_A, pt_B, dead_zone_half_px)

    # 3b. Optional: Draw ROI Overlay
    if draw_roi:
        h, w, _ = frame.shape
        if CONFIG.motion_roi is not None and len(CONFIG.motion_roi) >= 2:
            if len(CONFIG.motion_roi) == 2:
                # Rectangle / bounding box ROI
                rx1 = int(CONFIG.motion_roi[0][0] * w)
                ry1 = int(CONFIG.motion_roi[0][1] * h)
                rx2 = int(CONFIG.motion_roi[1][0] * w)
                ry2 = int(CONFIG.motion_roi[1][1] * h)
                x_min, x_max = sorted([rx1, rx2])
                y_min, y_max = sorted([ry1, ry2])
                
                # Semi-transparent overlay inside rectangle
                overlay = frame.copy()
                cv2.rectangle(overlay, (x_min, y_min), (x_max, y_max), (0, 255, 255), -1)
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                # Outline
                cv2.rectangle(frame, (x_min, y_min), (x_max, y_max), (0, 255, 255), 2, cv2.LINE_AA)
            else:
                # Polygon ROI
                pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in CONFIG.motion_roi], dtype=np.int32)
                
                # Semi-transparent overlay inside polygon
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], (0, 255, 255))
                cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
                # Outline
                cv2.polylines(frame, [pts], True, (0, 255, 255), 2, cv2.LINE_AA)
        if CONFIG.detection_roi and len(CONFIG.detection_roi) == 4:
            dx1 = int(CONFIG.detection_roi[0] * w)
            dy1 = int(CONFIG.detection_roi[1] * h)
            dx2 = int(CONFIG.detection_roi[2] * w)
            dy2 = int(CONFIG.detection_roi[3] * h)
            cv2.rectangle(frame, (dx1, dy1), (dx2, dy2), (255, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(frame, "DETECTION ROI", (dx1 + 6, max(18, dy1 + 18)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 1, cv2.LINE_AA)

    # 4. Optional: Resize frame
    if width or height:
        h, w, _ = frame.shape
        target_w = width or int(w * (height / h))
        target_h = height or int(h * (width / w))
        frame = cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_AREA)

    # 5. Encode to JPEG
    ret, jpeg = cv2.imencode(".jpg", frame)
    if not ret:
        raise HTTPException(status_code=500, detail="Failed to encode frame as JPEG.")
        
    return Response(content=jpeg.tobytes(), media_type="image/jpeg")


@app.post("/webhook/trigger_motion", tags=["Trigger"])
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
        "active_until": orchestrator.active_until
    }
