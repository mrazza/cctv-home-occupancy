import os
import json
from typing import Optional, Union
from pydantic import BaseModel, Field

class CameraConfig(BaseModel):
    rtsp_url: str = Field(default="rtsp://localhost:8554/nest-cam", description="RTSP URL for the camera stream")
    model_name: str = Field(default="yolov8n.pt", description="YOLO model configuration name or local PT path")
    fps_limit: int = Field(default=10, description="Target frames per second to process")
    video_buffer_size: int = Field(default=1, description="Size of the OpenCV VideoCapture buffer queue")
    yolo_imgsz: Union[int, list[int]] = Field(default=640, description="Image size (resolution) for YOLO inference")
    yolo_device: Optional[str] = Field(default=None, description="Device to run YOLO model on (e.g. 'cpu', 'cuda', '0')")
    aspect_ratio_override: Optional[float] = Field(
        default=None, 
        description="Optional manual display aspect ratio override (e.g. 1.7778 for 16:9 or 1.3333 for 4:3). "
                    "If set, the stream will be resized to match this aspect ratio. "
                    "If null, the system attempts to auto-detect using stream metadata (SAR)."
    )
    
    # API Server Settings
    host: str = Field(default="0.0.0.0", description="IP address to bind the API server to")
    port: int = Field(default=8000, description="Port to bind the API server to")
    api_token: Optional[str] = Field(default=None, description="Optional API token (CCTV_API_TOKEN) for protecting mutating/API endpoints")
    api_auth_all_routes: bool = Field(default=False, description="When true and api_token is set, also require auth on read and stream endpoints (excluding /health)")
    
    # Logging Settings
    log_level: str = Field(default="INFO", description="Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)")
    log_file: Optional[str] = Field(default="logs/cctv.log", description="Path to log file (set to null/None to disable file logging)")
    log_max_bytes: int = Field(default=10 * 1024 * 1024, description="Maximum size in bytes per rotating log file")
    log_backup_count: int = Field(default=5, description="Number of rotated backup log files to retain")
    
    # Trigger Mode
    trigger_mode: str = Field(default="continuous", description="Trigger mode: 'continuous' or 'event'")
    event_stream_duration: int = Field(default=45, description="Duration in seconds to keep stream active after a trigger event")
    
    # Motion Detection Parameters (Fast Stage)
    motion_threshold: float = Field(default=0.005, description="Fraction of frame pixels changed to trigger motion (0.0 to 1.0)")
    motion_min_contour_area: int = Field(default=500, description="Minimum contour area for motion detection")
    background_alpha: float = Field(default=0.05, description="Accumulator update speed for background subtraction")
    motion_cooldown_frames: int = Field(default=150, description="Number of idle frames before returning to fast motion detection stage")
    motion_roi: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Region of interest for motion detection as [(x1, y1), (x2, y2)] normalized between 0.0 and 1.0. If None, the entire frame is used."
    )
    motion_subtractor_type: str = Field(default="diff", description="Background subtraction algorithm: 'diff' or 'mog2'")
    motion_adaptive_threshold: bool = Field(default=True, description="Dynamically scale differencing threshold in low light")
    motion_detect_shadows: bool = Field(default=True, description="Enable MOG2 shadow detection and filter shadows from motion contours")
    motion_min_consecutive_frames: int = Field(default=1, description="Number of consecutive motion frames required before reporting motion")
    motion_preroll_seconds: float = Field(default=1.5, description="Seconds of buffered frames to replay through ObjectTracker upon IDLE -> ACTIVE transition (0.0 to disable)")

    # Low-Light Pre-Processing Parameters
    low_light_enhancement: bool = Field(default=False, description="Enable automatic low-light image enhancement")
    low_light_threshold: float = Field(default=50.0, description="Luminance threshold (0-255) below which low-light mode activates")
    low_light_method: str = Field(default="clahe", description="Low-light enhancement method: 'clahe', 'gamma', or 'both'")
    clahe_clip_limit: float = Field(default=2.0, description="Contrast limit factor for CLAHE enhancement")
    clahe_grid_size: int = Field(default=8, description="Tile grid size for CLAHE enhancement")
    gamma_value: float = Field(default=1.5, description="Gamma correction factor (> 0.0) for gamma enhancement")
    low_light_denoise_prefilter: bool = Field(default=True, description="Apply lightweight pre-smoothing to suppress sensor grain before CLAHE enhancement")
    occupancy_impute_missing_arrivals: bool = Field(default=False, description="When a LEAVE occurs while occupancy is 0, retroactively log an INFERRED_ENTER to maintain conservation of presence")

    # Diagnostic Video Clip Settings
    diagnostic_clip_enabled: bool = Field(default=False, description="Whether to save diagnostic video clips of crossing events")
    diagnostic_clip_dir: str = Field(default="diagnostics/clips", description="Directory path where diagnostic video clips are stored")
    diagnostic_clip_duration: int = Field(
        default=5,
        description="Duration in seconds for pre-event diagnostic video clips. "
                    "The rolling clip buffer stores uncompressed BGR frames at fps_limit "
                    "(~1.2 MB/frame at 480p, ~6.2 MB/frame at 1080p), so higher resolutions "
                    "or longer durations increase RAM usage proportionally.",
    )
    diagnostic_clip_post_seconds: float = Field(default=0.0, description="Extra seconds to record after an event fires")
    diagnostic_clip_low_light_only: bool = Field(default=True, description="Only record diagnostic video clips during low-light conditions")
    near_miss_clip_enabled: bool = Field(default=False, description="Whether to record clips of tracks in the ROI that expire without an event")
    near_miss_clip_dir: str = Field(default="diagnostics/near_miss", description="Directory path where near-miss diagnostic clips and metadata are stored")
    near_miss_min_frames: int = Field(default=8, description="Minimum tracked frames before an unmatched track qualifies as a near-miss")
    near_miss_cooldown_seconds: float = Field(default=30.0, description="Minimum seconds between consecutive near-miss clip captures")
    rtsp_transport: Optional[str] = Field(default="tcp", description="RTSP transport protocol hint for FFmpeg ('tcp', 'udp', or null)")

    # Line Crossing Parameters (Slow Stage)
    # Tripwire Line: list of tuples [(x1, y1), (x2, y2)] representing the door threshold.
    # Coordinates are normalized (0.0 to 1.0) so they don't depend on resolution.
    tripwire_line: list[tuple[float, float]] = Field(
        default=[(0.2, 0.5), (0.8, 0.5)],
        description="Coordinates of the tripwire line segment [(x1, y1), (x2, y2)] normalized between 0.0 and 1.0"
    )
    tripwire_dead_zone_width: float = Field(
        default=0.05,
        description="Width of the hysteresis dead zone around the tripwire, as a fraction of frame height (0.0 to 1.0). "
                    "The centroid must move beyond half this width on the far side of the line to register a crossing. "
                    "Set to 0.0 to disable the dead zone."
    )
    tripwire_strict_segment: bool = Field(
        default=False,
        description="If true, requires the centroid projection to fall strictly within the tripwire line segment to register a crossing."
                    "If false, treats the tripwire as an infinite line."
    )
    tracker_confidence: float = Field(
        default=0.1,
        description="Minimum detection confidence threshold for YOLO person detections (0.0 to 1.0). "
                    "Lower values catch more detections but may increase false positives."
    )
    track_high_thresh: Optional[float] = Field(
        default=None,
        description="BoT-SORT first-stage high detection threshold. Defaults to max(tracker_confidence, 0.20) when null."
    )
    track_low_thresh: Optional[float] = Field(
        default=None,
        description="BoT-SORT second-stage low detection threshold. Defaults to min(0.10, tracker_confidence) when null."
    )
    new_track_thresh: Optional[float] = Field(
        default=None,
        description="BoT-SORT threshold to initialize a new track. Defaults to max(tracker_confidence, 0.20) when null."
    )
    track_match_thresh: float = Field(
        default=0.8,
        description="BoT-SORT matching threshold."
    )
    track_buffer: int = Field(
        default=60,
        description="Number of frames to keep lost tracks alive before reassigning a new tracker ID. "
                    "At 10 FPS, the default of 60 means tracks survive 6 seconds of occlusion."
    )
    tracker_point: str = Field(
        default="bottom_center",
        description="Bounding box anchor point used for line/zone crossing: 'bottom_center', 'upper_torso', or 'centroid'"
    )
    detection_roi: Optional[list[float]] = Field(
        default=None,
        description="Optional normalized crop rectangle [x1, y1, x2, y2] applied before YOLO inference to exclude irrelevant areas."
    )
    tracking_roi: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Optional normalized polygon [(x, y), ...] restricting which person tracks enter the crossing state machine."
    )
    min_person_height_frac: float = Field(
        default=0.0,
        description="Minimum bounding box height as a fraction of frame height (0.0 to 1.0) to accept a person detection."
    )
    detection_containment_threshold: float = Field(
        default=0.75,
        description="Intersection-over-Min-Area (IoM) threshold for suppressing nested duplicate person boxes before tracking. "
                    "Values <= 0.0 or >= 1.0 disable containment suppression."
    )
    min_track_frames: int = Field(
        default=1,
        description="Minimum number of frames a track must be observed before triggering a crossing event."
    )
    crossing_cooldown_frames: int = Field(
        default=15,
        description="Minimum frame gap before the same track ID can emit another crossing event."
    )
    crossing_mode: str = Field(
        default="dual_zone",
        description="Crossing engine mode: 'dual_zone' (tripwire + dead zone) or 'doorway_corridor' (zone & trajectory state machine)."
    )
    approach_zone: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Normalized polygon [(x, y), ...] defining the exterior approach zone for 'doorway_corridor' mode."
    )
    doorway_zone: Optional[list[tuple[float, float]]] = Field(
        default=None,
        description="Normalized polygon [(x, y), ...] defining the doorway/entryway zone for 'doorway_corridor' mode."
    )
    porch_visit_enabled: bool = Field(
        default=True,
        description="In 'doorway_corridor' mode, classify brief APPROACH -> DOORWAY -> APPROACH turnarounds as PORCH_VISIT (0 occupancy change)."
    )
    doorway_vanish_frames: int = Field(
        default=20,
        description="Frames after vanishing in/at the doorway before confirming an ENTER event in 'doorway_corridor' mode."
    )
    doorway_emergence_enabled: bool = Field(
        default=True,
        description="In 'doorway_corridor' mode, infer LEAVE when a track emerges from the doorway/threshold moving toward approach."
    )
    track_stitching: bool = Field(
        default=True,
        description="Whether to stitch fragmented track IDs across the threshold zone if dropped within the stitching window"
    )
    track_stitching_max_frames: int = Field(
        default=30,
        description="Maximum frame gap between a dropped track and a new track to stitch"
    )
    track_stitching_max_dist: float = Field(
        default=120.0,
        description="Maximum pixel distance between dropped track's last point and new track's start point to stitch"
    )
    
    # Database Settings
    db_path: str = Field(default="db/presence.db", description="Path to SQLite database file")
    
    # Snapshot Capture settings
    snapshot_dir: str = Field(default="snapshots", description="Directory to save person/face croppings")
    
    # Webhook Settings
    webhook_urls: list[str] = Field(default_factory=list, description="List of webhook URLs to trigger on events")
    webhook_timeout: int = Field(default=5, description="Timeout in seconds for the webhook requests")

def _parse_yolo_imgsz(x: str) -> Union[int, list[int]]:
    try:
        parsed = json.loads(x)
        if isinstance(parsed, list):
            return [int(v) for v in parsed]
        return int(parsed)
    except Exception:
        if "," in x:
            return [int(v.strip()) for v in x.split(",") if v.strip()]
        return int(x)


def _parse_optional_float(x: str) -> Optional[float]:
    if x.lower() in ("null", "none", ""):
        return None
    return float(x)


def _parse_optional_str(x: str) -> Optional[str]:
    if x.lower() in ("null", "none", ""):
        return None
    return str(x)


def _parse_bool(x: str) -> bool:
    return str(x).lower() in ("true", "1", "yes")


def _parse_polygon_env(env_var: str, raw: str) -> Optional[list[tuple[float, float]]]:
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            return [(float(p[0]), float(p[1])) for p in parsed]
    except Exception:
        try:
            floats = [float(x.strip()) for x in raw.split(",") if x.strip()]
            if len(floats) >= 4 and len(floats) % 2 == 0:
                return [(floats[i], floats[i + 1]) for i in range(0, len(floats), 2)]
        except Exception as e:
            print(f"[-] Warning: Failed to parse {env_var} env: {e}")
    return None


def _parse_bbox_env(env_var: str, raw: str) -> Optional[list[float]]:
    if raw.lower() in ("null", "none", ""):
        return None
    try:
        parsed = json.loads(raw)
        if isinstance(parsed, list) and len(parsed) == 4:
            return [float(v) for v in parsed]
    except Exception:
        try:
            floats = [float(x.strip()) for x in raw.split(",") if x.strip()]
            if len(floats) == 4:
                return floats
        except Exception as e:
            print(f"[-] Warning: Failed to parse {env_var} env: {e}")
    return None

def load_config() -> CameraConfig:
    """
    Loads the system configuration.
    
    Precedence:
    1. Base defaults defined in CameraConfig pydantic model schema.
    2. JSON configuration file (defaults to config.json, overridden by CCTV_CONFIG_PATH env).
    3. Individual environment variables (e.g. CCTV_RTSP_URL, CCTV_MODEL_NAME).
    
    Handles custom parsing of structured/list environment variables like 
    CCTV_WEBHOOK_URLS, CCTV_MOTION_ROI, and CCTV_TRIPWIRE_LINE.

    Returns:
        CameraConfig pydantic model.
    """
    config_dict = {}
    
    # 1. Try loading from config.json if it exists
    config_json_path = os.getenv("CCTV_CONFIG_PATH", "config.json")
    if os.path.exists(config_json_path):
        try:
            with open(config_json_path, "r") as f:
                loaded = json.load(f)
                if isinstance(loaded, dict):
                    config_dict.update(loaded)
        except Exception as e:
            print(f"[-] Warning: Failed to parse config JSON: {e}")
            
    # Support 'conf' shorthand alias from JSON config for tracker_confidence
    if "conf" in config_dict and "tracker_confidence" not in config_dict:
        config_dict["tracker_confidence"] = float(config_dict.pop("conf"))
            
    # 2. Override from Environment Variables
    env_mappings = {
        "CCTV_RTSP_URL": ("rtsp_url", str),
        "CCTV_MODEL_NAME": ("model_name", str),
        "CCTV_FPS_LIMIT": ("fps_limit", int),
        "CCTV_HOST": ("host", str),
        "CCTV_PORT": ("port", int),
        "CCTV_API_TOKEN": ("api_token", _parse_optional_str),
        "CCTV_API_AUTH_ALL_ROUTES": ("api_auth_all_routes", _parse_bool),
        "CCTV_LOG_LEVEL": ("log_level", str),
        "CCTV_LOG_FILE": ("log_file", _parse_optional_str),
        "CCTV_LOG_MAX_BYTES": ("log_max_bytes", int),
        "CCTV_LOG_BACKUP_COUNT": ("log_backup_count", int),
        "CCTV_TRIGGER_MODE": ("trigger_mode", str),
        "CCTV_EVENT_STREAM_DURATION": ("event_stream_duration", int),
        "CCTV_MOTION_THRESHOLD": ("motion_threshold", float),
        "CCTV_MIN_CONTOUR_AREA": ("motion_min_contour_area", int),
        "CCTV_BACKGROUND_ALPHA": ("background_alpha", float),
        "CCTV_MOTION_COOLDOWN": ("motion_cooldown_frames", int),
        "CCTV_DB_PATH": ("db_path", str),
        "CCTV_SNAPSHOT_DIR": ("snapshot_dir", str),
        "CCTV_WEBHOOK_TIMEOUT": ("webhook_timeout", int),
        "CCTV_DEAD_ZONE_WIDTH": ("tripwire_dead_zone_width", float),
        "CCTV_TRIPWIRE_STRICT_SEGMENT": ("tripwire_strict_segment", _parse_bool),
        "CCTV_TRACKER_CONFIDENCE": ("tracker_confidence", float),
        "CCTV_CONF": ("tracker_confidence", float),
        "CCTV_TRACK_HIGH_THRESH": ("track_high_thresh", _parse_optional_float),
        "CCTV_TRACK_LOW_THRESH": ("track_low_thresh", _parse_optional_float),
        "CCTV_NEW_TRACK_THRESH": ("new_track_thresh", _parse_optional_float),
        "CCTV_TRACK_MATCH_THRESH": ("track_match_thresh", float),
        "CCTV_TRACKER_POINT": ("tracker_point", str),
        "CCTV_MIN_PERSON_HEIGHT_FRAC": ("min_person_height_frac", float),
        "CCTV_DETECTION_CONTAINMENT_THRESHOLD": ("detection_containment_threshold", float),
        "CCTV_MIN_TRACK_FRAMES": ("min_track_frames", int),
        "CCTV_CROSSING_COOLDOWN_FRAMES": ("crossing_cooldown_frames", int),
        "CCTV_CROSSING_MODE": ("crossing_mode", str),
        "CCTV_PORCH_VISIT_ENABLED": ("porch_visit_enabled", _parse_bool),
        "CCTV_DOORWAY_VANISH_FRAMES": ("doorway_vanish_frames", int),
        "CCTV_DOORWAY_EMERGENCE_ENABLED": ("doorway_emergence_enabled", _parse_bool),
        "CCTV_TRACK_STITCHING": ("track_stitching", _parse_bool),
        "CCTV_TRACK_STITCHING_MAX_FRAMES": ("track_stitching_max_frames", int),
        "CCTV_TRACK_STITCHING_MAX_DIST": ("track_stitching_max_dist", float),
        "CCTV_LOW_LIGHT_DENOISE_PREFILTER": ("low_light_denoise_prefilter", _parse_bool),
        "CCTV_OCCUPANCY_IMPUTE_MISSING_ARRIVALS": ("occupancy_impute_missing_arrivals", _parse_bool),
        "CCTV_TRACK_BUFFER": ("track_buffer", int),
        "CCTV_VIDEO_BUFFER_SIZE": ("video_buffer_size", int),
        "CCTV_YOLO_IMGSZ": ("yolo_imgsz", _parse_yolo_imgsz),
        "CCTV_YOLO_DEVICE": ("yolo_device", _parse_optional_str),
        "CCTV_ASPECT_RATIO_OVERRIDE": ("aspect_ratio_override", _parse_optional_float),
        "CCTV_MOTION_SUBTRACTOR_TYPE": ("motion_subtractor_type", str),
        "CCTV_MOTION_ADAPTIVE_THRESHOLD": ("motion_adaptive_threshold", _parse_bool),
        "CCTV_MOTION_DETECT_SHADOWS": ("motion_detect_shadows", _parse_bool),
        "CCTV_MOTION_MIN_CONSECUTIVE_FRAMES": ("motion_min_consecutive_frames", int),
        "CCTV_MOTION_PREROLL_SECONDS": ("motion_preroll_seconds", float),
        "CCTV_LOW_LIGHT_ENHANCEMENT": ("low_light_enhancement", _parse_bool),
        "CCTV_LOW_LIGHT_THRESHOLD": ("low_light_threshold", float),
        "CCTV_LOW_LIGHT_METHOD": ("low_light_method", str),
        "CCTV_CLAHE_CLIP_LIMIT": ("clahe_clip_limit", float),
        "CCTV_CLAHE_GRID_SIZE": ("clahe_grid_size", int),
        "CCTV_GAMMA_VALUE": ("gamma_value", float),
        "CCTV_DIAGNOSTIC_CLIP_ENABLED": ("diagnostic_clip_enabled", _parse_bool),
        "CCTV_DIAGNOSTIC_CLIP_DIR": ("diagnostic_clip_dir", str),
        "CCTV_DIAGNOSTIC_CLIP_DURATION": ("diagnostic_clip_duration", int),
        "CCTV_DIAGNOSTIC_CLIP_POST_SECONDS": ("diagnostic_clip_post_seconds", float),
        "CCTV_DIAGNOSTIC_CLIP_LOW_LIGHT_ONLY": ("diagnostic_clip_low_light_only", _parse_bool),
        "CCTV_NEAR_MISS_CLIP_ENABLED": ("near_miss_clip_enabled", _parse_bool),
        "CCTV_NEAR_MISS_CLIP_DIR": ("near_miss_clip_dir", str),
        "CCTV_NEAR_MISS_MIN_FRAMES": ("near_miss_min_frames", int),
        "CCTV_NEAR_MISS_COOLDOWN_SECONDS": ("near_miss_cooldown_seconds", float),
        "CCTV_RTSP_TRANSPORT": ("rtsp_transport", _parse_optional_str),
    }
    
    # Handle CCTV_WEBHOOK_URLS env variable
    webhook_urls_env = os.getenv("CCTV_WEBHOOK_URLS")
    if webhook_urls_env is not None:
        try:
            parsed = json.loads(webhook_urls_env)
            if isinstance(parsed, list):
                config_dict["webhook_urls"] = [str(p) for p in parsed]
        except Exception:
            config_dict["webhook_urls"] = [x.strip() for x in webhook_urls_env.split(",") if x.strip()]

    # Handle polygon ROI/zone env variables
    for env_var, config_key in (
        ("CCTV_MOTION_ROI", "motion_roi"),
        ("CCTV_TRACKING_ROI", "tracking_roi"),
        ("CCTV_APPROACH_ZONE", "approach_zone"),
        ("CCTV_DOORWAY_ZONE", "doorway_zone"),
    ):
        raw_val = os.getenv(env_var)
        if raw_val is not None:
            parsed_poly = _parse_polygon_env(env_var, raw_val)
            if parsed_poly is not None:
                config_dict[config_key] = parsed_poly

    # Handle CCTV_DETECTION_ROI env variable
    detection_roi_env = os.getenv("CCTV_DETECTION_ROI")
    if detection_roi_env is not None:
        parsed_bbox = _parse_bbox_env("CCTV_DETECTION_ROI", detection_roi_env)
        if parsed_bbox is not None:
            config_dict["detection_roi"] = parsed_bbox

    for env_var, (config_key, val_type) in env_mappings.items():
        val = os.getenv(env_var)
        if val is not None:
            try:
                config_dict[config_key] = val_type(val)
            except Exception as e:
                print(f"[-] Warning: Failed to parse environment variable {env_var}: {e}")
                
    # Handle CCTV_TRIPWIRE_LINE env variable
    tripwire_env = os.getenv("CCTV_TRIPWIRE_LINE")
    if tripwire_env is not None:
        try:
            parsed = json.loads(tripwire_env)
            if isinstance(parsed, list) and len(parsed) == 2:
                config_dict["tripwire_line"] = [(float(p[0]), float(p[1])) for p in parsed]
        except Exception:
            try:
                floats = [float(x.strip()) for x in tripwire_env.split(",") if x.strip()]
                if len(floats) == 4:
                    config_dict["tripwire_line"] = [(floats[0], floats[1]), (floats[2], floats[3])]
            except Exception as e:
                print(f"[-] Warning: Failed to parse CCTV_TRIPWIRE_LINE env: {e}")
                
    return CameraConfig(**config_dict)

CONFIG = load_config()
