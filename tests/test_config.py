import os
import json
from src.config import load_config, CameraConfig

def test_load_config_defaults(monkeypatch):
    # Ensure no environment variables are set that could pollute the test
    for key in list(os.environ.keys()):
        if key.startswith("CCTV_"):
            monkeypatch.delenv(key, raising=False)
    
    # Force CCTV_CONFIG_PATH to a non-existent file so config.json is not loaded
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    
    config = load_config()
    assert isinstance(config, CameraConfig)
    assert config.rtsp_url == "rtsp://localhost:8554/nest-cam"
    assert config.fps_limit == 10
    assert config.host == "0.0.0.0"
    assert config.port == 8000
    assert config.tripwire_line == [(0.2, 0.5), (0.8, 0.5)]
    assert config.detection_containment_threshold == 0.75

def test_load_config_env_overrides(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_RTSP_URL", "rtsp://testing-url")
    monkeypatch.setenv("CCTV_FPS_LIMIT", "15")
    monkeypatch.setenv("CCTV_HOST", "127.0.0.1")
    monkeypatch.setenv("CCTV_PORT", "9000")
    monkeypatch.setenv("CCTV_MOTION_THRESHOLD", "0.015")
    monkeypatch.setenv("CCTV_MIN_CONTOUR_AREA", "1000")
    monkeypatch.setenv("CCTV_BACKGROUND_ALPHA", "0.1")
    monkeypatch.setenv("CCTV_MOTION_COOLDOWN", "200")
    monkeypatch.setenv("CCTV_DB_PATH", "test_db.db")
    monkeypatch.setenv("CCTV_SNAPSHOT_DIR", "test_snapshots")

    config = load_config()
    assert config.rtsp_url == "rtsp://testing-url"
    assert config.fps_limit == 15
    assert config.host == "127.0.0.1"
    assert config.port == 9000
    assert config.motion_threshold == 0.015
    assert config.motion_min_contour_area == 1000
    assert config.background_alpha == 0.1
    assert config.motion_cooldown_frames == 200
    assert config.db_path == "test_db.db"
    assert config.snapshot_dir == "test_snapshots"

def test_load_config_tripwire_env_json(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    
    # Valid JSON string
    monkeypatch.setenv("CCTV_TRIPWIRE_LINE", "[[0.1, 0.2], [0.3, 0.4]]")
    config = load_config()
    assert config.tripwire_line == [(0.1, 0.2), (0.3, 0.4)]

def test_load_config_tripwire_env_comma_list(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    
    # Valid comma-separated string
    monkeypatch.setenv("CCTV_TRIPWIRE_LINE", "0.1, 0.2, 0.3, 0.4")
    config = load_config()
    assert config.tripwire_line == [(0.1, 0.2), (0.3, 0.4)]

def test_load_config_tripwire_env_invalid(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    
    # Invalid formats should fall back to default
    monkeypatch.setenv("CCTV_TRIPWIRE_LINE", "invalid_format")
    config = load_config()
    assert config.tripwire_line == [(0.2, 0.5), (0.8, 0.5)]

    # Incorrect number of coordinates
    monkeypatch.setenv("CCTV_TRIPWIRE_LINE", "0.1, 0.2, 0.3")
    config = load_config()
    assert config.tripwire_line == [(0.2, 0.5), (0.8, 0.5)]

def test_load_config_from_file(monkeypatch, temp_dir):
    config_file_path = os.path.join(temp_dir, "config.json")
    config_data = {
        "rtsp_url": "rtsp://file-url",
        "fps_limit": 5,
        "tripwire_line": [[0.5, 0.5], [0.6, 0.6]]
    }
    with open(config_file_path, "w") as f:
        json.dump(config_data, f)
        
    monkeypatch.setenv("CCTV_CONFIG_PATH", config_file_path)
    # Ensure no environment variables override file configuration
    for key in list(os.environ.keys()):
        if key.startswith("CCTV_") and key != "CCTV_CONFIG_PATH":
            monkeypatch.delenv(key, raising=False)
            
    config = load_config()
    assert config.rtsp_url == "rtsp://file-url"
    assert config.fps_limit == 5
    assert config.tripwire_line == [(0.5, 0.5), (0.6, 0.6)]


def test_load_config_invalid_file(monkeypatch, temp_dir, capsys):
    """Verifies config loading handles unparseable JSON file gracefully."""
    config_file_path = os.path.join(temp_dir, "config.json")
    with open(config_file_path, "w") as f:
        f.write("{invalid-json}")
    monkeypatch.setenv("CCTV_CONFIG_PATH", config_file_path)
    # Ensure no environment variables override
    for key in list(os.environ.keys()):
        if key.startswith("CCTV_") and key != "CCTV_CONFIG_PATH":
            monkeypatch.delenv(key, raising=False)

    config = load_config()
    # Should fallback to defaults
    assert config.rtsp_url == "rtsp://localhost:8554/nest-cam"
    captured = capsys.readouterr()
    assert "Failed to parse config JSON" in captured.out


def test_load_config_env_log_mappings(monkeypatch):
    """Verifies log file and log level map correctly from environment."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("CCTV_LOG_FILE", "null")
    config = load_config()
    assert config.log_level == "DEBUG"
    assert config.log_file is None

    monkeypatch.setenv("CCTV_LOG_FILE", "logs/test.log")
    config = load_config()
    assert config.log_file == "logs/test.log"


def test_load_config_invalid_env_vars(monkeypatch, capsys):
    """Verifies config loading reports parsing errors for invalid typed env overrides."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_FPS_LIMIT", "not-an-int")
    config = load_config()
    # FPS limit should remain default (10)
    assert config.fps_limit == 10
    captured = capsys.readouterr()
    assert "Failed to parse environment variable CCTV_FPS_LIMIT" in captured.out


def test_load_config_tripwire_invalid_line_env(monkeypatch, capsys):
    """Verifies warning printed when tripwire coordinate values are completely unparseable."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_TRIPWIRE_LINE", "unparseable_triplet_value")
    config = load_config()
    captured = capsys.readouterr()
    assert "Failed to parse CCTV_TRIPWIRE_LINE env" in captured.out

def test_load_config_trigger_mode_env(monkeypatch):
    """Verifies that trigger_mode and event_stream_duration map correctly from environment overrides."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_TRIGGER_MODE", "event")
    monkeypatch.setenv("CCTV_EVENT_STREAM_DURATION", "60")
    config = load_config()
    assert config.trigger_mode == "event"
    assert config.event_stream_duration == 60



def test_load_config_motion_roi_env_json(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_MOTION_ROI", "[[0.2, 0.3], [0.8, 0.9]]")
    config = load_config()
    assert config.motion_roi == [(0.2, 0.3), (0.8, 0.9)]


def test_load_config_motion_roi_env_comma_list(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_MOTION_ROI", "0.2, 0.3, 0.8, 0.9")
    config = load_config()
    assert config.motion_roi == [(0.2, 0.3), (0.8, 0.9)]


def test_load_config_motion_roi_polygon_env_json(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_MOTION_ROI", "[[0.1, 0.1], [0.5, 0.1], [0.5, 0.5]]")
    config = load_config()
    assert config.motion_roi == [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)]


def test_load_config_motion_roi_polygon_env_comma_list(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_MOTION_ROI", "0.1, 0.1, 0.5, 0.1, 0.5, 0.5")
    config = load_config()
    assert config.motion_roi == [(0.1, 0.1), (0.5, 0.1), (0.5, 0.5)]


def test_load_config_motion_roi_env_invalid(monkeypatch, capsys):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_MOTION_ROI", "invalid_format")
    config = load_config()
    assert config.motion_roi is None
    captured = capsys.readouterr()
    assert "Failed to parse CCTV_MOTION_ROI env" in captured.out

    monkeypatch.setenv("CCTV_MOTION_ROI", "0.2, 0.3, 0.8")
    config = load_config()
    assert config.motion_roi is None


def test_load_config_webhook_defaults(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    for key in list(os.environ.keys()):
        if key.startswith("CCTV_"):
            monkeypatch.delenv(key, raising=False)
    config = load_config()
    assert config.webhook_urls == []
    assert config.webhook_timeout == 5


def test_load_config_webhook_env_json(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_WEBHOOK_URLS", '["http://webhook1.internal", "http://webhook2.internal"]')
    monkeypatch.setenv("CCTV_WEBHOOK_TIMEOUT", "10")
    config = load_config()
    assert config.webhook_urls == ["http://webhook1.internal", "http://webhook2.internal"]
    assert config.webhook_timeout == 10


def test_load_config_webhook_env_comma(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_WEBHOOK_URLS", "http://webhook1.internal, http://webhook2.internal")
    config = load_config()
    assert config.webhook_urls == ["http://webhook1.internal", "http://webhook2.internal"]


def test_load_config_webhook_env_invalid_json(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    # This JSON parsing fails (missing bracket), so it falls back to comma parsing
    monkeypatch.setenv("CCTV_WEBHOOK_URLS", '["http://webhook1.internal"')
    config = load_config()
    assert config.webhook_urls == ['["http://webhook1.internal"']


def test_load_config_yolo_imgsz_env_variations(monkeypatch):
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    
    # Test JSON list format
    monkeypatch.setenv("CCTV_YOLO_IMGSZ", "[480, 864]")
    config = load_config()
    assert config.yolo_imgsz == [480, 864]
    
    # Test comma-separated string format
    monkeypatch.setenv("CCTV_YOLO_IMGSZ", "480, 864")
    config = load_config()
    assert config.yolo_imgsz == [480, 864]
    
    # Test standard integer format
    monkeypatch.setenv("CCTV_YOLO_IMGSZ", "640")
    config = load_config()
    assert config.yolo_imgsz == 640



def test_load_config_low_light_and_diagnostics_env(monkeypatch):
    """Verifies low-light pre-processing and diagnostic clip settings map from environment."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent_file.json")
    monkeypatch.setenv("CCTV_LOW_LIGHT_ENHANCEMENT", "true")
    monkeypatch.setenv("CCTV_LOW_LIGHT_THRESHOLD", "65.0")
    monkeypatch.setenv("CCTV_LOW_LIGHT_METHOD", "gamma")
    monkeypatch.setenv("CCTV_CLAHE_CLIP_LIMIT", "3.0")
    monkeypatch.setenv("CCTV_CLAHE_GRID_SIZE", "16")
    monkeypatch.setenv("CCTV_GAMMA_VALUE", "1.8")
    monkeypatch.setenv("CCTV_MOTION_SUBTRACTOR_TYPE", "mog2")
    monkeypatch.setenv("CCTV_MOTION_ADAPTIVE_THRESHOLD", "false")
    monkeypatch.setenv("CCTV_DIAGNOSTIC_CLIP_ENABLED", "true")
    monkeypatch.setenv("CCTV_DIAGNOSTIC_CLIP_DIR", "custom/clips")
    monkeypatch.setenv("CCTV_DIAGNOSTIC_CLIP_DURATION", "10")
    monkeypatch.setenv("CCTV_DIAGNOSTIC_CLIP_LOW_LIGHT_ONLY", "false")

    config = load_config()
    assert config.low_light_enhancement is True
    assert config.low_light_threshold == 65.0
    assert config.low_light_method == "gamma"
    assert config.clahe_clip_limit == 3.0
    assert config.clahe_grid_size == 16
    assert config.gamma_value == 1.8
    assert config.motion_subtractor_type == "mog2"
    assert config.motion_adaptive_threshold is False
    assert config.diagnostic_clip_enabled is True
    assert config.diagnostic_clip_dir == "custom/clips"
    assert config.diagnostic_clip_duration == 10
    assert config.diagnostic_clip_low_light_only is False


def test_load_config_conf_alias(monkeypatch, tmp_path):
    """Verifies that 'conf' in config.json is correctly aliased to tracker_confidence."""
    config_file = tmp_path / "config.json"
    config_file.write_text(json.dumps({"conf": 0.05, "model_name": "yolo11n.pt"}))
    monkeypatch.setenv("CCTV_CONFIG_PATH", str(config_file))
    
    cfg = load_config()
    assert cfg.tracker_confidence == 0.05
    assert cfg.model_name == "yolo11n.pt"


def test_load_config_phase2_env_vars(monkeypatch):
    """Verifies that Phase 2 tracking and pre-filtering parameters map from environment variables."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent.json")
    monkeypatch.setenv("CCTV_CONF", "0.08")
    monkeypatch.setenv("CCTV_TRACKER_POINT", "bottom_center")
    monkeypatch.setenv("CCTV_TRACK_STITCHING", "true")
    monkeypatch.setenv("CCTV_TRACK_STITCHING_MAX_FRAMES", "45")
    monkeypatch.setenv("CCTV_TRACK_STITCHING_MAX_DIST", "150.0")
    monkeypatch.setenv("CCTV_LOW_LIGHT_DENOISE_PREFILTER", "false")
    monkeypatch.setenv("CCTV_OCCUPANCY_IMPUTE_MISSING_ARRIVALS", "true")
    
    cfg = load_config()
    assert cfg.tracker_confidence == 0.08
    assert cfg.tracker_point == "bottom_center"
    assert cfg.track_stitching is True
    assert cfg.track_stitching_max_frames == 45
    assert cfg.track_stitching_max_dist == 150.0
    assert cfg.low_light_denoise_prefilter is False
    assert cfg.occupancy_impute_missing_arrivals is True


def test_load_config_upgrade_env_vars(monkeypatch):
    """Verifies new Phase 1-4 config fields map cleanly from environment variables."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent.json")
    monkeypatch.setenv("CCTV_LOG_MAX_BYTES", "5242880")
    monkeypatch.setenv("CCTV_LOG_BACKUP_COUNT", "3")
    monkeypatch.setenv("CCTV_TRACK_HIGH_THRESH", "0.22")
    monkeypatch.setenv("CCTV_TRACK_LOW_THRESH", "0.07")
    monkeypatch.setenv("CCTV_NEW_TRACK_THRESH", "0.21")
    monkeypatch.setenv("CCTV_TRACK_MATCH_THRESH", "0.75")
    monkeypatch.setenv("CCTV_DETECTION_ROI", "[0.3, 0.05, 1.0, 1.0]")
    monkeypatch.setenv("CCTV_TRACKING_ROI", "[[0.3, 0.1], [1.0, 0.1], [1.0, 1.0]]")
    monkeypatch.setenv("CCTV_MIN_PERSON_HEIGHT_FRAC", "0.15")
    monkeypatch.setenv("CCTV_DETECTION_CONTAINMENT_THRESHOLD", "0.85")
    monkeypatch.setenv("CCTV_MIN_TRACK_FRAMES", "3")
    monkeypatch.setenv("CCTV_CROSSING_COOLDOWN_FRAMES", "20")
    monkeypatch.setenv("CCTV_CROSSING_MODE", "doorway_corridor")
    monkeypatch.setenv("CCTV_APPROACH_ZONE", "[[0.35, 0.2], [0.68, 0.2], [0.68, 0.99], [0.35, 0.99]]")
    monkeypatch.setenv("CCTV_DOORWAY_ZONE", "[[0.70, 0.15], [0.99, 0.15], [0.99, 0.99], [0.70, 0.99]]")
    monkeypatch.setenv("CCTV_PORCH_VISIT_ENABLED", "true")
    monkeypatch.setenv("CCTV_DOORWAY_VANISH_FRAMES", "25")
    monkeypatch.setenv("CCTV_DOORWAY_EMERGENCE_ENABLED", "false")
    monkeypatch.setenv("CCTV_DIAGNOSTIC_CLIP_POST_SECONDS", "2.5")
    monkeypatch.setenv("CCTV_NEAR_MISS_CLIP_ENABLED", "true")
    monkeypatch.setenv("CCTV_NEAR_MISS_CLIP_DIR", "diag/nm")
    monkeypatch.setenv("CCTV_NEAR_MISS_MIN_FRAMES", "10")
    monkeypatch.setenv("CCTV_NEAR_MISS_COOLDOWN_SECONDS", "45")
    monkeypatch.setenv("CCTV_RTSP_TRANSPORT", "tcp")
    monkeypatch.setenv("CCTV_MOTION_DETECT_SHADOWS", "false")
    monkeypatch.setenv("CCTV_MOTION_MIN_CONSECUTIVE_FRAMES", "3")
    monkeypatch.setenv("CCTV_MOTION_PREROLL_SECONDS", "2.0")

    cfg = load_config()
    assert cfg.log_max_bytes == 5242880
    assert cfg.log_backup_count == 3
    assert cfg.track_high_thresh == 0.22
    assert cfg.track_low_thresh == 0.07
    assert cfg.new_track_thresh == 0.21
    assert cfg.track_match_thresh == 0.75
    assert cfg.detection_roi == [0.3, 0.05, 1.0, 1.0]
    assert cfg.tracking_roi == [(0.3, 0.1), (1.0, 0.1), (1.0, 1.0)]
    assert cfg.min_person_height_frac == 0.15
    assert cfg.detection_containment_threshold == 0.85
    assert cfg.min_track_frames == 3
    assert cfg.crossing_cooldown_frames == 20
    assert cfg.crossing_mode == "doorway_corridor"
    assert len(cfg.approach_zone) == 4
    assert len(cfg.doorway_zone) == 4
    assert cfg.porch_visit_enabled is True
    assert cfg.doorway_vanish_frames == 25
    assert cfg.doorway_emergence_enabled is False
    assert cfg.diagnostic_clip_post_seconds == 2.5
    assert cfg.near_miss_clip_enabled is True
    assert cfg.near_miss_clip_dir == "diag/nm"
    assert cfg.near_miss_min_frames == 10
    assert cfg.near_miss_cooldown_seconds == 45.0
    assert cfg.rtsp_transport == "tcp"
    assert cfg.motion_detect_shadows is False
    assert cfg.motion_min_consecutive_frames == 3
    assert cfg.motion_preroll_seconds == 2.0


def test_load_config_api_auth_env_vars(monkeypatch):
    """Verifies optional API token auth env vars parse cleanly."""
    monkeypatch.setenv("CCTV_CONFIG_PATH", "non_existent.json")
    monkeypatch.setenv("CCTV_API_TOKEN", "secret-token-123")
    monkeypatch.setenv("CCTV_API_AUTH_ALL_ROUTES", "true")
    cfg = load_config()
    assert cfg.api_token == "secret-token-123"
    assert cfg.api_auth_all_routes is True

    monkeypatch.setenv("CCTV_API_TOKEN", "null")
    monkeypatch.setenv("CCTV_API_AUTH_ALL_ROUTES", "false")
    cfg2 = load_config()
    assert cfg2.api_token is None
    assert cfg2.api_auth_all_routes is False

    monkeypatch.setenv("CCTV_DETECTION_CONTAINMENT_THRESHOLD", "0.0")
    cfg3 = load_config()
    assert cfg3.detection_containment_threshold == 0.0
