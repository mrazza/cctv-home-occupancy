import os
import cv2
import pytest
from unittest.mock import MagicMock
from fastapi.testclient import TestClient
from src.api import app, db_manager
from src.config import CONFIG

# Inject the test DB manager into the fast API app to prevent modifying the production db during test runs.
client = TestClient(app)

@pytest.fixture(autouse=True)
def setup_test_db(db_manager):
    """Enforces that the database used by the API routes is the temporary test database."""
    # Temporarily override db_manager inside api module
    import src.api as api
    original_db = api.db_manager
    api.db_manager = db_manager
    yield
    api.db_manager = original_db

def test_api_get_status_initial():
    """Verifies initially the status is empty / no one home."""
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["is_someone_home"] is False
    assert data["current_occupancy"] == 0
    assert data["last_updated"] != ""  # Should be populated with initial insert timestamp
    assert data["last_processed_frame"] is None
    assert data["system_state"] == "OFFLINE"


def test_api_get_status_with_system_states():
    """Verifies that the status API displays the correct system state when an orchestrator is running."""
    from src.pipeline import OrchestratorRegistry
    mock_orchestrator = MagicMock()
    mock_orchestrator.state = "IDLE"
    mock_orchestrator.object_tracker.session_id = "test-session-id-123"
    
    OrchestratorRegistry.set_instance(mock_orchestrator)
    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["system_state"] == "IDLE"
    
    mock_orchestrator.state = "ACTIVE"
    response2 = client.get("/status")
    assert response2.status_code == 200
    data2 = response2.json()
    assert data2["system_state"] == "ACTIVE"


def test_api_get_status_with_frame_processed():
    """Verifies that the status API displays the last processed frame's timestamp."""
    import numpy as np
    from src.pipeline import FrameRegistry

    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    FrameRegistry.set_frame(dummy_frame)

    response = client.get("/status")
    assert response.status_code == 200
    data = response.json()
    assert data["last_processed_frame"] is not None
    assert len(data["last_processed_frame"]) > 0


def test_api_get_events_empty():
    response = client.get("/events")
    assert response.status_code == 200
    assert response.json() == []

def test_api_manual_reset(db_manager):
    # Set to true with 3 people
    payload = {"is_someone_home": True, "current_occupancy": 3}
    response = client.post("/reset", json=payload)
    assert response.status_code == 200
    assert response.json()["status"] == "success"
    
    # Query status
    status_resp = client.get("/status")
    data = status_resp.json()
    assert data["is_someone_home"] is True
    assert data["current_occupancy"] == 3
    assert data["last_updated"] != ""
    
    # Check that FORCE_RESET logged in events
    events_resp = client.get("/events")
    events = events_resp.json()
    assert len(events) == 1
    assert events[0]["event_type"] == "FORCE_RESET"

def test_api_invalid_reset_payload():
    # Negative occupancy should fail validation
    payload = {"is_someone_home": True, "current_occupancy": -1}
    response = client.post("/reset", json=payload)
    assert response.status_code == 422 # Pydantic Validation Error

def test_api_get_status_error(monkeypatch):
    """Verifies that if db_manager throws an exception, the /status endpoint returns 500."""
    import src.api as api
    def mock_get_current_state():
        raise RuntimeError("Database connection lost")
    monkeypatch.setattr(api.db_manager, "get_current_state", mock_get_current_state)
    
    response = client.get("/status")
    assert response.status_code == 500
    assert "Database error" in response.json()["detail"]

def test_api_get_events_error(monkeypatch):
    """Verifies that if db_manager throws an exception, the /events endpoint returns 500."""
    import src.api as api
    def mock_get_recent_events(limit):
        raise RuntimeError("Database read failed")
    monkeypatch.setattr(api.db_manager, "get_recent_events", mock_get_recent_events)
    
    response = client.get("/events")
    assert response.status_code == 500
    assert "Database error" in response.json()["detail"]

def test_api_manual_reset_error(monkeypatch):
    """Verifies that if db_manager throws an exception during force_reset_state, the /reset endpoint returns 500."""
    import src.api as api
    def mock_force_reset_state(is_someone_home, current_occupancy):
        raise RuntimeError("Database write failed")
    monkeypatch.setattr(api.db_manager, "force_reset_state", mock_force_reset_state)
    
    payload = {"is_someone_home": True, "current_occupancy": 3}
    response = client.post("/reset", json=payload)
    assert response.status_code == 500
    assert "Database error" in response.json()["detail"]

def test_api_get_snapshot_not_found():
    """Verifies that a 404 is returned if a snapshot does not exist."""
    response = client.get("/snapshot/non_existent_snapshot.jpg")
    assert response.status_code == 404
    assert response.json()["detail"] == "Snapshot not found"

def test_api_get_snapshot_success(temp_dir, monkeypatch):
    """Verifies that a valid snapshot file is served successfully."""
    import src.api as api
    # Create a dummy image file
    snapshot_filename = "test_snapshot.jpg"
    filepath = os.path.join(temp_dir, snapshot_filename)
    with open(filepath, "wb") as f:
        f.write(b"dummy_image_data")
        
    # Temporarily override CONFIG.snapshot_dir
    monkeypatch.setattr(api.CONFIG, "snapshot_dir", temp_dir)
    
    response = client.get(f"/snapshot/{snapshot_filename}")
    assert response.status_code == 200
    assert response.content == b"dummy_image_data"


def test_api_calculate_arrow_endpoint_collinear():
    """Verifies calculate_arrow_endpoint returns center coordinates if points are collinear/identical."""
    from src.api import calculate_arrow_endpoint
    # Zero distance segment
    A = (10, 10)
    B = (10, 10)
    mid, dest = calculate_arrow_endpoint(A, B)
    assert mid == (10, 10)
    assert dest == (10, 10)


def test_api_get_frame_from_registry():
    """Verifies that the frame is correctly retrieved from FrameRegistry when available."""
    import numpy as np
    from src.pipeline import FrameRegistry

    # Create a dummy 480x640 color image (height, width, channels)
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    # Draw a line so it's not completely black
    cv2.line(dummy_frame, (0, 0), (640, 480), (0, 255, 0), 3)

    FrameRegistry.set_frame(dummy_frame)

    response = client.get("/frame")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    # Decode jpeg back to numpy array to verify
    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img is not None
    assert decoded_img.shape == (480, 640, 3)


def test_api_get_frame_with_tripwire():
    """Verifies that drawing the tripwire overlay works correctly and returns a valid image."""
    import numpy as np
    from src.pipeline import FrameRegistry

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    FrameRegistry.set_frame(dummy_frame)

    response = client.get("/frame?draw_tripwire=true")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"

    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img is not None
    assert decoded_img.shape == (480, 640, 3)


def test_api_get_frame_with_roi():
    """Verifies that drawing the ROI overlays (both rect and poly) works correctly and returns valid images."""
    import numpy as np
    from src.pipeline import FrameRegistry
    import src.api as api

    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    FrameRegistry.set_frame(dummy_frame)

    # 1. Bounding box / rectangle ROI
    original_roi = api.CONFIG.motion_roi
    api.CONFIG.motion_roi = [(0.25, 0.25), (0.75, 0.75)]
    try:
        response = client.get("/frame?draw_roi=true")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"

        img_data = np.frombuffer(response.content, dtype=np.uint8)
        decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        assert decoded_img is not None
        assert decoded_img.shape == (480, 640, 3)

        # 2. Polygon ROI
        api.CONFIG.motion_roi = [(0.1, 0.1), (0.6, 0.1), (0.5, 0.6)]
        response = client.get("/frame?draw_roi=true")
        assert response.status_code == 200
        assert response.headers["content-type"] == "image/jpeg"

        img_data = np.frombuffer(response.content, dtype=np.uint8)
        decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
        assert decoded_img is not None
        assert decoded_img.shape == (480, 640, 3)
    finally:
        api.CONFIG.motion_roi = original_roi


def test_api_get_frame_with_resizing():
    """Verifies that the retrieved frame can be resized based on query parameters."""
    import numpy as np
    from src.pipeline import FrameRegistry

    dummy_frame = np.zeros((400, 800, 3), dtype=np.uint8)
    FrameRegistry.set_frame(dummy_frame)

    # Test resizing with both width and height specified
    response = client.get("/frame?width=200&height=100")
    assert response.status_code == 200
    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img.shape == (100, 200, 3)

    # Test resizing with only width specified (aspect ratio maintained)
    response = client.get("/frame?width=400")
    assert response.status_code == 200
    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img.shape == (200, 400, 3)

    # Test resizing with only height specified (aspect ratio maintained)
    response = client.get("/frame?height=50")
    assert response.status_code == 200
    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img.shape == (50, 100, 3)


def test_api_get_frame_fallback_success(monkeypatch):
    """Verifies fallback to VideoCapture when the registry has no frame."""
    import numpy as np

    # Mock cv2.VideoCapture
    class MockVideoCapture:
        def __init__(self, src):
            self.src = src
        def isOpened(self):
            return True
        def read(self):
            # Return a valid dummy frame
            return True, np.zeros((240, 320, 3), dtype=np.uint8)
        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", MockVideoCapture)

    response = client.get("/frame")
    assert response.status_code == 200
    img_data = np.frombuffer(response.content, dtype=np.uint8)
    decoded_img = cv2.imdecode(img_data, cv2.IMREAD_COLOR)
    assert decoded_img.shape == (240, 320, 3)


def test_api_get_frame_fallback_capture_fail(monkeypatch):
    """Verifies 503 error is returned if fallback VideoCapture fails to open."""
    class MockVideoCaptureFail:
        def __init__(self, src):
            self.src = src
        def isOpened(self):
            return False
        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", MockVideoCaptureFail)

    response = client.get("/frame")
    assert response.status_code == 503
    assert "offline or unavailable" in response.json()["detail"]


def test_api_get_frame_fallback_read_fail(monkeypatch):
    """Verifies 503 error is returned if fallback VideoCapture fails to read a frame."""
    class MockVideoCaptureReadFail:
        def __init__(self, src):
            self.src = src
        def isOpened(self):
            return True
        def read(self):
            return False, None
        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", MockVideoCaptureReadFail)

    response = client.get("/frame")
    assert response.status_code == 503
    assert "Failed to retrieve frame" in response.json()["detail"]


def test_api_get_frame_fallback_encode_fail(monkeypatch):
    """Verifies 500 error is returned if jpeg encoding fails."""
    from src.pipeline import FrameRegistry
    import numpy as np

    with FrameRegistry._lock:
        FrameRegistry._last_frame = np.zeros((10, 10, 3), dtype=np.uint8)

    monkeypatch.setattr(cv2, "imencode", lambda ext, img: (False, None))

    response = client.get("/frame")
    assert response.status_code == 500
    assert "Failed to encode frame" in response.json()["detail"]

def test_api_trigger_motion_endpoint_disabled_by_default():
    """Verifies that trigger_motion returns 400 if trigger_mode is not 'event'."""
    from src.config import CONFIG
    original_mode = CONFIG.trigger_mode
    CONFIG.trigger_mode = "continuous"
    try:
        response = client.post("/webhook/trigger_motion")
        assert response.status_code == 400
        assert "not in on-demand" in response.json()["detail"]
    finally:
        CONFIG.trigger_mode = original_mode


def test_api_trigger_motion_endpoint_orchestrator_not_initialized():
    """Verifies that trigger_motion returns 503 if OrchestratorRegistry instance is None."""
    from src.config import CONFIG
    from src.pipeline import OrchestratorRegistry
    
    original_mode = CONFIG.trigger_mode
    CONFIG.trigger_mode = "event"
    
    OrchestratorRegistry.set_instance(None)
    
    try:
        response = client.post("/webhook/trigger_motion")
        assert response.status_code == 503
        assert "orchestrator is not running" in response.json()["detail"]
    finally:
        CONFIG.trigger_mode = original_mode


def test_api_trigger_motion_endpoint_success():
    """Verifies that trigger_motion successfully wakes up orchestrator when configured."""
    from src.config import CONFIG
    from src.pipeline import OrchestratorRegistry
    
    original_mode = CONFIG.trigger_mode
    CONFIG.trigger_mode = "event"
    
    mock_orchestrator = MagicMock()
    mock_orchestrator.active_until = 12345.67
    
    OrchestratorRegistry.set_instance(mock_orchestrator)
    
    try:
        response = client.post("/webhook/trigger_motion")
        assert response.status_code == 200
        assert response.json()["status"] == "success"
        mock_orchestrator.trigger_event_window.assert_called_once_with(duration=CONFIG.event_stream_duration)
    finally:
        CONFIG.trigger_mode = original_mode



def test_get_clip_endpoint(tmp_path, monkeypatch):
    from src.config import CONFIG
    clip_dir = tmp_path / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    test_clip = clip_dir / "diag_test_clip.mp4"
    test_clip.write_bytes(b"fake mp4 content")
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))
    
    response = client.get("/clip/diag_test_clip.mp4")
    assert response.status_code == 200
    assert response.content == b"fake mp4 content"

    response_404 = client.get("/clip/non_existent.mp4")
    assert response_404.status_code == 404


def test_get_current_frame_with_enhancement(reset_frame_registry):
    import numpy as np
    from src.pipeline import FrameRegistry
    
    # Register a dark test frame (e.g. 50 intensity)
    test_frame = np.full((100, 100, 3), 40, dtype=np.uint8)
    FrameRegistry.set_frame(test_frame)
    
    # Request without enhancement
    res_raw = client.get("/frame")
    assert res_raw.status_code == 200
    assert res_raw.headers["content-type"] == "image/jpeg"
    
    # Request with enhancement (default method: clahe)
    res_enh = client.get("/frame?enhance_low_light=true")
    assert res_enh.status_code == 200
    assert res_enh.headers["content-type"] == "image/jpeg"

    # Request with gamma override
    res_gamma = client.get("/frame?enhance_low_light=true&enhancement_method=gamma")
    assert res_gamma.status_code == 200
    assert res_gamma.headers["content-type"] == "image/jpeg"


def test_api_path_traversal_rejected(tmp_path, monkeypatch):
    from fastapi import HTTPException
    from src.api import _safe_resolve_path
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "snapshot_dir", str(tmp_path))
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(tmp_path))

    # Router blocks encoded slashes (404) or handler blocks traversal (400)
    assert client.get("/snapshot/..%2Fsecret.txt").status_code in (400, 404)
    assert client.get("/clip/..%2Fsecret.mp4").status_code in (400, 404)
    assert client.get("/snapshot/..secret.jpg").status_code == 400
    assert client.get("/clip/..secret.mp4").status_code == 400

    for bad in ("../secret.txt", "sub/file.jpg", "..\\evil.jpg", ""):
        with pytest.raises(HTTPException) as exc_info:
            _safe_resolve_path(str(tmp_path), bad)
        assert exc_info.value.status_code == 400


def test_api_status_includes_diagnostics():
    from src.pipeline import OrchestratorRegistry

    mock_orch = MagicMock()
    mock_orch.state = "IDLE"
    mock_orch.object_tracker.session_id = "diag-sess"
    mock_orch.object_tracker.track_histories = {1: [(10.0, 20.0)]}
    mock_orch.last_luminance = 42.5
    mock_orch.last_roi_luminance = 19.2
    mock_orch.effective_fps = 9.8
    mock_orch.near_miss_count = 3

    OrchestratorRegistry.set_instance(mock_orch)
    resp = client.get("/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["full_luminance"] == 42.5
    assert data["roi_luminance"] == 19.2
    assert data["effective_fps"] == 9.8
    assert data["active_tracks"] == 1
    assert data["near_miss_count"] == 3
    assert data["model_name"] is not None
    assert data["state_changed_at"] is None  # MagicMock ignored safely
    assert data["crossing_mode"] is not None
    assert data["tracker_point"] is not None
    assert data["trigger_mode"] is not None

    mock_orch.state_changed_at = "2026-12-19T18:45:00.123456"
    resp2 = client.get("/status")
    assert resp2.status_code == 200
    assert resp2.json()["state_changed_at"] == "2026-12-19T18:45:00.123456"


def test_get_clip_porch_visit_date_scoped_prefix(tmp_path, monkeypatch):
    from src.config import CONFIG

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    # Two clips with same event_type and tracker ID on different dates
    old_clip = clip_dir / "porch_visit_id123_20261218_100000_111111.mp4"
    target_clip = clip_dir / "porch_visit_id123_20261219_180000_222222.mp4"
    old_clip.write_bytes(b"old clip")
    target_clip.write_bytes(b"target clip")
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))

    # Requesting with drifted time on 20261219 must match target_clip, not old_clip
    resp = client.get("/clip/porch_visit_id123_20261219_180005_999999.mp4")
    assert resp.status_code == 200
    assert resp.content == b"target clip"


def test_get_near_misses_missing_dir_and_listing(tmp_path, monkeypatch):
    import json
    from src.config import CONFIG

    # Missing directory -> clean []
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(tmp_path / "does_not_exist"))
    resp_empty = client.get("/near_misses")
    assert resp_empty.status_code == 200
    assert resp_empty.json() == []

    nm_dir = tmp_path / "near_miss"
    nm_dir.mkdir(parents=True, exist_ok=True)
    (nm_dir / "near_miss_id1_20261219_100000_000001.json").write_text(json.dumps({
        "tracker_id": 1,
        "frames_seen": 10,
        "timestamp": "20261219_100000_000001",
        "clip_path": "diagnostics/near_miss/near_miss_id1_20261219_100000_000001.mp4",
        "frame_width": 852,
        "frame_height": 480,
    }))
    (nm_dir / "near_miss_id2_20261219_120000_000002.json").write_text(json.dumps({
        "tracker_id": 2,
        "frames_seen": 15,
        "timestamp": "20261219_120000_000002",
        "clip_path": "diagnostics/near_miss/near_miss_id2_20261219_120000_000002.mp4",
        "frame_width": 852,
        "frame_height": 480,
    }))
    (nm_dir / "corrupt.json").write_text("{not valid json")
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(nm_dir))

    resp = client.get("/near_misses")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) == 2
    assert data[0]["tracker_id"] == 2
    assert data[0]["clip_filename"] == "near_miss_id2_20261219_120000_000002.mp4"
    assert data[0]["meta_filename"] == "near_miss_id2_20261219_120000_000002.json"
    assert data[0]["frame_width"] == 852
    assert data[0]["frame_height"] == 480
    assert data[1]["tracker_id"] == 1

    resp_lim = client.get("/near_misses?limit=1")
    assert resp_lim.status_code == 200
    assert len(resp_lim.json()) == 1
    assert resp_lim.json()[0]["tracker_id"] == 2


def test_get_near_miss_file_security_and_serving(tmp_path, monkeypatch):
    from src.config import CONFIG

    nm_dir = tmp_path / "near_miss"
    nm_dir.mkdir(parents=True, exist_ok=True)
    meta_file = nm_dir / "nm_id5.json"
    meta_file.write_text('{"tracker_id": 5}')
    clip_file = nm_dir / "nm_id5.mp4"
    clip_file.write_bytes(b"fake nm mp4")
    bad_file = nm_dir / "nm_id5.txt"
    bad_file.write_text("nope")
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(nm_dir))

    assert client.get("/near_miss/..%2Fsecret.json").status_code in (400, 404)
    assert client.get("/near_miss/..secret.json").status_code == 400
    assert client.get("/near_miss/.hidden.json").status_code == 400
    assert client.get("/near_miss/nm_id5.txt").status_code == 400
    assert client.get("/near_miss/missing.json").status_code == 404

    resp_json = client.get("/near_miss/nm_id5.json")
    assert resp_json.status_code == 200
    assert resp_json.headers["content-type"].startswith("application/json")
    assert resp_json.json() == {"tracker_id": 5}

    resp_mp4 = client.get("/near_miss/nm_id5.mp4")
    assert resp_mp4.status_code == 200
    assert resp_mp4.headers["content-type"] == "video/mp4"
    assert resp_mp4.content == b"fake nm mp4"


def test_serve_web_video_unique_temp_files_and_cleanup(tmp_path, monkeypatch):
    """Concurrent transcodes use distinct temp files and clean them up on ffmpeg failure."""
    import concurrent.futures
    import threading
    import time
    from src.api import _serve_web_video

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    src_clip = clip_dir / "race_test.mp4"
    src_clip.write_bytes(b"raw mp4")

    recorded_tmps = []
    rec_lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=2.0)

    def fake_run_ok(cmd, stdout=None, stderr=None):
        out_path = cmd[-1]
        with rec_lock:
            recorded_tmps.append(out_path)
        try:
            barrier.wait()
        except threading.BrokenBarrierError:
            pass
        with open(out_path, "wb") as f:
            f.write(b"h264 bytes")
        res = MagicMock()
        res.returncode = 0
        return res

    monkeypatch.setattr("src.api.subprocess.run", fake_run_ok)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futs = [pool.submit(_serve_web_video, str(src_clip), str(clip_dir)) for _ in range(2)]
        resps = [f.result() for f in futs]

    assert len(resps) == 2
    assert len(recorded_tmps) == 2
    assert recorded_tmps[0] != recorded_tmps[1]
    assert not any(os.path.exists(p) for p in recorded_tmps)

    # Failure path: ffmpeg returns non-zero -> temp file must be removed
    fail_clip = clip_dir / "fail_test.mp4"
    fail_clip.write_bytes(b"raw fail")
    fail_tmps = []

    def fake_run_fail(cmd, stdout=None, stderr=None):
        out_path = cmd[-1]
        fail_tmps.append(out_path)
        with open(out_path, "wb") as f:
            f.write(b"partial")
        res = MagicMock()
        res.returncode = 1
        return res

    monkeypatch.setattr("src.api.subprocess.run", fake_run_fail)
    resp_fail = _serve_web_video(str(fail_clip), str(clip_dir))
    assert resp_fail.path == str(fail_clip)
    assert len(fail_tmps) == 1
    assert not os.path.exists(fail_tmps[0])
    # Give a moment in case of filesystem quirks; verify no leftover .tmp.mp4 files remain
    time.sleep(0.01)
    cache_dir = clip_dir / ".web_cache"
    assert [p for p in cache_dir.iterdir() if p.name.endswith(".tmp.mp4")] == []


def test_get_clip_allowlist_and_microsecondless_date_scope(tmp_path, monkeypatch):
    """GET /clip rejects dotfiles/non-video extensions and keeps date scope when microseconds are omitted."""
    from src.config import CONFIG

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    (clip_dir / ".hidden.mp4").write_bytes(b"hidden")
    (clip_dir / "notes.txt").write_text("text")
    (clip_dir / "meta.json").write_text("{}")
    old_clip = clip_dir / "porch_visit_id12_20261218_123456_111111.mp4"
    old_clip.write_bytes(b"old date clip")
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))

    assert client.get("/clip/.hidden.mp4").status_code == 400
    assert client.get("/clip/notes.txt").status_code == 400
    assert client.get("/clip/meta.json").status_code == 400

    # Different date with no microseconds must NOT match 20261218 clip
    assert client.get("/clip/porch_visit_id12_20261219_123456.mp4").status_code == 404

    # Same date with no microseconds matches the 20261219 clip
    target_clip = clip_dir / "porch_visit_id12_20261219_123450_222222.mp4"
    target_clip.write_bytes(b"target date clip")
    resp = client.get("/clip/porch_visit_id12_20261219_123456.mp4")
    assert resp.status_code == 200
    assert resp.content == b"target date clip"


def test_events_enriched_fields_and_has_clip(db_manager, tmp_path):
    """GET /events exposes clip_path, has_clip, transitions, reason, trajectory, and X-Total-Count."""
    existing_clip = tmp_path / "enter_id1.mp4"
    existing_clip.write_bytes(b"video")
    missing_clip = str(tmp_path / "gone.mp4")

    db_manager.log_event(
        "ENTER",
        tracker_id=1,
        confidence=0.91,
        clip_path=str(existing_clip),
        reason="corridor_cross",
        frame_width=1280,
        frame_height=720,
        first_point=[100.0, 200.0],
        last_point=[300.0, 400.0],
        trajectory=[[100.0, 200.0], [200.0, 300.0], [300.0, 400.0]],
    )
    db_manager.log_event("LEAVE", tracker_id=1, confidence=0.88, clip_path=missing_clip)

    resp = client.get("/events?limit=10")
    assert resp.status_code == 200
    assert resp.headers["x-total-count"] == "2"
    data = resp.json()
    assert len(data) == 2

    leave_ev = data[0]
    assert leave_ev["has_clip"] is False
    assert leave_ev["clip_path"] is None
    assert leave_ev["occupancy_before"] == 1
    assert leave_ev["occupancy_after"] == 0

    enter_ev = data[1]
    assert enter_ev["has_clip"] is True
    assert enter_ev["clip_path"] == str(existing_clip)
    assert enter_ev["occupancy_before"] == 0
    assert enter_ev["occupancy_after"] == 1
    assert enter_ev["reason"] == "corridor_cross"
    assert enter_ev["frame_width"] == 1280
    assert enter_ev["frame_height"] == 720
    assert enter_ev["trajectory"] == [[100.0, 200.0], [200.0, 300.0], [300.0, 400.0]]


def test_events_legacy_clip_resolution_and_deleted_clip(db_manager, tmp_path, monkeypatch):
    """GET /events resolves & backfills legacy NULL clip_path, returns false for deleted or snapshotless rows."""
    from src.config import CONFIG

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))

    legacy_clip = clip_dir / "leave_id1417_20261219_214713_042623.mp4"
    legacy_clip.write_bytes(b"fake mp4 data")
    other_same_day_clip = clip_dir / "leave_id1417_20261219_100000_000000.mp4"
    other_same_day_clip.write_bytes(b"different clip")

    # 1. Legacy row: clip_path=NULL, matching .mp4 on disk
    e_legacy = db_manager.log_event(
        "LEAVE",
        tracker_id=1417,
        snapshot_path="snapshots/leave_id1417_20261219_214713_042623.jpg",
    )
    # 2. Deleted/rotated row: stored clip_path points to missing file (must NOT match other_same_day_clip)
    deleted_path = str(clip_dir / "leave_id1417_20261219_120000_000000.mp4")
    e_deleted = db_manager.log_event(
        "LEAVE",
        tracker_id=1417,
        snapshot_path="snapshots/leave_id1417_20261219_120000_000000.jpg",
        clip_path=deleted_path,
    )
    # 3. FORCE_RESET row with no snapshot_path
    e_reset = db_manager.force_reset_state(is_someone_home=False, current_occupancy=0, reason="sync")

    resp = client.get("/events?limit=10")
    assert resp.status_code == 200
    by_id = {ev["id"]: ev for ev in resp.json()}

    assert by_id[e_legacy]["has_clip"] is True
    assert by_id[e_legacy]["clip_path"] == str(legacy_clip)
    # Verify served cleanly by GET /clip/{basename} with Range 206
    r_clip = client.get(
        f"/clip/{os.path.basename(by_id[e_legacy]['clip_path'])}",
        headers={"Range": "bytes=0-3"},
    )
    assert r_clip.status_code == 206
    # Verify backfilled in SQLite
    assert db_manager.get_event_by_id(e_legacy).clip_path == str(legacy_clip)

    assert by_id[e_deleted]["has_clip"] is False
    assert by_id[e_deleted]["clip_path"] is None

    assert by_id[e_reset]["has_clip"] is False
    assert by_id[e_reset]["clip_path"] is None


def test_events_filtering_pagination_and_validation(db_manager):
    """GET /events supports event_type, session_id, since/until, low_light_only, offset, before_id."""
    e1 = db_manager.log_event("ENTER", tracker_id=1, session_id="sa", luminance=100.0)
    e2 = db_manager.log_event("PORCH_VISIT", tracker_id=2, session_id="sa", luminance=25.0)
    e3 = db_manager.log_event("LEAVE", tracker_id=1, session_id="sb", roi_luminance=15.0, luminance=90.0)

    r_types = client.get("/events?event_type=ENTER,PORCH_VISIT")
    assert r_types.status_code == 200
    assert r_types.headers["x-total-count"] == "2"
    assert [e["id"] for e in r_types.json()] == [e2, e1]

    r_sess = client.get("/events?session_id=sb")
    assert r_sess.status_code == 200
    assert r_sess.headers["x-total-count"] == "1"
    assert r_sess.json()[0]["id"] == e3

    r_ll = client.get("/events?low_light_only=true")
    assert r_ll.status_code == 200
    assert r_ll.headers["x-total-count"] == "2"
    assert [e["id"] for e in r_ll.json()] == [e3, e2]

    r_cursor = client.get(f"/events?before_id={e3}&limit=10")
    assert r_cursor.status_code == 200
    assert r_cursor.headers["x-total-count"] == "3"
    assert [e["id"] for e in r_cursor.json()] == [e2, e1]

    r_offset = client.get("/events?limit=1&offset=1")
    assert r_offset.status_code == 200
    assert r_offset.headers["x-total-count"] == "3"
    assert r_offset.json()[0]["id"] == e2

    assert client.get("/events?since=not-a-timestamp").status_code == 422
    assert client.get("/events?until=not-a-timestamp").status_code == 422
    assert client.get("/events?limit=200").status_code == 200
    assert client.get("/events?limit=201").status_code == 422


def test_frame_etag_304_and_telemetry_headers():
    """GET /frame emits ETag + telemetry headers and returns 304 when If-None-Match matches."""
    import numpy as np
    from src.pipeline import FrameRegistry, OrchestratorRegistry

    mock_orch = MagicMock()
    mock_orch.object_tracker.track_histories = {1: [(0, 0)], 2: [(1, 1)]}
    mock_orch.effective_fps = 8.75
    mock_orch.last_roi_luminance = 33.4
    OrchestratorRegistry.set_instance(mock_orch)

    FrameRegistry.set_frame(np.zeros((100, 120, 3), dtype=np.uint8))
    r1 = client.get("/frame?draw_roi=true")
    assert r1.status_code == 200
    assert r1.headers["cache-control"] == "no-store"
    assert "etag" in r1.headers
    assert "x-frame-timestamp" in r1.headers
    assert r1.headers["x-active-tracks"] == "2"
    assert r1.headers["x-effective-fps"] == "8.75"
    assert r1.headers["x-roi-luminance"] == "33.40"

    etag = r1.headers["etag"]
    r304 = client.get("/frame?draw_roi=true", headers={"If-None-Match": etag})
    assert r304.status_code == 304
    assert r304.content == b""

    # Different overlay flag invalidates ETag
    r_diff = client.get("/frame?draw_roi=false", headers={"If-None-Match": etag})
    assert r_diff.status_code == 200

    # New frame invalidates ETag
    FrameRegistry.set_frame(np.ones((100, 120, 3), dtype=np.uint8) * 50)
    r_new = client.get("/frame?draw_roi=true", headers={"If-None-Match": etag})
    assert r_new.status_code == 200
    assert r_new.headers["etag"] != etag


def test_media_range_requests_and_cache_headers(tmp_path, monkeypatch):
    """Clip and near-miss video endpoints support HTTP Range 206 and emit Cache-Control headers."""
    from src.config import CONFIG

    clip_dir = tmp_path / "clips"
    clip_dir.mkdir()
    nm_dir = tmp_path / "nm"
    nm_dir.mkdir()
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir()

    payload = bytes(range(256)) * 16  # 4096 bytes
    (clip_dir / "range_test.mp4").write_bytes(payload)
    (nm_dir / "nm_range.mp4").write_bytes(payload)
    (nm_dir / "nm_range.json").write_text('{"tracker_id": 1}')
    (snap_dir / "snap.jpg").write_bytes(b"jpegbytes")

    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(nm_dir))
    monkeypatch.setattr(CONFIG, "snapshot_dir", str(snap_dir))

    r_clip = client.get("/clip/range_test.mp4", headers={"Range": "bytes=0-1023"})
    assert r_clip.status_code == 206
    assert r_clip.headers["accept-ranges"] == "bytes"
    assert r_clip.headers["cache-control"] == "public, max-age=86400, immutable"
    assert len(r_clip.content) == 1024
    assert r_clip.content == payload[:1024]

    r_nm = client.get("/near_miss/nm_range.mp4", headers={"Range": "bytes=0-1023"})
    assert r_nm.status_code == 206
    assert r_nm.headers["cache-control"] == "public, max-age=86400, immutable"
    assert len(r_nm.content) == 1024

    r_json = client.get("/near_miss/nm_range.json")
    assert r_json.status_code == 200
    assert r_json.headers["cache-control"] == "no-cache"

    r_snap = client.get("/snapshot/snap.jpg")
    assert r_snap.status_code == 200
    assert r_snap.headers["cache-control"] == "public, max-age=86400, immutable"

    r_status = client.get("/status")
    assert r_status.status_code == 200
    assert r_status.headers["cache-control"] == "no-store"
    assert "daemon_version" in r_status.json()
    assert "uptime_seconds" in r_status.json()


def test_near_miss_pagination_thumbnail_label_and_delete(tmp_path, monkeypatch):
    """Tests near-miss offset/X-Total-Count, thumbnail serving, labeling, and safe deletion."""
    import json
    from src.config import CONFIG
    from src.pipeline import OrchestratorRegistry

    nm_dir = tmp_path / "near_miss"
    cache_dir = nm_dir / ".web_cache"
    cache_dir.mkdir(parents=True)

    for idx in (1, 2):
        meta = {
            "tracker_id": idx,
            "frames_seen": 10 + idx,
            "timestamp": f"20261219_12000{idx}_000000",
            "clip_path": str(nm_dir / f"nm_{idx}.mp4"),
            "thumbnail_filename": f"nm_{idx}.jpg",
            "rejection_reason": "never_reached_doorway",
        }
        (nm_dir / f"nm_{idx}.json").write_text(json.dumps(meta))
        (nm_dir / f"nm_{idx}.mp4").write_bytes(b"mp4data")
        (nm_dir / f"nm_{idx}.jpg").write_bytes(b"jpgdata")
    (cache_dir / "nm_2_h264.mp4").write_bytes(b"cached")

    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(nm_dir))
    mock_orch = MagicMock()
    mock_orch.near_miss_count = 2
    OrchestratorRegistry.set_instance(mock_orch)

    # Pagination + X-Total-Count
    r_list = client.get("/near_misses?limit=1&offset=1")
    assert r_list.status_code == 200
    assert r_list.headers["x-total-count"] == "2"
    items = r_list.json()
    assert len(items) == 1
    assert items[0]["tracker_id"] == 1
    assert items[0]["rejection_reason"] == "never_reached_doorway"
    assert items[0]["thumbnail_filename"] == "nm_1.jpg"

    # Thumbnail endpoint + security
    r_thumb = client.get("/near_miss/thumb/nm_1.jpg")
    assert r_thumb.status_code == 200
    assert r_thumb.headers["content-type"] == "image/jpeg"
    assert r_thumb.headers["cache-control"] == "public, max-age=86400, immutable"
    assert r_thumb.content == b"jpgdata"
    assert client.get("/near_miss/thumb/missing.jpg").status_code == 404
    assert client.get("/near_miss/thumb/nm_1.mp4").status_code == 400
    assert client.get("/near_miss/thumb/.hidden.jpg").status_code == 400
    assert client.get("/near_miss/thumb/..%2Fnm_1.jpg").status_code in (400, 404)

    # Labeling
    r_label = client.post(
        "/near_misses/nm_2.json/label",
        json={"label": "true_enter", "notes": "Fast walk-in"},
    )
    assert r_label.status_code == 200
    labeled = r_label.json()
    assert labeled["label"] == "true_enter"
    assert labeled["notes"] == "Fast walk-in"
    assert client.post("/near_misses/nm_2.json/label", json={"label": "bogus"}).status_code == 422
    assert client.post("/near_misses/..evil.json/label", json={"label": "false_positive"}).status_code == 400
    assert client.post("/near_misses/missing.json/label", json={"label": "false_positive"}).status_code == 404

    # Delete removes json, mp4, jpg, and cached transcode, and decrements count
    r_del = client.delete("/near_misses/nm_2.json")
    assert r_del.status_code == 200
    assert r_del.json() == {"status": "deleted", "meta_filename": "nm_2.json"}
    assert not (nm_dir / "nm_2.json").exists()
    assert not (nm_dir / "nm_2.mp4").exists()
    assert not (nm_dir / "nm_2.jpg").exists()
    assert not (cache_dir / "nm_2_h264.mp4").exists()
    assert mock_orch.near_miss_count == 1
    assert client.delete("/near_misses/nm_2.json").status_code == 404
    assert client.delete("/near_misses/..bad.json").status_code == 400


def test_stats_endpoint_windows_and_segments(db_manager, tmp_path, monkeypatch):
    """GET /stats returns counts, segments, hourly buckets, near_miss count, and rejects invalid window."""
    import json
    from datetime import datetime, timedelta
    from src.config import CONFIG

    nm_dir = tmp_path / "nm_stats"
    nm_dir.mkdir()
    recent_ts = (datetime.now() - timedelta(hours=1)).strftime("%Y%m%d_%H%M%S_%f")
    (nm_dir / "nm_recent.json").write_text(json.dumps({"tracker_id": 1, "timestamp": recent_ts}))
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(nm_dir))

    db_manager.log_event("ENTER", tracker_id=1, confidence=0.9, luminance=30.0)
    db_manager.log_event("PORCH_VISIT", tracker_id=2, confidence=0.7, luminance=80.0)

    r = client.get("/stats?window=24h")
    assert r.status_code == 200
    data = r.json()
    assert data["window"] == "24h"
    assert data["counts"]["enter"] == 1
    assert data["counts"]["porch_visit"] == 1
    assert data["counts"]["near_miss"] == 1
    assert data["occupancy_summary"]["peak_occupancy"] == 1
    assert data["occupancy_summary"]["low_light_event_count"] == 1
    assert data["occupancy_summary"]["average_confidence"] == 0.8
    assert len(data["segments"]) >= 1
    assert len(data["hourly_buckets"]) == 1

    assert client.get("/stats?window=7d").status_code == 200
    assert client.get("/stats?window=30d").status_code == 200
    assert client.get("/stats?window=99d").status_code == 422


def test_config_endpoint_geometry_and_redaction(tmp_path, monkeypatch):
    """GET /config scales geometry to pixel space when frame known and never leaks secrets."""
    import numpy as np
    from src.config import CONFIG
    from src.pipeline import FrameRegistry, OrchestratorRegistry

    monkeypatch.setattr(CONFIG, "rtsp_url", "rtsp://admin:supersecret@10.0.0.5/stream")
    monkeypatch.setattr(CONFIG, "webhook_urls", ["http://secret-webhook.internal/hook"])
    monkeypatch.setattr(CONFIG, "api_token", "top-secret-token")
    monkeypatch.setattr(CONFIG, "api_auth_all_routes", False)
    monkeypatch.setattr(CONFIG, "detection_roi", [0.1, 0.2, 0.9, 0.8])
    monkeypatch.setattr(CONFIG, "motion_roi", [(0.0, 0.0), (1.0, 1.0)])
    monkeypatch.setattr(CONFIG, "snapshot_dir", str(tmp_path / "snaps"))
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(tmp_path / "clips"))
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", str(tmp_path / "nm"))

    mock_orch = MagicMock()
    mock_orch.rtsp_reconnect_count = 2
    mock_orch.dropped_frames = 5
    mock_orch.object_tracker._last_frame_shape = None
    OrchestratorRegistry.set_instance(mock_orch)

    # Without a frame -> normalized coordinate space
    r_norm = client.get("/config")
    assert r_norm.status_code == 200
    norm_data = r_norm.json()
    assert norm_data["geometry"]["coordinate_space"] == "normalized"
    assert norm_data["camera_resolution"] is None

    # With a frame -> pixel coordinate space
    FrameRegistry.set_frame(np.zeros((720, 1280, 3), dtype=np.uint8))
    r_px = client.get("/config")
    assert r_px.status_code == 200
    px_data = r_px.json()
    assert px_data["geometry"]["coordinate_space"] == "pixel"
    assert px_data["camera_resolution"] == {"width": 1280, "height": 720}
    assert px_data["geometry"]["detection_roi"][0] == [128, 144]
    assert px_data["thresholds"]["detection_containment_threshold"] == CONFIG.detection_containment_threshold
    assert px_data["health"]["rtsp_reconnect_count"] == 2
    assert px_data["health"]["dropped_frames"] == 5

    raw_text = r_px.text
    assert "supersecret" not in raw_text
    assert "rtsp_url" not in raw_text
    assert "secret-webhook" not in raw_text
    assert "top-secret-token" not in raw_text


def test_reset_reason_normalization_and_adjust_endpoint(db_manager):
    """POST /reset persists reason & returns occupancy_status; POST /adjust is atomic and clamps at 0."""
    r_reset = client.post(
        "/reset",
        json={"is_someone_home": False, "current_occupancy": 4, "reason": "Manual clear"},
    )
    assert r_reset.status_code == 200
    body = r_reset.json()
    assert body["occupancy_status"]["is_someone_home"] is False
    assert body["occupancy_status"]["current_occupancy"] == 0
    ev = db_manager.get_event_by_id(body["event_id"])
    assert ev.reason == "Manual clear"

    r_plus = client.post("/adjust", json={"delta": 1, "reason": "Guest arrived"})
    assert r_plus.status_code == 200
    assert r_plus.json()["occupancy_status"]["current_occupancy"] == 1
    assert r_plus.json()["occupancy_status"]["is_someone_home"] is True

    r_minus = client.post("/adjust", json={"delta": -1})
    assert r_minus.status_code == 200
    assert r_minus.json()["occupancy_status"]["current_occupancy"] == 0
    assert r_minus.json()["occupancy_status"]["is_someone_home"] is False

    r_clamp = client.post("/adjust", json={"delta": -1})
    assert r_clamp.status_code == 200
    assert r_clamp.json()["occupancy_status"]["current_occupancy"] == 0

    assert client.post("/adjust", json={"delta": 2}).status_code == 422


def test_health_endpoint_states():
    """GET /health returns 200 in API-only/healthy mode and 503 when orchestrator stopped."""
    from src.pipeline import OrchestratorRegistry

    OrchestratorRegistry.set_instance(None)
    r_api_only = client.get("/health")
    assert r_api_only.status_code == 200
    assert r_api_only.json()["ok"] is True
    assert r_api_only.json()["camera_connected"] is False

    mock_orch = MagicMock()
    mock_orch.running = True
    mock_orch.reader = MagicMock(running=True)
    OrchestratorRegistry.set_instance(mock_orch)
    r_ok = client.get("/health")
    assert r_ok.status_code == 200
    assert r_ok.json()["camera_connected"] is True

    mock_orch.running = False
    r_down = client.get("/health")
    assert r_down.status_code == 503
    assert r_down.json()["ok"] is False


def test_api_token_auth_protection(monkeypatch):
    """When CCTV_API_TOKEN is set, mutating routes require auth; /health stays open."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "api_token", "my-secret-token")
    monkeypatch.setattr(CONFIG, "api_auth_all_routes", False)

    # /health and reads remain open by default
    assert client.get("/health").status_code == 200
    assert client.get("/status").status_code == 200

    # Mutating routes require Bearer or X-API-Key
    assert client.post("/adjust", json={"delta": 1}).status_code == 401
    assert client.post("/adjust", json={"delta": 1}, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/adjust", json={"delta": 1}, headers={"Authorization": "Bearer my-secret-token"}).status_code == 200
    assert client.post("/adjust", json={"delta": -1}, headers={"X-API-Key": "my-secret-token"}).status_code == 200

    # Opt-in full route protection still keeps /health open
    monkeypatch.setattr(CONFIG, "api_auth_all_routes", True)
    assert client.get("/health").status_code == 200
    assert client.get("/status").status_code == 401
    assert client.get("/status", headers={"X-API-Key": "my-secret-token"}).status_code == 200


def test_sse_stream_events_and_subscriber_cap():
    """GET /stream/events emits initial status, pushes live activity, enforces cap, and cleans up."""
    import asyncio
    import src.api as api
    from src.events_bus import event_broadcaster

    event_broadcaster.clear()

    class _FakeRequest:
        async def is_disconnected(self):
            return False

    async def _run():
        resp = await api.stream_events(_FakeRequest())
        assert resp.media_type == "text/event-stream"
        assert resp.headers["cache-control"] == "no-cache"
        assert resp.headers["x-accel-buffering"] == "no"

        try:
            first_chunk = await resp.body_iterator.__anext__()
            assert "event: status" in first_chunk

            event_broadcaster.publish("activity", {"id": 99, "event_type": "ENTER"})
            second_chunk = await resp.body_iterator.__anext__()
            assert "event: activity" in second_chunk
            assert '"ENTER"' in second_chunk
        finally:
            await resp.body_iterator.aclose()

        assert event_broadcaster.subscriber_count() == 0

        # Subscriber cap returns 503
        loop = asyncio.get_running_loop()
        queues = [event_broadcaster.subscribe(loop) for _ in range(event_broadcaster.max_subscribers)]
        try:
            r503 = client.get("/stream/events")
            assert r503.status_code == 503
        finally:
            for q in queues:
                if q is not None:
                    event_broadcaster.unsubscribe(q)
        assert event_broadcaster.subscriber_count() == 0

    asyncio.run(_run())


def test_mjpeg_stream_and_viewer_cap(monkeypatch):
    """GET /stream/mjpeg streams multipart JPEG frames and enforces MAX_MJPEG_VIEWERS."""
    import asyncio
    import numpy as np
    import src.api as api
    from src.pipeline import FrameRegistry

    FrameRegistry.set_frame(np.zeros((40, 60, 3), dtype=np.uint8))

    class _FakeRequest:
        async def is_disconnected(self):
            return False

    async def _run():
        resp = await api.stream_mjpeg(
            _FakeRequest(),
            draw_tripwire=False,
            draw_roi=False,
            enhance_low_light=False,
            enhancement_method=None,
            width=None,
            height=None,
            fps=10.0,
        )
        assert resp.media_type.startswith("multipart/x-mixed-replace")
        try:
            chunk = await resp.body_iterator.__anext__()
            assert b"--frame\r\n" in chunk
            assert b"Content-Type: image/jpeg" in chunk
            assert b"\xff\xd8" in chunk
        finally:
            await resp.body_iterator.aclose()

        assert api._mjpeg_viewers == 0

        # Viewer cap -> 503
        monkeypatch.setattr(api, "_mjpeg_viewers", api.MAX_MJPEG_VIEWERS)
        r503 = client.get("/stream/mjpeg")
        assert r503.status_code == 503

    asyncio.run(_run())


def test_signal_stream_shutdown_exits_sse_and_mjpeg_immediately():
    """signal_stream_shutdown wakes open SSE and MJPEG generators and cleans up counts."""
    import asyncio
    import numpy as np
    import src.api as api
    from src.events_bus import event_broadcaster
    from src.pipeline import FrameRegistry

    event_broadcaster.clear()
    api.reset_stream_shutdown()
    FrameRegistry.set_frame(np.zeros((20, 30, 3), dtype=np.uint8))

    class _FakeRequest:
        async def is_disconnected(self):
            return False

    async def _run():
        try:
            sse_resp = await api.stream_events(_FakeRequest())
            mjpeg_resp = await api.stream_mjpeg(
                _FakeRequest(),
                draw_tripwire=False,
                draw_roi=False,
                enhance_low_light=False,
                enhancement_method=None,
                width=None,
                height=None,
                fps=0.5,  # long sleep interval proves shutdown wakes immediately
            )

            # Consume first chunk from each so both generators are actively waiting
            assert "event: status" in await sse_resp.body_iterator.__anext__()
            assert b"--frame\r\n" in await mjpeg_resp.body_iterator.__anext__()
            assert event_broadcaster.subscriber_count() == 1
            assert api._mjpeg_viewers == 1

            sse_next = asyncio.create_task(sse_resp.body_iterator.__anext__())
            mjpeg_next = asyncio.create_task(mjpeg_resp.body_iterator.__anext__())
            await asyncio.sleep(0.02)

            api.signal_stream_shutdown()

            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(sse_next, timeout=0.5)
            with pytest.raises(StopAsyncIteration):
                await asyncio.wait_for(mjpeg_next, timeout=0.5)

            assert event_broadcaster.subscriber_count() == 0
            assert api._mjpeg_viewers == 0

            # New SSE/MJPEG connections while shutting down return clear 503 detail
            r_sse_sd = client.get("/stream/events")
            assert r_sse_sd.status_code == 503
            assert r_sse_sd.json()["detail"] == "Server is shutting down"
            r_mjpeg_sd = client.get("/stream/mjpeg")
            assert r_mjpeg_sd.status_code == 503
            assert r_mjpeg_sd.json()["detail"] == "Server is shutting down"
        finally:
            api.reset_stream_shutdown()

    asyncio.run(_run())


def test_static_files_protected_and_immutable_headers(monkeypatch, tmp_path):
    """Mounted /snapshots enforces auth when api_auth_all_routes=True and sets immutable Cache-Control."""
    import src.api as api
    from src.config import CONFIG

    snap_file = os.path.join(CONFIG.snapshot_dir, "pr11_auth_test.jpg")
    with open(snap_file, "wb") as f:
        f.write(b"jpgbytes")
    try:
        monkeypatch.setattr(CONFIG, "api_token", "static-secret")
        monkeypatch.setattr(CONFIG, "api_auth_all_routes", True)

        assert client.get("/snapshots/pr11_auth_test.jpg").status_code == 401
        r_ok = client.get(
            "/snapshots/pr11_auth_test.jpg",
            headers={"Authorization": "Bearer static-secret"},
        )
        assert r_ok.status_code == 200
        assert r_ok.headers["cache-control"] == "public, max-age=86400, immutable"

        r_key = client.get(
            "/snapshots/pr11_auth_test.jpg",
            headers={"X-API-Key": "static-secret"},
        )
        assert r_key.status_code == 200
    finally:
        if os.path.exists(snap_file):
            os.remove(snap_file)


def test_reset_normalizes_true_zero_and_events_no_date_fallback(db_manager, tmp_path, monkeypatch):
    """POST /reset normalizes (True, 0) -> (True, 1); GET /events does not backfill unrelated same-day clips."""
    from src.config import CONFIG

    r = client.post("/reset", json={"is_someone_home": True, "current_occupancy": 0})
    assert r.status_code == 200
    occ_status = r.json()["occupancy_status"]
    assert occ_status["is_someone_home"] is True
    assert occ_status["current_occupancy"] == 1

    clip_dir = tmp_path / "clips_nodate"
    clip_dir.mkdir()
    (clip_dir / "leave_id1417_20261219_220000_000000.mp4").write_bytes(b"unrelated")
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", str(clip_dir))

    eid = db_manager.log_event(
        "LEAVE",
        tracker_id=1417,
        snapshot_path="snapshots/leave_id1417_20261219_080000_000000.jpg",
    )
    resp = client.get("/events?limit=10")
    assert resp.status_code == 200
    by_id = {ev["id"]: ev for ev in resp.json()}
    assert by_id[eid]["has_clip"] is False
    assert by_id[eid]["clip_path"] is None
    assert db_manager.get_event_by_id(eid).clip_path is None


def test_sse_emits_keepalive_independently_of_heartbeat(monkeypatch):
    """SSE emits : keepalive comments even when SSE_HEARTBEAT_SECONDS < SSE_KEEPALIVE_SECONDS."""
    import asyncio
    import src.api as api
    from src.events_bus import event_broadcaster

    event_broadcaster.clear()
    api.reset_stream_shutdown()
    monkeypatch.setattr(api, "SSE_HEARTBEAT_SECONDS", 0.04)
    monkeypatch.setattr(api, "SSE_KEEPALIVE_SECONDS", 0.07)

    class _FakeRequest:
        async def is_disconnected(self):
            return False

    async def _run():
        resp = await api.stream_events(_FakeRequest())
        chunks = []
        try:
            for _ in range(5):
                chunks.append(await asyncio.wait_for(resp.body_iterator.__anext__(), timeout=0.5))
                if any(c.startswith(": keepalive") for c in chunks):
                    break
        finally:
            await resp.body_iterator.aclose()
        assert any(c.startswith("event: status") for c in chunks)
        assert any(c.startswith(": keepalive") for c in chunks)

    asyncio.run(_run())


def test_api_status_includes_cooldown_and_moving_tracks():
    from src.pipeline import OrchestratorRegistry

    mock_orch = MagicMock()
    mock_orch.state = "ACTIVE"
    mock_orch.object_tracker.session_id = "cool-sess"
    mock_orch.object_tracker.track_histories = {1: [(10.0, 20.0)], 2: [(30.0, 40.0)]}
    mock_orch._get_moving_active_track_count.return_value = 0
    mock_orch.last_motion_detected = False
    mock_orch.cooldown_counter = 42

    OrchestratorRegistry.set_instance(mock_orch)
    resp = client.get("/status")
    assert resp.status_code == 200
    data = resp.json()
    assert data["active_tracks"] == 2
    assert data["moving_active_tracks"] == 0
    assert data["last_motion_detected"] is False
    assert data["cooldown_counter"] == 42
