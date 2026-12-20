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
