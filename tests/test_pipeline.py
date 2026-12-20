import os
import time
import numpy as np
from unittest.mock import MagicMock, patch
import logging
from src.pipeline import PipelineOrchestrator
from src.video_reader import ThreadedVideoReader
from src.motion_detector import MotionDetector
from src.object_tracker import ObjectTracker
from src.types import CrossingEvent

def test_pipeline_states_idle_to_active(db_manager):
    """Verifies that the orchestrator switches states correctly when motion is detected."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    
    # Configure mock object tracker to have empty tracks
    mock_ot.track_histories = {}
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        cooldown_frames=5
    )
    
    assert orchestrator.state == "IDLE"
    
    # 1. No motion frame
    mock_md.detect.return_value = False
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    events = orchestrator.process_single_frame(frame)
    
    assert len(events) == 0
    assert orchestrator.state == "IDLE"
    assert mock_ot.process_frame.called is False
    
    # 2. Motion detected frame
    mock_md.detect.return_value = True
    mock_ot.process_frame.return_value = []
    
    events = orchestrator.process_single_frame(frame)
    assert len(events) == 0
    assert orchestrator.state == "ACTIVE"
    assert orchestrator.cooldown_counter == 5
    assert mock_ot.process_frame.called is True

def test_pipeline_active_cooldown(db_manager):
    """Verifies the active cooldown works and reverts back to IDLE after cooldown frames."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    
    mock_ot.track_histories = {}
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        cooldown_frames=2
    )
    
    # Prime pipeline into ACTIVE state
    orchestrator.state = "ACTIVE"
    orchestrator.cooldown_counter = 2
    
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Frame 1: No motion, no tracks -> Cooldown decrements
    mock_md.detect.return_value = False
    mock_ot.process_frame.return_value = []
    
    orchestrator.process_single_frame(frame)
    assert orchestrator.state == "ACTIVE"
    assert orchestrator.cooldown_counter == 1
    
    # Frame 2: Still no motion, no tracks -> Reverts to IDLE
    orchestrator.process_single_frame(frame)
    assert orchestrator.state == "IDLE"
    assert mock_md.reset.called is True

def test_pipeline_logs_events(db_manager):
    """Verifies that detected events are logged into the database and update presence."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    
    mock_ot.track_histories = {}
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        cooldown_frames=5
    )
    
    # Prime into active
    orchestrator.state = "ACTIVE"
    
    # Set mock_ot to return an ENTER event
    mock_md.detect.return_value = True
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="ENTER",
        tracker_id=9,
        confidence=0.88,
        snapshot_path="/fake/path.jpg"
    )]
    
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    events = orchestrator.process_single_frame(frame)
    
    assert len(events) == 1
    assert events[0].event_type == "ENTER"
    
    # Check DB
    state = db_manager.get_current_state()
    assert state.is_someone_home is True
    assert state.current_occupancy == 1
    
    recent_events = db_manager.get_recent_events(limit=1)
    assert recent_events[0].event_type == "ENTER"
    assert recent_events[0].tracker_id == 9
    assert recent_events[0].confidence == 0.88
    assert recent_events[0].snapshot_path == "/fake/path.jpg"

def test_pipeline_process_frame_exception(db_manager):
    """Verifies process_single_frame handles exceptions gracefully."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.side_effect = RuntimeError("Motion detector failure")
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    # This should log but not raise the exception
    events = orchestrator.process_single_frame(frame)
    assert events == []

@patch('cv2.VideoCapture')
def test_threaded_video_reader_loop_and_reconnect(mock_video_capture):
    """Tests ThreadedVideoReader frame loop, timeout, and reconnection behavior."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    
    # Return a frame on first call, then trigger failure
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Read calls:
    # 1st call: (True, dummy_frame)
    # 2nd call: Raises an exception to test exception handling
    # 3rd call: (True, dummy_frame) for heartbeat log cover
    # 4th call: (True, dummy_frame) for heartbeat log cover
    # 5th call onwards: (False, None)
    def side_effect():
        if side_effect.count == 0:
            side_effect.count += 1
            return True, dummy_frame
        elif side_effect.count == 1:
            side_effect.count += 1
            raise RuntimeError("Capture read failure")
        elif side_effect.count in (2, 3, 4, 5):
            side_effect.count += 1
            return True, dummy_frame
        return False, None
    side_effect.count = 0
    mock_cap.read.side_effect = side_effect
    
    mock_video_capture.return_value = mock_cap
    
    reader = ThreadedVideoReader("rtsp://test-url")
    assert reader.start() == reader
    assert reader.start() == reader # Already running coverage
    
    # Force _last_read_time backwards to trigger timeout immediately on failure
    reader._last_read_time = time.time() - 20.0
    
    # Wait briefly for thread execution
    time.sleep(0.5)
    
    # Verify we successfully read at least once
    ret, frame = reader.read()
    assert ret is True
    assert frame is not None
    assert np.array_equal(frame, dummy_frame)
    
    # Test closed state behavior
    mock_cap.isOpened.return_value = False
    time.sleep(0.6)
    
    # Now set it open again but returning none so we timeout and reconnect
    mock_cap.isOpened.return_value = True
    reader._last_read_time = time.time() - 20.0
    # Make sure self.cap.read() returns False, None so we hit the timeout block
    mock_cap.read.side_effect = lambda: (False, None)
    time.sleep(1.2) # Allow more than 1.0 second sleep time of the reconnect routine to be executed
    
    reader.stop()
    assert reader.running is False

@patch('src.pipeline.ThreadedVideoReader')
def test_pipeline_orchestrator_run_on_stream(mock_reader_class, db_manager):
    """Verifies PipelineOrchestrator.run_on_stream loops and handles stops."""
    mock_reader = MagicMock()
    mock_reader_class.return_value = mock_reader
    mock_reader.start.return_value = mock_reader
    
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    mock_reader.read.return_value = (True, dummy_frame)
    
    orchestrator = PipelineOrchestrator(db_manager=db_manager, fps_limit=100)
    
    # We will patch time.sleep inside run_on_stream to avoid delay
    with patch('time.sleep') as mock_sleep:
        # Instead of infinite loop, let's stop running inside sleep mock
        def sleep_side_effect(seconds):
            orchestrator.running = False
        mock_sleep.side_effect = sleep_side_effect
        
        orchestrator.run_on_stream("rtsp://dummy")
        
    assert orchestrator.running is False

@patch('src.pipeline.ThreadedVideoReader')
def test_pipeline_orchestrator_run_on_stream_exception(mock_reader_class, db_manager):
    """Verifies that unhandled exceptions in run_on_stream loop are caught gracefully."""
    orchestrator = PipelineOrchestrator(db_manager=db_manager)
    
    mock_reader = MagicMock()
    mock_reader_class.return_value = mock_reader
    mock_reader.start.return_value = mock_reader
    # Trigger an exception during the first iteration loop by raising it in read()
    mock_reader.read.side_effect = RuntimeError("Reader crash")
    
    # This should handle the crash inside try/except block of run_on_stream
    orchestrator.run_on_stream("rtsp://dummy")
    assert orchestrator.running is False

def test_pipeline_orchestrator_stop_log(db_manager):
    """Verifies PipelineOrchestrator.stop logging coverage."""
    orchestrator = PipelineOrchestrator(db_manager=db_manager)
    orchestrator.stop()
    assert orchestrator.running is False

def test_pipeline_orchestrator_run_on_stream_event_trigger_mode(db_manager):
    """Verifies that run_on_stream behaves correctly in on-demand 'event' trigger mode."""
    from src.config import CONFIG
    original_mode = CONFIG.trigger_mode
    CONFIG.trigger_mode = "event"
    
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        fps_limit=100
    )
    
    # 1. Initially trigger_mode = event, inactive trigger window, no active tracks
    # We patch ThreadedVideoReader to verify it isn't started
    with patch('src.pipeline.ThreadedVideoReader') as mock_reader_class:
        mock_reader = MagicMock()
        mock_reader_class.return_value = mock_reader
        mock_reader.start.return_value = mock_reader
        
        # Patch time.sleep to terminate loop after first iteration
        with patch('time.sleep') as mock_sleep:
            def sleep_side_effect(seconds):
                orchestrator.running = False
            mock_sleep.side_effect = sleep_side_effect
            
            orchestrator.run_on_stream("rtsp://dummy")
            
        assert orchestrator.reader is None
        assert mock_reader_class.called is False

    # 2. Trigger window active: reader should be started lazily
    CONFIG.trigger_mode = "event"
    orchestrator.active_until = time.time() + 10.0
    with patch('src.pipeline.ThreadedVideoReader') as mock_reader_class:
        mock_reader = MagicMock()
        mock_reader_class.return_value = mock_reader
        mock_reader.start.return_value = mock_reader
        
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_reader.read.return_value = (True, dummy_frame)
        
        with patch('time.sleep') as mock_sleep:
            def sleep_side_effect(seconds):
                orchestrator.running = False
            mock_sleep.side_effect = sleep_side_effect
            
            orchestrator.run_on_stream("rtsp://dummy")
            
        assert mock_reader_class.called is True
        assert mock_reader.start.called is True
        assert mock_reader.stop.called is True

    # 3. Active tracks extend the trigger window even when active_until has passed
    CONFIG.trigger_mode = "event"
    orchestrator.active_until = time.time() - 10.0 # expired
    mock_ot.track_histories = {1: [(50, 50)]} # active track!
    
    with patch('src.pipeline.ThreadedVideoReader') as mock_reader_class:
        mock_reader = MagicMock()
        mock_reader_class.return_value = mock_reader
        mock_reader.start.return_value = mock_reader
        
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_reader.read.return_value = (True, dummy_frame)
        
        with patch('time.sleep') as mock_sleep:
            def sleep_side_effect(seconds):
                orchestrator.running = False
            mock_sleep.side_effect = sleep_side_effect
            
            orchestrator.run_on_stream("rtsp://dummy")
            
        assert orchestrator.active_until > time.time() # window should be extended
        assert mock_reader_class.called is True
        assert mock_reader.start.called is True
        assert mock_reader.stop.called is True

    # Restore original config
    CONFIG.trigger_mode = original_mode


def test_pipeline_orchestrator_event_mode_cleanup_on_expiry(db_manager):
    """Verifies that an active stream reader is stopped and cleared when active_until expires and there are no active tracks."""
    from src.config import CONFIG
    original_mode = CONFIG.trigger_mode
    CONFIG.trigger_mode = "event"
    
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        fps_limit=100
    )
    
    # Set the active window to be in the past
    orchestrator.active_until = time.time() - 10.0
    
    # We pre-populate the orchestrator with an active mock reader
    mock_reader = MagicMock()
    mock_reader.running = True
    orchestrator.reader = mock_reader
    
    with patch('time.sleep') as mock_sleep:
        def sleep_side_effect(seconds):
            orchestrator.running = False
        mock_sleep.side_effect = sleep_side_effect
        
        orchestrator.run_on_stream("rtsp://dummy")
        
    # Since active_until was in the past and track_histories is empty,
    # the reader should have been stopped and cleared.
    assert mock_reader.stop.called is True
    assert orchestrator.reader is None
    
    CONFIG.trigger_mode = original_mode


def test_pipeline_orchestrator_trigger_event_window(db_manager):
    """Verifies trigger_event_window increases active_until as expected."""
    orchestrator = PipelineOrchestrator(db_manager=db_manager)
    assert orchestrator.active_until == 0.0
    
    orchestrator.trigger_event_window(30)
    assert orchestrator.active_until > time.time() + 25.0
    assert orchestrator.active_until < time.time() + 35.0


@patch('cv2.VideoCapture')
def test_threaded_video_reader_heartbeat(mock_video_capture):
    """Tests that ThreadedVideoReader successfully triggers heartbeat log after 3 frames."""
    mock_cap = MagicMock()
    mock_cap.isOpened.return_value = True
    dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    def side_effect():
        return True, dummy_frame
    mock_cap.read.side_effect = side_effect
    mock_video_capture.return_value = mock_cap
    
    reader = ThreadedVideoReader("rtsp://test-url")
    reader.start()
    
    # Allow background thread to process several frames to trigger the heartbeat log
    time.sleep(0.5)
    reader.stop()
    
    assert reader._frame_count >= 3


def test_pipeline_webhook_success(db_manager, monkeypatch):
    """Verifies that webhook urls are successfully called when events are processed."""
    import httpx
    from src.config import CameraConfig
    
    # Configure mock object tracker to return an event
    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="ENTER",
        tracker_id=1,
        confidence=0.85,
        snapshot_path="snapshots/test_snapshot.jpg"
    )]
    
    # Inject CONFIG overrides using monkeypatch
    monkeypatch.setattr("src.pipeline.CONFIG.webhook_urls", ["http://webhook1.test", "http://webhook2.test"])
    monkeypatch.setattr("src.pipeline.CONFIG.webhook_timeout", 3)
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot
    )
    
    # We patch httpx.post
    posted_payloads = []
    posted_urls = []
    posted_timeouts = []
    
    def mock_post(url, json, timeout):
        posted_urls.append(url)
        posted_payloads.append(json)
        posted_timeouts.append(timeout)
        mock_response = MagicMock()
        mock_response.status_code = 200
        return mock_response
        
    with patch("httpx.post", side_effect=mock_post):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        events = orchestrator.process_frame(frame) if hasattr(orchestrator, "process_frame") else orchestrator.process_single_frame(frame)
        
        # Give threads a short time to finish since they are executed in separate threads
        time.sleep(0.1)
        
    assert len(events) == 1
    assert len(posted_urls) == 2
    assert "http://webhook1.test" in posted_urls
    assert "http://webhook2.test" in posted_urls
    assert posted_timeouts == [3, 3]
    
    # Check payload contents
    payload = posted_payloads[0]
    assert payload["event_type"] == "ENTER"
    assert payload["tracker_id"] == 1
    assert payload["confidence"] == 0.85
    assert payload["snapshot_path"] == "snapshots/test_snapshot.jpg"
    assert payload["is_someone_home"] is True
    assert payload["current_occupancy"] == 1
    assert payload["timestamp"] is not None


def test_pipeline_webhook_failure(db_manager, monkeypatch, caplog):
    """Verifies that webhook errors (network error, timeout, non-200 status) are handled gracefully."""
    import httpx
    
    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="LEAVE",
        tracker_id=2,
        confidence=0.90,
        snapshot_path="snapshots/test_snapshot_2.jpg"
    )]
    
    monkeypatch.setattr("src.pipeline.CONFIG.webhook_urls", ["http://webhook-fail-status.test", "http://webhook-fail-network.test", "http://webhook-fail-unexpected.test"])
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot
    )
    
    def mock_post(url, json, timeout):
        if "fail-status" in url:
            mock_resp = MagicMock()
            mock_resp.status_code = 500
            return mock_resp
        elif "fail-network" in url:
            raise httpx.RequestError("Network error", request=MagicMock())
        else:
            raise ValueError("Unexpected exception")
            
    with caplog.at_level(logging.WARNING), patch("httpx.post", side_effect=mock_post):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        orchestrator.process_single_frame(frame)
        time.sleep(0.1)
        
    # Check that appropriate warning/error messages are logged
    log_texts = [record.message for record in caplog.records]
    assert any("returned non-success status code" in text for text in log_texts)
    assert any("An error occurred while requesting" in text for text in log_texts)
    assert any("Unexpected error dispatching webhook" in text for text in log_texts)


def test_pipeline_webhook_db_failure(db_manager, monkeypatch):
    """Verifies that webhook payload is built with fallback values if database state retrieval fails."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="ENTER",
        tracker_id=1,
        confidence=0.85,
        snapshot_path="snapshots/test_snapshot.jpg"
    )]
    
    monkeypatch.setattr("src.pipeline.CONFIG.webhook_urls", ["http://webhook1.test"])
    
    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot
    )
    
    # Mock self.db.get_current_state to raise an exception
    orchestrator.db.get_current_state = MagicMock(side_effect=Exception("DB error"))
    
    posted_payloads = []
    def mock_post(url, json, timeout):
        posted_payloads.append(json)
        mock_response = MagicMock()
        mock_response.status_code = 200
        return mock_response
        
    with patch("httpx.post", side_effect=mock_post):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        orchestrator.process_single_frame(frame)
        time.sleep(0.1)
        
    assert len(posted_payloads) == 1
    payload = posted_payloads[0]
    assert payload["event_type"] == "ENTER"
    assert payload["is_someone_home"] is None
    assert payload["current_occupancy"] is None
    assert payload["timestamp"] is None


def test_threaded_video_reader_timeout_reconnect():
    """Deterministic test for ThreadedVideoReader reconnection upon a read timeout (>10s)."""
    with patch('src.pipeline.cv2.VideoCapture') as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        
        # Reader is created
        reader = ThreadedVideoReader("rtsp://test-url")
        reader.running = True
        
        # We want to exit the loop after the first iteration
        iteration = [0]
        def mock_read():
            iteration[0] += 1
            if iteration[0] > 1:
                reader.running = False
            return False, None
        mock_cap.read.side_effect = mock_read
        
        # Manually backdate the last read time to 20 seconds ago to trigger timeout
        reader._last_read_time = time.time() - 20.0
        
        # Run the update loop synchronously, patching sleep to avoid actual blocking
        with patch('time.sleep') as mock_sleep:
            reader._update()
            
        # Assert reconnect was executed
        assert mock_cap.release.called is True
        # Initial call + reconnect call
        assert mock_vc_class.call_count >= 2


def test_threaded_video_reader_aspect_ratio_correction(monkeypatch):
    """Tests that aspect ratio correction behaves correctly with both override and auto-detect."""
    from src.config import CONFIG
    import cv2
    
    # 1. Test aspect ratio override
    monkeypatch.setattr(CONFIG, "aspect_ratio_override", 1.7778)
    
    with patch('src.pipeline.cv2.VideoCapture') as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        mock_cap.get.side_effect = lambda prop: 0.0
        
        reader = ThreadedVideoReader("rtsp://test-url")
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        corrected = reader._apply_aspect_ratio_correction(dummy_frame)
        
        # Expected new width: int(480 * 1.7778) = 853
        assert corrected.shape[1] == 853
        assert corrected.shape[0] == 480
        
    # 2. Test auto-detect aspect ratio (non-square pixels)
    monkeypatch.setattr(CONFIG, "aspect_ratio_override", None)
    
    with patch('src.pipeline.cv2.VideoCapture') as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True
        
        def mock_get(prop):
            if prop == cv2.CAP_PROP_SAR_NUM:
                return 4.0
            if prop == cv2.CAP_PROP_SAR_DEN:
                return 3.0
            return 0.0
        mock_cap.get.side_effect = mock_get
        
        reader = ThreadedVideoReader("rtsp://test-url")
        assert reader.par_correction == 4.0 / 3.0
        
        dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
        corrected = reader._apply_aspect_ratio_correction(dummy_frame)
        
        assert corrected.shape[1] == 853
        assert corrected.shape[0] == 480






def test_threaded_video_reader_buffer_and_save_clip(temp_dir):
    """Verifies rolling frame buffer and diagnostic clip saving functionality."""
    with patch('src.video_reader.cv2.VideoCapture') as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True

        reader = ThreadedVideoReader("rtsp://test-url", rolling_buffer_seconds=5.0, fps_estimate=10)
        
        # Test empty buffer returns None for clip
        assert reader.save_diagnostic_clip(output_dir=temp_dir) is None

        # Manually push frames into buffer
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)
        now = time.time()
        for i in range(15):
            reader.frame_buffer.append((now - (14 - i) * 0.1, dummy_frame.copy()))

        buffered = reader.get_buffered_frames(duration_sec=1.0)
        assert len(buffered) > 0

        clip_path = reader.save_diagnostic_clip(output_dir=temp_dir, prefix="test_clip", fps=10, duration_sec=2.0)
        assert clip_path is not None
        assert os.path.exists(clip_path)
        assert clip_path.startswith(temp_dir)

def test_pipeline_low_light_enhancement_applied(db_manager, monkeypatch):
    """Verifies that when low_light_enhancement is enabled and frame is dark, enhanced frame is processed."""
    from src.config import CONFIG
    monkeypatch.setattr(CONFIG, "low_light_enhancement", True)
    monkeypatch.setattr(CONFIG, "low_light_threshold", 100.0)
    monkeypatch.setattr(CONFIG, "low_light_method", "gamma")
    monkeypatch.setattr(CONFIG, "gamma_value", 2.0)

    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = []

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot
    )

    # Frame with dark intensity (30)
    dark_frame = np.ones((50, 50, 3), dtype=np.uint8) * 30
    orchestrator.process_single_frame(dark_frame)

    # Verify that mock_md.detect was called with enhanced frame (higher mean than original 30)
    called_frame = mock_md.detect.call_args[0][0]
    assert np.mean(called_frame) > 30.0

def test_pipeline_diagnostic_clip_triggered(db_manager, monkeypatch, temp_dir):
    """Verifies diagnostic video clip saving is triggered on event when enabled."""
    from src.config import CONFIG
    monkeypatch.setattr(CONFIG, "diagnostic_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_low_light_only", False)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True

    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "test-session-123"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="ENTER",
        tracker_id=7,
        confidence=0.91,
        snapshot_path="snapshots/clip_test.jpg"
    )]

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot
    )

    # Create mock reader with save_diagnostic_clip
    mock_reader = MagicMock()
    orchestrator.reader = mock_reader

    frame = np.ones((50, 50, 3), dtype=np.uint8) * 50
    orchestrator.process_single_frame(frame)
    time.sleep(0.1)

    assert mock_reader.save_diagnostic_clip.called is True


def test_pipeline_roi_luminance_and_near_miss(db_manager, monkeypatch, temp_dir):
    """Pipeline records roi_luminance telemetry and triggers near-miss diagnostic capture."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "near_miss_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "near_miss_cooldown_seconds", 0.0)
    monkeypatch.setattr(CONFIG, "motion_roi", [(0.5, 0.0), (1.0, 1.0)])
    monkeypatch.setattr(CONFIG, "doorway_zone", None)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "nm-sess"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = []
    mock_ot.latest_near_misses = [{
        "tracker_id": 55,
        "frames_seen": 10,
        "origin_zone": -1,
        "last_side": -1,
        "max_conf": 0.44,
        "first_point": [50.0, 40.0],
        "last_point": [70.0, 40.0],
        "trajectory": [[50.0, 40.0], [70.0, 40.0]],
    }]

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
    )
    mock_reader = MagicMock()
    mock_reader.save_diagnostic_clip.return_value = os.path.join(temp_dir, "nm.mp4")
    orchestrator.reader = mock_reader

    # Left half bright (200), right half dark (20) -> roi_luminance << full_luminance
    frame = np.full((100, 100, 3), 200, dtype=np.uint8)
    frame[:, 50:, :] = 20
    orchestrator.process_single_frame(frame)
    time.sleep(0.15)

    assert orchestrator.last_luminance > 100.0
    assert orchestrator.last_roi_luminance < 30.0
    assert orchestrator.near_miss_count == 1
    assert mock_reader.save_diagnostic_clip.called is True
    json_files = [f for f in os.listdir(temp_dir) if f.endswith(".json")]
    assert len(json_files) == 1


def test_pipeline_preroll_replay_on_wake(db_manager, monkeypatch):
    """IDLE -> ACTIVE replays downsampled buffered frames before current frame and logs emitted events."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "motion_preroll_seconds", 1.5)
    monkeypatch.setattr(CONFIG, "low_light_enhancement", False)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True

    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "preroll-sess"
    mock_ot.track_histories = {}
    mock_ot.latest_near_misses = []

    replay_event = CrossingEvent(
        event_type="ENTER",
        tracker_id=42,
        confidence=0.81,
        snapshot_path=None,
        reason="dual_zone_cross",
    )
    # First replayed frame emits an event, remaining calls return []
    seen_intensities = []

    def track_side_effect(fr):
        seen_intensities.append(int(fr[0, 0, 0]))
        return [replay_event] if len(seen_intensities) == 2 else []

    mock_ot.process_frame.side_effect = track_side_effect

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        fps_limit=10,
    )

    mock_reader = MagicMock()
    # Simulate 20 FPS buffer (0.05s spacing) -> downsampled to ~10 FPS, excluding final frame
    base_t = 1000.0
    mock_reader.get_buffered_frames.return_value = [
        (base_t + i * 0.05, np.full((20, 20, 3), i * 10, dtype=np.uint8))
        for i in range(6)
    ]
    orchestrator.reader = mock_reader

    curr_frame = np.full((20, 20, 3), 255, dtype=np.uint8)
    events = orchestrator.process_single_frame(curr_frame)

    assert orchestrator.state == "ACTIVE"
    assert mock_reader.get_buffered_frames.called is True
    # Frames 0, 2, 4 (downsampled from 0..4, excluding frame 5) + current frame (255)
    assert seen_intensities == [0, 20, 40, 255]
    assert len(events) == 1
    assert events[0].event_type == "ENTER"
    assert db_manager.get_current_state().current_occupancy == 1


def test_pipeline_porch_visit_clip_timestamp_parsing(db_manager, monkeypatch, temp_dir):
    """PORCH_VISIT snapshot filenames must strip full event prefix without duplicating tracker ID."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "diagnostic_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_low_light_only", False)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_post_seconds", 0.0)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "pv-sess"
    mock_ot.track_histories = {}
    mock_ot.latest_near_misses = []
    mock_ot.process_frame.return_value = [CrossingEvent(
        event_type="PORCH_VISIT",
        tracker_id=123,
        confidence=0.65,
        snapshot_path="snapshots/porch_visit_id123_20261219_180000_123456.jpg",
        reason="turnaround",
    )]

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
    )
    mock_reader = MagicMock()
    orchestrator.reader = mock_reader

    orchestrator.process_single_frame(np.zeros((20, 20, 3), dtype=np.uint8))
    time.sleep(0.1)

    mock_reader.save_diagnostic_clip.assert_called_once()
    call_kwargs = mock_reader.save_diagnostic_clip.call_args.kwargs
    assert call_kwargs["prefix"] == "porch_visit_id123"
    assert call_kwargs["timestamp_str"] == "20261219_180000_123456"


def test_pipeline_state_changed_at_tracks_real_transitions(db_manager):
    """state_changed_at updates on IDLE <-> ACTIVE transitions and stays stable on no-op _set_state."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "state-ts-sess"
    mock_ot.track_histories = {}
    mock_ot.latest_near_misses = []
    mock_ot.process_frame.return_value = []

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        cooldown_frames=1,
    )
    t0 = orchestrator.state_changed_at
    assert isinstance(t0, str) and len(t0) > 0

    # No-op IDLE -> IDLE does not change state_changed_at
    time.sleep(0.01)
    orchestrator._set_state("IDLE")
    assert orchestrator.state_changed_at == t0

    # IDLE -> ACTIVE updates state_changed_at
    time.sleep(0.01)
    mock_md.detect.return_value = True
    orchestrator.process_single_frame(np.zeros((20, 20, 3), dtype=np.uint8))
    t1 = orchestrator.state_changed_at
    assert orchestrator.state == "ACTIVE"
    assert t1 != t0

    # ACTIVE -> IDLE updates state_changed_at
    time.sleep(0.01)
    mock_md.detect.return_value = False
    orchestrator.process_single_frame(np.zeros((20, 20, 3), dtype=np.uint8))
    t2 = orchestrator.state_changed_at
    assert orchestrator.state == "IDLE"
    assert t2 != t1


def test_pipeline_near_miss_metadata_includes_frame_dimensions(db_manager, monkeypatch, temp_dir):
    """Near-miss metadata JSON records frame_width and frame_height even if missing from tracker item."""
    import json
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "near_miss_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "near_miss_cooldown_seconds", 0.0)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "nm-dim-sess"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = []
    mock_ot.latest_near_misses = [{
        "tracker_id": 88,
        "frames_seen": 9,
        "origin_zone": -1,
        "last_side": -1,
        "max_conf": 0.5,
        "first_point": [10.0, 20.0],
        "last_point": [30.0, 40.0],
        "trajectory": [[10.0, 20.0], [30.0, 40.0]],
    }]

    orchestrator = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
    )
    mock_reader = MagicMock()
    mock_reader.save_diagnostic_clip.return_value = os.path.join(temp_dir, "near_miss_id88.mp4")
    orchestrator.reader = mock_reader

    orchestrator.process_single_frame(np.zeros((120, 160, 3), dtype=np.uint8))
    time.sleep(0.15)

    json_files = [f for f in os.listdir(temp_dir) if f.endswith(".json")]
    assert len(json_files) == 1
    with open(os.path.join(temp_dir, json_files[0]), "r") as f:
        meta = json.load(f)
    assert meta["frame_width"] == 160
    assert meta["frame_height"] == 120


def test_threaded_video_reader_throttles_frame_buffer(monkeypatch):
    """ThreadedVideoReader sizes frame_buffer from fps_estimate and throttles appends while updating self.frame."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "diagnostic_clip_duration", 5)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_post_seconds", 0.0)

    with patch("src.video_reader.cv2.VideoCapture") as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True

        reader = ThreadedVideoReader("rtsp://test-url", rolling_buffer_seconds=10.0, fps_estimate=10)
        # needed_seconds = 10.0 -> ceil(10.0 * 10) + 5 = 105 (not 250+)
        assert reader.frame_buffer.maxlen == 105

        frames = [np.full((10, 10, 3), i, dtype=np.uint8) for i in range(6)]
        # Simulate 6 reads at 50ms intervals (20 FPS) with buffer_fps=10 (100ms interval)
        read_idx = {"i": 0}
        times = [100.0 + i * 0.05 for i in range(6)]
        fake_clock = {"t": 100.0}

        def fake_read():
            idx = read_idx["i"]
            if idx < len(frames):
                fake_clock["t"] = times[idx]
                read_idx["i"] += 1
                return True, frames[idx]
            reader.running = False
            return False, None

        mock_cap.read.side_effect = fake_read
        with patch("src.video_reader.time.time", side_effect=lambda: fake_clock["t"]):
            reader.running = True
            reader._update()

        # Live frame is the very last frame read; buffer throttled to ~half the reads
        assert np.array_equal(reader.frame, frames[-1])
        assert len(reader.frame_buffer) == 3
        buffered_vals = [int(f[0, 0, 0]) for _, f in reader.frame_buffer]
        assert buffered_vals == [0, 2, 4]


def test_pipeline_updates_event_clip_path_after_save(db_manager, monkeypatch, temp_dir):
    """Diagnostic clip thread writes clip_path back to the events_log row."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "diagnostic_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_low_light_only", False)
    monkeypatch.setattr(CONFIG, "diagnostic_clip_post_seconds", 0.0)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "clip-backfill-sess"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = [
        CrossingEvent(
            event_type="ENTER",
            tracker_id=21,
            confidence=0.92,
            snapshot_path="snapshots/enter_id21_20261219_120000_000000.jpg",
            reason="corridor_cross",
            frame_width=640,
            frame_height=480,
            first_point=[100.0, 200.0],
            last_point=[300.0, 200.0],
            trajectory=[[100.0, 200.0], [200.0, 200.0], [300.0, 200.0]],
        )
    ]

    orchestrator = PipelineOrchestrator(db_manager=db_manager, motion_detector=mock_md, object_tracker=mock_ot)
    expected_clip = os.path.join(temp_dir, "enter_id21_20261219_120000_000000.mp4")
    mock_reader = MagicMock()
    mock_reader.save_diagnostic_clip.return_value = expected_clip
    orchestrator.reader = mock_reader

    orchestrator.process_single_frame(np.zeros((480, 640, 3), dtype=np.uint8))
    time.sleep(0.15)

    ev = db_manager.get_recent_events(limit=1)[0]
    assert ev.clip_path == expected_clip
    assert ev.reason == "corridor_cross"
    assert ev.occupancy_before == 0
    assert ev.occupancy_after == 1
    assert ev.trajectory == [[100.0, 200.0], [200.0, 200.0], [300.0, 200.0]]


def test_pipeline_near_miss_saves_thumbnail_and_rejection_reason(db_manager, monkeypatch, temp_dir):
    """Near-miss thread writes a JPEG thumbnail from buffered frames and records rejection_reason."""
    import json
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "near_miss_clip_enabled", True)
    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", temp_dir)
    monkeypatch.setattr(CONFIG, "near_miss_cooldown_seconds", 0.0)

    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = True
    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "nm-thumb-sess"
    mock_ot.track_histories = {}
    mock_ot.process_frame.return_value = []
    mock_ot.latest_near_misses = [{
        "tracker_id": 77,
        "frames_seen": 12,
        "origin_zone": -1,
        "last_side": -1,
        "max_conf": 0.8,
        "first_point": [10.0, 20.0],
        "last_point": [30.0, 40.0],
        "trajectory": [[10.0, 20.0], [30.0, 40.0]],
        "rejection_reason": "never_reached_doorway",
    }]

    orchestrator = PipelineOrchestrator(db_manager=db_manager, motion_detector=mock_md, object_tracker=mock_ot)
    mock_reader = MagicMock()
    mock_reader.save_diagnostic_clip.return_value = os.path.join(temp_dir, "near_miss_id77.mp4")
    mock_reader.get_buffered_frames.return_value = [
        (1.0, np.full((60, 80, 3), 10, dtype=np.uint8)),
        (2.0, np.full((60, 80, 3), 128, dtype=np.uint8)),
        (3.0, np.full((60, 80, 3), 240, dtype=np.uint8)),
    ]
    orchestrator.reader = mock_reader

    orchestrator.process_single_frame(np.zeros((60, 80, 3), dtype=np.uint8))
    time.sleep(0.15)

    json_files = [f for f in os.listdir(temp_dir) if f.endswith(".json")]
    assert len(json_files) == 1
    with open(os.path.join(temp_dir, json_files[0]), "r") as f:
        meta = json.load(f)
    assert meta["rejection_reason"] == "never_reached_doorway"
    assert meta["thumbnail_filename"] is not None
    assert meta["thumbnail_filename"].endswith(".jpg")
    assert os.path.exists(os.path.join(temp_dir, meta["thumbnail_filename"]))


def test_threaded_video_reader_tracks_reconnects_and_dropped_frames():
    """ThreadedVideoReader increments dropped_frames when overwriting unconsumed frames and reconnect_count on reconnect."""
    with patch("src.video_reader.cv2.VideoCapture") as mock_vc_class:
        mock_cap = MagicMock()
        mock_vc_class.return_value = mock_cap
        mock_cap.isOpened.return_value = True

        reader = ThreadedVideoReader("rtsp://test-url")
        frame = np.zeros((10, 10, 3), dtype=np.uint8)
        calls = {"n": 0}

        def fake_read():
            calls["n"] += 1
            if calls["n"] <= 3:
                return True, frame
            reader.running = False
            return False, None

        mock_cap.read.side_effect = fake_read
        reader.running = True
        reader._update()
        assert reader.dropped_frames == 2

        # Trigger timeout reconnect
        reader._last_read_time = time.time() - 20.0
        reader.running = True
        calls["n"] = 0

        def fake_read_fail():
            calls["n"] += 1
            if calls["n"] >= 2:
                reader.running = False
            return False, None

        mock_cap.read.side_effect = fake_read_fail
        with patch("time.sleep"):
            reader._update()
        assert reader.reconnect_count >= 1


def test_pipeline_publishes_sse_events(db_manager):
    """PipelineOrchestrator broadcasts status and activity events to subscribed SSE queues."""
    import asyncio
    from src.events_bus import event_broadcaster

    async def _run():
        loop = asyncio.get_running_loop()
        q = event_broadcaster.subscribe(loop)
        try:
            mock_md = MagicMock(spec=MotionDetector)
            mock_md.detect.return_value = True
            mock_ot = MagicMock(spec=ObjectTracker)
            mock_ot.session_id = "sse-sess"
            mock_ot.track_histories = {}
            mock_ot.process_frame.return_value = [
                CrossingEvent(event_type="ENTER", tracker_id=5, confidence=0.9, snapshot_path=None, reason="dual_zone_cross")
            ]
            orch = PipelineOrchestrator(db_manager=db_manager, motion_detector=mock_md, object_tracker=mock_ot)
            orch.process_single_frame(np.zeros((20, 20, 3), dtype=np.uint8))
            await asyncio.sleep(0)
            received = []
            while not q.empty():
                received.append(q.get_nowait())
            names = [name for name, _ in received]
            assert "status" in names
            assert "activity" in names
        finally:
            event_broadcaster.unsubscribe(q)

    asyncio.run(_run())


def test_pipeline_near_miss_captures_thumbnail_before_encoding(db_manager, monkeypatch, temp_dir):
    """_save_near_miss_thread captures the middle buffered frame BEFORE calling save_diagnostic_clip."""
    from src.config import CONFIG

    monkeypatch.setattr(CONFIG, "near_miss_clip_dir", temp_dir)
    call_order = []

    mock_reader = MagicMock()

    def fake_get_buffered(duration_sec=None):
        call_order.append("get_buffered_frames")
        return [
            (1.0, np.full((30, 40, 3), 10, dtype=np.uint8)),
            (2.0, np.full((30, 40, 3), 120, dtype=np.uint8)),
            (3.0, np.full((30, 40, 3), 240, dtype=np.uint8)),
        ]

    def fake_save_clip(**kwargs):
        call_order.append("save_diagnostic_clip")
        return os.path.join(temp_dir, "nm_order.mp4")

    mock_reader.get_buffered_frames.side_effect = fake_get_buffered
    mock_reader.save_diagnostic_clip.side_effect = fake_save_clip

    orch = PipelineOrchestrator(db_manager=db_manager, motion_detector=MagicMock(spec=MotionDetector), object_tracker=MagicMock(spec=ObjectTracker))
    orch.reader = mock_reader
    orch._save_near_miss_thread({"tracker_id": 9, "frames_seen": 10})

    assert call_order == ["get_buffered_frames", "save_diagnostic_clip"]


def test_pipeline_reverts_idle_on_stationary_tracks(db_manager):
    """Non-empty track_histories with 0 moving tracks lets cooldown expire back to IDLE without flushing live tracks."""
    mock_md = MagicMock(spec=MotionDetector)
    mock_md.detect.return_value = False

    mock_ot = MagicMock(spec=ObjectTracker)
    mock_ot.session_id = "stationary-sess"
    mock_ot.track_histories = {1: [(50.0, 50.0)]}  # stationary background track still present
    mock_ot.get_moving_active_track_count.return_value = 0
    mock_ot.process_frame.return_value = []
    mock_ot.flush_pending_tracks.return_value = []
    mock_ot.latest_near_misses = []

    orch = PipelineOrchestrator(
        db_manager=db_manager,
        motion_detector=mock_md,
        object_tracker=mock_ot,
        cooldown_frames=2,
    )
    orch.state = "ACTIVE"
    orch.cooldown_counter = 2

    frame = np.zeros((40, 40, 3), dtype=np.uint8)
    orch.process_single_frame(frame)
    assert orch.state == "ACTIVE"
    assert orch.cooldown_counter == 1
    assert orch.last_motion_detected is False

    orch.process_single_frame(frame)
    assert orch.state == "IDLE"
    assert orch.cooldown_counter == 0
    assert mock_ot.flush_pending_tracks.called is False
    assert mock_md.reset.called is True
