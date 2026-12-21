from unittest.mock import patch
from src.config import CameraConfig
from src.motion_detector import MotionDetector
from src.object_tracker import ObjectTracker


def test_motion_detector_from_config_forwards_all_fields():
    cfg = CameraConfig(
        motion_threshold=0.02,
        motion_min_contour_area=350,
        background_alpha=0.12,
        motion_roi=[(0.3, 0.1), (1.0, 0.1), (1.0, 1.0)],
        motion_subtractor_type="mog2",
        motion_adaptive_threshold=False,
        low_light_threshold=42.0,
        motion_detect_shadows=True,
        motion_min_consecutive_frames=2,
    )
    det = MotionDetector.from_config(cfg)
    assert det.threshold == 0.02
    assert det.min_contour_area == 350
    assert det.alpha == 0.12
    assert det.roi == cfg.motion_roi
    assert det.subtractor_type == "mog2"
    assert det.adaptive_threshold is False
    assert det.low_light_threshold == 42.0
    assert det.detect_shadows is True
    assert det.min_consecutive_frames == 2


def test_object_tracker_from_config_forwards_all_fields(temp_dir):
    cfg = CameraConfig(
        model_name="yolo11n.pt",
        tripwire_line=[(0.7, 0.9), (0.72, 0.1)],
        snapshot_dir=temp_dir,
        tripwire_dead_zone_width=0.06,
        tripwire_strict_segment=True,
        tracker_confidence=0.08,
        track_buffer=45,
        yolo_imgsz=[448, 608],
        yolo_device="cpu",
        tracker_point="upper_torso",
        track_stitching=True,
        track_stitching_max_frames=25,
        track_stitching_max_dist=140.0,
        track_high_thresh=0.22,
        track_low_thresh=0.06,
        new_track_thresh=0.21,
        track_match_thresh=0.75,
        detection_roi=[0.3, 0.05, 1.0, 1.0],
        tracking_roi=[(0.32, 0.05), (0.99, 0.05), (0.99, 0.99)],
        min_person_height_frac=0.12,
        detection_containment_threshold=0.8,
        min_track_frames=3,
        crossing_cooldown_frames=18,
        crossing_mode="doorway_corridor",
        approach_zone=[(0.35, 0.1), (0.68, 0.1), (0.68, 0.99), (0.35, 0.99)],
        doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
        porch_visit_enabled=True,
        doorway_vanish_frames=22,
        doorway_emergence_enabled=False,
        near_miss_min_frames=9,
    )
    with patch("src.object_tracker.YOLO"):
        tr = ObjectTracker.from_config(cfg)

    assert tr.tripwire_line == cfg.tripwire_line
    assert tr.dead_zone_width == 0.06
    assert tr.tripwire_strict_segment is True
    assert tr.conf == 0.08
    assert tr.track_buffer == 45
    assert tr.yolo_imgsz == [448, 608]
    assert tr.yolo_device == "cpu"
    assert tr.tracker_point == "upper_torso"
    assert tr.track_stitching is True
    assert tr.track_stitching_max_frames == 25
    assert tr.track_stitching_max_dist == 140.0
    assert tr.track_high_thresh == 0.22
    assert tr.track_low_thresh == 0.06
    assert tr.new_track_thresh == 0.21
    assert tr.track_match_thresh == 0.75
    assert tr.detection_roi == [0.3, 0.05, 1.0, 1.0]
    assert tr.tracking_roi == cfg.tracking_roi
    assert tr.min_person_height_frac == 0.12
    assert tr.detection_containment_threshold == 0.8
    assert tr.min_track_frames == 3
    assert tr.crossing_cooldown_frames == 18
    assert tr.crossing_mode == "doorway_corridor"
    assert tr.approach_zone == cfg.approach_zone
    assert tr.doorway_zone == cfg.doorway_zone
    assert tr.porch_visit_enabled is True
    assert tr.doorway_vanish_frames == 22
    assert tr.doorway_emergence_enabled is False
    assert tr.near_miss_min_frames == 9

    with open(tr._tracker_config_path) as f:
        yaml_text = f.read()
    assert "track_high_thresh: 0.220" in yaml_text
    assert "track_low_thresh: 0.060" in yaml_text
    assert "new_track_thresh: 0.210" in yaml_text
    assert "match_thresh: 0.750" in yaml_text


def test_graceful_uvicorn_server_signals_stream_shutdown():
    """_GracefulUvicornServer.shutdown signals SSE/MJPEG shutdown on the event loop before super().shutdown()."""
    import asyncio
    import uvicorn
    import src.api as api
    from run import _GracefulUvicornServer

    order = []
    api.reset_stream_shutdown()
    try:
        server = _GracefulUvicornServer(uvicorn.Config("src.api:app"))

        async def fake_super_shutdown(self, sockets=None):
            order.append("super.shutdown")

        def fake_signal_shutdown():
            order.append("signal_stream_shutdown")

        with patch("src.api.signal_stream_shutdown", side_effect=fake_signal_shutdown), \
             patch.object(uvicorn.Server, "shutdown", new=fake_super_shutdown):
            asyncio.run(server.shutdown())

        assert order == ["signal_stream_shutdown", "super.shutdown"]
    finally:
        api.reset_stream_shutdown()
