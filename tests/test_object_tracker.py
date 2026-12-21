import os
import numpy as np
import pytest
from unittest.mock import patch
from src.object_tracker import ObjectTracker

def test_get_point_side():
    tracker = ObjectTracker()
    A = (0.0, 0.0)
    B = (2.0, 0.0)
    
    # Point above line AB
    P_above = (1.0, 1.0)
    # Point below line AB
    P_below = (1.0, -1.0)
    # Collinear point
    P_on = (1.0, 0.0)
    
    # Formula: (B_x - A_x)*(P_y - A_y) - (B_y - A_y)*(P_x - A_x)
    # P_above: (2-0)*(1-0) - (0)*(1-0) = 2 > 0 -> +1 (Left/Clockwise side, "inside")
    assert tracker._get_point_side(A, B, P_above) == 1
    assert tracker._get_point_side(A, B, P_below) == -1
    assert tracker._get_point_side(A, B, P_on) == 0

def test_save_crop(temp_dir):
    tracker = ObjectTracker(snapshot_dir=temp_dir)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    frame[10:50, 10:50, :] = 255 # Draw a square
    
    bbox = (10, 10, 50, 50)
    filepath = tracker.save_crop(frame, bbox, tracker_id=42, event_type="ENTER")
    
    assert filepath is not None
    assert os.path.exists(filepath)
    assert "enter_id42_" in os.path.basename(filepath)

def test_save_crop_error(temp_dir):
    tracker = ObjectTracker(snapshot_dir=temp_dir)
    # Use empty frame or invalid bbox to trigger exception
    filepath = tracker.save_crop(None, (0, 0, 0, 0), tracker_id=42, event_type="ENTER")
    assert filepath is None

class MockTensor:
    def __init__(self, data):
        self.data = np.array(data)
    def cpu(self):
        return self
    def numpy(self):
        return self.data

class MockBoxes:
    def __init__(self, xyxy, ids, conf):
        self.xyxy = MockTensor(xyxy)
        self.id = MockTensor(ids) if ids is not None else None
        self.conf = MockTensor(conf)

class MockResult:
    def __init__(self, boxes):
        self.boxes = boxes

def test_process_frame_no_results():
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker()
        mock_yolo.return_value.track.return_value = []
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        events = tracker.process_frame(frame)
        assert events == []

def test_process_frame_no_boxes_id():
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker()
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[10, 10, 20, 20]], None, [0.9]))]
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        events = tracker.process_frame(frame)
        assert events == []

def test_process_frame_crossing_events(temp_dir):
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 (middle of frame) horizontal
        tracker = ObjectTracker(tripwire_line=[(0.0, 0.5), (1.0, 0.5)], snapshot_dir=temp_dir)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: Person 1 starts at bottom (y = 80, outside/below tripwire)
        # Point A = (0, 50), Point B = (100, 50)
        # P_prev = (50, 80)
        # Side of (50, 80): (100 - 0)*(80 - 50) - (50 - 50)*(50 - 0) = 100 * 30 = 3000 > 0 -> 1 (inside/above or wait, let's verify)
        # Wait, A=(0,50), B=(100,50). P=(50, 80). (B_x - A_x)*(P_y - A_y) = (100-0)*(80-50) = 3000 -> +1.
        # So P=(50, 80) is side +1.
        # Frame 2: Person 1 moves to top (y = 20)
        # P_curr = (50, 20). Side: (100-0)*(20-50) = -3000 -> -1.
        # Transition from +1 to -1.
        # Wait! If prev_side = 1 and curr_side = -1: event_type = "LEAVE"
        
        # Track 1
        boxes_f1 = MockBoxes([[40, 70, 60, 90]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        events_f1 = tracker.process_frame(frame)
        assert events_f1 == []
        assert len(tracker.track_histories[1]) == 1
        assert tracker.track_confirmed_sides[1] == 1
        
        # Frame 2: Track 1 crosses
        boxes_f2 = MockBoxes([[40, 10, 60, 30]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events_f2 = tracker.process_frame(frame)
        assert len(events_f2) == 1
        assert events_f2[0].event_type == "LEAVE"
        assert events_f2[0].tracker_id == 1
        assert events_f2[0].confidence == 0.96
        assert events_f2[0].snapshot_path is not None
        assert os.path.exists(events_f2[0].snapshot_path)

        # Frame 3: Track 1 is still active but hasn't crossed again
        boxes_f3 = MockBoxes([[40, 5, 60, 25]], [1], [0.97])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f3)]
        events_f3 = tracker.process_frame(frame)
        assert events_f3 == []

        # Frame 4: Track 1 disappears (but history is kept due to TTL buffer)
        boxes_f4 = MockBoxes([], [], [])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f4)]
        events_f4 = tracker.process_frame(frame)
        assert events_f4 == []
        assert 1 in tracker.track_histories

        # Fast forward frames to exceed track_buffer (30 by default)
        for _ in range(35):
            tracker.process_frame(frame)
        
        # Now it should be cleaned up
        assert 1 not in tracker.track_histories


def test_object_tracker_save_crop_zero_size(temp_dir):
    """Verifies save_crop returns None if the calculated crop bounding box is of zero size."""
    tracker = ObjectTracker(snapshot_dir=temp_dir)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Bounding box coordinates with size 0: x1=50, y1=50, x2=50, y2=50
    crop_path = tracker.save_crop(frame, (50, 50, 50, 50), 99, "ENTER")
    assert crop_path is None


def test_object_tracker_save_crop_exception(temp_dir):
    """Verifies save_crop handles unexpected exceptions gracefully and returns None."""
    tracker = ObjectTracker(snapshot_dir=temp_dir)
    # Passing None instead of image to raise exception
    crop_path = tracker.save_crop(None, (10, 10, 20, 20), 99, "ENTER")
    assert crop_path is None



def test_object_tracker_get_point_side_almost_collinear():
    """Verifies _get_point_side handles very small non-zero float values as collinear."""
    tracker = ObjectTracker()
    A = (0.0, 0.0)
    B = (1.0, 0.0)
    # P is extremely close to the line segment AB
    P = (0.5, 1e-11)
    assert tracker._get_point_side(A, B, P) == 0


def test_object_tracker_enter_crossing_and_history_pop(temp_dir):
    """Verifies that transition from -1 to 1 triggers ENTER, and history is capped at 10 items."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 (middle of frame) horizontal
        tracker = ObjectTracker(tripwire_line=[(0.0, 0.5), (1.0, 0.5)], snapshot_dir=temp_dir)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: Person starts above (y = 20, side = -1)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        events_f1 = tracker.process_frame(frame)
        assert events_f1 == []
        assert tracker.track_confirmed_sides[1] == -1
        
        # Frame 2: Moves below (y = 80, side = 1) -> triggers ENTER
        boxes_f2 = MockBoxes([[40, 70, 60, 90]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events_f2 = tracker.process_frame(frame)
        assert len(events_f2) == 1
        assert events_f2[0].event_type == "ENTER"
        
        # Now let's push many more frames to trigger popping the history when len > 10
        for i in range(15):
            boxes_loop = MockBoxes([[40 + i, 70, 60 + i, 90]], [1], [0.95])
            mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_loop)]
            tracker.process_frame(frame)
            
        # The history length should be capped at 10
        assert len(tracker.track_histories[1]) == 10


def test_object_tracker_unreachable_else(temp_dir):
    """Verifies fallback when sides don't map to standard ENTER/LEAVE (though mathematically impossible with -1/1)."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(tripwire_line=[(0.0, 0.5), (1.0, 0.5)], snapshot_dir=temp_dir)
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Prime the track
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        tracker.process_frame(frame)
        
        # Manually alter track_confirmed_sides to a non-standard value to hit 'else' branch
        tracker.track_confirmed_sides[1] = 42
        
        # Move across line
        boxes_f2 = MockBoxes([[40, 70, 60, 90]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events = tracker.process_frame(frame)
        assert len(events) == 0  # event_type is None


def test_tripwire_jitter_does_not_produce_spurious_events(temp_dir):
    """Regression test reproducing tripwire jitter causing spurious ENTER/LEAVE events."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 (middle of frame) horizontal
        # Set dead_zone_width to 0.1 (10% of frame height -> 10 px total width on 100 px height, i.e., ±5 px)
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.1
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        all_events = []
        
        # Frame 1: Person starts outside/above (centroid y = 20)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 2: Person crosses to inside/below (centroid y = 80) -> Should trigger ENTER
        boxes_f2 = MockBoxes([[40, 65, 60, 95]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 3: Person jitters inside dead zone (centroid y = 48) -> Should NOT trigger event
        boxes_f3 = MockBoxes([[40, 38, 60, 58]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f3)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 4: Person jitters inside dead zone (centroid y = 52) -> Should NOT trigger event
        boxes_f4 = MockBoxes([[40, 42, 60, 62]], [1], [0.94])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f4)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 5: Person jitters inside dead zone (centroid y = 46) -> Should NOT trigger event
        boxes_f5 = MockBoxes([[40, 36, 60, 56]], [1], [0.93])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f5)]
        all_events.extend(tracker.process_frame(frame))
        
        # Assert total events across all 5 frames is exactly 1 (only the first ENTER)
        assert len(all_events) == 1
        assert all_events[0].event_type == "ENTER"


def test_dead_zone_zero_width_equivalent_to_old_behavior(temp_dir):
    """Verifies that dead_zone_width=0.0 matches old intersection/side crossing behavior."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 horizontal, dead_zone_width = 0.0
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.0
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: starts outside/above (centroid y = 20)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        events_f1 = tracker.process_frame(frame)
        assert events_f1 == []
        
        # Frame 2: crosses inside/below (centroid y = 80) -> ENTER
        boxes_f2 = MockBoxes([[40, 70, 60, 90]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events_f2 = tracker.process_frame(frame)
        assert len(events_f2) == 1
        assert events_f2[0].event_type == "ENTER"
        
        # Frame 3: crosses back outside/above (centroid y = 20) -> LEAVE
        boxes_f3 = MockBoxes([[40, 10, 60, 30]], [1], [0.97])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f3)]
        events_f3 = tracker.process_frame(frame)
        assert len(events_f3) == 1
        assert events_f3[0].event_type == "LEAVE"


def test_genuine_crossing_with_dead_zone(temp_dir):
    """Verifies a genuine crossing event is triggered when the centroid fully clears the dead zone."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 horizontal, dead_zone_width = 0.2 (20 px total, ±10 px, so inside is y > 60, outside is y < 40)
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.2
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: Person starts outside (centroid y = 20)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        assert tracker.process_frame(frame) == []
        
        # Frame 2: Person enters dead zone but does not clear it (centroid y = 55, inside is y > 60)
        boxes_f2 = MockBoxes([[40, 45, 60, 65]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        assert tracker.process_frame(frame) == []
        
        # Frame 3: Person fully clears the dead zone (centroid y = 65, which is > 60) -> Should trigger ENTER
        boxes_f3 = MockBoxes([[40, 55, 60, 75]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f3)]
        events = tracker.process_frame(frame)
        assert len(events) == 1
        assert events[0].event_type == "ENTER"


def test_signed_distance_method():
    """Unit tests for _get_signed_distance with known horizontal and vertical line orientations."""
    tracker = ObjectTracker()
    
    # Directed segment AB from (0, 0) to (10, 0) - Horizontal vector pointing right
    A = (0.0, 0.0)
    B = (10.0, 0.0)
    
    # Point on vector AB
    P_on = (5.0, 0.0)
    assert tracker._get_signed_distance(A, B, P_on) == pytest.approx(0.0)
    
    # Point above vector AB (Left hand side of vector -> Positive distance)
    # A to B is right, so left is up (+y)
    P_above = (5.0, 3.0)
    assert tracker._get_signed_distance(A, B, P_above) == pytest.approx(3.0)
    
    # Point below vector AB (Right hand side of vector -> Negative distance)
    P_below = (5.0, -4.0)
    assert tracker._get_signed_distance(A, B, P_below) == pytest.approx(-4.0)
    
    # Directed segment CD from (0, 0) to (0, 10) - Vertical vector pointing down/up?
    # In screen coords, positive y is down, but let's test general math: CD from (0, 0) to (0, 10)
    C = (0.0, 0.0)
    D = (0.0, 10.0)
    
    # C to D is along +y. Left hand side of CD vector is -x (dx = 0, dy = 10, nx = -10, ny = 0)
    # Formula: (dx * (P_y - A_y) - dy * (P_x - A_x)) / line_len = (0 - 10 * (P_x - 0)) / 10 = -P_x
    P_left = (-3.0, 5.0)
    assert tracker._get_signed_distance(C, D, P_left) == pytest.approx(3.0)
    
    P_right = (4.0, 5.0)
    assert tracker._get_signed_distance(C, D, P_right) == pytest.approx(-4.0)

def test_track_recovery_prevents_duplicate_events(temp_dir):
    """Verifies that if a track drops for a frame and recovers, it retains its confirmed side and doesn't trigger duplicate events."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 horizontal, dead_zone_width = 0.2
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.2
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        all_events = []
        
        # Frame 1: Person starts inside (centroid y = 80, inside is +1, outside is -1)
        # Bounding box y centers: 80
        boxes_f1 = MockBoxes([[40, 70, 60, 90]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 2: Person crosses to outside (centroid y = 20) -> LEAVE
        boxes_f2 = MockBoxes([[40, 10, 60, 30]], [1], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 3: YOLO drops the track (e.g. occlusion)
        boxes_f3 = MockBoxes([], [], [])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f3)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 4: YOLO recovers the track with same ID (track buffer), but jitter makes it centroid y=52 (inside dead zone)
        # Wait, if y=52, it's slightly "inside" the absolute center y=50, but within dead zone (40-60).
        boxes_f4 = MockBoxes([[40, 42, 60, 62]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f4)]
        all_events.extend(tracker.process_frame(frame))
        
        # Frame 5: Person moves fully outside again (y=20)
        boxes_f5 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f5)]
        all_events.extend(tracker.process_frame(frame))
        
        # Assert only 1 LEAVE event was triggered (the original one)
        assert len(all_events) == 1
        assert all_events[0].event_type == "LEAVE"

def test_strict_segment_ignores_out_of_bounds_crossing(temp_dir):
    """Verifies that with tripwire_strict_segment=True, crossings outside the segment bounds are ignored."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Segment from x=0.2 to x=0.8 (pixels 20 to 80).
        tracker_strict = ObjectTracker(
            tripwire_line=[(0.2, 0.5), (0.8, 0.5)],
            snapshot_dir=temp_dir,
            tripwire_strict_segment=True
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Person crosses at x=90 (outside the segment bounds 20-80).
        # Frame 1: inside
        boxes_f1 = MockBoxes([[85, 70, 95, 90]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        tracker_strict.process_frame(frame)
        
        # Frame 2: crosses outside
        boxes_f2 = MockBoxes([[85, 10, 95, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events = tracker_strict.process_frame(frame)
        
        # Should be ignored
        assert len(events) == 0

def test_infinite_line_allows_out_of_bounds_crossing(temp_dir):
    """Verifies that with tripwire_strict_segment=False, crossings outside the segment bounds trigger events."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Segment from x=0.2 to x=0.8 (pixels 20 to 80).
        tracker_inf = ObjectTracker(
            tripwire_line=[(0.2, 0.5), (0.8, 0.5)],
            snapshot_dir=temp_dir,
            tripwire_strict_segment=False
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Person crosses at x=90 (outside the segment bounds 20-80).
        # Frame 1: inside
        boxes_f1 = MockBoxes([[85, 70, 95, 90]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        tracker_inf.process_frame(frame)
        
        # Frame 2: crosses outside
        boxes_f2 = MockBoxes([[85, 10, 95, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events = tracker_inf.process_frame(frame)
        
        # Should trigger event
        assert len(events) == 1
        assert events[0].event_type == "LEAVE"


def test_latest_boxes_tracking(temp_dir):
    """Verifies that ObjectTracker.latest_boxes tracks YOLO results correctly."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(snapshot_dir=temp_dir)
        
        # 1. Initially, latest_boxes must be None
        assert tracker.latest_boxes is None
        
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # 2. Process frame with no boxes -> latest_boxes must remain None
        mock_yolo.return_value.track.return_value = []
        tracker.process_frame(frame)
        assert tracker.latest_boxes is None
        
        # 3. Process frame with boxes -> latest_boxes must store the active boxes
        boxes_f1 = MockBoxes([[40, 70, 60, 90]], [1], [0.95])
        mock_result = MockResult(boxes=boxes_f1)
        mock_yolo.return_value.track.return_value = [mock_result]
        
        tracker.process_frame(frame)
        assert tracker.latest_boxes is not None
        assert tracker.latest_boxes == boxes_f1
        
        # 4. Next frame, tracking returns no detections -> latest_boxes resets to None
        mock_yolo.return_value.track.return_value = []
        tracker.process_frame(frame)
        assert tracker.latest_boxes is None


def test_object_tracker_get_signed_distance_zero_length():
    """Verifies that _get_signed_distance returns 0.0 when the tripwire segment has zero length."""
    tracker = ObjectTracker()
    A = (1.0, 1.0)
    B = (1.0, 1.0)
    P = (2.0, 2.0)
    assert tracker._get_signed_distance(A, B, P) == 0.0


def test_object_tracker_is_point_in_segment_bounds_zero_length():
    """Verifies that _is_point_in_segment_bounds returns False when the segment has zero length."""
    tracker = ObjectTracker()
    A = (1.0, 1.0)
    B = (1.0, 1.0)
    P = (2.0, 2.0)
    assert tracker._is_point_in_segment_bounds(A, B, P) is False


def test_collinear_resolution_inside_and_outside(temp_dir):
    """Verifies that a collinear track is correctly resolved to either inside or outside side."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 horizontal (pixel y=50 on 100 height)
        # Set dead_zone_width to 0.1 (10 pixels total, ±5 px)
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.1
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # 1. SCENARIO A: Resolving collinear to INSIDE (+1)
        # Frame 1: Person starts exactly collinear at y=50
        # Centroid y is 50.
        boxes_a1 = MockBoxes([[40, 40, 60, 60]], [10], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_a1)]
        tracker.process_frame(frame)
        
        # Verify initial side is collinear (0)
        assert tracker.track_confirmed_sides[10] == 0

        # Frame 2: Person moves inside (centroid y=80, which is outside the dead zone y > 55)
        boxes_a2 = MockBoxes([[40, 70, 60, 90]], [10], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_a2)]
        tracker.process_frame(frame)

        # Verify side resolved to INSIDE (+1)
        assert tracker.track_confirmed_sides[10] == 1

        # 2. SCENARIO B: Resolving collinear to OUTSIDE (-1)
        # Frame 1: Person starts exactly collinear at y=50
        boxes_b1 = MockBoxes([[40, 40, 60, 60]], [20], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_b1)]
        tracker.process_frame(frame)

        # Verify initial side is collinear (0)
        assert tracker.track_confirmed_sides[20] == 0

        # Frame 2: Person moves outside (centroid y=20, which is outside the dead zone y < 45)
        boxes_b2 = MockBoxes([[40, 10, 60, 30]], [20], [0.96])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_b2)]
        tracker.process_frame(frame)

        # Verify side resolved to OUTSIDE (-1)
        assert tracker.track_confirmed_sides[20] == -1


def test_object_tracker_yolo_imgsz_and_device(temp_dir):
    """Verifies yolo_imgsz and yolo_device config options are parsed and passed to YOLO track."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Test defaults
        tracker_default = ObjectTracker(snapshot_dir=temp_dir)
        assert tracker_default.yolo_imgsz == 640
        assert tracker_default.yolo_device is None
        
        # Test custom parameters
        tracker_custom = ObjectTracker(
            snapshot_dir=temp_dir,
            yolo_imgsz=1280,
            yolo_device="cuda"
        )
        assert tracker_custom.yolo_imgsz == 1280
        assert tracker_custom.yolo_device == "cuda"
        
        # Process a frame and assert mock_yolo.track received parameters
        mock_yolo.return_value.track.return_value = []
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        tracker_custom.process_frame(frame)
        
        mock_yolo.return_value.track.assert_called_once_with(
            frame,
            persist=True,
            classes=[0],
            verbose=False,
            conf=0.25,
            tracker=tracker_custom._tracker_config_path,
            imgsz=1280,
            device="cuda"
        )




def test_tracker_point_bottom_center(temp_dir):
    """Verifies that tracker_point='bottom_center' tracks the ground contact point (cx, y2)."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 (middle of frame at y=50 on 100-height frame)
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            tracker_point="bottom_center"
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Bounding box: y1=10, y2=45.
        # Centroid y is (10+45)/2 = 27.5 (outside, y < 50)
        # Foot contact y is y2 = 45 (also outside, y < 50)
        boxes_f1 = MockBoxes([[40, 10, 60, 45]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        tracker.process_frame(frame)
        
        # Verify track history recorded bottom-center foot coordinate: (50.0, 45.0)
        assert tracker.track_histories[1][-1] == (50.0, 45.0)
        assert tracker.track_confirmed_sides[1] == -1  # Outside (-1 side)


def test_track_stitching_across_threshold(temp_dir):
    """
    Verifies that spatial-temporal track stitching correctly fuses a fragmented track
    that dropped in the threshold zone, enabling successful ENTER event registration.
    """
    with patch("src.object_tracker.YOLO") as mock_yolo:
        # Tripwire at y = 0.5 (pixel 50), dead zone = 0.2 (±10 px, threshold zone is 40..60)
        # Inside is y > 60, Outside is y < 40.
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.2,
            tracker_point="centroid",
            track_stitching=True,
            track_stitching_max_frames=10,
            track_stitching_max_dist=50.0
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: Track 1 starts in Outside Zone (centroid y = 20)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        events_f1 = tracker.process_frame(frame)
        assert events_f1 == []
        assert tracker.track_confirmed_sides[1] == -1  # Confirmed OUTSIDE (-1)
        
        # Frame 2: Track 1 moves into Threshold Zone (centroid y = 48)
        boxes_f2 = MockBoxes([[40, 38, 60, 58]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f2)]
        events_f2 = tracker.process_frame(frame)
        assert events_f2 == []
        
        # Frame 3-5: Track 1 drops (occlusion/low-light dropout for 3 frames)
        for _ in range(tracker.track_buffer + 1):
            mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
            tracker.process_frame(frame)
            
        # Track 1 has expired and moved into stitching buffer
        assert 1 not in tracker.track_histories
        assert len(tracker._recent_lost_tracks) == 1
        assert tracker._recent_lost_tracks[0]["tracker_id"] == 1
        assert tracker._recent_lost_tracks[0]["confirmed_side"] == -1
        
        # Next Frame: ByteTrack spawns a NEW Track ID: Track 2 at (50, 70), inside Inside Zone!
        # Distance from (50, 48) to (50, 70) is 22px <= 50px max_dist, and gap <= 10 frames.
        boxes_fnew = MockBoxes([[40, 60, 60, 80]], [2], [0.92])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_fnew)]
        events_new = tracker.process_frame(frame)
        
        # Track 2 should have stitched to Track 1's OUTSIDE origin, and now reached INSIDE -> ENTER!
        assert len(events_new) == 1
        assert events_new[0].event_type == "ENTER"
        assert events_new[0].tracker_id == 2


def test_track_stitching_disabled(temp_dir):
    """Verifies that when track_stitching=False, fragmented tracks do NOT stitch across threshold."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.2,
            tracker_point="centroid",
            track_stitching=False
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Frame 1: Track 1 starts in Outside Zone (centroid y = 20)
        boxes_f1 = MockBoxes([[40, 10, 60, 30]], [1], [0.95])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_f1)]
        tracker.process_frame(frame)
        
        # Fast forward to drop Track 1
        for _ in range(tracker.track_buffer + 1):
            mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
            tracker.process_frame(frame)
            
        # Track 2 spawns inside Inside Zone (y = 70)
        boxes_fnew = MockBoxes([[40, 60, 60, 80]], [2], [0.92])
        mock_yolo.return_value.track.return_value = [MockResult(boxes=boxes_fnew)]
        events_new = tracker.process_frame(frame)
        
        # Without stitching, Track 2 initializes as INSIDE (+1) and does NOT trigger ENTER!
        assert events_new == []
        assert tracker.track_confirmed_sides[2] == 1


def test_detection_roi_crops_and_translates_boxes(temp_dir):
    """Verifies detection_roi crops input frame before YOLO and translates boxes back to full-frame coords."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.0), (0.7, 1.0)],
            snapshot_dir=temp_dir,
            detection_roi=[0.5, 0.2, 1.0, 1.0],
            tracker_point="upper_torso",
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        # Crop starts at x=100, y=20, shape=(80, 100, 3)
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes([[10, 10, 30, 50]], [5], [0.85]))
        ]
        tracker.process_frame(frame)
        called_frame = mock_yolo.return_value.track.call_args[0][0]
        assert called_frame.shape == (80, 100, 3)

        translated = tracker.latest_boxes.xyxy.cpu().numpy()
        assert list(translated[0]) == [110, 30, 130, 70]
        # upper_torso anchor: cx=120, y = 30 + 0.35 * 40 = 44
        assert tracker.track_histories[5][-1] == (120.0, 44.0)


def test_tracking_roi_and_min_height_filters(temp_dir):
    """Small boxes and boxes outside tracking_roi are excluded from tracking state."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            snapshot_dir=temp_dir,
            tracking_roi=[(0.5, 0.0), (1.0, 0.0), (1.0, 1.0), (0.5, 1.0)],
            min_person_height_frac=0.25,
            tracker_point="centroid",
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes(
                [
                    [10, 10, 30, 80],   # outside tracking_roi
                    [60, 10, 75, 25],   # height 15% < 25%
                    [60, 10, 80, 60],   # valid
                ],
                [1, 2, 3],
                [0.9, 0.9, 0.9],
            ))
        ]
        tracker.process_frame(frame)
        assert list(tracker.track_histories.keys()) == [3]


def test_corridor_porch_visit_turnaround(temp_dir):
    """APPROACH -> DOORWAY -> APPROACH turnaround emits PORCH_VISIT instead of ENTER/LEAVE."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.3, 0.1), (0.68, 0.1), (0.68, 0.99), (0.3, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            porch_visit_enabled=True,
            tracker_point="centroid",
            min_track_frames=1,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # In APPROACH (x=50)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [10], [0.8]))]
        assert tracker.process_frame(frame) == []

        # Enters DOORWAY (x=80) -> held pending_enter
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[75, 30, 85, 70]], [10], [0.75]))]
        assert tracker.process_frame(frame) == []

        # Turns around back to APPROACH (x=50) for 2 frames -> PORCH_VISIT
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [10], [0.8]))]
        assert tracker.process_frame(frame) == []
        events = tracker.process_frame(frame)
        assert len(events) == 1
        assert events[0].event_type == "PORCH_VISIT"
        assert events[0].reason == "turnaround"


def test_corridor_doorway_vanish_confirms_enter(temp_dir):
    """APPROACH -> DOORWAY -> vanishes for doorway_vanish_frames confirms ENTER using best cached crop."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.3, 0.1), (0.68, 0.1), (0.68, 0.99), (0.3, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            porch_visit_enabled=True,
            doorway_vanish_frames=3,
            tracker_point="centroid",
        )
        frame = np.full((100, 100, 3), 120, dtype=np.uint8)

        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [20], [0.91]))]
        tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[75, 30, 85, 70]], [20], [0.42]))]
        tracker.process_frame(frame)

        events = []
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        for _ in range(4):
            events.extend(tracker.process_frame(frame))

        assert len(events) == 1
        assert events[0].event_type == "ENTER"
        assert events[0].reason == "doorway_vanish"
        assert events[0].confidence == pytest.approx(0.91)
        assert events[0].snapshot_path is not None
        assert os.path.exists(events[0].snapshot_path)


def test_corridor_doorway_edge_vanish_and_emergence_leave(temp_dir):
    """Verifies edge_vanish ENTER recovery and doorway emergence LEAVE recovery."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.72, 0.95), (0.72, 0.05)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.05,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.3, 0.1), (0.68, 0.1), (0.68, 0.99), (0.3, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            doorway_vanish_frames=3,
            tracker_point="centroid",
            min_track_frames=1,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # 1. Edge vanish ENTER: walk from x=40 -> 55 -> 67 toward doorway x=72, then vanish in dark recess
        # Note: tripwire A=(72,95), B=(72,5) -> left-hand side (+1) is x > 72
        for x in (40, 55, 67):
            mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[x-5, 30, x+5, 70]], [30], [0.7]))]
            tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        ev_enter = []
        for _ in range(4):
            ev_enter.extend(tracker.process_frame(frame))
        assert len(ev_enter) == 1
        assert ev_enter[0].event_type == "ENTER"
        assert ev_enter[0].reason == "edge_vanish"

        # 2. Emergence LEAVE: track spawns in DOORWAY (x=78) and steps into APPROACH (x=55)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[73, 30, 83, 70]], [31], [0.6]))]
        assert tracker.process_frame(frame) == []
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[50, 30, 60, 70]], [31], [0.8]))]
        ev_leave = tracker.process_frame(frame)
        assert len(ev_leave) == 1
        assert ev_leave[0].event_type == "LEAVE"
        assert ev_leave[0].reason == "doorway_emergence"


def test_corridor_threshold_emergence_leave(temp_dir):
    """A track spawning in THRESHOLD (0) between zones and moving into APPROACH emits LEAVE (threshold_emergence)."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.72, 0.95), (0.72, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.30, 0.10), (0.68, 0.10), (0.68, 0.99), (0.30, 0.99)],
            doorway_zone=[(0.74, 0.10), (0.99, 0.10), (0.99, 0.99), (0.74, 0.99)],
            doorway_emergence_enabled=True,
            tracker_point="centroid",
            min_track_frames=1,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # Spawn in THRESHOLD gap at x=71 (between approach x<=68 and doorway x>=74)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[66, 30, 76, 70]], [41], [0.65]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[41] == 0

        # Move outward into APPROACH at x=55 -> LEAVE (threshold_emergence)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[50, 30, 60, 70]], [41], [0.80]))]
        events = tracker.process_frame(frame)
        assert len(events) == 1
        assert events[0].event_type == "LEAVE"
        assert events[0].reason == "threshold_emergence"


def test_near_miss_recorded_for_unmatched_track(temp_dir):
    """Tracks lingering >= near_miss_min_frames without an event appear in latest_near_misses."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            track_buffer=2,
            near_miss_min_frames=3,
            tracker_point="centroid",
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        for _ in range(4):
            mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[35, 30, 45, 70]], [77], [0.7]))]
            tracker.process_frame(frame)

        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        collected = []
        for _ in range(4):
            tracker.process_frame(frame)
            collected.extend(tracker.latest_near_misses)

        assert len(collected) == 1
        assert collected[0]["tracker_id"] == 77
        assert collected[0]["frames_seen"] == 4
        assert collected[0]["frame_width"] == 100
        assert collected[0]["frame_height"] == 100


def test_bipartite_stitching_preserves_two_people_identities(temp_dir):
    """Two adjacent people lost briefly should stitch cleanly 1-to-1 without stealing origins."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.0, 0.5), (1.0, 0.5)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.1,
            tracker_point="centroid",
            track_stitching=True,
            track_stitching_max_frames=10,
            track_stitching_max_dist=50.0,
        )
        frame = np.zeros((100, 200, 3), dtype=np.uint8)
        # Person 1 on left starts OUTSIDE (y=20), Person 2 on right starts INSIDE (y=80)
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes([[20, 10, 40, 30], [140, 70, 160, 90]], [1, 2], [0.9, 0.9]))
        ]
        tracker.process_frame(frame)

        # Both drop for 2 frames
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        tracker.process_frame(frame)
        tracker.process_frame(frame)

        # Reappear with new IDs 10 (near Person 1) and 20 (near Person 2)
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes([[25, 12, 45, 32], [142, 68, 162, 88]], [10, 20], [0.9, 0.9]))
        ]
        tracker.process_frame(frame)
        assert tracker.track_confirmed_sides[10] == tracker.track_confirmed_sides[1] if 1 in tracker.track_confirmed_sides else True
        assert tracker.track_meta[10].get("stitched") is True
        assert tracker.track_meta[20].get("stitched") is True
        # Person 1 started at y=20 (side -1 for A=(0,50)->B=(200,50)), Person 2 at y=80 (side +1)
        assert tracker.track_confirmed_sides[10] == -1
        assert tracker.track_confirmed_sides[20] == 1


def test_corridor_min_track_frames_defers_side_update_porch_visit(temp_dir):
    """Entering DOORWAY before min_track_frames must not swallow pending_enter or turn turnaround into LEAVE."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.3, 0.1), (0.68, 0.1), (0.68, 0.99), (0.3, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            porch_visit_enabled=True,
            tracker_point="centroid",
            min_track_frames=3,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # Frame 1: APPROACH (-1)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [31], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[31] == -1

        # Frame 2: enters DOORWAY (+1) before min_track_frames=3 -> side must remain -1
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[75, 30, 85, 70]], [31], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[31] == -1
        assert not tracker.track_meta[31].get("pending_enter")

        # Frame 3: stays in DOORWAY (+1), now frames_seen == 3 -> advances side & arms pending_enter
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[31] == 1
        assert tracker.track_meta[31].get("pending_enter") is True

        # Frames 4-5: returns to APPROACH -> emits PORCH_VISIT, NOT LEAVE
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [31], [0.8]))]
        assert tracker.process_frame(frame) == []
        events = tracker.process_frame(frame)
        assert len(events) == 1
        assert events[0].event_type == "PORCH_VISIT"
        assert events[0].reason == "turnaround"


def test_corridor_min_track_frames_defers_enter_without_porch_visit(temp_dir):
    """With porch_visit disabled, entering DOORWAY before min_track_frames delays ENTER until min_track_frames."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.3, 0.1), (0.68, 0.1), (0.68, 0.99), (0.3, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            porch_visit_enabled=False,
            tracker_point="centroid",
            min_track_frames=3,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # Frame 1: APPROACH (-1)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [32], [0.8]))]
        assert tracker.process_frame(frame) == []

        # Frame 2: DOORWAY (+1) before min_track_frames=3
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[75, 30, 85, 70]], [32], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[32] == -1

        # Frame 3: stays in DOORWAY (+1) -> ENTER fires now
        events = tracker.process_frame(frame)
        assert len(events) == 1
        assert events[0].event_type == "ENTER"
        assert events[0].reason == "corridor_cross"


def test_dual_zone_min_track_frames_defers_enter_and_leave(temp_dir):
    """In dual_zone mode, crossing before min_track_frames defers confirmed side update and emits on frame N."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.5, 0.0), (0.5, 1.0)],
            snapshot_dir=temp_dir,
            crossing_mode="dual_zone",
            dead_zone_width=0.05,
            tracker_point="centroid",
            min_track_frames=3,
        )
        frame = np.zeros((100, 100, 3), dtype=np.uint8)

        # ENTER: frame 1 on side -1 (x=70), frame 2 on side +1 (x=30), frame 3 on side +1 (x=30)
        # Note: verify side sign with a vertical line [(0.5, 0.0) -> (0.5, 1.0)]:
        # cross product (B-A)x(P-A) = (0, 100)x(Px-50, Py) = -100*(Px-50), so Px<50 is +1, Px>50 is -1.
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[65, 30, 75, 70]], [41], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[41] == -1

        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[25, 30, 35, 70]], [41], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[41] == -1

        events_enter = tracker.process_frame(frame)
        assert len(events_enter) == 1
        assert events_enter[0].event_type == "ENTER"
        assert tracker.track_confirmed_sides[41] == 1

        # LEAVE: track 42 starts on +1 (x=30), moves to -1 (x=70) on frame 2, stays -1 on frame 3
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[25, 30, 35, 70]], [42], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[42] == 1

        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[65, 30, 75, 70]], [42], [0.8]))]
        assert tracker.process_frame(frame) == []
        assert tracker.track_confirmed_sides[42] == 1

        events_leave = tracker.process_frame(frame)
        assert len(events_leave) == 1
        assert events_leave[0].event_type == "LEAVE"
        assert tracker.track_confirmed_sides[42] == -1


def test_crossing_event_includes_full_trajectory_and_dimensions(temp_dir):
    """CrossingEvent carries full trajectory (beyond 10-point trail cap) and frame dims."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.5, 0.0), (0.5, 1.0)],
            snapshot_dir=temp_dir,
            crossing_mode="dual_zone",
            dead_zone_width=0.05,
            tracker_point="centroid",
        )
        frame = np.zeros((100, 120, 3), dtype=np.uint8)
        # 12 frames on side -1 (x=80..91) then cross to side +1 (x=30)
        for i in range(12):
            cx = 90 - i
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[cx - 5, 30, cx + 5, 70]], [9], [0.85]))
            ]
            assert tracker.process_frame(frame) == []

        assert len(tracker.track_histories[9]) == 10
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes([[25, 30, 35, 70]], [9], [0.9]))
        ]
        events = tracker.process_frame(frame)
        assert len(events) == 1
        ev = events[0]
        assert ev.frame_width == 120
        assert ev.frame_height == 100
        assert len(ev.trajectory) == 13
        assert ev.first_point == [90.0, 50.0]
        assert ev.last_point == [30.0, 50.0]


def test_near_miss_rejection_reasons(temp_dir):
    """Expired unmatched tracks receive standardized rejection_reason values."""
    frame = np.zeros((100, 100, 3), dtype=np.uint8)

    # 1. Corridor mode: stayed in APPROACH -> never_reached_doorway
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            crossing_mode="doorway_corridor",
            approach_zone=[(0.2, 0.1), (0.65, 0.1), (0.65, 0.99), (0.2, 0.99)],
            doorway_zone=[(0.70, 0.1), (0.99, 0.1), (0.99, 0.99), (0.70, 0.99)],
            track_buffer=1,
            near_miss_min_frames=3,
            tracker_point="centroid",
            conf=0.1,
            track_high_thresh=0.3,
        )
        for _ in range(4):
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[35, 30, 45, 70]], [11], [0.8]))
            ]
            tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        collected = []
        for _ in range(3):
            tracker.process_frame(frame)
            collected.extend(tracker.latest_near_misses)
        assert collected[0]["rejection_reason"] == "never_reached_doorway"

    # 2. Low confidence track
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.7, 0.95), (0.7, 0.05)],
            snapshot_dir=temp_dir,
            track_buffer=1,
            near_miss_min_frames=3,
            tracker_point="centroid",
            conf=0.1,
            track_high_thresh=0.5,
        )
        for _ in range(4):
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[35, 30, 45, 70]], [12], [0.2]))
            ]
            tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        collected = []
        for _ in range(3):
            tracker.process_frame(frame)
            collected.extend(tracker.latest_near_misses)
        assert collected[0]["rejection_reason"] == "low_confidence"

    # 3. Timeout in threshold (zone 0)
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.5, 0.0), (0.5, 1.0)],
            snapshot_dir=temp_dir,
            dead_zone_width=0.4,
            track_buffer=1,
            near_miss_min_frames=3,
            tracker_point="centroid",
        )
        for _ in range(4):
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[45, 30, 55, 70]], [13], [0.9]))
            ]
            tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        collected = []
        for _ in range(3):
            tracker.process_frame(frame)
            collected.extend(tracker.latest_near_misses)
        assert collected[0]["rejection_reason"] == "timeout_in_threshold"

    # 4. too_few_frames suppression takes precedence
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.5, 0.0), (0.5, 1.0)],
            snapshot_dir=temp_dir,
            min_track_frames=10,
            track_buffer=1,
            near_miss_min_frames=3,
            tracker_point="centroid",
        )
        for _ in range(4):
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[35, 30, 45, 70]], [14], [0.9]))
            ]
            tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        collected = []
        for _ in range(3):
            tracker.process_frame(frame)
            collected.extend(tracker.latest_near_misses)
        assert collected[0]["rejection_reason"] == "too_few_frames"


def test_trajectory_uniform_decimation_over_long_track(temp_dir):
    """Long tracks (200 frames) are uniformly resampled to 50 points preserving start, midpoint, and end."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(
            tripwire_line=[(0.9, 0.0), (0.9, 1.0)],
            snapshot_dir=temp_dir,
            crossing_mode="dual_zone",
            dead_zone_width=0.02,
            tracker_point="centroid",
        )
        frame = np.zeros((100, 1000, 3), dtype=np.uint8)
        for i in range(199):
            cx = 10 + i * 4  # 10 .. 802 (side +1)
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[cx - 5, 30, cx + 5, 70]], [55], [0.9]))
            ]
            assert tracker.process_frame(frame) == []

        # Frame 200 crosses to x=960 (side -1 -> LEAVE)
        mock_yolo.return_value.track.return_value = [
            MockResult(boxes=MockBoxes([[955, 30, 965, 70]], [55], [0.9]))
        ]
        events = tracker.process_frame(frame)
        assert len(events) == 1
        traj = events[0].trajectory
        assert len(traj) == 50
        assert traj[0] == [10.0, 50.0]
        assert traj[-1] == [960.0, 50.0]
        # Uniform sampling keeps midpoint near the middle (~408), not bunched at the end (~850)
        assert 350.0 <= traj[25][0] <= 470.0


def test_has_moving_active_tracks_filters_stationary_and_stale(temp_dir):
    """Stationary tracks (>=30f, <12px) and stale buffer tracks (>5f unseen) are excluded; pending_enter stays active."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(snapshot_dir=temp_dir, track_buffer=60, tracker_point="centroid")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)

        # Track 1: stationary for 30 frames (displacement 2px < 12px)
        for i in range(30):
            dx = 2 if i % 2 else 0
            mock_yolo.return_value.track.return_value = [
                MockResult(boxes=MockBoxes([[40 + dx, 30, 60 + dx, 70]], [1], [0.5]))
            ]
            tracker.process_frame(frame)
            if i < 29:
                assert tracker.has_moving_active_tracks() is True
        assert tracker.get_moving_active_track_count() == 0
        assert tracker.has_moving_active_tracks() is False

        # Track 2: moves >= 12px -> active, then goes unseen > 5 frames -> stale excluded
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[40, 30, 60, 70]], [2], [0.8]))]
        tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[60, 30, 80, 70]], [2], [0.8]))]
        tracker.process_frame(frame)
        assert tracker.has_moving_active_tracks() is True
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([], [], []))]
        for _ in range(6):
            tracker.process_frame(frame)
        assert tracker.has_moving_active_tracks() is False

        # Absent pending_enter track counts as active while within doorway_vanish_frames
        tracker.track_meta[2]["pending_enter"] = True
        assert tracker.has_moving_active_tracks() is True

        # Absent pending_enter track past doorway_vanish_frames is no longer counted
        tracker.track_last_seen[2] = tracker.frame_count - (tracker.doorway_vanish_frames + 1)
        assert tracker.has_moving_active_tracks() is False

        # Visibly frozen pending_enter track stops counting once >= max_immobile_frames elapse
        tracker.track_last_seen[2] = tracker.frame_count
        tracker.track_meta[2]["last_move_frame"] = tracker.frame_count - 150
        assert tracker.has_moving_active_tracks() is False


def test_has_moving_active_tracks_filters_track_that_becomes_immobile(temp_dir):
    """A track that moved initially but then stays immobile >= 150 frames is excluded."""
    with patch("src.object_tracker.YOLO") as mock_yolo:
        tracker = ObjectTracker(snapshot_dir=temp_dir, track_buffer=60, tracker_point="centroid")
        frame = np.zeros((100, 200, 3), dtype=np.uint8)

        # Move 30px from x=50 to x=80
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[40, 30, 60, 70]], [9], [0.8]))]
        tracker.process_frame(frame)
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[70, 30, 90, 70]], [9], [0.8]))]
        tracker.process_frame(frame)
        assert tracker.has_moving_active_tracks() is True

        # Stay motionless at x=80 for 150 frames
        mock_yolo.return_value.track.return_value = [MockResult(boxes=MockBoxes([[70, 30, 90, 70]], [9], [0.8]))]
        for _ in range(149):
            tracker.process_frame(frame)
            assert tracker.has_moving_active_tracks() is True
        tracker.process_frame(frame)
        assert tracker.has_moving_active_tracks() is False


def test_suppress_contained_boxes_nested_partial_suppressed():
    """Narrow partial-body box nested inside full-torso box (IoM >= 0.75) is suppressed."""
    from src.object_tracker import suppress_contained_boxes

    # Matches real-world exit duplicate: primary full torso (conf 0.51) + narrow left-half slice (conf 0.45)
    boxes = [
        [100.0, 100.0, 220.0, 380.0],  # full torso, area = 120 * 280 = 33600
        [102.0, 110.0, 148.0, 370.0],  # narrow nested slice, 100% inside -> IoM = 1.0
    ]
    confs = [0.51, 0.45]
    assert suppress_contained_boxes(boxes, confs, containment_threshold=0.75) == [0]

    # Reversed input order produces the same surviving full-torso box index
    assert suppress_contained_boxes(boxes[::-1], confs[::-1], containment_threshold=0.75) == [1]


def test_suppress_contained_boxes_prefers_full_body_when_conf_close():
    """When nested box has slightly higher conf (within 0.15, including exact boundary), keep full-body box."""
    from src.object_tracker import suppress_contained_boxes

    boxes = [
        [100.0, 100.0, 220.0, 380.0],  # full torso
        [105.0, 110.0, 150.0, 370.0],  # narrow nested slice (IoM = 1.0)
    ]
    # Narrow slice higher by 0.12 (<= 0.15) -> keep full torso
    assert suppress_contained_boxes(boxes, [0.50, 0.62], containment_threshold=0.75) == [0]
    # Exact boundary 0.65 - 0.50 == 0.15000000000000002 in IEEE-754 -> still keep full torso
    assert suppress_contained_boxes(boxes, [0.50, 0.65], containment_threshold=0.75) == [0]


def test_suppress_contained_boxes_prefers_much_higher_conf():
    """When nested box confidence exceeds enclosing box by > 0.15, keep higher-confidence box."""
    from src.object_tracker import suppress_contained_boxes

    boxes = [
        [100.0, 100.0, 220.0, 380.0],  # full torso, conf 0.50
        [105.0, 110.0, 150.0, 370.0],  # narrow slice, conf 0.85 (diff 0.35 > 0.15)
    ]
    assert suppress_contained_boxes(boxes, [0.50, 0.85], containment_threshold=0.75) == [1]


def test_suppress_contained_boxes_keeps_side_by_side_people():
    """Two side-by-side / partially overlapping people (IoM < 0.75) both survive."""
    from src.object_tracker import suppress_contained_boxes

    # Moderate overlap: each box 100x200, overlap width 30 -> IoM = 0.30
    boxes_mod = [
        [100.0, 100.0, 200.0, 300.0],
        [170.0, 100.0, 270.0, 300.0],
    ]
    assert suppress_contained_boxes(boxes_mod, [0.80, 0.75], containment_threshold=0.75) == [0, 1]

    # Closer overlap: overlap width 60 -> IoM = 0.60 < 0.75
    boxes_close = [
        [100.0, 100.0, 200.0, 300.0],
        [140.0, 100.0, 240.0, 300.0],
    ]
    assert suppress_contained_boxes(boxes_close, [0.80, 0.75], containment_threshold=0.75) == [0, 1]


def test_suppress_contained_boxes_edge_cases():
    """Handles empty lists, single box, non-overlapping, zero-area, and inverted degenerate boxes safely."""
    from src.object_tracker import suppress_contained_boxes

    assert suppress_contained_boxes([], [], containment_threshold=0.75) == []
    assert suppress_contained_boxes(np.empty((0, 4)), np.empty((0,)), containment_threshold=0.75) == []
    assert suppress_contained_boxes([[10, 10, 50, 90]], [0.8], containment_threshold=0.75) == [0]

    # Non-overlapping boxes
    disjoint = [
        [10, 10, 50, 90],
        [100, 10, 140, 90],
        [200, 10, 240, 90],
    ]
    assert suppress_contained_boxes(disjoint, [0.9, 0.7, 0.5], containment_threshold=0.75) == [0, 1, 2]

    # Zero-area (x1==x2, y1==y2) and inverted (x2<x1) boxes do not divide by zero or suppress valid boxes
    degenerate = [
        [50, 50, 50, 50],
        [10, 10, 10, 90],
        [80, 10, 20, 90],
        [0, 0, 100, 100],
    ]
    assert suppress_contained_boxes(degenerate, [0.9, 0.85, 0.8, 0.7], containment_threshold=0.75) == [0, 1, 2, 3]


def test_suppress_contained_boxes_disabled_thresholds():
    """Thresholds <= 0.0 or >= 1.0 disable suppression even for identical/100%-contained boxes."""
    from src.object_tracker import suppress_contained_boxes

    boxes = [
        [100.0, 100.0, 200.0, 300.0],
        [100.0, 100.0, 200.0, 300.0],
        [120.0, 120.0, 180.0, 280.0],
    ]
    confs = [0.90, 0.50, 0.40]
    for disabled_thresh in (0.0, -0.5, 1.0, 1.5):
        assert suppress_contained_boxes(boxes, confs, containment_threshold=disabled_thresh) == [0, 1, 2]


def test_suppress_contained_boxes_doomed_box_does_not_suppress_third_box():
    """A narrow box defeated by a larger close-conf box must not suppress a separate third box first."""
    from src.object_tracker import suppress_contained_boxes

    #   Box 1 (full torso, conf 0.50): [0, 0, 200, 200] (area=40000)
    #   Box 0 (doomed narrow/offset, conf 0.60): [10, 0, 210, 100] (area=20000)
    #     inter(0, 1) = [10, 0, 200, 100] -> 190*100=19000 -> IoM = 19000/20000 = 0.95 >= 0.75
    #     area(1)=40000 > area(0)=20000 and conf diff = 0.10 <= 0.15 -> Box 1 beats Box 0!
    #   Box 2 (small box, conf 0.55): [202, 10, 210, 90] (area=640)
    #     completely inside Box 0 (IoM=1.0), completely disjoint from Box 1 (IoM=0.0).
    boxes = [
        [10.0, 0.0, 210.0, 100.0],
        [0.0, 0.0, 200.0, 200.0],
        [202.0, 10.0, 210.0, 90.0],
    ]
    confs = [0.60, 0.50, 0.55]
    assert suppress_contained_boxes(boxes, confs, containment_threshold=0.75) == [1, 2]


def test_containment_callback_filters_only_person_class_before_tracker(temp_dir):
    """Pre-tracker callback removes nested person boxes while leaving non-person boxes untouched."""
    from types import SimpleNamespace
    import torch
    from ultralytics.engine.results import Results

    with patch("src.object_tracker.YOLO"):
        tracker = ObjectTracker(snapshot_dir=temp_dir, detection_containment_threshold=0.75)

    frame = np.zeros((400, 400, 3), dtype=np.uint8)
    boxes_tensor = torch.tensor([
        [100.0, 100.0, 220.0, 360.0, 0.51, 0.0],   # full-torso person (cls 0)
        [105.0, 110.0, 145.0, 350.0, 0.45, 0.0],   # nested partial person slice (cls 0) -> suppress
        [110.0, 150.0, 170.0, 240.0, 0.60, 24.0],  # nested backpack (cls 24) -> keep
    ])
    res = Results(orig_img=frame, path="test.jpg", names={0: "person", 24: "backpack"}, boxes=boxes_tensor)
    predictor = SimpleNamespace(results=[res])
    tracker._suppress_contained_detections_callback(predictor)

    filtered = predictor.results[0].boxes
    assert len(filtered) == 2
    classes = filtered.cls.cpu().numpy().astype(int).tolist()
    assert classes == [0, 24]
    assert filtered.xyxy[0].tolist() == pytest.approx([100.0, 100.0, 220.0, 360.0])

    # Disabled thresholds (0.0 and 1.0) leave all boxes untouched
    for disabled_thresh in (0.0, 1.0):
        tracker.detection_containment_threshold = disabled_thresh
        res_unfiltered = Results(
            orig_img=frame, path="test.jpg", names={0: "person", 24: "backpack"}, boxes=boxes_tensor
        )
        pred_unfiltered = SimpleNamespace(results=[res_unfiltered])
        tracker._suppress_contained_detections_callback(pred_unfiltered)
        assert len(pred_unfiltered.results[0].boxes) == 3


def test_containment_callback_registered_before_ultralytics_tracker(temp_dir):
    """Containment callback runs before Ultralytics' BoT-SORT callback even after register_tracker()."""
    from ultralytics.trackers import register_tracker

    tracker = ObjectTracker(model_name="yolov8n.pt", snapshot_dir=temp_dir)
    register_tracker(tracker.model, persist=True)
    register_tracker(tracker.model, persist=True)

    cbs = tracker.model.callbacks["on_predict_postprocess_end"]
    contain_idx = cbs.index(tracker._suppress_contained_detections_callback)
    tracker_idx = next(
        idx
        for idx, cb in enumerate(cbs)
        if getattr(getattr(cb, "func", cb), "__module__", "").startswith("ultralytics.trackers")
    )
    assert contain_idx < tracker_idx
