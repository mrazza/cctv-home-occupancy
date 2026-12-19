import numpy as np
from src.motion_detector import MotionDetector

def test_motion_detector_init():
    detector = MotionDetector(threshold=0.01, min_contour_area=100, alpha=0.1)
    assert detector.threshold == 0.01
    assert detector.min_contour_area == 100
    assert detector.alpha == 0.1
    assert detector.background_accumulator is None

def test_motion_detector_first_frame():
    """First frame should initialize background accumulator and return False."""
    detector = MotionDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    assert detector.detect(frame) is False
    assert detector.background_accumulator is not None

def test_motion_detector_no_motion():
    """Subsequent frames with identical content should return False (no motion)."""
    detector = MotionDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    # Init
    detector.detect(frame)
    # Check
    assert detector.detect(frame) is False

def test_motion_detector_with_motion():
    """Frame with substantial change should register as motion."""
    # Use small threshold to make testing easy
    detector = MotionDetector(threshold=0.01, min_contour_area=10, alpha=0.5)
    
    # 1. Init background with black image
    frame_black = np.zeros((100, 100, 3), dtype=np.uint8)
    detector.detect(frame_black)
    
    # 2. Introduce a large white block (50x50, 25% of 100x100 frame)
    frame_motion = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion[25:75, 25:75, :] = 255
    
    # detect should return True
    assert detector.detect(frame_motion) is True

def test_motion_detector_reset():
    detector = MotionDetector()
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    
    detector.detect(frame)
    assert detector.background_accumulator is not None
    
    detector.reset()
    assert detector.background_accumulator is None


def test_motion_detector_with_roi():
    # Set ROI to center 50%
    detector = MotionDetector(threshold=0.01, min_contour_area=10, alpha=0.5, roi=[(0.25, 0.25), (0.75, 0.75)])
    
    # 1. Init background with black frame
    frame_black = np.zeros((100, 100, 3), dtype=np.uint8)
    detector.detect(frame_black)
    
    # 2. Introduce motion OUTSIDE of the ROI (at top-left 0:20, 0:20)
    frame_motion_outside = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion_outside[0:20, 0:20, :] = 255
    # Should NOT register motion because it's outside the ROI
    assert detector.detect(frame_motion_outside) is False
    
    # 3. Introduce motion INSIDE of the ROI (at center 45:55, 45:55)
    frame_motion_inside = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion_inside[45:55, 45:55, :] = 255
    # Should register motion
    assert detector.detect(frame_motion_inside) is True


def test_motion_detector_with_polygon_roi():
    # Set ROI to a triangular polygon: top-left corner region
    detector = MotionDetector(threshold=0.01, min_contour_area=10, alpha=0.5, roi=[(0.0, 0.0), (0.8, 0.0), (0.0, 0.8)])
    
    # 1. Init background with black frame
    frame_black = np.zeros((100, 100, 3), dtype=np.uint8)
    detector.detect(frame_black)
    
    # 2. Introduce motion OUTSIDE of the triangular ROI (at bottom-right corner 80:100, 80:100)
    frame_motion_outside = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion_outside[80:100, 80:100, :] = 255
    # Should NOT register motion
    assert detector.detect(frame_motion_outside) is False
    
    # 3. Introduce motion INSIDE of the triangular ROI (at top-left 10:20, 10:20)
    frame_motion_inside = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion_inside[10:20, 10:20, :] = 255
    # Should register motion
    assert detector.detect(frame_motion_inside) is True


def test_motion_detector_invalid_roi():
    # Empty or short ROI list should fall back to entire frame
    detector = MotionDetector(threshold=0.01, min_contour_area=10, alpha=0.5, roi=[])
    frame_black = np.zeros((100, 100, 3), dtype=np.uint8)
    detector.detect(frame_black)
    
    frame_motion = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion[45:55, 45:55, :] = 255
    assert detector.detect(frame_motion) is True

def test_motion_detector_mog2_subtractor():
    """Verifies MOG2 background subtractor detects moving foreground and preserves model on soft reset."""
    detector = MotionDetector(threshold=0.01, min_contour_area=10, subtractor_type="mog2")
    
    # Train background with black frames
    frame_black = np.zeros((100, 100, 3), dtype=np.uint8)
    for _ in range(5):
        detector.detect(frame_black)
        
    # Introduce motion
    frame_motion = np.zeros((100, 100, 3), dtype=np.uint8)
    frame_motion[20:80, 20:80, :] = 255
    assert detector.detect(frame_motion) is True

    # Soft reset preserves learned MOG2 background instance
    orig_mog2 = detector._mog2
    detector.reset()
    assert detector._mog2 is orig_mog2

    # Hard reset rebuilds MOG2 background instance
    detector.reset(hard=True)
    assert detector._mog2 is not None
    assert detector._mog2 is not orig_mog2

def test_motion_detector_adaptive_low_light():
    """Verifies that in low-light conditions, adaptive thresholding detects subtle movement."""
    # In dark image (mean intensity 20, below low_light_threshold=50),
    # a subtle intensity change of +15 (from 20 to 35) should trigger under adaptive mode.
    detector_adaptive = MotionDetector(
        threshold=0.01,
        min_contour_area=50,
        adaptive_threshold=True,
        low_light_threshold=50.0
    )
    
    dark_bg = np.ones((100, 100, 3), dtype=np.uint8) * 20
    detector_adaptive.detect(dark_bg)
    
    # Motion with subtle change (+15 intensity delta, 30x30 patch)
    dark_motion = np.ones((100, 100, 3), dtype=np.uint8) * 20
    dark_motion[35:65, 35:65, :] = 35
    
    assert detector_adaptive.detect(dark_motion) is True

def test_motion_detector_empty_frame():
    detector = MotionDetector()
    assert detector.detect(None) is False
    assert detector.detect(np.array([])) is False


def test_motion_detector_mog2_filters_shadow_pixels():
    """MOG2 shadow pixels (value 127) must be excluded when thresholding at 200."""
    from unittest.mock import MagicMock

    detector = MotionDetector(
        threshold=0.01,
        min_contour_area=10,
        subtractor_type="mog2",
        detect_shadows=True,
    )
    mock_mog2 = MagicMock()
    # Mask contains only shadow value 127
    mock_mog2.apply.return_value = np.full((100, 100), 127, dtype=np.uint8)
    detector._mog2 = mock_mog2

    frame = np.full((100, 100, 3), 80, dtype=np.uint8)
    assert detector.detect(frame) is False

    # Mask contains true foreground value 255 -> triggers motion
    mock_fg = np.zeros((100, 100), dtype=np.uint8)
    mock_fg[20:80, 20:80] = 255
    mock_mog2.apply.return_value = mock_fg
    assert detector.detect(frame) is True


def test_motion_detector_consecutive_frame_debounce():
    """min_consecutive_frames=2 suppresses a 1-frame spike and triggers on 2 consecutive frames."""
    detector = MotionDetector(
        threshold=0.01,
        min_contour_area=10,
        alpha=0.01,
        min_consecutive_frames=2,
    )
    bg = np.zeros((100, 100, 3), dtype=np.uint8)
    motion = np.zeros((100, 100, 3), dtype=np.uint8)
    motion[25:75, 25:75, :] = 255

    detector.detect(bg)
    # Single spike -> suppressed
    assert detector.detect(motion) is False
    # Back to static -> counter resets
    assert detector.detect(bg) is False
    # Two consecutive motion frames -> 1st False, 2nd True
    assert detector.detect(motion) is False
    assert detector.detect(motion) is True
