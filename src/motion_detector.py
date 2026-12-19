import cv2
import numpy as np
from typing import Optional

class MotionDetector:
    def __init__(self, 
                 threshold: float = 0.005, 
                 min_contour_area: int = 500, 
                 alpha: float = 0.05, 
                 roi: Optional[list[tuple[float, float]]] = None,
                 subtractor_type: str = "diff",
                 adaptive_threshold: bool = True,
                 low_light_threshold: float = 50.0,
                 detect_shadows: bool = True,
                 min_consecutive_frames: int = 1):
        """
        Fast Motion Detector supporting running average frame differencing and adaptive MOG2 subtraction,
        with dynamic sensitivity scaling for low-light conditions, MOG2 shadow filtering, and debounce.
        
        Args:
            threshold: Fraction of frame pixels that must be different to classify as motion (0.0 to 1.0)
            min_contour_area: Minimum area in pixels of a contour to count as moving object
            alpha: Accumulation rate for the running average background model (0.0 to 1.0)
            roi: Optional normalized coordinates [(x1, y1), (x2, y2), ...] representing the bounding box or polygon for motion detection.
            subtractor_type: "diff" (frame differencing with running average) or "mog2" (Gaussian Mixture Model)
            adaptive_threshold: Whether to dynamically scale detection threshold based on ambient luminance.
            low_light_threshold: Luminance threshold (0-255) below which sensitivity is boosted.
            detect_shadows: Enable MOG2 shadow detection and exclude shadow pixels (127) from motion.
            min_consecutive_frames: Number of consecutive frames exceeding threshold required to trigger motion.
        """
        self.threshold = threshold
        self.min_contour_area = min_contour_area
        self.alpha = alpha
        self.roi = roi
        self.subtractor_type = subtractor_type.lower().strip()
        self.adaptive_threshold = adaptive_threshold
        self.low_light_threshold = low_light_threshold
        self.detect_shadows = detect_shadows
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        
        self.background_accumulator: Optional[np.ndarray] = None
        self._mask_cache: Optional[np.ndarray] = None
        self._roi_area: Optional[int] = None
        self._mog2 = None
        self._consecutive_motion_frames: int = 0
        
        if self.subtractor_type == "mog2":
            self._mog2 = cv2.createBackgroundSubtractorMOG2(
                history=300, varThreshold=16, detectShadows=self.detect_shadows
            )

    @classmethod
    def from_config(cls, config, **overrides) -> "MotionDetector":
        """Constructs a MotionDetector using all relevant fields from CameraConfig."""
        params = {
            "threshold": config.motion_threshold,
            "min_contour_area": config.motion_min_contour_area,
            "alpha": config.background_alpha,
            "roi": config.motion_roi,
            "subtractor_type": config.motion_subtractor_type,
            "adaptive_threshold": config.motion_adaptive_threshold,
            "low_light_threshold": config.low_light_threshold,
            "detect_shadows": config.motion_detect_shadows,
            "min_consecutive_frames": config.motion_min_consecutive_frames,
        }
        params.update(overrides)
        return cls(**params)

    def reset(self, hard: bool = False):
        """
        Resets the accumulated background model and clears ROI binary mask/area caches.
        For MOG2, preserves the learned background model across routine ACTIVE -> IDLE
        transitions unless hard=True (or the subtractor has not been created yet).
        """
        self.background_accumulator = None
        self._mask_cache = None
        self._roi_area = None
        self._consecutive_motion_frames = 0
        if self.subtractor_type == "mog2" and (hard or self._mog2 is None):
            self._mog2 = cv2.createBackgroundSubtractorMOG2(
                history=300, varThreshold=16, detectShadows=self.detect_shadows
            )

    def detect(self, frame: np.ndarray) -> bool:
        """
        Processes a frame, updates the background model, and checks for significant motion.

        Args:
            frame: Raw BGR image frame (numpy array).

        Returns:
            True if the calculated motion pixel fraction meets or exceeds the threshold, False otherwise.
        """
        if frame is None or frame.size == 0:
            return False

        h, w, _ = frame.shape
        
        # Apply binary mask if ROI is specified
        if self.roi is not None and len(self.roi) >= 2:
            if self._mask_cache is None or self._mask_cache.shape[:2] != (h, w):
                mask = np.zeros((h, w), dtype=np.uint8)
                if len(self.roi) == 2:
                    # Bounding box / rectangle
                    x1 = int(self.roi[0][0] * w)
                    y1 = int(self.roi[0][1] * h)
                    x2 = int(self.roi[1][0] * w)
                    y2 = int(self.roi[1][1] * h)
                    x_min, x_max = sorted([x1, x2])
                    y_min, y_max = sorted([y1, y2])
                    cv2.rectangle(mask, (x_min, y_min), (x_max, y_max), 255, -1)
                else:
                    # Polygon (3 or more vertices)
                    pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in self.roi], dtype=np.int32)
                    cv2.fillPoly(mask, [pts], 255)
                self._mask_cache = mask
                self._roi_area = max(1, np.count_nonzero(mask))

        # Convert to grayscale and blur to remove high frequency noise
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (21, 21), 0)

        # Apply mask on the blurred frame to zero out regions outside ROI
        if self.roi is not None and len(self.roi) >= 2:
            blurred = cv2.bitwise_and(blurred, blurred, mask=self._mask_cache)

        # Compute ambient luminance for adaptive thresholding
        lum = float(np.mean(gray))
        if self.adaptive_threshold and lum < self.low_light_threshold and self.low_light_threshold > 0:
            # In low light conditions, scale diff threshold from 25 down to as low as 12,
            # and scale contour area down proportionally to catch faint movements.
            scale_ratio = max(0.48, lum / self.low_light_threshold)
            bin_thresh_val = max(12, int(25 * scale_ratio))
            eff_min_contour = max(50, int(self.min_contour_area * scale_ratio))
        else:
            bin_thresh_val = 25
            eff_min_contour = self.min_contour_area

        if self.subtractor_type == "mog2":
            if self._mog2 is None:
                self._mog2 = cv2.createBackgroundSubtractorMOG2(
                    history=300, varThreshold=16, detectShadows=self.detect_shadows
                )
            if self.adaptive_threshold and lum < self.low_light_threshold and self.low_light_threshold > 0:
                scale_ratio = max(0.48, lum / self.low_light_threshold)
                self._mog2.setVarThreshold(max(8.0, 16.0 * scale_ratio))
            else:
                self._mog2.setVarThreshold(16.0)
            fg_mask = self._mog2.apply(blurred)
            # Threshold at 200 so MOG2 shadow pixels (127) are filtered out while foreground (255) is kept
            thresh = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)[1]
            dilated = cv2.dilate(thresh, None, iterations=2)
        else:
            # Initialize background model with first frame
            if self.background_accumulator is None:
                self.background_accumulator = blurred.astype("float")
                return False

            # Accumulate the weighted running average background
            cv2.accumulateWeighted(blurred, self.background_accumulator, self.alpha)
            background = cv2.convertScaleAbs(self.background_accumulator)

            # Compute absolute difference between current frame and background
            frame_delta = cv2.absdiff(blurred, background)
            
            # Apply binary thresholding
            thresh = cv2.threshold(frame_delta, bin_thresh_val, 255, cv2.THRESH_BINARY)[1]
            
            # Dilate thresholded image to fill in holes/gaps
            dilated = cv2.dilate(thresh, None, iterations=2)

        # Find contours of moving regions
        contours, _ = cv2.findContours(dilated.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        total_motion_area = 0
        for contour in contours:
            area = cv2.contourArea(contour)
            if area >= eff_min_contour:
                total_motion_area += area

        # Calculate fraction of motion pixels
        if self.roi is not None and len(self.roi) >= 2:
            total_pixels = self._roi_area
        else:
            total_pixels = h * w
            
        motion_fraction = total_motion_area / total_pixels

        raw_motion = bool(motion_fraction >= self.threshold)
        if raw_motion:
            self._consecutive_motion_frames += 1
        else:
            self._consecutive_motion_frames = 0
        return self._consecutive_motion_frames >= self.min_consecutive_frames
