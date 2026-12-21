import os
import cv2
import uuid
import math
import logging
import numpy as np
from datetime import datetime
from typing import Optional, Tuple, Dict, List, Any, Set
from src.types import CrossingEvent
from ultralytics import YOLO

logger = logging.getLogger(__name__)


class _NumpyTensorProxy:
    """Minimal proxy matching Ultralytics tensor `.cpu().numpy()` interface for translated boxes."""

    def __init__(self, array: np.ndarray):
        self._array = array

    def cpu(self):
        return self

    def numpy(self) -> np.ndarray:
        return self._array


class _TranslatedBoxes:
    """Wraps translated full-frame boxes when YOLO inference runs on a cropped detection_roi."""

    def __init__(
        self,
        xyxy: np.ndarray,
        ids: Optional[np.ndarray],
        conf: np.ndarray,
    ):
        self.xyxy = _NumpyTensorProxy(xyxy)
        self.id = _NumpyTensorProxy(ids) if ids is not None else None
        self.conf = _NumpyTensorProxy(conf)


def suppress_contained_boxes(
    xyxy: Any,
    confidences: Any,
    containment_threshold: float = 0.75,
    conf_margin: float = 0.15,
) -> List[int]:
    """
    Greedy Intersection-over-Min-Area (IoM) containment suppression on [x1, y1, x2, y2] boxes.

    For any pair with iom = intersection_area / min(area_a, area_b) >= containment_threshold:
    - Prefer the higher-confidence box;
    - If confidences are within `conf_margin` (default 0.15), prefer the larger-area box so a
      narrow partial-body slice never replaces the enclosing full torso.

    Returns surviving original indices in ascending order.
    Thresholds <= 0.0 or >= 1.0 disable suppression.
    """
    boxes = np.asarray(xyxy, dtype=np.float64)
    confs = np.asarray(confidences, dtype=np.float64)
    if boxes.size == 0 or boxes.ndim != 2 or len(boxes) == 0:
        return []
    n = len(boxes)
    if len(confs) != n:
        raise ValueError("xyxy and confidences must have the same length")
    if n <= 1 or containment_threshold <= 0.0 or containment_threshold >= 1.0:
        return list(range(n))

    widths = np.maximum(0.0, boxes[:, 2] - boxes[:, 0])
    heights = np.maximum(0.0, boxes[:, 3] - boxes[:, 1])
    areas = widths * heights
    order = sorted(range(n), key=lambda idx: (-float(confs[idx]), -float(areas[idx]), idx))

    def _box_iom(i: int, j: int) -> float:
        min_area = min(float(areas[i]), float(areas[j]))
        if not (math.isfinite(min_area) and min_area > 0.0):
            return 0.0
        ix1 = max(float(boxes[i, 0]), float(boxes[j, 0]))
        iy1 = max(float(boxes[i, 1]), float(boxes[j, 1]))
        ix2 = min(float(boxes[i, 2]), float(boxes[j, 2]))
        iy2 = min(float(boxes[i, 3]), float(boxes[j, 3]))
        inter_w = ix2 - ix1
        inter_h = iy2 - iy1
        if inter_w <= 0.0 or inter_h <= 0.0:
            return 0.0
        inter_area = inter_w * inter_h
        if not math.isfinite(inter_area):
            return 0.0
        return inter_area / min_area

    suppressed = [False] * n
    margin_tol = conf_margin + 1e-6

    for pos_a in range(n):
        i = order[pos_a]
        if suppressed[i]:
            continue

        # Check if any later unsuppressed box within conf_margin has strictly larger area and high IoM
        for pos_b in range(pos_a + 1, n):
            j = order[pos_b]
            if suppressed[j]:
                continue
            if (float(confs[i]) - float(confs[j])) > margin_tol:
                break
            if float(areas[j]) > float(areas[i]) and _box_iom(i, j) >= containment_threshold:
                suppressed[i] = True
                break
        if suppressed[i]:
            continue

        # Box i survives; suppress all later unsuppressed boxes with IoM >= containment_threshold
        for pos_b in range(pos_a + 1, n):
            j = order[pos_b]
            if suppressed[j]:
                continue
            if _box_iom(i, j) >= containment_threshold:
                suppressed[j] = True

    return [idx for idx in range(n) if not suppressed[idx]]


class ObjectTracker:
    # Class-level attribute to support mocking/autospecing
    session_id: Optional[str] = None

    # Default thresholds for moving vs. stationary/stale active track detection
    MOTION_REF_DRIFT_PX: float = 8.0
    DEFAULT_MAX_STALE_FRAMES: int = 5
    DEFAULT_MIN_ORIGIN_DISPLACEMENT_PX: float = 12.0
    DEFAULT_STATIONARY_GRACE_FRAMES: int = 30
    DEFAULT_MAX_IMMOBILE_FRAMES: int = 150

    def __init__(
        self,
        model_name: str = "yolov8n.pt",
        tripwire_line: Optional[List[Tuple[float, float]]] = None,
        snapshot_dir: str = "snapshots",
        dead_zone_width: float = 0.0,
        tripwire_strict_segment: bool = False,
        conf: float = 0.25,
        track_buffer: int = 30,
        yolo_imgsz: int = 640,
        yolo_device: Optional[str] = None,
        tracker_point: str = "centroid",
        track_stitching: bool = False,
        track_stitching_max_frames: int = 30,
        track_stitching_max_dist: float = 120.0,
        track_high_thresh: Optional[float] = None,
        track_low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None,
        track_match_thresh: float = 0.8,
        detection_roi: Optional[List[float]] = None,
        tracking_roi: Optional[List[Tuple[float, float]]] = None,
        min_person_height_frac: float = 0.0,
        detection_containment_threshold: float = 0.75,
        min_track_frames: int = 1,
        crossing_cooldown_frames: int = 0,
        crossing_mode: str = "dual_zone",
        approach_zone: Optional[List[Tuple[float, float]]] = None,
        doorway_zone: Optional[List[Tuple[float, float]]] = None,
        porch_visit_enabled: bool = True,
        doorway_vanish_frames: int = 20,
        doorway_emergence_enabled: bool = True,
        near_miss_min_frames: int = 8,
    ):
        """
        Object Tracker utilizing YOLO and BoT-SORT with:
        - Optional detection_roi cropping before inference (coordinate-mapped back to full frame)
        - Configurable & synced BoT-SORT thresholds
        - Velocity-extrapolated optimal bipartite track stitching (via lap)
        - Dual-Zone Tripwire OR Doorway Corridor State Machine (with PORCH_VISIT,
          dark-recess vanish ENTER recovery, and doorway emergence LEAVE recovery)
        - Best-frame snapshot caching and near-miss track reporting
        """
        # Disable Ultralytics telemetry and sync settings safely (ignore removed keys)
        try:
            from ultralytics import settings
            desired_settings = {
                "sync": False,
                "clearml": False,
                "comet": False,
                "dvc": False,
                "mlflow": False,
                "neptune": False,
                "raytune": False,
                "tensorboard": False,
                "wandb": False,
            }
            valid_keys = set(settings.keys())
            filtered_settings = {k: v for k, v in desired_settings.items() if k in valid_keys}
            if filtered_settings:
                settings.update(filtered_settings)
        except Exception as e:
            logger.warning(f"Could not disable YOLO telemetry/sync settings: {e}")

        # Load YOLO model
        self.model = YOLO(model_name)
        self._register_containment_callback()

        # Unique session ID for this instantiation
        self.session_id = str(uuid.uuid4())

        # Normalized tripwire line segment, e.g. [(0.2, 0.5), (0.8, 0.5)]
        self.tripwire_line = tripwire_line or [(0.2, 0.5), (0.8, 0.5)]
        self.snapshot_dir = snapshot_dir
        self.dead_zone_width = dead_zone_width
        self.tripwire_strict_segment = tripwire_strict_segment
        self.conf = conf
        self.track_buffer = track_buffer
        self.yolo_imgsz = yolo_imgsz
        self.yolo_device = yolo_device
        self.tracker_point = tracker_point.lower().strip()
        self.track_stitching = track_stitching
        self.track_stitching_max_frames = track_stitching_max_frames
        self.track_stitching_max_dist = track_stitching_max_dist
        self.track_high_thresh = track_high_thresh
        self.track_low_thresh = track_low_thresh
        self.new_track_thresh = new_track_thresh
        self.track_match_thresh = track_match_thresh
        self.detection_roi = detection_roi
        self.tracking_roi = tracking_roi
        self.min_person_height_frac = min_person_height_frac
        self.detection_containment_threshold = float(detection_containment_threshold)
        self.min_track_frames = max(1, int(min_track_frames))
        self.crossing_cooldown_frames = max(0, int(crossing_cooldown_frames))
        self.crossing_mode = crossing_mode.lower().strip()
        self.approach_zone = approach_zone
        self.doorway_zone = doorway_zone
        self.porch_visit_enabled = porch_visit_enabled
        self.doorway_vanish_frames = max(1, int(doorway_vanish_frames))
        self.doorway_emergence_enabled = doorway_emergence_enabled
        self.near_miss_min_frames = max(1, int(near_miss_min_frames))
        os.makedirs(self.snapshot_dir, exist_ok=True)

        # Generate a custom tracker config synced with detection confidence
        self._tracker_config_path = self._create_tracker_config(
            track_buffer,
            self.snapshot_dir,
            conf=self.conf,
            track_high_thresh=self.track_high_thresh,
            track_low_thresh=self.track_low_thresh,
            new_track_thresh=self.new_track_thresh,
            match_thresh=self.track_match_thresh,
        )
        logger.info(
            f"ObjectTracker initialized: mode={self.crossing_mode}, conf={self.conf}, "
            f"track_buffer={track_buffer}, dead_zone_width={dead_zone_width}, "
            f"anchor={self.tracker_point}, stitching={self.track_stitching}, "
            f"detection_roi={self.detection_roi}, containment_thresh={self.detection_containment_threshold}, "
            f"porch_visit={self.porch_visit_enabled}"
        )

        # Track history: mapping of tracker_id -> list of anchor points (x, y)
        self.track_histories: Dict[int, List[Tuple[float, float]]] = {}
        # Track bbox height history for stitching scale check
        self.track_heights: Dict[int, float] = {}
        # Track confirmed side state: mapping of tracker_id -> last known confirmed side (+1 or -1 or 0)
        self.track_confirmed_sides: Dict[int, int] = {}
        # Track zone history: mapping of tracker_id -> list of zones visited (-1, 0, 1)
        self.track_zone_history: Dict[int, List[int]] = {}
        # Track events triggered per track (used for diagnostics & near-miss check)
        self.track_events_triggered: Dict[int, Set[str]] = {}
        # Frame index of last emitted event per track (enables cooldown-based re-crossing)
        self.track_last_event_frame: Dict[int, int] = {}
        # Track last seen frame count to implement TTL buffer
        self.track_last_seen: Dict[int, int] = {}
        # Per-track lifecycle metadata for doorway_corridor & near-miss reporting
        self.track_meta: Dict[int, Dict[str, Any]] = {}
        # Best-confidence crop cache: tracker_id -> (conf, bbox, crop_bgr)
        self.track_best_snapshots: Dict[int, Tuple[float, Tuple[int, int, int, int], np.ndarray]] = {}
        # Internal frame counter
        self.frame_count: int = 0
        # Expose latest processed bounding boxes for visualization
        self.latest_boxes = None
        # Recent lost tracks buffer for spatial-temporal stitching
        self._recent_lost_tracks: List[Dict[str, Any]] = []
        # Tracks that expired without firing any crossing event (for near-miss recording)
        self.latest_near_misses: List[Dict[str, Any]] = []
        # Last known frame dimensions (used by flush_pending_tracks)
        self._last_frame_shape: Tuple[int, int] = (480, 852)

    @classmethod
    def from_config(cls, config, **overrides) -> "ObjectTracker":
        """Constructs an ObjectTracker forwarding every relevant CameraConfig field."""
        params = {
            "model_name": config.model_name,
            "tripwire_line": config.tripwire_line,
            "snapshot_dir": config.snapshot_dir,
            "dead_zone_width": config.tripwire_dead_zone_width,
            "tripwire_strict_segment": config.tripwire_strict_segment,
            "conf": config.tracker_confidence,
            "track_buffer": config.track_buffer,
            "yolo_imgsz": config.yolo_imgsz,
            "yolo_device": config.yolo_device,
            "tracker_point": config.tracker_point,
            "track_stitching": config.track_stitching,
            "track_stitching_max_frames": config.track_stitching_max_frames,
            "track_stitching_max_dist": config.track_stitching_max_dist,
            "track_high_thresh": config.track_high_thresh,
            "track_low_thresh": config.track_low_thresh,
            "new_track_thresh": config.new_track_thresh,
            "track_match_thresh": config.track_match_thresh,
            "detection_roi": config.detection_roi,
            "tracking_roi": config.tracking_roi,
            "min_person_height_frac": config.min_person_height_frac,
            "detection_containment_threshold": config.detection_containment_threshold,
            "min_track_frames": config.min_track_frames,
            "crossing_cooldown_frames": config.crossing_cooldown_frames,
            "crossing_mode": config.crossing_mode,
            "approach_zone": config.approach_zone,
            "doorway_zone": config.doorway_zone,
            "porch_visit_enabled": config.porch_visit_enabled,
            "doorway_vanish_frames": config.doorway_vanish_frames,
            "doorway_emergence_enabled": config.doorway_emergence_enabled,
            "near_miss_min_frames": config.near_miss_min_frames,
        }
        params.update(overrides)
        return cls(**params)

    def _register_containment_callback(self) -> None:
        """
        Registers the pre-tracker IoM containment filter callback on the YOLO model
        before Ultralytics' BoT-SORT tracker callback so duplicate nested person boxes
        are suppressed before tracker assignment.
        """
        callbacks = getattr(self.model, "callbacks", None)
        if isinstance(callbacks, dict) and "on_predict_postprocess_end" in callbacks:
            cb_list = callbacks["on_predict_postprocess_end"]
            if self._suppress_contained_detections_callback in cb_list:
                return
            tracker_cb_idx = next(
                (
                    idx
                    for idx, cb in enumerate(cb_list)
                    if getattr(getattr(cb, "func", cb), "__module__", "").startswith("ultralytics.trackers")
                ),
                None,
            )
            if tracker_cb_idx is not None:
                cb_list.insert(tracker_cb_idx, self._suppress_contained_detections_callback)
            else:
                cb_list.append(self._suppress_contained_detections_callback)
        elif hasattr(self.model, "add_callback") and callable(self.model.add_callback):
            self.model.add_callback("on_predict_postprocess_end", self._suppress_contained_detections_callback)

    def _suppress_contained_detections_callback(self, predictor: Any) -> None:
        """Ultralytics on_predict_postprocess_end hook that suppresses nested person boxes before tracking."""
        threshold = self.detection_containment_threshold
        if threshold <= 0.0 or threshold >= 1.0:
            return
        results = getattr(predictor, "results", None)
        if not results:
            return

        for i, result in enumerate(results):
            boxes = getattr(result, "boxes", None)
            if boxes is None or len(boxes) <= 1:
                continue
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            n = len(xyxy)
            if n <= 1:
                continue

            cls_attr = getattr(boxes, "cls", None)
            if cls_attr is not None:
                classes = cls_attr.cpu().numpy().astype(int)
                person_indices = [idx for idx in range(n) if classes[idx] == 0]
                if len(person_indices) <= 1:
                    continue
                kept_rel = suppress_contained_boxes(
                    xyxy[person_indices],
                    confs[person_indices],
                    containment_threshold=threshold,
                )
                if len(kept_rel) == len(person_indices):
                    continue
                kept_person_set = {person_indices[rel] for rel in kept_rel}
                keep_indices = [idx for idx in range(n) if classes[idx] != 0 or idx in kept_person_set]
                suppressed_count = len(person_indices) - len(kept_rel)
            else:
                keep_indices = suppress_contained_boxes(
                    xyxy,
                    confs,
                    containment_threshold=threshold,
                )
                if len(keep_indices) == n:
                    continue
                suppressed_count = n - len(keep_indices)

            logger.debug(
                f"IoM containment filter suppressed {suppressed_count} nested person box(es) "
                f"(threshold={threshold:.2f})"
            )
            results[i] = result[keep_indices]

    @staticmethod
    def _create_tracker_config(
        track_buffer: int,
        snapshot_dir: str,
        conf: float = 0.25,
        track_high_thresh: Optional[float] = None,
        track_low_thresh: Optional[float] = None,
        new_track_thresh: Optional[float] = None,
        match_thresh: float = 0.8,
    ) -> str:
        """Creates a custom BoT-SORT tracker config YAML synced with the configured thresholds."""
        eff_low = track_low_thresh if track_low_thresh is not None else min(0.10, max(0.01, conf))
        eff_high = track_high_thresh if track_high_thresh is not None else max(conf, 0.20)
        eff_new = new_track_thresh if new_track_thresh is not None else max(conf, 0.20)
        config_content = f"""# Custom BoT-SORT tracker config (auto-generated by ObjectTracker)
tracker_type: botsort
track_high_thresh: {eff_high:.3f}
track_low_thresh: {eff_low:.3f}
new_track_thresh: {eff_new:.3f}
track_buffer: {track_buffer}
match_thresh: {match_thresh:.3f}
fuse_score: true
gmc_method: none
proximity_thresh: 0.5
appearance_thresh: 0.8
with_reid: false
"""
        config_path = os.path.join(snapshot_dir, "tracker_config.yaml")
        with open(config_path, "w") as f:
            f.write(config_content)
        logger.debug(f"Custom tracker config written to: {config_path}")
        return config_path

    def _get_point_side(self, A: Tuple[float, float], B: Tuple[float, float], P: Tuple[float, float]) -> int:
        """
        Determines which side of the directed line segment AB point P is on.
        Returns:
            +1: Left/Clockwise side (designated "inside")
            -1: Right/Counterclockwise side (designated "outside")
            0: Collinear
        """
        val = (B[0] - A[0]) * (P[1] - A[1]) - (B[1] - A[1]) * (P[0] - A[0])
        if abs(val) < 1e-9:
            return 0
        return 1 if val > 0 else -1

    def _get_signed_distance(
        self,
        A: Tuple[float, float],
        B: Tuple[float, float],
        P: Tuple[float, float],
    ) -> float:
        """
        Returns the signed perpendicular distance from point P to the directed line AB.
        Positive = left/inside side (+1), Negative = right/outside side (-1).
        """
        dx = B[0] - A[0]
        dy = B[1] - A[1]
        line_len = math.sqrt(dx * dx + dy * dy)
        if line_len < 1e-9:
            return 0.0
        return (dx * (P[1] - A[1]) - dy * (P[0] - A[0])) / line_len

    def _is_point_in_segment_bounds(
        self,
        A: Tuple[float, float],
        B: Tuple[float, float],
        P: Tuple[float, float],
    ) -> bool:
        """Checks if the projection of point P onto line AB falls within segment AB (±10% margin)."""
        dot_product = (P[0] - A[0]) * (B[0] - A[0]) + (P[1] - A[1]) * (B[1] - A[1])
        segment_len_sq = (B[0] - A[0]) ** 2 + (B[1] - A[1]) ** 2
        if segment_len_sq < 1e-9:
            return False
        t = dot_product / segment_len_sq
        return -0.1 <= t <= 1.1

    @staticmethod
    def _point_in_polygon(
        poly_norm: List[Tuple[float, float]],
        pt: Tuple[float, float],
        w: int,
        h: int,
    ) -> bool:
        pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in poly_norm], dtype=np.int32)
        return cv2.pointPolygonTest(pts, (float(pt[0]), float(pt[1])), False) >= 0

    def _compute_anchor(self, x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float]:
        cx = float((x1 + x2) / 2.0)
        if self.tracker_point == "bottom_center":
            return (cx, float(y2))
        if self.tracker_point == "upper_torso":
            return (cx, float(y1 + 0.35 * (y2 - y1)))
        return (cx, float((y1 + y2) / 2.0))

    def _classify_zone(
        self,
        A: Tuple[float, float],
        B: Tuple[float, float],
        curr_point: Tuple[float, float],
        dead_zone_half_px: float,
        w: int,
        h: int,
    ) -> Tuple[int, float]:
        signed_dist = self._get_signed_distance(A, B, curr_point)
        if (
            self.crossing_mode == "doorway_corridor"
            and self.approach_zone
            and len(self.approach_zone) >= 3
            and self.doorway_zone
            and len(self.doorway_zone) >= 3
        ):
            if self._point_in_polygon(self.doorway_zone, curr_point, w, h):
                return 1, signed_dist
            if self._point_in_polygon(self.approach_zone, curr_point, w, h):
                return -1, signed_dist
            return 0, signed_dist

        if signed_dist > dead_zone_half_px:
            return 1, signed_dist
        if signed_dist < -dead_zone_half_px:
            return -1, signed_dist
        return 0, signed_dist

    @staticmethod
    def _estimate_velocity(history: List[Tuple[float, float]]) -> Tuple[float, float]:
        if len(history) < 2:
            return (0.0, 0.0)
        window = history[-5:]
        dt = float(len(window) - 1)
        return ((window[-1][0] - window[0][0]) / dt, (window[-1][1] - window[0][1]) / dt)

    def _get_detection_crop_bounds(self, w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
        if not self.detection_roi or len(self.detection_roi) != 4:
            return None
        rx1, ry1, rx2, ry2 = self.detection_roi
        cx1 = max(0, min(w - 1, int(round(rx1 * w))))
        cy1 = max(0, min(h - 1, int(round(ry1 * h))))
        cx2 = max(cx1 + 1, min(w, int(round(rx2 * w))))
        cy2 = max(cy1 + 1, min(h, int(round(ry2 * h))))
        return (cx1, cy1, cx2, cy2)

    def save_crop(
        self,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
        tracker_id: int,
        event_type: str,
    ) -> Optional[str]:
        """Saves a high-resolution crop of the person bounding box."""
        try:
            h, w, _ = frame.shape
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return None

            return self._write_crop_image(crop, tracker_id, event_type)
        except Exception:
            return None

    def _write_crop_image(self, crop: np.ndarray, tracker_id: int, event_type: str) -> Optional[str]:
        try:
            if crop is None or crop.size == 0:
                return None
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename = f"{event_type.lower()}_id{tracker_id}_{timestamp}.jpg"
            filepath = os.path.join(self.snapshot_dir, filename)
            cv2.imwrite(filepath, crop)
            return filepath
        except Exception:
            return None

    def _update_best_snapshot(
        self,
        tracker_id: int,
        conf: float,
        frame: np.ndarray,
        bbox: Tuple[int, int, int, int],
    ):
        prev = self.track_best_snapshots.get(tracker_id)
        if prev is not None and conf <= prev[0]:
            return
        try:
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            crop = frame[y1:y2, x1:x2]
            if crop.size > 0:
                self.track_best_snapshots[tracker_id] = (float(conf), (x1, y1, x2, y2), crop.copy())
        except Exception:
            pass

    def _save_best_snapshot_or_crop(
        self,
        tracker_id: int,
        event_type: str,
        frame: Optional[np.ndarray] = None,
        bbox: Optional[Tuple[int, int, int, int]] = None,
        curr_conf: float = 0.0,
    ) -> Optional[str]:
        cached = self.track_best_snapshots.get(tracker_id)
        if cached is not None and (frame is None or bbox is None or cached[0] >= curr_conf):
            return self._write_crop_image(cached[2], tracker_id, event_type)
        if frame is not None and bbox is not None:
            return self.save_crop(frame, bbox, tracker_id, event_type)
        return None

    def _build_stitch_candidates(self, active_tracker_ids: Set[int]) -> List[Dict[str, Any]]:
        """Collects eligible inactive & recently purged tracks for optimal stitching."""
        candidates: List[Dict[str, Any]] = []
        for old_tid in list(self.track_histories.keys()):
            if old_tid in active_tracker_ids or old_tid not in self.track_last_seen:
                continue
            gap = self.frame_count - self.track_last_seen[old_tid]
            if 1 <= gap <= self.track_stitching_max_frames and self.track_histories[old_tid]:
                hist = self.track_histories[old_tid]
                candidates.append({
                    "source": "active",
                    "tracker_id": old_tid,
                    "last_frame": self.track_last_seen[old_tid],
                    "last_point": hist[-1],
                    "velocity": self._estimate_velocity(hist),
                    "height": self.track_heights.get(old_tid, 0.0),
                    "confirmed_side": self.track_confirmed_sides.get(old_tid, 0),
                    "zone_history": list(self.track_zone_history.get(old_tid, [])),
                    "events_triggered": set(self.track_events_triggered.get(old_tid, set())),
                    "last_event_frame": self.track_last_event_frame.get(old_tid),
                    "meta": dict(self.track_meta.get(old_tid, {})),
                })

        for idx, lost in enumerate(self._recent_lost_tracks):
            gap = self.frame_count - lost["last_frame"]
            max_allowed_gap = self.track_buffer + self.track_stitching_max_frames
            if 1 <= gap <= max_allowed_gap:
                entry = dict(lost)
                entry["source"] = "lost"
                entry["lost_idx"] = idx
                candidates.append(entry)

        return candidates

    def _match_new_tracks_to_candidates(
        self,
        new_dets: List[Dict[str, Any]],
        candidates: List[Dict[str, Any]],
    ) -> Dict[int, Dict[str, Any]]:
        """
        Optimal bipartite matching (using lap.lapjv when available, greedy sorted fallback)
        between newly spawned tracks and candidate lost tracks using velocity extrapolation
        and bounding-box height similarity.
        """
        if not new_dets or not candidates:
            return {}

        big_cost = 1e6
        n_new = len(new_dets)
        n_cand = len(candidates)
        cost_matrix = np.full((n_new, n_cand), big_cost, dtype=np.float64)

        for i, det in enumerate(new_dets):
            curr_pt = det["point"]
            curr_h = det["height"]
            for j, cand in enumerate(candidates):
                gap = self.frame_count - cand["last_frame"]
                vx, vy = cand.get("velocity", (0.0, 0.0))
                extrap_steps = min(max(0, gap), 10)
                pred_pt = (
                    cand["last_point"][0] + vx * extrap_steps,
                    cand["last_point"][1] + vy * extrap_steps,
                )
                dist_pred = math.dist(curr_pt, pred_pt)
                dist_raw = math.dist(curr_pt, cand["last_point"])
                dist = min(dist_pred, dist_raw)
                if dist > self.track_stitching_max_dist:
                    continue

                cand_h = cand.get("height", 0.0)
                scale_penalty = 0.0
                if cand_h > 1.0 and curr_h > 1.0:
                    ratio = curr_h / cand_h
                    if ratio > 2.2 or ratio < 0.45:
                        continue
                    scale_penalty = abs(math.log(ratio)) * 30.0

                cost_matrix[i, j] = dist + gap * 1.5 + scale_penalty

        matches: Dict[int, Dict[str, Any]] = {}
        try:
            import lap
            _, x_to_y, _ = lap.lapjv(cost_matrix, extend_cost=True, cost_limit=self.track_stitching_max_dist * 1.5)
            for i, j in enumerate(x_to_y):
                if j >= 0 and cost_matrix[i, j] < big_cost * 0.5:
                    matches[new_dets[i]["tracker_id"]] = candidates[j]
        except Exception:
            used_cands = set()
            pairs = []
            for i in range(n_new):
                for j in range(n_cand):
                    if cost_matrix[i, j] < big_cost * 0.5:
                        pairs.append((cost_matrix[i, j], i, j))
            pairs.sort(key=lambda t: t[0])
            used_new = set()
            for _, i, j in pairs:
                if i not in used_new and j not in used_cands:
                    used_new.add(i)
                    used_cands.add(j)
                    matches[new_dets[i]["tracker_id"]] = candidates[j]

        return matches

    def _consume_stitched_candidate(self, cand: Dict[str, Any]):
        if cand["source"] == "active":
            old_tid = cand["tracker_id"]
            self.track_histories.pop(old_tid, None)
            self.track_heights.pop(old_tid, None)
            self.track_confirmed_sides.pop(old_tid, None)
            self.track_zone_history.pop(old_tid, None)
            self.track_events_triggered.pop(old_tid, None)
            self.track_last_event_frame.pop(old_tid, None)
            self.track_last_seen.pop(old_tid, None)
            self.track_meta.pop(old_tid, None)
            self.track_best_snapshots.pop(old_tid, None)
        else:
            tid_to_remove = cand["tracker_id"]
            self._recent_lost_tracks = [
                t for t in self._recent_lost_tracks if t["tracker_id"] != tid_to_remove
            ]

    def _can_emit_event(self, tracker_id: int) -> bool:
        if self.crossing_cooldown_frames <= 0:
            return True
        last_f = self.track_last_event_frame.get(tracker_id)
        if last_f is None:
            return True
        return (self.frame_count - last_f) >= self.crossing_cooldown_frames

    def _should_infer_edge_vanish_enter(
        self,
        meta: Dict[str, Any],
        dead_zone_half_px: float,
        w: int,
    ) -> bool:
        """
        Determines whether an expiring track that originated in APPROACH should be
        inferred as an ENTER because it vanished right at the doorway/dark-recess edge.
        """
        if meta.get("origin_zone") != -1:
            return False
        if meta.get("frames_seen", 0) < max(3, self.min_track_frames):
            return False
        if meta.get("emitted_enter") or meta.get("pending_enter"):
            return False
        first_dist = meta.get("first_signed_dist", 0.0)
        last_dist = meta.get("last_signed_dist", -1e9)
        max_dist = meta.get("max_signed_dist", -1e9)
        # Moved significantly toward the INSIDE (+1) side and ended near or inside the threshold
        min_progress_px = max(12.0, 0.04 * w)
        progress = max_dist - first_dist
        near_edge = (last_dist >= -max(dead_zone_half_px * 1.5, 25.0)) or (max_dist >= -dead_zone_half_px)
        moving_inward = (max_dist - last_dist) <= max(25.0, 0.04 * w)
        return progress >= min_progress_px and near_edge and moving_inward

    @staticmethod
    def _resample_trajectory(traj: List[List[float]], max_points: int = 50) -> List[List[float]]:
        """Uniformly resamples a trajectory down to max_points while preserving exact start and end."""
        n = len(traj)
        if n <= max_points or max_points < 2:
            return [[float(p[0]), float(p[1])] for p in traj]
        indices = [round(i * (n - 1) / (max_points - 1)) for i in range(max_points)]
        return [[float(traj[idx][0]), float(traj[idx][1])] for idx in indices]

    @classmethod
    def _append_meta_trajectory(cls, meta: Dict[str, Any], pt: Tuple[float, float], max_raw_points: int = 1000) -> None:
        traj = meta.setdefault("trajectory", [])
        traj.append([float(pt[0]), float(pt[1])])
        if len(traj) > max_raw_points:
            meta["trajectory"] = cls._resample_trajectory(traj, max_points=max_raw_points // 2)

    def _build_event_trajectory_fields(
        self,
        tid: int,
        w: int,
        h: int,
        fallback_point: Optional[Tuple[float, float]] = None,
    ) -> Dict[str, Any]:
        meta = self.track_meta.get(tid, {})
        raw_traj = meta.get("trajectory")
        if isinstance(raw_traj, list) and raw_traj:
            traj = self._resample_trajectory(raw_traj, max_points=50)
        else:
            hist = self.track_histories.get(tid, [])
            traj = [[float(p[0]), float(p[1])] for p in hist]
            if fallback_point is not None:
                fp_list = [float(fallback_point[0]), float(fallback_point[1])]
                if not traj or traj[-1] != fp_list:
                    traj.append(fp_list)
            traj = self._resample_trajectory(traj, max_points=50)
        first_pt = meta.get("first_point")
        first_list = [float(first_pt[0]), float(first_pt[1])] if first_pt is not None else (list(traj[0]) if traj else None)
        last_list = list(traj[-1]) if traj else (
            [float(fallback_point[0]), float(fallback_point[1])] if fallback_point is not None else None
        )
        return {
            "frame_width": int(w),
            "frame_height": int(h),
            "first_point": first_list,
            "last_point": last_list,
            "trajectory": traj if traj else None,
        }

    def _classify_near_miss_reason(
        self,
        meta: Dict[str, Any],
        last_side: int,
        zone_history: List[int],
    ) -> str:
        """Maps an expired unmatched track's metadata to a standardized rejection reason."""
        if meta.get("cooldown_suppressed"):
            return "cooldown_suppressed"
        if meta.get("too_few_frames_suppressed") or meta.get("frames_seen", 0) < self.min_track_frames:
            return "too_few_frames"
        high_thresh = self.track_high_thresh if self.track_high_thresh is not None else max(self.conf, 0.20)
        if meta.get("max_conf", 0.0) < high_thresh:
            return "low_confidence"
        origin = meta.get("origin_zone", last_side)
        if self.crossing_mode == "doorway_corridor":
            if origin == -1 and 1 not in zone_history:
                return "never_reached_doorway"
            if origin == 1 and -1 not in zone_history:
                return "never_reached_approach"
            if last_side == 0:
                return "timeout_in_threshold"
            if origin == last_side:
                return "exited_same_side"
        else:
            if last_side == 0:
                return "timeout_in_threshold"
            if origin == last_side:
                return "exited_same_side"
        return "unknown"

    def _finalize_expired_corridor_track(
        self,
        tid: int,
        dead_zone_half_px: float,
        w: int,
    ) -> Optional[CrossingEvent]:
        """Handles doorway_corridor pending_enter / edge_vanish confirmation on track expiry."""
        meta = self.track_meta.get(tid, {})
        h = self._last_frame_shape[0]
        if meta.get("pending_enter") and not meta.get("emitted_enter"):
            meta["pending_enter"] = False
            meta["emitted_enter"] = True
            self.track_events_triggered.setdefault(tid, set()).add("ENTER")
            snap_path = self._save_best_snapshot_or_crop(tid, "ENTER")
            best_conf = self.track_best_snapshots[tid][0] if tid in self.track_best_snapshots else meta.get("max_conf", 0.0)
            traj_fields = self._build_event_trajectory_fields(tid, w, h)
            logger.info(
                f"Tracker {tid} confirmed ENTER (reason=doorway_vanish, frames={meta.get('frames_seen', 0)}, conf={best_conf:.2f})"
            )
            return CrossingEvent(
                event_type="ENTER",
                tracker_id=int(tid),
                confidence=float(best_conf),
                snapshot_path=snap_path,
                reason="doorway_vanish",
                **traj_fields,
            )

        if self._should_infer_edge_vanish_enter(meta, dead_zone_half_px, w):
            meta["emitted_enter"] = True
            self.track_events_triggered.setdefault(tid, set()).add("ENTER")
            snap_path = self._save_best_snapshot_or_crop(tid, "ENTER")
            best_conf = self.track_best_snapshots[tid][0] if tid in self.track_best_snapshots else meta.get("max_conf", 0.0)
            traj_fields = self._build_event_trajectory_fields(tid, w, h)
            logger.info(
                f"Tracker {tid} confirmed ENTER (reason=edge_vanish, frames={meta.get('frames_seen', 0)}, conf={best_conf:.2f})"
            )
            return CrossingEvent(
                event_type="ENTER",
                tracker_id=int(tid),
                confidence=float(best_conf),
                snapshot_path=snap_path,
                reason="edge_vanish",
                **traj_fields,
            )

        return None

    def flush_pending_tracks(self) -> List[CrossingEvent]:
        """
        Flushes any pending doorway_corridor tracks (e.g., at the end of an offline clip).
        Returns any ENTER events confirmed by pending doorway/edge vanish.
        """
        events: List[CrossingEvent] = []
        if self.crossing_mode != "doorway_corridor":
            return events
        h, w = self._last_frame_shape
        dead_zone_half_px = (self.dead_zone_width * h) / 2.0
        for tid in list(self.track_histories.keys()):
            ev = self._finalize_expired_corridor_track(tid, dead_zone_half_px, w)
            if ev is not None:
                events.append(ev)
        return events

    def get_moving_active_track_count(
        self,
        max_stale_frames: int = DEFAULT_MAX_STALE_FRAMES,
        min_origin_displacement_px: float = DEFAULT_MIN_ORIGIN_DISPLACEMENT_PX,
        stationary_grace_frames: int = DEFAULT_STATIONARY_GRACE_FRAMES,
        max_immobile_frames: int = DEFAULT_MAX_IMMOBILE_FRAMES,
    ) -> int:
        """
        Counts active tracks that represent genuine recent movement (or a pending doorway ENTER),
        excluding stale tracks lingering in track_buffer and stationary background false positives.
        Safe to call from API/SSE worker threads concurrently with process_frame().
        """
        count = 0
        for tid in list(self.track_histories.keys()):
            meta = self.track_meta.get(tid)
            last_seen = self.track_last_seen.get(tid)
            if meta is None or last_seen is None:
                continue
            frames_since_seen = self.frame_count - last_seen
            last_move = meta.get("last_move_frame", self.frame_count)
            if meta.get("pending_enter"):
                # Exempt absent pending_enter tracks from max_stale_frames while waiting on doorway_vanish_frames,
                # but still apply max_immobile_frames if a pending_enter track remains visibly frozen in DOORWAY.
                if frames_since_seen > 0:
                    if frames_since_seen <= self.doorway_vanish_frames:
                        count += 1
                    continue
                if (self.frame_count - last_move) >= max_immobile_frames:
                    continue
                count += 1
                continue
            if frames_since_seen > max_stale_frames:
                continue
            frames_seen = meta.get("frames_seen", 0)
            max_disp = float(meta.get("max_displacement", 0.0))
            if frames_seen >= stationary_grace_frames and max_disp < min_origin_displacement_px:
                continue
            if (self.frame_count - last_move) >= max_immobile_frames:
                continue
            count += 1
        return count

    def has_moving_active_tracks(
        self,
        max_stale_frames: int = DEFAULT_MAX_STALE_FRAMES,
        min_origin_displacement_px: float = DEFAULT_MIN_ORIGIN_DISPLACEMENT_PX,
        stationary_grace_frames: int = DEFAULT_STATIONARY_GRACE_FRAMES,
        max_immobile_frames: int = DEFAULT_MAX_IMMOBILE_FRAMES,
    ) -> bool:
        return self.get_moving_active_track_count(
            max_stale_frames=max_stale_frames,
            min_origin_displacement_px=min_origin_displacement_px,
            stationary_grace_frames=stationary_grace_frames,
            max_immobile_frames=max_immobile_frames,
        ) > 0

    def process_frame(self, frame: np.ndarray) -> List[CrossingEvent]:
        """
        Runs object tracking on the frame using Dual-Zone or Doorway Corridor state machine,
        optional detection_roi cropping, configurable anchor point, and velocity-predicted stitching.
        """
        self.frame_count += 1
        self.latest_boxes = None
        self.latest_near_misses = []
        h, w, _ = frame.shape
        self._last_frame_shape = (h, w)

        dead_zone_half_px = (self.dead_zone_width * h) / 2.0

        tx1, ty1 = int(self.tripwire_line[0][0] * w), int(self.tripwire_line[0][1] * h)
        tx2, ty2 = int(self.tripwire_line[1][0] * w), int(self.tripwire_line[1][1] * h)
        A = (float(tx1), float(ty1))
        B = (float(tx2), float(ty2))

        crop_bounds = self._get_detection_crop_bounds(w, h)
        if crop_bounds is not None:
            cx1, cy1, cx2, cy2 = crop_bounds
            inference_frame = frame[cy1:cy2, cx1:cx2]
            ox, oy = float(cx1), float(cy1)
        else:
            inference_frame = frame
            ox, oy = 0.0, 0.0

        # Run tracking. Classes=0 is 'person'.
        results = self.model.track(
            inference_frame,
            persist=True,
            classes=[0],
            verbose=False,
            conf=self.conf,
            tracker=self._tracker_config_path,
            imgsz=self.yolo_imgsz,
            device=self.yolo_device,
        )

        events: List[CrossingEvent] = []
        active_tracker_ids: Set[int] = set()
        parsed_dets: List[Dict[str, Any]] = []

        if results and len(results) > 0 and results[0].boxes is not None:
            boxes = results[0].boxes
            if crop_bounds is not None:
                raw_xyxy = boxes.xyxy.cpu().numpy().astype(np.float32, copy=True)
                if raw_xyxy.size > 0:
                    raw_xyxy[:, [0, 2]] += ox
                    raw_xyxy[:, [1, 3]] += oy
                raw_ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else None
                raw_conf = boxes.conf.cpu().numpy()
                self.latest_boxes = _TranslatedBoxes(raw_xyxy, raw_ids, raw_conf)
            else:
                self.latest_boxes = boxes

            if self.latest_boxes.id is not None:
                xyxy = self.latest_boxes.xyxy.cpu().numpy()
                tracker_ids = self.latest_boxes.id.cpu().numpy().astype(int)
                confidences = self.latest_boxes.conf.cpu().numpy()

                for i, tid_raw in enumerate(tracker_ids):
                    tid = int(tid_raw)
                    x1, y1, x2, y2 = xyxy[i]
                    box_h = float(y2 - y1)
                    if self.min_person_height_frac > 0.0 and (box_h / h) < self.min_person_height_frac:
                        continue

                    curr_point = self._compute_anchor(x1, y1, x2, y2)
                    if self.tracking_roi and len(self.tracking_roi) >= 3:
                        if not self._point_in_polygon(self.tracking_roi, curr_point, w, h):
                            continue

                    active_tracker_ids.add(tid)
                    current_zone, signed_dist = self._classify_zone(A, B, curr_point, dead_zone_half_px, w, h)
                    parsed_dets.append({
                        "tracker_id": tid,
                        "bbox": (float(x1), float(y1), float(x2), float(y2)),
                        "height": box_h,
                        "conf": float(confidences[i]),
                        "point": curr_point,
                        "zone": current_zone,
                        "signed_dist": signed_dist,
                    })

        # Optimal bipartite stitching for all newly spawned tracks in this frame
        new_dets = [d for d in parsed_dets if d["tracker_id"] not in self.track_histories]
        stitch_matches: Dict[int, Dict[str, Any]] = {}
        if self.track_stitching and new_dets:
            candidates = self._build_stitch_candidates(active_tracker_ids)
            stitch_matches = self._match_new_tracks_to_candidates(new_dets, candidates)

        # Process detections and update state machines
        for det in parsed_dets:
            tracker_id = det["tracker_id"]
            x1, y1, x2, y2 = det["bbox"]
            conf = det["conf"]
            curr_point = det["point"]
            current_zone = det["zone"]
            signed_dist = det["signed_dist"]

            self.track_last_seen[tracker_id] = self.frame_count
            self.track_heights[tracker_id] = det["height"]
            bbox_int = (int(x1), int(y1), int(x2), int(y2))

            if tracker_id not in self.track_histories:
                self.track_histories[tracker_id] = []
                self.track_zone_history[tracker_id] = []
                self.track_events_triggered[tracker_id] = set()

                stitched_from = stitch_matches.get(tracker_id)
                if stitched_from is not None:
                    old_tid = stitched_from["tracker_id"]
                    old_snap = self.track_best_snapshots.get(old_tid)
                    self._consume_stitched_candidate(stitched_from)
                    self.track_confirmed_sides[tracker_id] = stitched_from["confirmed_side"]
                    self.track_zone_history[tracker_id] = list(stitched_from["zone_history"])
                    self.track_events_triggered[tracker_id] = set(stitched_from["events_triggered"])
                    if stitched_from.get("last_event_frame") is not None:
                        self.track_last_event_frame[tracker_id] = stitched_from["last_event_frame"]
                    meta = dict(stitched_from.get("meta", {}))
                    meta["frames_seen"] = meta.get("frames_seen", 0)
                    meta["stitched"] = True
                    meta["trajectory"] = list(meta.get("trajectory", []))
                    meta.setdefault("cooldown_suppressed", False)
                    meta.setdefault("too_few_frames_suppressed", False)
                    meta.setdefault("max_displacement", 0.0)
                    meta.setdefault("motion_ref_point", curr_point)
                    meta.setdefault("last_move_frame", self.frame_count)
                    self.track_meta[tracker_id] = meta
                    if old_snap is not None:
                        self.track_best_snapshots[tracker_id] = old_snap
                    logger.info(
                        f"Stitched new tracker {tracker_id} at ({curr_point[0]:.1f}, {curr_point[1]:.1f}) "
                        f"to dropped tracker {old_tid} (origin: {stitched_from['confirmed_side']}, "
                        f"gap: {self.frame_count - stitched_from['last_frame']} frames)"
                    )
                else:
                    init_side = (
                        current_zone
                        if self.crossing_mode == "doorway_corridor"
                        else (current_zone if current_zone != 0 else self._get_point_side(A, B, curr_point))
                    )
                    self.track_confirmed_sides[tracker_id] = init_side
                    self.track_meta[tracker_id] = {
                        "origin_zone": current_zone if self.crossing_mode == "doorway_corridor" else init_side,
                        "first_point": curr_point,
                        "first_signed_dist": signed_dist,
                        "max_signed_dist": signed_dist,
                        "last_signed_dist": signed_dist,
                        "frames_seen": 0,
                        "max_conf": conf,
                        "pending_enter": False,
                        "emitted_enter": False,
                        "emitted_leave": False,
                        "return_frames": 0,
                        "trajectory": [],
                        "cooldown_suppressed": False,
                        "too_few_frames_suppressed": False,
                        "max_displacement": 0.0,
                        "motion_ref_point": curr_point,
                        "last_move_frame": self.frame_count,
                    }
                    side_label = {1: "INSIDE (+1)", -1: "OUTSIDE (-1)", 0: "THRESHOLD (0)"}.get(init_side, str(init_side))
                    logger.debug(
                        f"New tracker ID {tracker_id} at ({curr_point[0]:.1f}, {curr_point[1]:.1f}), "
                        f"anchor: {self.tracker_point}, side: {side_label}, conf: {conf:.2f}"
                    )

            meta = self.track_meta[tracker_id]
            meta["frames_seen"] = meta.get("frames_seen", 0) + 1
            meta["last_signed_dist"] = signed_dist
            meta["max_signed_dist"] = max(meta.get("max_signed_dist", signed_dist), signed_dist)
            meta["max_conf"] = max(meta.get("max_conf", 0.0), conf)
            dist_from_origin = math.dist(curr_point, meta.get("first_point", curr_point))
            meta["max_displacement"] = max(float(meta.get("max_displacement", 0.0)), dist_from_origin)
            dist_from_ref = math.dist(curr_point, meta.get("motion_ref_point", curr_point))
            if dist_from_ref >= self.MOTION_REF_DRIFT_PX:
                meta["motion_ref_point"] = curr_point
                meta["last_move_frame"] = self.frame_count
            self._append_meta_trajectory(meta, curr_point)
            self._update_best_snapshot(tracker_id, conf, frame, bbox_int)

            # Update zone history
            if not self.track_zone_history[tracker_id] or self.track_zone_history[tracker_id][-1] != current_zone:
                self.track_zone_history[tracker_id].append(current_zone)

            confirmed_side = self.track_confirmed_sides[tracker_id]
            event_type = None
            event_reason = None

            in_bounds = True
            if self.tripwire_strict_segment and self.crossing_mode != "doorway_corridor":
                in_bounds = self._is_point_in_segment_bounds(A, B, curr_point)

            if self.crossing_mode == "doorway_corridor":
                enough_frames = meta["frames_seen"] >= self.min_track_frames
                can_emit = self._can_emit_event(tracker_id)

                if confirmed_side == -1 and current_zone == 1:
                    if enough_frames:
                        self.track_confirmed_sides[tracker_id] = 1
                        if not can_emit:
                            meta["cooldown_suppressed"] = True
                        elif not meta.get("pending_enter"):
                            if self.porch_visit_enabled:
                                meta["pending_enter"] = True
                                meta["return_frames"] = 0
                                logger.debug(
                                    f"Tracker {tracker_id} entered DOORWAY from APPROACH; holding pending_enter for porch_visit check."
                                )
                            else:
                                event_type = "ENTER"
                                event_reason = "corridor_cross"
                                meta["emitted_enter"] = True
                                self.track_events_triggered[tracker_id].add("ENTER")
                                self.track_last_event_frame[tracker_id] = self.frame_count
                    else:
                        meta["too_few_frames_suppressed"] = True
                elif confirmed_side == 1 and current_zone == -1:
                    if meta.get("pending_enter"):
                        meta["return_frames"] = meta.get("return_frames", 0) + 1
                        if meta["return_frames"] >= 2 or not self.porch_visit_enabled:
                            self.track_confirmed_sides[tracker_id] = -1
                            meta["pending_enter"] = False
                            meta["return_frames"] = 0
                            event_type = "PORCH_VISIT"
                            event_reason = "turnaround"
                            self.track_events_triggered[tracker_id].add("PORCH_VISIT")
                            self.track_last_event_frame[tracker_id] = self.frame_count
                            logger.info(
                                f"Tracker {tracker_id} classified as PORCH_VISIT (APPROACH -> DOORWAY -> APPROACH turnaround)"
                            )
                    else:
                        if enough_frames:
                            self.track_confirmed_sides[tracker_id] = -1
                            if can_emit:
                                event_type = "LEAVE"
                                event_reason = "doorway_emergence" if meta.get("origin_zone") in (0, 1) else "corridor_cross"
                                meta["emitted_leave"] = True
                                self.track_events_triggered[tracker_id].add("LEAVE")
                                self.track_last_event_frame[tracker_id] = self.frame_count
                                logger.info(
                                    f"Tracker {tracker_id} crossed corridor: DOORWAY (+1) -> APPROACH (-1) (LEAVE, reason={event_reason})"
                                )
                            else:
                                meta["cooldown_suppressed"] = True
                        else:
                            meta["too_few_frames_suppressed"] = True
                elif confirmed_side == 0 and current_zone != 0:
                    # Handle threshold emergence for doorway_corridor
                    if enough_frames:
                        self.track_confirmed_sides[tracker_id] = current_zone
                        if (
                            current_zone == -1
                            and self.doorway_emergence_enabled
                            and meta.get("origin_zone") == 0
                            and not meta.get("emitted_leave")
                        ):
                            if not can_emit:
                                meta["cooldown_suppressed"] = True
                            else:
                                first_pt = meta.get("first_point", curr_point)
                                if (self._get_signed_distance(A, B, first_pt) - signed_dist) >= max(10.0, 0.03 * w):
                                    event_type = "LEAVE"
                                    event_reason = "threshold_emergence"
                                    meta["emitted_leave"] = True
                                    self.track_events_triggered[tracker_id].add("LEAVE")
                                    self.track_last_event_frame[tracker_id] = self.frame_count
                                    logger.info(
                                        f"Tracker {tracker_id} resolved THRESHOLD -> APPROACH (LEAVE, reason=threshold_emergence)"
                                    )
                    else:
                        meta["too_few_frames_suppressed"] = True
                else:
                    if meta.get("pending_enter") and current_zone == 1:
                        meta["return_frames"] = 0
            else:
                # Dual-Zone State Machine transitions:
                enough_frames = meta["frames_seen"] >= self.min_track_frames
                can_emit = self._can_emit_event(tracker_id)
                if confirmed_side == -1 and current_zone == 1:
                    if enough_frames:
                        self.track_confirmed_sides[tracker_id] = 1
                        if in_bounds:
                            if can_emit:
                                event_type = "ENTER"
                                event_reason = "dual_zone_cross"
                                self.track_events_triggered[tracker_id].add("ENTER")
                                self.track_last_event_frame[tracker_id] = self.frame_count
                                logger.info(
                                    f"Tracker {tracker_id} crossed dual-zone: OUTSIDE (-1) -> INSIDE (+1) (ENTER), "
                                    f"signed_dist: {signed_dist:.1f}, dead_zone_half: {dead_zone_half_px:.1f}"
                                )
                            else:
                                meta["cooldown_suppressed"] = True
                    else:
                        meta["too_few_frames_suppressed"] = True
                elif confirmed_side == 1 and current_zone == -1:
                    if enough_frames:
                        self.track_confirmed_sides[tracker_id] = -1
                        if in_bounds:
                            if can_emit:
                                event_type = "LEAVE"
                                event_reason = "dual_zone_cross"
                                self.track_events_triggered[tracker_id].add("LEAVE")
                                self.track_last_event_frame[tracker_id] = self.frame_count
                                logger.info(
                                    f"Tracker {tracker_id} crossed dual-zone: INSIDE (+1) -> OUTSIDE (-1) (LEAVE), "
                                    f"signed_dist: {signed_dist:.1f}, dead_zone_half: {dead_zone_half_px:.1f}"
                                )
                            else:
                                meta["cooldown_suppressed"] = True
                    else:
                        meta["too_few_frames_suppressed"] = True
                elif confirmed_side == 0:
                    if current_zone != 0:
                        self.track_confirmed_sides[tracker_id] = current_zone
                        side_label = "INSIDE (+1)" if current_zone == 1 else "OUTSIDE (-1)"
                        logger.debug(
                            f"Tracker {tracker_id} resolved from THRESHOLD (0) -> {side_label}, signed_dist: {signed_dist:.1f}"
                        )

            if event_type:
                if event_type in ("ENTER", "LEAVE") and self.track_best_snapshots.get(tracker_id):
                    snapshot_path = self._save_best_snapshot_or_crop(
                        tracker_id, event_type, frame=frame, bbox=bbox_int, curr_conf=conf
                    )
                else:
                    snapshot_path = self.save_crop(frame, bbox_int, tracker_id, event_type)
                traj_fields = self._build_event_trajectory_fields(tracker_id, w, h, fallback_point=curr_point)
                events.append(CrossingEvent(
                    event_type=event_type,
                    tracker_id=int(tracker_id),
                    confidence=float(conf),
                    snapshot_path=snapshot_path,
                    reason=event_reason,
                    **traj_fields,
                ))

            # Append current point to history and limit size to last 10 points
            self.track_histories[tracker_id].append(curr_point)
            if len(self.track_histories[tracker_id]) > 10:
                self.track_histories[tracker_id].pop(0)

        # Finalize doorway_corridor tracks that have been absent for >= doorway_vanish_frames
        if self.crossing_mode == "doorway_corridor":
            for tid in list(self.track_histories.keys()):
                if tid in active_tracker_ids:
                    continue
                gap = self.frame_count - self.track_last_seen.get(tid, 0)
                if gap >= self.doorway_vanish_frames:
                    ev = self._finalize_expired_corridor_track(tid, dead_zone_half_px, w)
                    if ev is not None:
                        events.append(ev)

        # Cleanup old tracking histories that exceeded track_buffer
        dead_ids = []
        for tid in self.track_histories:
            last_seen = self.track_last_seen.get(tid, 0)
            if tid not in active_tracker_ids and (self.frame_count - last_seen) > self.track_buffer:
                dead_ids.append(tid)

        for tid in dead_ids:
            last_side = self.track_confirmed_sides.get(tid, 0)
            hist = self.track_histories[tid]
            last_pt = hist[-1] if hist else (0.0, 0.0)
            meta = self.track_meta.get(tid, {})
            ev_triggered = self.track_events_triggered.get(tid, set())

            if self.crossing_mode == "doorway_corridor":
                ev = self._finalize_expired_corridor_track(tid, dead_zone_half_px, w)
                if ev is not None:
                    events.append(ev)
                    ev_triggered = self.track_events_triggered.get(tid, set())

            if not ev_triggered and meta.get("frames_seen", 0) >= self.near_miss_min_frames:
                zone_hist = list(self.track_zone_history.get(tid, []))
                raw_traj = meta.get("trajectory")
                traj_out = (
                    self._resample_trajectory(raw_traj, max_points=50)
                    if isinstance(raw_traj, list) and raw_traj
                    else [[float(p[0]), float(p[1])] for p in hist]
                )
                first_pt = meta.get("first_point", last_pt)
                self.latest_near_misses.append({
                    "tracker_id": int(tid),
                    "frames_seen": int(meta.get("frames_seen", 0)),
                    "origin_zone": int(meta.get("origin_zone", last_side)),
                    "last_side": int(last_side),
                    "max_conf": float(meta.get("max_conf", 0.0)),
                    "first_point": [float(first_pt[0]), float(first_pt[1])],
                    "last_point": [float(last_pt[0]), float(last_pt[1])],
                    "trajectory": traj_out,
                    "frame_width": int(w),
                    "frame_height": int(h),
                    "rejection_reason": self._classify_near_miss_reason(meta, last_side, zone_hist),
                })

            logger.debug(
                f"Tracker {tid} lost (inactive >{self.track_buffer} frames). Last side: {last_side}."
            )

            if self.track_stitching:
                self._recent_lost_tracks.append({
                    "tracker_id": tid,
                    "last_frame": self.track_last_seen.get(tid, self.frame_count),
                    "dropped_at_frame": self.frame_count,
                    "last_point": last_pt,
                    "velocity": self._estimate_velocity(hist),
                    "height": self.track_heights.get(tid, 0.0),
                    "confirmed_side": last_side,
                    "zone_history": list(self.track_zone_history.get(tid, [])),
                    "events_triggered": set(ev_triggered),
                    "last_event_frame": self.track_last_event_frame.get(tid),
                    "meta": dict(meta),
                })

            self.track_histories.pop(tid, None)
            self.track_heights.pop(tid, None)
            self.track_confirmed_sides.pop(tid, None)
            self.track_zone_history.pop(tid, None)
            self.track_events_triggered.pop(tid, None)
            self.track_last_event_frame.pop(tid, None)
            self.track_last_seen.pop(tid, None)
            self.track_meta.pop(tid, None)
            self.track_best_snapshots.pop(tid, None)

        # Prune stale lost tracks beyond track_buffer + 2x stitching window
        if self._recent_lost_tracks:
            cutoff = self.frame_count - (self.track_buffer + self.track_stitching_max_frames * 2)
            self._recent_lost_tracks = [t for t in self._recent_lost_tracks if t["last_frame"] >= cutoff]

        return events
