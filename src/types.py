from dataclasses import dataclass
from typing import List, Optional

@dataclass
class CrossingEvent:
    event_type: str
    tracker_id: int
    confidence: float
    snapshot_path: Optional[str]
    reason: Optional[str] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    first_point: Optional[List[float]] = None
    last_point: Optional[List[float]] = None
    trajectory: Optional[List[List[float]]] = None


@dataclass
class PresenceState:
    is_someone_home: bool
    current_occupancy: int
    last_updated: str


@dataclass
class DatabaseEvent:
    id: int
    event_type: str
    tracker_id: Optional[int]
    confidence: Optional[float]
    timestamp: str
    snapshot_path: Optional[str]
    session_id: Optional[str] = None
    luminance: Optional[float] = None
    blur_metric: Optional[float] = None
    roi_luminance: Optional[float] = None
    clip_path: Optional[str] = None
    occupancy_before: Optional[int] = None
    occupancy_after: Optional[int] = None
    reason: Optional[str] = None
    frame_width: Optional[int] = None
    frame_height: Optional[int] = None
    first_point: Optional[List[float]] = None
    last_point: Optional[List[float]] = None
    trajectory: Optional[List[List[float]]] = None
