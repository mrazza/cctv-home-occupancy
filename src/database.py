import glob
import json
import os
import re
import sqlite3
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from src.types import PresenceState, DatabaseEvent

_CLIP_EXTENSIONS = {".mp4", ".avi"}
_CLIP_TS_RE = re.compile(r"^(?P<head>.+)_(?P<date>\d{8})_(?P<time>\d{6})(?:_(?P<us>\d{6}))?$")


class ClipDirIndex:
    """Single-pass O(M) index of video clips in a directory for O(1) exact and prefix lookups."""

    def __init__(self, clip_dir: str):
        self.clip_dir = clip_dir
        self.exact: Dict[str, str] = {}
        self.by_sec: Dict[Tuple[str, str, str, str], str] = {}
        self.by_date: Dict[Tuple[str, str, str], str] = {}
        self._build()

    def _build(self) -> None:
        if not self.clip_dir or not os.path.isdir(self.clip_dir):
            return
        base_real = os.path.realpath(self.clip_dir)
        valid_names: List[str] = []
        try:
            with os.scandir(self.clip_dir) as it:
                for entry in it:
                    name = entry.name
                    if name.startswith("."):
                        continue
                    _, raw_ext = os.path.splitext(name)
                    if raw_ext.lower() not in _CLIP_EXTENSIONS:
                        continue
                    try:
                        entry_real = os.path.realpath(entry.path)
                        if os.path.commonpath([base_real, entry_real]) != base_real:
                            continue
                        if not os.path.isfile(entry_real):
                            continue
                    except OSError:
                        continue
                    valid_names.append(name)
        except OSError:
            return

        valid_names.sort()
        for name in valid_names:
            full_path = os.path.join(self.clip_dir, name)
            self.exact[name] = full_path
            base, raw_ext = os.path.splitext(name)
            ext_lower = raw_ext.lower()
            m = _CLIP_TS_RE.match(base)
            if m:
                head = m.group("head")
                date_part = m.group("date")
                time_part = m.group("time")
                sec_key = (head, date_part, time_part, ext_lower)
                if sec_key not in self.by_sec:
                    self.by_sec[sec_key] = full_path
                date_key = (head, date_part, ext_lower)
                if date_key not in self.by_date:
                    self.by_date[date_key] = full_path

    def resolve(
        self,
        filename: str,
        allow_prefix_match: bool = True,
        allow_date_fallback: bool = True,
    ) -> Optional[str]:
        """O(1) safe resolution of filename against the indexed directory."""
        if not filename or filename != os.path.basename(filename) or filename.startswith(".") or ".." in filename or "/" in filename or "\\" in filename:
            return None
        base, raw_ext = os.path.splitext(filename)
        ext_lower = raw_ext.lower()
        if ext_lower not in _CLIP_EXTENSIONS:
            return None
        exact_hit = self.exact.get(filename)
        if exact_hit is not None:
            return exact_hit
        if not allow_prefix_match:
            return None
        m = _CLIP_TS_RE.match(base)
        if not m:
            return None
        head = m.group("head")
        date_part = m.group("date")
        time_part = m.group("time")
        sec_hit = self.by_sec.get((head, date_part, time_part, ext_lower))
        if sec_hit is not None:
            return sec_hit
        if allow_date_fallback:
            return self.by_date.get((head, date_part, ext_lower))
        return None

    def derive_from_snapshot(self, snapshot_path: Optional[str]) -> Optional[str]:
        """
        O(1) derivation and resolution of .mp4/.avi clip path from a snapshot path.
        Uses exact + same-second prefix matching only (no date-wide fallback) so backfill
        cannot permanently attach an unrelated same-day clip that reused a tracker ID.
        """
        if not snapshot_path:
            return None
        snap_base = os.path.basename(snapshot_path)
        stem, _ = os.path.splitext(snap_base)
        if not stem or stem.startswith("."):
            return None
        return (
            self.resolve(f"{stem}.mp4", allow_prefix_match=True, allow_date_fallback=False)
            or self.resolve(f"{stem}.avi", allow_prefix_match=True, allow_date_fallback=False)
        )


def build_clip_index(clip_dir: str) -> Optional[ClipDirIndex]:
    """Builds a ClipDirIndex for clip_dir, or returns None if the directory does not exist."""
    if not clip_dir or not os.path.isdir(clip_dir):
        return None
    return ClipDirIndex(clip_dir)


def resolve_clip_on_disk(
    clip_dir: str,
    filename: str,
    allow_prefix_match: bool = True,
    allow_date_fallback: bool = True,
) -> Optional[str]:
    """
    Safely resolves a video clip filename inside clip_dir, returning its path if present.
    When allow_prefix_match is True, falls back to second-scoped prefix matching (and
    date-scoped fallback when allow_date_fallback is also True) to resolve microsecond drift.
    """
    if not clip_dir or not os.path.isdir(clip_dir):
        return None
    if not filename or filename != os.path.basename(filename) or filename.startswith(".") or ".." in filename or "/" in filename or "\\" in filename:
        return None
    base, raw_ext = os.path.splitext(filename)
    if raw_ext.lower() not in _CLIP_EXTENSIONS:
        return None

    base_real = os.path.realpath(clip_dir)
    exact_path = os.path.join(clip_dir, filename)
    exact_real = os.path.realpath(exact_path)
    if os.path.commonpath([base_real, exact_real]) != base_real:
        return None
    if os.path.isfile(exact_real):
        return exact_path

    if not allow_prefix_match:
        return None

    m = _CLIP_TS_RE.match(base)
    if not m:
        return None

    head = m.group("head")
    date_part = m.group("date")
    time_part = m.group("time")

    sec_prefix = f"{head}_{date_part}_{time_part}"
    matches = sorted(
        glob.glob(os.path.join(clip_dir, f"{glob.escape(sec_prefix)}*{glob.escape(raw_ext)}"))
    )
    if not matches and allow_date_fallback:
        date_prefix = f"{head}_{date_part}_"
        matches = sorted(
            glob.glob(os.path.join(clip_dir, f"{glob.escape(date_prefix)}*{glob.escape(raw_ext)}"))
        )

    for match in matches:
        match_real = os.path.realpath(match)
        if os.path.commonpath([base_real, match_real]) == base_real and os.path.isfile(match_real):
            return os.path.join(clip_dir, os.path.basename(match))

    return None


def derive_clip_from_snapshot(clip_dir: str, snapshot_path: Optional[str]) -> Optional[str]:
    """
    Derives and resolves an existing .mp4/.avi clip path in clip_dir from a snapshot path.
    Uses exact + same-second prefix matching only (no date-wide fallback) so backfill
    cannot permanently attach an unrelated same-day clip that reused a tracker ID.
    """
    if not snapshot_path or not clip_dir or not os.path.isdir(clip_dir):
        return None
    snap_base = os.path.basename(snapshot_path)
    stem, _ = os.path.splitext(snap_base)
    if not stem or stem.startswith("."):
        return None
    return (
        resolve_clip_on_disk(clip_dir, f"{stem}.mp4", allow_prefix_match=True, allow_date_fallback=False)
        or resolve_clip_on_disk(clip_dir, f"{stem}.avi", allow_prefix_match=True, allow_date_fallback=False)
    )

_EVENTS_SELECT_COLS = (
    "id, event_type, tracker_id, confidence, timestamp, snapshot_path, "
    "session_id, luminance, blur_metric, roi_luminance, clip_path, "
    "occupancy_before, occupancy_after, reason, frame_width, frame_height, "
    "first_point, last_point, trajectory"
)

_EXTRA_COLUMNS = (
    ("luminance", "REAL"),
    ("blur_metric", "REAL"),
    ("roi_luminance", "REAL"),
    ("clip_path", "TEXT"),
    ("occupancy_before", "INTEGER"),
    ("occupancy_after", "INTEGER"),
    ("reason", "TEXT"),
    ("frame_width", "INTEGER"),
    ("frame_height", "INTEGER"),
    ("first_point", "TEXT"),
    ("last_point", "TEXT"),
    ("trajectory", "TEXT"),
)


def _normalize_iso_for_query(ts: str) -> str:
    """
    Parses an ISO-8601 timestamp (naive or timezone-aware / trailing 'Z')
    and normalizes it to a naive local ISO string matching SQLite storage.
    Raises ValueError if the input is not a valid ISO-8601 timestamp.
    """
    if not isinstance(ts, str) or not ts.strip():
        raise ValueError("Empty timestamp")
    cleaned = ts.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt.isoformat()


def _serialize_point(pt: Any) -> Optional[str]:
    if pt is None:
        return None
    try:
        return json.dumps([float(pt[0]), float(pt[1])])
    except Exception:
        return None


def _serialize_trajectory(traj: Any) -> Optional[str]:
    if traj is None:
        return None
    try:
        return json.dumps([[float(p[0]), float(p[1])] for p in traj])
    except Exception:
        return None


def _parse_json_field(raw: Any) -> Optional[Any]:
    if raw is None or not isinstance(raw, str) or not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def _row_to_event(row: sqlite3.Row) -> DatabaseEvent:
    return DatabaseEvent(
        id=row["id"],
        event_type=row["event_type"],
        tracker_id=row["tracker_id"],
        confidence=row["confidence"],
        timestamp=row["timestamp"],
        snapshot_path=row["snapshot_path"],
        session_id=row["session_id"],
        luminance=row["luminance"],
        blur_metric=row["blur_metric"],
        roi_luminance=row["roi_luminance"],
        clip_path=row["clip_path"],
        occupancy_before=row["occupancy_before"],
        occupancy_after=row["occupancy_after"],
        reason=row["reason"],
        frame_width=row["frame_width"],
        frame_height=row["frame_height"],
        first_point=_parse_json_field(row["first_point"]),
        last_point=_parse_json_field(row["last_point"]),
        trajectory=_parse_json_field(row["trajectory"]),
    )


class DatabaseManager:
    def __init__(self, db_path: str, clip_dir: Optional[str] = None):
        """
        Initializes the DatabaseManager, creating parent directories for the SQLite file if needed,
        and triggers table initialization, schema migration, and optional clip_path backfill.
        """
        self.db_path = db_path
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.init_db()
        if clip_dir:
            self.backfill_clip_paths(clip_dir)

    def backfill_clip_paths(self, clip_dir: str) -> int:
        """
        Idempotently backfills events_log.clip_path for legacy rows where clip_path IS NULL
        and snapshot_path IS NOT NULL, using a single-pass directory index for O(N+M) performance.
        Returns the number of rows updated.
        """
        clip_index = build_clip_index(clip_dir)
        if clip_index is None or not clip_index.exact:
            return 0
        conn = self.get_connection()
        try:
            rows = conn.execute(
                "SELECT id, snapshot_path FROM events_log WHERE clip_path IS NULL AND snapshot_path IS NOT NULL"
            ).fetchall()
            updates: List[Tuple[str, int]] = []
            for row in rows:
                resolved = clip_index.derive_from_snapshot(row["snapshot_path"])
                if resolved:
                    updates.append((resolved, int(row["id"])))
            if updates:
                with conn:
                    conn.executemany(
                        "UPDATE events_log SET clip_path = ? WHERE id = ?",
                        updates,
                    )
                    conn.commit()
            return len(updates)
        finally:
            conn.close()

    def get_connection(self) -> sqlite3.Connection:
        """
        Establishes a connection to the SQLite database.
        Enables foreign key constraints and sets sqlite3.Row row factory for column access.
        """
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def init_db(self):
        """
        Initializes the database schema by creating presence_state and events_log tables.
        Also inserts initial default state row if not already present, enables WAL mode,
        creates query indexes, and applies automatic schema migrations (telemetry, media,
        transition, trajectory columns, and expanded event_type CHECK constraints).
        """
        conn = self.get_connection()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            with conn:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS presence_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        is_someone_home BOOLEAN NOT NULL DEFAULT 0,
                        current_occupancy INTEGER NOT NULL DEFAULT 0,
                        last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)

                conn.execute("""
                    INSERT OR IGNORE INTO presence_state (id, is_someone_home, current_occupancy)
                    VALUES (1, 0, 0);
                """)

                conn.execute("""
                    CREATE TABLE IF NOT EXISTS events_log (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_type TEXT NOT NULL CHECK(event_type IN ('ENTER', 'LEAVE', 'FORCE_RESET', 'PORCH_VISIT', 'INFERRED_ENTER')),
                        tracker_id INTEGER,
                        confidence REAL,
                        timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                        snapshot_path TEXT,
                        session_id TEXT,
                        luminance REAL,
                        blur_metric REAL,
                        roi_luminance REAL,
                        clip_path TEXT,
                        occupancy_before INTEGER,
                        occupancy_after INTEGER,
                        reason TEXT,
                        frame_width INTEGER,
                        frame_height INTEGER,
                        first_point TEXT,
                        last_point TEXT,
                        trajectory TEXT
                    );
                """)

                sql_row = conn.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='events_log';"
                ).fetchone()
                table_sql = (sql_row["sql"] or "") if sql_row else ""

                cur = conn.execute("PRAGMA table_info(events_log);")
                existing_cols = {row["name"] for row in cur.fetchall()}

                if "PORCH_VISIT" not in table_sql:
                    conn.execute("""
                        CREATE TABLE events_log_new (
                            id INTEGER PRIMARY KEY AUTOINCREMENT,
                            event_type TEXT NOT NULL CHECK(event_type IN ('ENTER', 'LEAVE', 'FORCE_RESET', 'PORCH_VISIT', 'INFERRED_ENTER')),
                            tracker_id INTEGER,
                            confidence REAL,
                            timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                            snapshot_path TEXT,
                            session_id TEXT,
                            luminance REAL,
                            blur_metric REAL,
                            roi_luminance REAL,
                            clip_path TEXT,
                            occupancy_before INTEGER,
                            occupancy_after INTEGER,
                            reason TEXT,
                            frame_width INTEGER,
                            frame_height INTEGER,
                            first_point TEXT,
                            last_point TEXT,
                            trajectory TEXT
                        );
                    """)
                    target_cols = [
                        "id", "event_type", "tracker_id", "confidence", "timestamp",
                        "snapshot_path", "session_id", "luminance", "blur_metric", "roi_luminance",
                        "clip_path", "occupancy_before", "occupancy_after", "reason",
                        "frame_width", "frame_height", "first_point", "last_point", "trajectory",
                    ]
                    select_exprs = [col if col in existing_cols else f"NULL AS {col}" for col in target_cols]
                    conn.execute(
                        f"INSERT INTO events_log_new ({', '.join(target_cols)}) "
                        f"SELECT {', '.join(select_exprs)} FROM events_log;"
                    )
                    conn.execute("DROP TABLE events_log;")
                    conn.execute("ALTER TABLE events_log_new RENAME TO events_log;")
                else:
                    for col_name, col_type in _EXTRA_COLUMNS:
                        if col_name not in existing_cols:
                            conn.execute(f"ALTER TABLE events_log ADD COLUMN {col_name} {col_type};")

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_log_timestamp
                    ON events_log(timestamp DESC, id DESC);
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_log_session
                    ON events_log(session_id);
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_log_event_type
                    ON events_log(event_type);
                """)

                conn.commit()
        finally:
            conn.close()

    def get_current_state(self) -> PresenceState:
        """Fetches the current household presence state from the presence_state table."""
        conn = self.get_connection()
        try:
            cursor = conn.execute(
                "SELECT is_someone_home, current_occupancy, last_updated FROM presence_state WHERE id = 1"
            )
            row = cursor.fetchone()
            if row:
                return PresenceState(
                    is_someone_home=bool(row["is_someone_home"]),
                    current_occupancy=row["current_occupancy"],
                    last_updated=row["last_updated"]
                )
            return PresenceState(is_someone_home=False, current_occupancy=0, last_updated="")
        finally:
            conn.close()

    def log_event(
        self,
        event_type: str,
        tracker_id: Optional[int] = None,
        confidence: Optional[float] = None,
        snapshot_path: Optional[str] = None,
        session_id: Optional[str] = None,
        luminance: Optional[float] = None,
        blur_metric: Optional[float] = None,
        roi_luminance: Optional[float] = None,
        impute_missing_arrivals: bool = False,
        clip_path: Optional[str] = None,
        reason: Optional[str] = None,
        frame_width: Optional[int] = None,
        frame_height: Optional[int] = None,
        first_point: Optional[List[float]] = None,
        last_point: Optional[List[float]] = None,
        trajectory: Optional[List[List[float]]] = None,
    ) -> int:
        """
        Logs an event to the database and atomically updates occupancy and presence status.
        PORCH_VISIT and INFERRED_ENTER do not alter occupancy directly.
        When event_type == 'LEAVE' and impute_missing_arrivals=True while occupancy is 0,
        an INFERRED_ENTER record is inserted first to maintain conservation of presence.
        """
        if tracker_id is not None:
            tracker_id = int(tracker_id)
        if confidence is not None:
            confidence = float(confidence)
        if luminance is not None:
            luminance = float(luminance)
        if blur_metric is not None:
            blur_metric = float(blur_metric)
        if roi_luminance is not None:
            roi_luminance = float(roi_luminance)
        if frame_width is not None:
            frame_width = int(frame_width)
        if frame_height is not None:
            frame_height = int(frame_height)

        first_pt_json = _serialize_point(first_point)
        last_pt_json = _serialize_point(last_point)
        traj_json = _serialize_trajectory(trajectory)

        conn = self.get_connection()
        conn.isolation_level = None
        try:
            now = datetime.now().isoformat()
            conn.execute("BEGIN IMMEDIATE")
            try:
                occ_row = conn.execute(
                    "SELECT current_occupancy FROM presence_state WHERE id = 1"
                ).fetchone()
                curr_occ = int(occ_row["current_occupancy"]) if occ_row else 0

                if event_type == "LEAVE" and impute_missing_arrivals and curr_occ == 0:
                    conn.execute("""
                        INSERT INTO events_log (
                            event_type, tracker_id, confidence, timestamp, snapshot_path,
                            session_id, luminance, blur_metric, roi_luminance,
                            occupancy_before, occupancy_after, reason
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        "INFERRED_ENTER", None, None, now, None,
                        session_id, luminance, blur_metric, roi_luminance,
                        0, 1, "Inferred from outbound leave at occupancy 0"
                    ))
                    occ_before = 1
                    delta = -1
                    occ_after = 0
                else:
                    occ_before = curr_occ
                    delta = 0
                    if event_type == "ENTER":
                        delta = 1
                    elif event_type == "LEAVE":
                        delta = -1
                    occ_after = max(0, occ_before + delta)

                cursor = conn.execute("""
                    INSERT INTO events_log (
                        event_type, tracker_id, confidence, timestamp, snapshot_path,
                        session_id, luminance, blur_metric, roi_luminance,
                        clip_path, occupancy_before, occupancy_after, reason,
                        frame_width, frame_height, first_point, last_point, trajectory
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    event_type, tracker_id, confidence, now, snapshot_path,
                    session_id, luminance, blur_metric, roi_luminance,
                    clip_path, occ_before, occ_after, reason,
                    frame_width, frame_height, first_pt_json, last_pt_json, traj_json
                ))
                event_id = cursor.lastrowid

                if delta != 0:
                    conn.execute("""
                        UPDATE presence_state
                        SET current_occupancy = MAX(0, current_occupancy + ?),
                            is_someone_home = CASE WHEN MAX(0, current_occupancy + ?) > 0 THEN 1 ELSE 0 END,
                            last_updated = ?
                        WHERE id = 1
                    """, (delta, delta, now))

                conn.execute("COMMIT")
                return event_id
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def update_event_clip_path(self, event_id: int, clip_path: Optional[str]) -> None:
        """Associates a finalized diagnostic clip path with an existing event row."""
        conn = self.get_connection()
        try:
            with conn:
                conn.execute(
                    "UPDATE events_log SET clip_path = ? WHERE id = ?",
                    (clip_path, int(event_id)),
                )
                conn.commit()
        finally:
            conn.close()

    def get_event_by_id(self, event_id: int) -> Optional[DatabaseEvent]:
        """Retrieves a single event row by ID, or None if not found."""
        conn = self.get_connection()
        try:
            row = conn.execute(
                f"SELECT {_EVENTS_SELECT_COLS} FROM events_log WHERE id = ?",
                (int(event_id),),
            ).fetchone()
            return _row_to_event(row) if row else None
        finally:
            conn.close()

    def force_reset_state(
        self,
        is_someone_home: bool,
        current_occupancy: int,
        reason: Optional[str] = None,
    ) -> int:
        """Forces a reset on state for reconciliation purposes and logs a FORCE_RESET event."""
        occ = max(0, int(current_occupancy))
        is_home = bool(is_someone_home)
        if not is_home:
            occ = 0
        elif occ == 0:
            occ = 1

        conn = self.get_connection()
        conn.isolation_level = None
        try:
            now = datetime.now().isoformat()
            conn.execute("BEGIN IMMEDIATE")
            try:
                occ_row = conn.execute(
                    "SELECT current_occupancy FROM presence_state WHERE id = 1"
                ).fetchone()
                occ_before = int(occ_row["current_occupancy"]) if occ_row else 0

                cursor = conn.execute("""
                    INSERT INTO events_log (
                        event_type, tracker_id, confidence, timestamp, snapshot_path,
                        occupancy_before, occupancy_after, reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, ("FORCE_RESET", None, None, now, None, occ_before, occ, reason))
                event_id = cursor.lastrowid

                conn.execute("""
                    UPDATE presence_state
                    SET is_someone_home = ?,
                        current_occupancy = ?,
                        last_updated = ?
                    WHERE id = 1
                """, (1 if is_home else 0, occ, now))

                conn.execute("COMMIT")
                return event_id
            except Exception:
                conn.execute("ROLLBACK")
                raise
        finally:
            conn.close()

    def adjust_occupancy(
        self,
        delta: int,
        reason: Optional[str] = None,
    ) -> Tuple[int, PresenceState]:
        """
        Atomically adjusts current_occupancy by delta (clamped >= 0) using BEGIN IMMEDIATE
        to prevent races between concurrent UI adjustments and pipeline events.
        """
        conn = self.get_connection()
        conn.isolation_level = None
        try:
            now = datetime.now().isoformat()
            effective_reason = reason if reason is not None else f"Manual adjustment ({delta:+d})"
            conn.execute("BEGIN IMMEDIATE")
            try:
                occ_row = conn.execute(
                    "SELECT current_occupancy FROM presence_state WHERE id = 1"
                ).fetchone()
                occ_before = int(occ_row["current_occupancy"]) if occ_row else 0
                occ_after = max(0, occ_before + int(delta))
                is_home = occ_after > 0

                cursor = conn.execute("""
                    INSERT INTO events_log (
                        event_type, tracker_id, confidence, timestamp, snapshot_path,
                        occupancy_before, occupancy_after, reason
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, ("FORCE_RESET", None, None, now, None, occ_before, occ_after, effective_reason))
                event_id = cursor.lastrowid

                conn.execute("""
                    UPDATE presence_state
                    SET is_someone_home = ?,
                        current_occupancy = ?,
                        last_updated = ?
                    WHERE id = 1
                """, (1 if is_home else 0, occ_after, now))

                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
            return event_id, PresenceState(
                is_someone_home=is_home,
                current_occupancy=occ_after,
                last_updated=now,
            )
        finally:
            conn.close()

    def get_recent_events(self, limit: int = 10) -> List[DatabaseEvent]:
        """Retrieves a list of recent database event log entries, sorted newest first."""
        conn = self.get_connection()
        try:
            cursor = conn.execute(f"""
                SELECT {_EVENTS_SELECT_COLS}
                FROM events_log
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
            """, (limit,))
            return [_row_to_event(row) for row in cursor.fetchall()]
        finally:
            conn.close()

    def count_events(self) -> int:
        """Returns the total count of rows in events_log."""
        conn = self.get_connection()
        try:
            row = conn.execute("SELECT COUNT(*) FROM events_log").fetchone()
            return int(row[0]) if row else 0
        finally:
            conn.close()

    def query_events(
        self,
        limit: int = 10,
        offset: int = 0,
        before_id: Optional[int] = None,
        event_types: Optional[List[str]] = None,
        session_id: Optional[str] = None,
        since: Optional[str] = None,
        until: Optional[str] = None,
        low_light_only: bool = False,
        low_light_threshold: float = 50.0,
    ) -> Tuple[List[DatabaseEvent], int]:
        """
        Queries events_log with optional filtering, offset, and cursor pagination.
        Returns (events, total_matching_before_cursor_and_pagination).
        """
        clauses: List[str] = []
        params: List[Any] = []

        if event_types:
            placeholders = ", ".join(["?"] * len(event_types))
            clauses.append(f"event_type IN ({placeholders})")
            params.extend(event_types)

        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)

        if since is not None:
            clauses.append("timestamp >= ?")
            params.append(_normalize_iso_for_query(since))

        if until is not None:
            clauses.append("timestamp <= ?")
            params.append(_normalize_iso_for_query(until))

        if low_light_only:
            clauses.append("COALESCE(roi_luminance, luminance) IS NOT NULL AND COALESCE(roi_luminance, luminance) < ?")
            params.append(float(low_light_threshold))

        base_where = f"WHERE {' AND '.join(clauses)}" if clauses else ""

        query_clauses = list(clauses)
        query_params = list(params)
        if before_id is not None:
            query_clauses.append("id < ?")
            query_params.append(int(before_id))
        query_where = f"WHERE {' AND '.join(query_clauses)}" if query_clauses else ""

        conn = self.get_connection()
        try:
            total_row = conn.execute(
                f"SELECT COUNT(*) FROM events_log {base_where}",
                params,
            ).fetchone()
            total = int(total_row[0]) if total_row else 0

            order_by = "ORDER BY id DESC" if before_id is not None else "ORDER BY timestamp DESC, id DESC"
            rows = conn.execute(
                f"""
                SELECT {_EVENTS_SELECT_COLS}
                FROM events_log
                {query_where}
                {order_by}
                LIMIT ? OFFSET ?
                """,
                [*query_params, int(limit), int(offset)],
            ).fetchall()
            return [_row_to_event(row) for row in rows], total
        finally:
            conn.close()

    def get_events_in_window(
        self,
        since_iso: str,
        until_iso: str,
    ) -> Tuple[List[DatabaseEvent], Optional[DatabaseEvent]]:
        """
        Returns all events inside [since_iso, until_iso] ordered ascending,
        plus the single latest event strictly before since_iso (if any).
        """
        since_norm = _normalize_iso_for_query(since_iso)
        until_norm = _normalize_iso_for_query(until_iso)
        conn = self.get_connection()
        try:
            rows = conn.execute(
                f"""
                SELECT {_EVENTS_SELECT_COLS}
                FROM events_log
                WHERE timestamp >= ? AND timestamp <= ?
                ORDER BY timestamp ASC, id ASC
                """,
                (since_norm, until_norm),
            ).fetchall()

            prior_row = conn.execute(
                f"""
                SELECT {_EVENTS_SELECT_COLS}
                FROM events_log
                WHERE timestamp < ?
                ORDER BY timestamp DESC, id DESC
                LIMIT 1
                """,
                (since_norm,),
            ).fetchone()

            return [_row_to_event(r) for r in rows], (_row_to_event(prior_row) if prior_row else None)
        finally:
            conn.close()
