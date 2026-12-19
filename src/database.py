import os
import sqlite3
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List
from src.types import PresenceState, DatabaseEvent

class DatabaseManager:
    def __init__(self, db_path: str):
        """
        Initializes the DatabaseManager, creating parent directories for the SQLite file if needed,
        and triggers table initialization and schema migration.
        """
        self.db_path = db_path
        # Create parent directory if needed
        db_dir = os.path.dirname(self.db_path)
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
        self.init_db()

    def get_connection(self) -> sqlite3.Connection:
        """
        Establishes a connection to the SQLite database.
        Enables foreign key constraints and sets sqlite3.Row row factory for column access.
        """
        # Enable foreign keys and autocommit/concurrency tuning for SQLite
        conn = sqlite3.connect(self.db_path, timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        return conn

    def init_db(self):
        """
        Initializes the database schema by creating presence_state and events_log tables.
        Also inserts initial default state row if not already present, enables WAL mode,
        creates query indexes, and applies automatic schema migrations (telemetry columns
        and expanded event_type CHECK constraints for PORCH_VISIT / INFERRED_ENTER).
        """
        conn = self.get_connection()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute("PRAGMA synchronous = NORMAL;")
            with conn:
                # Table 1: presence_state (Single row table)
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS presence_state (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        is_someone_home BOOLEAN NOT NULL DEFAULT 0,
                        current_occupancy INTEGER NOT NULL DEFAULT 0,
                        last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
                    );
                """)
                
                # Ensure the single row exists
                conn.execute("""
                    INSERT OR IGNORE INTO presence_state (id, is_someone_home, current_occupancy)
                    VALUES (1, 0, 0);
                """)

                # Table 2: events_log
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
                        roi_luminance REAL
                    );
                """)

                # Schema migration check: rebuild table if legacy CHECK constraint lacks PORCH_VISIT / INFERRED_ENTER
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
                            roi_luminance REAL
                        );
                    """)
                    target_cols = [
                        "id", "event_type", "tracker_id", "confidence", "timestamp",
                        "snapshot_path", "session_id", "luminance", "blur_metric", "roi_luminance"
                    ]
                    select_exprs = [col if col in existing_cols else f"NULL AS {col}" for col in target_cols]
                    conn.execute(
                        f"INSERT INTO events_log_new ({', '.join(target_cols)}) "
                        f"SELECT {', '.join(select_exprs)} FROM events_log;"
                    )
                    conn.execute("DROP TABLE events_log;")
                    conn.execute("ALTER TABLE events_log_new RENAME TO events_log;")
                else:
                    if "luminance" not in existing_cols:
                        conn.execute("ALTER TABLE events_log ADD COLUMN luminance REAL;")
                    if "blur_metric" not in existing_cols:
                        conn.execute("ALTER TABLE events_log ADD COLUMN blur_metric REAL;")
                    if "roi_luminance" not in existing_cols:
                        conn.execute("ALTER TABLE events_log ADD COLUMN roi_luminance REAL;")

                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_log_timestamp
                    ON events_log(timestamp DESC, id DESC);
                """)
                conn.execute("""
                    CREATE INDEX IF NOT EXISTS idx_events_log_session
                    ON events_log(session_id);
                """)

                conn.commit()
        finally:
            conn.close()

    def get_current_state(self) -> PresenceState:
        """
        Fetches the current household presence state from the presence_state table.
        
        Returns:
            PresenceState representing current occupancy count and home/away status.
        """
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

    def log_event(self, event_type: str, tracker_id: Optional[int] = None, 
                  confidence: Optional[float] = None, snapshot_path: Optional[str] = None,
                  session_id: Optional[str] = None, luminance: Optional[float] = None,
                  blur_metric: Optional[float] = None, roi_luminance: Optional[float] = None,
                  impute_missing_arrivals: bool = False) -> int:
        """
        Logs an event to the database and atomically updates occupancy and presence status.
        PORCH_VISIT and INFERRED_ENTER do not alter occupancy directly.
        When event_type == 'LEAVE' and impute_missing_arrivals=True while occupancy is 0,
        an INFERRED_ENTER record is inserted first to maintain conservation of presence.
        """
        # Convert any numpy integers/floats or other convertible types to standard python types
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
            
        conn = self.get_connection()
        try:
            with conn:
                now = datetime.now().isoformat()

                # Impute missing arrival when leaving from empty state
                if event_type == "LEAVE" and impute_missing_arrivals:
                    occ_row = conn.execute(
                        "SELECT current_occupancy FROM presence_state WHERE id = 1"
                    ).fetchone()
                    if occ_row and occ_row["current_occupancy"] == 0:
                        conn.execute("""
                            INSERT INTO events_log (event_type, tracker_id, confidence, timestamp, snapshot_path, session_id, luminance, blur_metric, roi_luminance)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, ("INFERRED_ENTER", None, None, now, None, session_id, luminance, blur_metric, roi_luminance))
                
                # Determine change in occupancy
                delta = 0
                if event_type == "ENTER":
                    delta = 1
                elif event_type == "LEAVE":
                    delta = -1
                    
                # Log the event
                cursor = conn.execute("""
                    INSERT INTO events_log (event_type, tracker_id, confidence, timestamp, snapshot_path, session_id, luminance, blur_metric, roi_luminance)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (event_type, tracker_id, confidence, now, snapshot_path, session_id, luminance, blur_metric, roi_luminance))
                event_id = cursor.lastrowid
                
                # Update state atomically only when occupancy changes (preserve last_updated on PORCH_VISIT)
                if delta != 0:
                    conn.execute("""
                        UPDATE presence_state
                        SET current_occupancy = MAX(0, current_occupancy + ?),
                            is_someone_home = CASE WHEN MAX(0, current_occupancy + ?) > 0 THEN 1 ELSE 0 END,
                            last_updated = ?
                        WHERE id = 1
                    """, (delta, delta, now))
                
                conn.commit()
                return event_id
        finally:
            conn.close()

    def force_reset_state(self, is_someone_home: bool, current_occupancy: int) -> int:
        """Forces a reset on state for reconciliation purposes and logs a FORCE_RESET event."""
        conn = self.get_connection()
        try:
            with conn:
                now = datetime.now().isoformat()
                
                # Log the reset event
                cursor = conn.execute("""
                    INSERT INTO events_log (event_type, tracker_id, confidence, timestamp, snapshot_path)
                    VALUES (?, ?, ?, ?, ?)
                """, ("FORCE_RESET", None, None, now, None))
                event_id = cursor.lastrowid
                
                # Update state
                conn.execute("""
                    UPDATE presence_state
                    SET is_someone_home = ?,
                        current_occupancy = ?,
                        last_updated = ?
                    WHERE id = 1
                """, (1 if is_someone_home else 0, max(0, current_occupancy), now))
                
                conn.commit()
                return event_id
        finally:
            conn.close()

    def get_recent_events(self, limit: int = 10) -> List[DatabaseEvent]:
        """
        Retrieves a list of recent database event log entries, sorted newest first.

        Args:
            limit: The maximum number of entries to retrieve.

        Returns:
            List of DatabaseEvent objects.
        """
        conn = self.get_connection()
        try:
            cursor = conn.execute("""
                SELECT id, event_type, tracker_id, confidence, timestamp, snapshot_path, session_id, luminance, blur_metric, roi_luminance
                FROM events_log
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            return [
                DatabaseEvent(
                    id=row["id"],
                    event_type=row["event_type"],
                    tracker_id=row["tracker_id"],
                    confidence=row["confidence"],
                    timestamp=row["timestamp"],
                    snapshot_path=row["snapshot_path"],
                    session_id=row["session_id"],
                    luminance=row["luminance"],
                    blur_metric=row["blur_metric"],
                    roi_luminance=row["roi_luminance"]
                )
                for row in rows
            ]
        finally:
            conn.close()
