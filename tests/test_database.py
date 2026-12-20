from src.database import DatabaseManager

def test_database_initialization(db_manager):
    """Ensures database is initialized with default schema and correct state single row."""
    state = db_manager.get_current_state()
    assert state.is_someone_home is False
    assert state.current_occupancy == 0
    assert state.last_updated != ""  # Should be populated with initial insert timestamp


def test_log_enter_event(db_manager):
    """Ensures entering increments occupancy and activates presence."""
    eid = db_manager.log_event("ENTER", tracker_id=1, confidence=0.92, session_id="test-session-123")
    assert eid > 0
    
    state = db_manager.get_current_state()
    assert state.is_someone_home is True
    assert state.current_occupancy == 1
    assert state.last_updated != ""

    events = db_manager.get_recent_events(limit=1)
    assert len(events) == 1
    assert events[0].event_type == "ENTER"
    assert events[0].tracker_id == 1
    assert events[0].confidence == 0.92
    assert events[0].session_id == "test-session-123"

def test_log_leave_event(db_manager):
    """Ensures leaving decrements occupancy correctly."""
    # First enter
    db_manager.log_event("ENTER", tracker_id=1)
    db_manager.log_event("ENTER", tracker_id=2)
    
    # Verify current occupancy
    assert db_manager.get_current_state().current_occupancy == 2
    
    # Leave 1 person
    db_manager.log_event("LEAVE", tracker_id=1)
    state = db_manager.get_current_state()
    assert state.is_someone_home is True
    assert state.current_occupancy == 1

    # Leave second person
    db_manager.log_event("LEAVE", tracker_id=2)
    state = db_manager.get_current_state()
    assert state.is_someone_home is False
    assert state.current_occupancy == 0

def test_log_leave_event_negative_safety(db_manager):
    """Ensures leaving doesn't result in negative occupancy numbers."""
    db_manager.log_event("LEAVE", tracker_id=1)
    state = db_manager.get_current_state()
    assert state.is_someone_home is False
    assert state.current_occupancy == 0

def test_force_reset_state(db_manager):
    """Ensures forced state updates function correctly and are recorded in the log."""
    db_manager.log_event("ENTER", tracker_id=1)
    
    # Force reset
    db_manager.force_reset_state(is_someone_home=True, current_occupancy=5)
    state = db_manager.get_current_state()
    assert state.is_someone_home is True
    assert state.current_occupancy == 5

    events = db_manager.get_recent_events(limit=5)
    assert events[0].event_type == "FORCE_RESET"

def test_log_event_numpy_types(db_manager):
    """Ensures that passing NumPy types (like np.int64 and np.float32) does not result in BLOB insertions."""
    import numpy as np

    # Use NumPy types
    np_tracker_id = np.int64(42)
    np_confidence = np.float32(0.85)

    eid = db_manager.log_event("ENTER", tracker_id=np_tracker_id, confidence=np_confidence)
    assert eid > 0

    # Ensure get_recent_events retrieves Python native int and float, not bytes or numpy types
    events = db_manager.get_recent_events(limit=1)
    assert len(events) == 1
    retrieved_tracker_id = events[0].tracker_id
    retrieved_confidence = events[0].confidence

    # Assert correct values and types
    assert retrieved_tracker_id == 42
    assert isinstance(retrieved_tracker_id, int)
    assert abs(retrieved_confidence - 0.85) < 1e-5
    assert isinstance(retrieved_confidence, float)


def test_database_get_current_state_empty(temp_dir):
    """Verifies that if presence_state table is queried but returns no rows, empty defaults are returned."""
    # Create a fresh db without initializing the row
    import os
    from src.database import DatabaseManager
    db_file = os.path.join(temp_dir, "empty_state.db")
    db = DatabaseManager(db_file)
    
    # Manually delete the default row that is inserted on init_db
    conn = db.get_connection()
    try:
        with conn:
            conn.execute("DELETE FROM presence_state;")
            conn.commit()
    finally:
        conn.close()
        
    state = db.get_current_state()
    assert state.is_someone_home is False
    assert state.current_occupancy == 0
    assert state.last_updated == ""

def test_log_event_with_telemetry(db_manager):
    """Ensures luminance and blur_metric telemetry are correctly recorded and retrieved."""
    import numpy as np

    eid = db_manager.log_event(
        "ENTER",
        tracker_id=10,
        confidence=0.89,
        session_id="session-abc",
        luminance=np.float32(42.5),
        blur_metric=np.float64(150.75)
    )
    assert eid > 0

    events = db_manager.get_recent_events(limit=1)
    assert len(events) == 1
    ev = events[0]
    assert ev.tracker_id == 10
    assert abs(ev.luminance - 42.5) < 1e-4
    assert abs(ev.blur_metric - 150.75) < 1e-4
    assert isinstance(ev.luminance, float)
    assert isinstance(ev.blur_metric, float)

def test_database_schema_migration_legacy_db(temp_dir):
    """Ensures that existing databases without luminance/blur_metric are automatically migrated."""
    import os
    import sqlite3
    from src.database import DatabaseManager

    legacy_db_path = os.path.join(temp_dir, "legacy_presence.db")
    
    # Create legacy table schema without luminance/blur_metric
    conn = sqlite3.connect(legacy_db_path)
    with conn:
        conn.execute("""
            CREATE TABLE presence_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                is_someone_home BOOLEAN NOT NULL DEFAULT 0,
                current_occupancy INTEGER NOT NULL DEFAULT 0,
                last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.execute("""
            CREATE TABLE events_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL CHECK(event_type IN ('ENTER', 'LEAVE', 'FORCE_RESET')),
                tracker_id INTEGER,
                confidence REAL,
                timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                snapshot_path TEXT,
                session_id TEXT
            );
        """)
        conn.execute("INSERT INTO presence_state (id, is_someone_home, current_occupancy) VALUES (1, 0, 0);")
        conn.commit()
    conn.close()

    # Now open with DatabaseManager (triggers init_db and migration)
    db = DatabaseManager(legacy_db_path)
    eid = db.log_event("ENTER", tracker_id=5, luminance=35.0, blur_metric=88.0)
    assert eid > 0

    events = db.get_recent_events(limit=1)
    assert len(events) == 1
    assert events[0].luminance == 35.0
    assert events[0].blur_metric == 88.0


def test_database_migration_preserves_rows_and_allows_porch_visit(temp_dir):
    """Ensures legacy CHECK constraints are rebuilt atomically without losing existing rows."""
    import os
    import sqlite3

    legacy_db_path = os.path.join(temp_dir, "legacy_check.db")
    conn = sqlite3.connect(legacy_db_path)
    with conn:
        conn.execute("""
            CREATE TABLE presence_state (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                is_someone_home BOOLEAN NOT NULL DEFAULT 0,
                current_occupancy INTEGER NOT NULL DEFAULT 0,
                last_updated DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
            );
        """)
        conn.execute("""
            CREATE TABLE events_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_type TEXT NOT NULL CHECK(event_type IN ('ENTER', 'LEAVE', 'FORCE_RESET')),
                tracker_id INTEGER,
                confidence REAL,
                timestamp DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
                snapshot_path TEXT,
                session_id TEXT,
                luminance REAL,
                blur_metric REAL
            );
        """)
        conn.execute("INSERT INTO presence_state (id, is_someone_home, current_occupancy) VALUES (1, 1, 2);")
        conn.execute(
            "INSERT INTO events_log (event_type, tracker_id, confidence, timestamp, luminance, blur_metric) "
            "VALUES ('ENTER', 7, 0.85, '2026-01-01T00:00:00', 60.0, 200.0);"
        )
        conn.commit()
    conn.close()

    db = DatabaseManager(legacy_db_path)
    state_before = db.get_current_state()
    assert state_before.current_occupancy == 2

    pv_id = db.log_event("PORCH_VISIT", tracker_id=8, confidence=0.6, roi_luminance=24.5)
    assert pv_id > 0

    state_after = db.get_current_state()
    assert state_after.current_occupancy == 2
    assert state_after.last_updated == state_before.last_updated

    events = db.get_recent_events(limit=5)
    assert len(events) == 2
    assert events[0].event_type == "PORCH_VISIT"
    assert events[0].roi_luminance == 24.5
    assert events[1].tracker_id == 7

    conn = db.get_connection()
    journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
    conn.close()
    assert journal_mode.lower() == "wal"


def test_database_impute_missing_arrivals(db_manager):
    """When LEAVE occurs at occupancy 0 with impute_missing_arrivals=True, INFERRED_ENTER is logged first."""
    db_manager.log_event("LEAVE", tracker_id=12, confidence=0.77, roi_luminance=30.0, impute_missing_arrivals=True)
    state = db_manager.get_current_state()
    assert state.current_occupancy == 0
    assert state.is_someone_home is False

    events = db_manager.get_recent_events(limit=5)
    assert len(events) == 2
    types = {e.event_type for e in events}
    assert types == {"LEAVE", "INFERRED_ENTER"}


def test_database_connection_sets_synchronous_normal(db_manager):
    """PRAGMA synchronous is per-connection in SQLite; get_connection must set NORMAL (1)."""
    conn = db_manager.get_connection()
    try:
        sync_val = conn.execute("PRAGMA synchronous;").fetchone()[0]
    finally:
        conn.close()
    assert sync_val == 1
