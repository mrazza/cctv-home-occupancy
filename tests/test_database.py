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


def test_database_event_transitions_trajectory_and_clip_update(db_manager):
    """Records occupancy_before/after, reason, trajectory, and supports updating clip_path."""
    eid1 = db_manager.log_event(
        "ENTER",
        tracker_id=3,
        confidence=0.91,
        reason="corridor_cross",
        frame_width=1280,
        frame_height=720,
        first_point=[400.0, 600.0],
        last_point=[640.0, 300.0],
        trajectory=[[400.0, 600.0], [520.0, 450.0], [640.0, 300.0]],
    )
    eid2 = db_manager.log_event("LEAVE", tracker_id=3, confidence=0.88, reason="doorway_emergence")
    db_manager.update_event_clip_path(eid1, "diagnostics/clips/enter_id3.mp4")

    ev1 = db_manager.get_event_by_id(eid1)
    assert ev1 is not None
    assert ev1.occupancy_before == 0
    assert ev1.occupancy_after == 1
    assert ev1.reason == "corridor_cross"
    assert ev1.clip_path == "diagnostics/clips/enter_id3.mp4"
    assert ev1.frame_width == 1280
    assert ev1.frame_height == 720
    assert ev1.first_point == [400.0, 600.0]
    assert ev1.last_point == [640.0, 300.0]
    assert ev1.trajectory == [[400.0, 600.0], [520.0, 450.0], [640.0, 300.0]]

    ev2 = db_manager.get_event_by_id(eid2)
    assert ev2.occupancy_before == 1
    assert ev2.occupancy_after == 0


def test_database_inferred_enter_transitions(db_manager):
    """LEAVE at occupancy 0 with imputation logs INFERRED_ENTER 0->1 then LEAVE 1->0."""
    leave_id = db_manager.log_event("LEAVE", tracker_id=15, impute_missing_arrivals=True)
    events = db_manager.get_recent_events(limit=5)
    assert len(events) == 2
    by_type = {e.event_type: e for e in events}
    assert by_type["INFERRED_ENTER"].occupancy_before == 0
    assert by_type["INFERRED_ENTER"].occupancy_after == 1
    assert "Inferred" in by_type["INFERRED_ENTER"].reason
    assert by_type["LEAVE"].id == leave_id
    assert by_type["LEAVE"].occupancy_before == 1
    assert by_type["LEAVE"].occupancy_after == 0


def test_database_adjust_occupancy_atomic_and_clamped(db_manager):
    """adjust_occupancy increments/decrements atomically and clamps at 0."""
    eid1, st1 = db_manager.adjust_occupancy(1, reason="Quick +1")
    assert st1.current_occupancy == 1
    assert st1.is_someone_home is True
    ev1 = db_manager.get_event_by_id(eid1)
    assert ev1.event_type == "FORCE_RESET"
    assert ev1.occupancy_before == 0
    assert ev1.occupancy_after == 1
    assert ev1.reason == "Quick +1"

    eid2, st2 = db_manager.adjust_occupancy(-1)
    assert st2.current_occupancy == 0
    assert st2.is_someone_home is False
    assert db_manager.get_event_by_id(eid2).reason == "Manual adjustment (-1)"

    eid3, st3 = db_manager.adjust_occupancy(-1)
    assert st3.current_occupancy == 0
    assert st3.is_someone_home is False
    ev3 = db_manager.get_event_by_id(eid3)
    assert ev3.occupancy_before == 0
    assert ev3.occupancy_after == 0


def test_database_force_reset_normalizes_and_records_reason(db_manager):
    """force_reset_state normalizes contradictory args and records occupancy transition + reason."""
    db_manager.log_event("ENTER", tracker_id=1)
    eid = db_manager.force_reset_state(is_someone_home=False, current_occupancy=3, reason="Everyone left")
    state = db_manager.get_current_state()
    assert state.is_someone_home is False
    assert state.current_occupancy == 0
    ev = db_manager.get_event_by_id(eid)
    assert ev.occupancy_before == 1
    assert ev.occupancy_after == 0
    assert ev.reason == "Everyone left"


def test_database_query_events_filters_and_cursor(db_manager):
    """query_events supports event_type, session_id, since/until, low_light_only, offset, and before_id."""
    e1 = db_manager.log_event("ENTER", tracker_id=1, session_id="s1", luminance=100.0)
    e2 = db_manager.log_event("PORCH_VISIT", tracker_id=2, session_id="s1", luminance=30.0)
    e3 = db_manager.log_event("LEAVE", tracker_id=1, session_id="s2", roi_luminance=20.0, luminance=90.0)
    e4 = db_manager.log_event("ENTER", tracker_id=3, session_id="s2", luminance=80.0)

    # Filter by event_types
    evs, total = db_manager.query_events(event_types=["ENTER", "PORCH_VISIT"])
    assert total == 3
    assert [e.id for e in evs] == [e4, e2, e1]

    # Filter by session_id
    evs, total = db_manager.query_events(session_id="s1")
    assert total == 2
    assert [e.id for e in evs] == [e2, e1]

    # Filter by low_light_only (uses COALESCE(roi_luminance, luminance))
    evs, total = db_manager.query_events(low_light_only=True, low_light_threshold=50.0)
    assert total == 2
    assert [e.id for e in evs] == [e3, e2]

    # Cursor pagination with before_id
    evs, total = db_manager.query_events(before_id=e3, limit=10)
    assert total == 4
    assert [e.id for e in evs] == [e2, e1]

    # Offset pagination
    evs, total = db_manager.query_events(limit=2, offset=1)
    assert total == 4
    assert [e.id for e in evs] == [e3, e2]


def test_database_migration_adds_all_new_columns(temp_dir):
    """Legacy DB missing new columns is migrated cleanly without losing data."""
    import os
    import sqlite3

    legacy_path = os.path.join(temp_dir, "legacy_full.db")
    conn = sqlite3.connect(legacy_path)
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
        conn.execute("INSERT INTO presence_state (id, is_someone_home, current_occupancy) VALUES (1, 1, 1);")
        conn.execute("INSERT INTO events_log (event_type, tracker_id, timestamp) VALUES ('ENTER', 9, '2026-06-01T12:00:00');")
    conn.close()

    db = DatabaseManager(legacy_path)
    events = db.get_recent_events(limit=5)
    assert len(events) == 1
    assert events[0].tracker_id == 9
    assert events[0].clip_path is None
    assert events[0].trajectory is None

    new_id = db.log_event("LEAVE", tracker_id=9, reason="test", trajectory=[[1.0, 2.0]])
    ev = db.get_event_by_id(new_id)
    assert ev.occupancy_before == 1
    assert ev.occupancy_after == 0
    assert ev.trajectory == [[1.0, 2.0]]


def test_database_backfill_clip_paths_idempotent(temp_dir):
    """Startup backfill populates clip_path for exact and microsecond-drifted legacy rows only."""
    import os
    import sqlite3

    clip_dir = os.path.join(temp_dir, "clips")
    os.makedirs(clip_dir, exist_ok=True)
    exact_clip = os.path.join(clip_dir, "leave_id1417_20261219_214713_042623.mp4")
    drifted_clip = os.path.join(clip_dir, "enter_id99_20261219_100000_999999.mp4")
    with open(exact_clip, "wb") as f:
        f.write(b"exact")
    with open(drifted_clip, "wb") as f:
        f.write(b"drifted")

    db_path = os.path.join(temp_dir, "backfill.db")
    conn = sqlite3.connect(db_path)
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
        conn.execute("INSERT INTO presence_state (id, is_someone_home, current_occupancy) VALUES (1, 0, 0);")
        conn.execute(
            "INSERT INTO events_log (event_type, tracker_id, snapshot_path) VALUES "
            "('LEAVE', 1417, 'snapshots/leave_id1417_20261219_214713_042623.jpg'), "
            "('ENTER', 99, 'snapshots/enter_id99_20261219_100000_111111.jpg'), "
            "('ENTER', 50, 'snapshots/enter_id50_20261219_110000_000000.jpg'), "
            "('FORCE_RESET', NULL, NULL);"
        )
    conn.close()

    # Startup with clip_dir triggers migration + backfill
    db = DatabaseManager(db_path, clip_dir=clip_dir)
    events = {e.id: e for e in db.get_recent_events(limit=10)}
    assert events[1].clip_path == exact_clip
    assert events[2].clip_path == drifted_clip
    assert events[3].clip_path is None  # no clip on disk
    assert events[4].clip_path is None  # FORCE_RESET, no snapshot_path

    # Idempotent: re-running backfill updates 0 rows
    assert db.backfill_clip_paths(clip_dir) == 0


def test_database_backfill_clip_paths_single_pass_performance(temp_dir):
    """Single-pass ClipDirIndex backfills hundreds of rows and clips quickly and accurately."""
    import os
    import time

    clip_dir = os.path.join(temp_dir, "many_clips")
    os.makedirs(clip_dir, exist_ok=True)
    for i in range(200):
        clip_name = f"enter_id{i}_20261219_{i // 60:02d}{i % 60:02d}00_000001.mp4"
        with open(os.path.join(clip_dir, clip_name), "wb") as f:
            f.write(b"x")

    db_path = os.path.join(temp_dir, "many.db")
    db = DatabaseManager(db_path)
    conn = db.get_connection()
    with conn:
        rows = [
            (
                "ENTER",
                i,
                f"snapshots/enter_id{i}_20261219_{i // 60:02d}{i % 60:02d}00_999999.jpg"
                if i < 200
                else f"snapshots/leave_id{i}_20261219_230000_000000.jpg",
            )
            for i in range(500)
        ]
        conn.executemany(
            "INSERT INTO events_log (event_type, tracker_id, snapshot_path) VALUES (?, ?, ?)",
            rows,
        )
        conn.commit()
    conn.close()

    t0 = time.monotonic()
    updated = db.backfill_clip_paths(clip_dir)
    elapsed = time.monotonic() - t0
    assert updated == 200
    assert elapsed < 0.5
    assert db.backfill_clip_paths(clip_dir) == 0


def test_database_backfill_does_not_match_different_time_same_day(temp_dir):
    """backfill_clip_paths only matches exact or same-second drifted clips, never different times on the same day."""
    import os

    clip_dir = os.path.join(temp_dir, "clips_strict")
    os.makedirs(clip_dir, exist_ok=True)
    # Later clip reusing tracker_id 1417 on the same day
    later_clip = os.path.join(clip_dir, "leave_id1417_20261219_220000_000000.mp4")
    with open(later_clip, "wb") as f:
        f.write(b"later")

    db_path = os.path.join(temp_dir, "strict.db")
    db = DatabaseManager(db_path)
    eid = db.log_event("LEAVE", tracker_id=1417, snapshot_path="snapshots/leave_id1417_20261219_100000_000000.jpg")
    assert db.backfill_clip_paths(clip_dir) == 0
    assert db.get_event_by_id(eid).clip_path is None


def test_database_force_reset_normalizes_true_zero_and_cursor_order(db_manager):
    """force_reset_state(True, 0) normalizes to (True, 1); before_id orders strictly by id DESC."""
    eid = db_manager.force_reset_state(is_someone_home=True, current_occupancy=0, reason="check")
    state = db_manager.get_current_state()
    assert state.is_someone_home is True
    assert state.current_occupancy == 1
    assert db_manager.get_event_by_id(eid).occupancy_after == 1

    # Insert rows with reversed timestamps (simulating DST fallback / clock jump)
    conn = db_manager.get_connection()
    with conn:
        conn.execute(
            "INSERT INTO events_log (event_type, timestamp) VALUES ('ENTER', '2026-11-01T01:55:00'), "
            "('ENTER', '2026-11-01T01:10:00'), ('ENTER', '2026-11-01T01:30:00')"
        )
        conn.commit()
    ids = [r[0] for r in conn.execute("SELECT id FROM events_log ORDER BY id DESC").fetchall()]
    conn.close()

    # before_id cursor must return rows strictly ordered by id DESC regardless of timestamp
    evs, _ = db_manager.query_events(before_id=ids[0], limit=10)
    assert [e.id for e in evs] == ids[1:]
