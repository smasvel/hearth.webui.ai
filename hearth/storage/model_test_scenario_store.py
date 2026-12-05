"""PostgreSQL storage for built-in model test catalog and user-authored test scenarios."""
import json
import time
import uuid

from hearth.storage import database


def init_db():
    with database.connect() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_test_scenarios (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                prompt TEXT NOT NULL,
                expected_answer TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'contains'
                    CHECK (match_mode IN ('contains', 'exact')),
                enabled BOOLEAN NOT NULL DEFAULT TRUE,
                created_by TEXT REFERENCES users(id) ON DELETE SET NULL,
                created_at DOUBLE PRECISION NOT NULL,
                updated_at DOUBLE PRECISION NOT NULL
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_model_test_scenarios_enabled ON model_test_scenarios(enabled, updated_at DESC)")
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_test_catalog (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                description TEXT NOT NULL,
                test_type TEXT NOT NULL,
                type_label TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'Normal',
                suites JSONB NOT NULL DEFAULT '[]'::jsonb,
                source TEXT NOT NULL DEFAULT 'built-in',
                sort_order INTEGER NOT NULL DEFAULT 0,
                enabled BOOLEAN NOT NULL DEFAULT TRUE
            )
        """)
        conn.execute("CREATE INDEX IF NOT EXISTS idx_model_test_catalog_type ON model_test_catalog(test_type, sort_order, id)")
        if database.MODEL_TEST_CATALOG_SEED_PATH.is_file():
            conn.execute(database.MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding="utf-8"))


def seed_builtin_catalog():
    """Apply model_test_catalog_seed.sql idempotently into PostgreSQL."""
    if not database.MODEL_TEST_CATALOG_SEED_PATH.is_file():
        return 0
    with database.connect() as conn:
        conn.execute(database.MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding="utf-8"))
        row = conn.execute("SELECT COUNT(*) AS c FROM model_test_catalog").fetchone()
    return int(row["c"]) if row else 0


def list_builtin_catalog():
    """Return built-in model test scenarios persisted in PostgreSQL."""
    with database.connect() as conn:
        rows = conn.execute(
            "SELECT id, name, description, test_type, type_label, mode, suites, source, enabled "
            "FROM model_test_catalog ORDER BY sort_order ASC, id ASC"
        ).fetchall()
        if not rows and database.MODEL_TEST_CATALOG_SEED_PATH.is_file():
            conn.execute(database.MODEL_TEST_CATALOG_SEED_PATH.read_text(encoding="utf-8"))
            rows = conn.execute(
                "SELECT id, name, description, test_type, type_label, mode, suites, source, enabled "
                "FROM model_test_catalog ORDER BY sort_order ASC, id ASC"
            ).fetchall()
    out = []
    for row in rows:
        suites = row["suites"]
        if isinstance(suites, str):
            try:
                suites = json.loads(suites)
            except ValueError:
                suites = []
        out.append({
            "id": row["id"],
            "name": row["name"],
            "description": row["description"],
            "type": row["test_type"],
            "type_label": row["type_label"],
            "modes": row["mode"],
            "suites": list(suites) if isinstance(suites, list) else [],
            "source": row["source"] or "built-in",
            "enabled": bool(row["enabled"]),
        })
    return out


def list_scenarios(*, enabled_only=False, owner_id=None):
    query = "SELECT * FROM model_test_scenarios WHERE created_by IS NOT DISTINCT FROM %s"
    if enabled_only:
        query += " AND enabled=TRUE"
    query += " ORDER BY updated_at DESC, name ASC"
    with database.connect() as conn:
        return [dict(row) for row in conn.execute(query, (owner_id,)).fetchall()]


def get_scenario(scenario_id, *, owner_id=None):
    with database.connect() as conn:
        row = conn.execute("SELECT * FROM model_test_scenarios WHERE id=%s AND created_by IS NOT DISTINCT FROM %s", (scenario_id, owner_id)).fetchone()
    return dict(row) if row else None


def save_scenario(*, name, prompt, expected_answer, match_mode='contains',
                  created_by=None, scenario_id=None, enabled=True):
    now = time.time()
    scenario_id = scenario_id or uuid.uuid4().hex
    with database.connect() as conn:
        existing = conn.execute("SELECT created_by FROM model_test_scenarios WHERE id=%s FOR UPDATE",
                                (scenario_id,)).fetchone()
        if existing and existing["created_by"] != created_by:
            return None
        if existing:
            conn.execute("""UPDATE model_test_scenarios SET name=%s, prompt=%s,
                expected_answer=%s, match_mode=%s, enabled=%s, updated_at=%s WHERE id=%s""",
                (name, prompt, expected_answer, match_mode, enabled, now, scenario_id))
        else:
            conn.execute("""INSERT INTO model_test_scenarios
                (id,name,prompt,expected_answer,match_mode,enabled,created_by,created_at,updated_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                (scenario_id, name, prompt, expected_answer, match_mode, enabled,
                 created_by, now, now))
    return get_scenario(scenario_id, owner_id=created_by)


def set_enabled(scenario_id, enabled, *, owner_id=None):
    with database.connect() as conn:
        row = conn.execute("""UPDATE model_test_scenarios SET enabled=%s, updated_at=%s
            WHERE id=%s AND created_by IS NOT DISTINCT FROM %s RETURNING *""", (enabled, time.time(), scenario_id, owner_id)).fetchone()
    return dict(row) if row else None


def delete_scenario(scenario_id, *, owner_id=None):
    with database.connect() as conn:
        return conn.execute("DELETE FROM model_test_scenarios "
                            "WHERE id=%s AND created_by IS NOT DISTINCT FROM %s RETURNING id",
                            (scenario_id, owner_id)).fetchone() is not None
