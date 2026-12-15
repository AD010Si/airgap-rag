import os
import sqlite3
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
from airgap.agent import parse_refs  # noqa: E402
from airgap.sqltool import ReadOnlySQL, SQLToolError, format_result  # noqa: E402
from make_mission_db import build  # noqa: E402


@pytest.fixture(scope="module")
def db(tmp_path_factory):
    path = str(tmp_path_factory.mktemp("db") / "m.db")
    counts = build(path, seed=7)
    return path, counts


def test_generator_is_deterministic(db, tmp_path):
    path, counts = db
    other = str(tmp_path / "again.db")
    assert build(other, seed=7) == counts
    q = "SELECT * FROM casualties ORDER BY casualty_id"
    assert sqlite3.connect(path).execute(q).fetchall() == sqlite3.connect(other).execute(q).fetchall()


def test_select_works(db):
    t = ReadOnlySQL(db[0])
    cols, rows, trunc = t.run("SELECT COUNT(*) AS n FROM missions;")
    assert cols == ["n"] and rows[0][0] == db[1]["missions"] and not trunc
    assert "CREATE TABLE casualties" in t.schema() and "meta" not in t.schema()


@pytest.mark.parametrize("sql", [
    "INSERT INTO units VALUES ('x', 'x', 'x', 'x', NULL)",
    "DELETE FROM missions",
    "DROP TABLE units",
    "PRAGMA writable_schema = 1",
    "ATTACH DATABASE 'other.db' AS o",
    "SELECT 1; DELETE FROM missions",
    "WITH x AS (SELECT 1) DELETE FROM missions",
    "",
])
def test_writes_and_tricks_are_refused(db, sql):
    t = ReadOnlySQL(db[0])
    with pytest.raises(SQLToolError):
        t.run(sql)
    assert t.run("SELECT COUNT(*) FROM missions")[1][0][0] == db[1]["missions"]


def test_authorizer_blocks_even_without_keyword_check(db):
    t = ReadOnlySQL(db[0])
    with pytest.raises(sqlite3.DatabaseError):
        t.con.execute("DELETE FROM missions")


def test_runaway_query_is_stopped(db):
    t = ReadOnlySQL(db[0], timeout_s=0.5)
    with pytest.raises(SQLToolError, match="longer than"):
        t.run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) SELECT COUNT(*) FROM c")


def test_row_cap(db):
    t = ReadOnlySQL(db[0], max_rows=5)
    cols, rows, trunc = t.run("SELECT mission_id FROM missions")
    assert len(rows) == 5 and trunc
    assert "first 5 rows" in format_result(cols, rows, trunc)


def test_parse_refs():
    m, q, bad = parse_refs("Four were late [Q1]. Limit is one hour [M2][M1, M3]. See [Q4] and [M2, 9].", 3, 2)
    assert m == [2, 1, 3, 2] and q == [1] and bad == ["Q4", "M9"]
