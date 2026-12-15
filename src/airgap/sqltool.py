"""A read-only SQL tool over the mission-log database, safe to hand to an LLM.

Three independent guards, so a mistake in one does not open the database to writes:
1. the file is opened with SQLite's read-only URI mode (mode=ro);
2. an authorizer allows only reading actions (SELECT, column reads, functions, CTEs) and denies
   everything else: INSERT/UPDATE/DELETE, DDL, PRAGMA, ATTACH, transactions;
3. one statement per call, a row cap and a time limit (a progress handler aborts long queries).
"""
import sqlite3
import time

ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION,
           getattr(sqlite3, "SQLITE_RECURSIVE", 33)}


class SQLToolError(Exception):
    pass


class ReadOnlySQL:
    def __init__(self, path, max_rows=50, timeout_s=3.0):
        self.path, self.max_rows, self.timeout_s = path, max_rows, timeout_s
        self.con = sqlite3.connect(f"file:{path}?mode=ro", uri=True, check_same_thread=False)
        self._schema = self._read_schema()          # read before the authorizer locks sqlite_master use down
        self.con.set_authorizer(self._authorize)
        self._deadline = None
        self.con.set_progress_handler(self._tick, 1000)

    def _authorize(self, action, arg1, arg2, dbname, source):
        if action in ALLOWED:
            return sqlite3.SQLITE_OK
        return sqlite3.SQLITE_DENY

    def _tick(self):
        return 1 if self._deadline and time.monotonic() > self._deadline else 0

    def _read_schema(self):
        rows = self.con.execute("SELECT sql FROM sqlite_master WHERE type='table' AND name != 'meta' "
                                "ORDER BY rowid").fetchall()
        return "\n".join(r[0].strip() + ";" for r in rows)

    def schema(self):
        return self._schema

    def run(self, sql):
        """Returns (columns, rows, truncated). Raises SQLToolError with a message the model can act on."""
        q = sql.strip().rstrip(";").strip()
        if not q:
            raise SQLToolError("empty query")
        if ";" in q:
            raise SQLToolError("only one statement per call is allowed")
        if not q.split(None, 1)[0].upper() in ("SELECT", "WITH"):
            raise SQLToolError("only SELECT queries are allowed (the database is read-only)")
        self._deadline = time.monotonic() + self.timeout_s
        try:
            cur = self.con.execute(q)
            rows = cur.fetchmany(self.max_rows + 1)
        except sqlite3.DatabaseError as e:
            msg = str(e)
            if msg == "interrupted":
                msg = f"query took longer than {self.timeout_s:.0f} s and was stopped"
            elif "not authorized" in msg:
                msg = "not authorized: the database is read-only"
            raise SQLToolError(msg) from None
        finally:
            self._deadline = None
        cols = [d[0] for d in cur.description or []]
        return cols, rows[: self.max_rows], len(rows) > self.max_rows

    def close(self):
        self.con.close()


def format_result(cols, rows, truncated, max_chars=2500):
    if not rows:
        return "(no rows)"
    lines = [" | ".join(cols)] + [" | ".join("NULL" if v is None else str(v) for v in r) for r in rows]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[:max_chars].rsplit("\n", 1)[0] + "\n… (output cut; add filters, aggregates or LIMIT)"
    elif truncated:
        text += f"\n… (only the first {len(rows)} rows shown; add filters, aggregates or LIMIT)"
    return text
