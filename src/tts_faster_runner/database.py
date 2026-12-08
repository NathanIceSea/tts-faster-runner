from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid

from .messages import Text

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, transcript TEXT NOT NULL, note TEXT NOT NULL,
    source TEXT NOT NULL, duration REAL NOT NULL, sample_rate INTEGER NOT NULL,
    created_at TEXT NOT NULL, origin TEXT
);
CREATE TABLE IF NOT EXISTS voices (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, model_id TEXT NOT NULL,
    runtime TEXT NOT NULL, params TEXT NOT NULL,
    sample_id TEXT REFERENCES samples(id) ON DELETE RESTRICT,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS locations (model_id TEXT PRIMARY KEY, paths TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS downloads (model_id TEXT PRIMARY KEY, finished_at TEXT NOT NULL);
"""
COLUMNS = {
    "samples": ("name", "transcript", "note", "source", "duration", "sample_rate", "created_at", "origin"),
    "voices": ("name", "model_id", "runtime", "params", "sample_id", "created_at"),
}
JSON_COLUMNS = {"origin", "runtime", "params", "paths"}
ORDER = {"samples": "created_at DESC, id", "voices": "name, id"}


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunnerError(Exception):
    """A failure to report to whoever asked. The message is a Text, put into words when the response is written."""

    def __init__(self, message, code="invalid_request", status=400):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status


def _decode(row):
    return {key: json.loads(value) if key in JSON_COLUMNS and value is not None else value
            for key, value in dict(row).items()}


def _encode(key, value):
    return json.dumps(value, ensure_ascii=False) if key in JSON_COLUMNS and value is not None else value


class Database:
    def __init__(self, path: Path):
        self.path = path
        db = sqlite3.connect(path)
        try:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript(SCHEMA)
        finally:
            db.close()

    @contextmanager
    def connect(self, write=False):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                db.execute("BEGIN IMMEDIATE" if write else "BEGIN")
                yield db
        finally:
            db.close()

    def list(self, table, db):
        return [_decode(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY {ORDER[table]}")]

    def get(self, table, key, db):
        assert table in COLUMNS
        row = db.execute(f"SELECT * FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            raise RunnerError(Text("error.notFound"), "not_found", 404)
        return _decode(row)

    def add(self, table, data, db, key=None):
        columns = ("id", *COLUMNS[table])
        key = key or uuid.uuid4().hex
        values = {"id": key, "created_at": now(), **data}
        db.execute(f"INSERT INTO {table} ({', '.join(columns)}) VALUES ({', '.join('?' for _ in columns)})",
                   [_encode(column, values.get(column)) for column in columns])
        return self.get(table, key, db)

    def update(self, table, key, data, db):
        assert set(data).issubset(COLUMNS[table])
        self.get(table, key, db)
        fields = ", ".join(f"{column}=?" for column in data)
        db.execute(f"UPDATE {table} SET {fields} WHERE id=?",
                   (*(_encode(column, value) for column, value in data.items()), key))
        return self.get(table, key, db)

    def delete(self, table, key, db):
        self.get(table, key, db)
        try:
            db.execute(f"DELETE FROM {table} WHERE id=?", (key,))
        except sqlite3.IntegrityError as exc:
            raise RunnerError(Text("error.inUse"), "in_use", 409) from exc

    def locations(self, db):
        return {row["model_id"]: json.loads(row["paths"]) for row in db.execute("SELECT * FROM locations")}

    def set_location(self, model_id, paths, db):
        db.execute("INSERT INTO locations (model_id, paths) VALUES (?, ?) "
                   "ON CONFLICT(model_id) DO UPDATE SET paths=excluded.paths",
                   (model_id, json.dumps(paths, ensure_ascii=False)))

    def remove_location(self, model_id, db):
        db.execute("DELETE FROM locations WHERE model_id=?", (model_id,))

    def downloaded(self, db):
        return {row["model_id"] for row in db.execute("SELECT model_id FROM downloads")}

    def mark_downloaded(self, model_id, db):
        db.execute("INSERT OR REPLACE INTO downloads (model_id, finished_at) VALUES (?, ?)", (model_id, now()))

    def forget_download(self, model_id, db):
        db.execute("DELETE FROM downloads WHERE model_id=?", (model_id,))
