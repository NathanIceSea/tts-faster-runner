from contextlib import contextmanager
from pathlib import Path
import sqlite3
import uuid

SCHEMA = """
CREATE TABLE IF NOT EXISTS samples (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, language TEXT NOT NULL,
    transcript TEXT NOT NULL, source TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS runtimes (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, model_id TEXT NOT NULL,
    directory TEXT NOT NULL, device TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS recipes (
    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
    language TEXT NOT NULL, speaker TEXT NOT NULL, instructions TEXT NOT NULL,
    sample_id TEXT REFERENCES samples(id) ON DELETE RESTRICT,
    speaker_only INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS voices (
    id TEXT PRIMARY KEY, name TEXT NOT NULL,
    runtime_id TEXT NOT NULL REFERENCES runtimes(id) ON DELETE RESTRICT,
    recipe_id TEXT NOT NULL REFERENCES recipes(id) ON DELETE RESTRICT
);
"""
COLUMNS = {
    "samples": ("name", "language", "transcript", "source"),
    "runtimes": ("name", "model_id", "directory", "device"),
    "recipes": ("name", "kind", "language", "speaker", "instructions", "sample_id", "speaker_only"),
    "voices": ("name", "runtime_id", "recipe_id"),
}


class RunnerError(Exception):
    def __init__(self, message, code="invalid_request", status=400):
        super().__init__(message)
        self.code = code
        self.status = status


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

    def list(self, table, db=None):
        if db is None:
            with self.connect() as db:
                return self.list(table, db)
        assert table in COLUMNS
        return [dict(row) for row in db.execute(f"SELECT * FROM {table} ORDER BY name, id")]

    def get(self, table, key, db):
        assert table in COLUMNS
        row = db.execute(f"SELECT * FROM {table} WHERE id=?", (key,)).fetchone()
        if row is None:
            raise RunnerError("所选项目不存在。", "not_found", 404)
        return dict(row)

    def add(self, table, data, db, key=None):
        columns = ("id", *COLUMNS[table])
        key = key or uuid.uuid4().hex
        values = {"id": key, **data}
        fields = ", ".join(columns)
        placeholders = ", ".join("?" for _ in columns)
        db.execute(f"INSERT INTO {table} ({fields}) VALUES ({placeholders})",
                   [values.get(field) for field in columns])
        return self.get(table, key, db)

    def update(self, table, key, data, db):
        assert set(data).issubset(COLUMNS[table])
        self.get(table, key, db)
        fields = ", ".join(f"{column}=?" for column in data)
        db.execute(f"UPDATE {table} SET {fields} WHERE id=?", (*data.values(), key))
        return self.get(table, key, db)

    def delete(self, table, key, db):
        self.get(table, key, db)
        try:
            db.execute(f"DELETE FROM {table} WHERE id=?", (key,))
        except sqlite3.IntegrityError as exc:
            raise RunnerError("这个项目仍在使用中。请先替换引用。", "in_use", 409) from exc
