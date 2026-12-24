import json
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import pandas as pd


def initialize(path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("""
            CREATE TABLE IF NOT EXISTS predictions (
                sequence INTEGER PRIMARY KEY,
                transaction_id TEXT NOT NULL UNIQUE,
                received_at REAL NOT NULL,
                model_version TEXT NOT NULL,
                score REAL NOT NULL,
                is_fraud INTEGER NOT NULL,
                features TEXT NOT NULL
            )
        """)
        db.execute("""
            CREATE TABLE IF NOT EXISTS labels (
                transaction_id TEXT PRIMARY KEY REFERENCES predictions(transaction_id) ON DELETE CASCADE,
                actual INTEGER NOT NULL CHECK (actual IN (0, 1)),
                labeled_at REAL NOT NULL
            )
        """)


def record(path, transaction_id, version, score, is_fraud, features):
    values = (transaction_id, time.time(), version, score, is_fraud, json.dumps(features))
    for attempt in range(3):
        try:
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("PRAGMA foreign_keys = ON")
                inserted = db.execute(
                    """INSERT INTO predictions
                       (transaction_id, received_at, model_version, score, is_fraud, features)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(transaction_id) DO NOTHING""",
                    values,
                )
                if inserted.rowcount:
                    db.execute("DELETE FROM predictions WHERE sequence <= last_insert_rowid() - 10000")
            return
        except sqlite3.OperationalError as error:
            if str(error) != "disk I/O error" or attempt == 2:
                raise
            time.sleep(0.1 * (attempt + 1))


def attach_labels(path, labels):
    """Apply a batch atomically and make retries safe."""
    added = duplicates = missing = 0
    with closing(sqlite3.connect(path)) as db, db:
        db.execute("PRAGMA foreign_keys = ON")
        db.execute("BEGIN IMMEDIATE")
        for transaction_id, actual in labels:
            if actual not in (0, 1):
                raise ValueError("Class must be 0 or 1")
            row = db.execute(
                """SELECT l.actual FROM predictions p
                   LEFT JOIN labels l USING (transaction_id)
                   WHERE p.transaction_id = ?""",
                (transaction_id,),
            ).fetchone()
            if row is None:
                missing += 1
            elif row[0] is None:
                db.execute(
                    "INSERT INTO labels VALUES (?, ?, ?)",
                    (transaction_id, actual, time.time()),
                )
                added += 1
            elif row[0] == actual:
                duplicates += 1
            else:
                raise ValueError(f"Conflicting label for {transaction_id}")
    return added, duplicates, missing


def performance(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute("""
            SELECT p.model_version, COUNT(*), SUM(p.is_fraud), SUM(l.actual),
                   SUM(p.is_fraud * l.actual)
            FROM predictions p JOIN labels l USING (transaction_id)
            GROUP BY p.model_version
            ORDER BY p.model_version
        """).fetchall()


def recent(path, limit):
    uri = Path(path).resolve().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = db.execute(
            """SELECT model_version, features FROM predictions
               WHERE model_version = (SELECT model_version FROM predictions
                                      ORDER BY sequence DESC LIMIT 1)
               ORDER BY sequence DESC LIMIT ?""",
            (limit,),
        ).fetchall()
    version = rows[0][0] if rows else None
    return version, pd.DataFrame(json.loads(features) for _, features in rows)
