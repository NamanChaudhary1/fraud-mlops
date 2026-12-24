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


def record(path, transaction_id, version, score, is_fraud, features):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute(
            """INSERT INTO predictions
               (transaction_id, received_at, model_version, score, is_fraud, features)
               VALUES (?, ?, ?, ?, ?, ?)""",
            (transaction_id, time.time(), version, score, is_fraud, json.dumps(features)),
        )
        db.execute("DELETE FROM predictions WHERE sequence <= last_insert_rowid() - 10000")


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
