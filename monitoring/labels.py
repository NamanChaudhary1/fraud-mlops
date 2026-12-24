import argparse
import csv
import math
import time
from pathlib import Path

from src.traffic import attach_labels


def reveal(path, database, now):
    ready = []
    pending = 0
    with path.open(newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != ["transaction_id", "Class", "available_at"]:
            raise ValueError("Expected transaction_id,Class,available_at")
        for row in reader:
            transaction_id = row["transaction_id"]
            available = float(row["available_at"])
            if not transaction_id or row["Class"] not in ("0", "1") or not math.isfinite(available):
                raise ValueError(f"Invalid label on line {reader.line_num}")
            if available <= now:
                ready.append((transaction_id, int(row["Class"])))
            else:
                pending += 1
    added, duplicates, missing = attach_labels(database, ready)
    return added, duplicates, missing, pending


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=Path)
    parser.add_argument("--db", type=Path, default=Path("monitoring/traffic/predictions.sqlite3"))
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("Prediction database not found. Start the API first.")
    added, duplicates, missing, pending = reveal(args.file, args.db, time.time())
    print(f"Attached {added}, already labeled {duplicates}, missing or expired {missing}, pending {pending}")
    return int(missing > 0)


if __name__ == "__main__":
    raise SystemExit(main())
