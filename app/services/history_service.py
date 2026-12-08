import json
import sqlite3
import threading
from datetime import datetime, timezone
from typing import Any, Dict, List

from app.config import DB_PATH, FEATURE_NAMES


class HistoryService:
    """Lightweight SQLite persistence for Run Prediction history."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=5.0)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        """Create the prediction_history table if it does not exist."""
        with self._lock:
            if self._initialized and DB_PATH.exists():
                return
            with self._connect() as conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS prediction_history (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        source TEXT NOT NULL DEFAULT 'manual',
                        pelvic_incidence REAL NOT NULL,
                        pelvic_tilt REAL NOT NULL,
                        lumbar_lordosis_angle REAL NOT NULL,
                        sacral_slope REAL NOT NULL,
                        pelvic_radius REAL NOT NULL,
                        degree_spondylolisthesis REAL NOT NULL,
                        prediction TEXT NOT NULL,
                        probabilities_json TEXT NOT NULL,
                        clinical_flags_json TEXT NOT NULL,
                        created_at TEXT NOT NULL
                    );
                    """
                )
                conn.commit()
            self._initialized = True

    def save_prediction(
        self,
        features: Dict[str, float],
        result: Dict[str, Any],
        source: str = "manual",
    ) -> Dict[str, Any]:
        """Persist a single prediction result and return its row id and UTC timestamp."""
        self.init_db()
        created_at = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO prediction_history (
                        source,
                        pelvic_incidence,
                        pelvic_tilt,
                        lumbar_lordosis_angle,
                        sacral_slope,
                        pelvic_radius,
                        degree_spondylolisthesis,
                        prediction,
                        probabilities_json,
                        clinical_flags_json,
                        created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        source,
                        *[float(features[name]) for name in FEATURE_NAMES],
                        str(result["prediction"]),
                        json.dumps(result["probabilities"]),
                        json.dumps(result["clinical_flags"]),
                        created_at,
                    ),
                )
                conn.commit()
                return {"id": cursor.lastrowid, "created_at": created_at}

    def list_history(self, limit: int = 50, offset: int = 0) -> Dict[str, Any]:
        """Return newest-first prediction history items with total row count."""
        self.init_db()
        with self._lock:
            with self._connect() as conn:
                total_row = conn.execute(
                    "SELECT COUNT(*) AS cnt FROM prediction_history"
                ).fetchone()
                total = int(total_row["cnt"]) if total_row else 0

                rows = conn.execute(
                    """
                    SELECT *
                    FROM prediction_history
                    ORDER BY id DESC
                    LIMIT ? OFFSET ?
                    """,
                    (limit, offset),
                ).fetchall()

        items: List[Dict[str, Any]] = [
            {
                "id": int(row["id"]),
                "source": row["source"],
                "pelvic_incidence": float(row["pelvic_incidence"]),
                "pelvic_tilt": float(row["pelvic_tilt"]),
                "lumbar_lordosis_angle": float(row["lumbar_lordosis_angle"]),
                "sacral_slope": float(row["sacral_slope"]),
                "pelvic_radius": float(row["pelvic_radius"]),
                "degree_spondylolisthesis": float(row["degree_spondylolisthesis"]),
                "prediction": row["prediction"],
                "probabilities": json.loads(row["probabilities_json"]),
                "clinical_flags": json.loads(row["clinical_flags_json"]),
                "created_at": row["created_at"],
            }
            for row in rows
        ]
        return {"total": total, "items": items}

    def delete_item(self, item_id: int) -> bool:
        """Delete a single history row by ID. Returns True if a row was removed."""
        self.init_db()
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute(
                    "DELETE FROM prediction_history WHERE id = ?", (item_id,)
                )
                conn.commit()
                return cursor.rowcount > 0

    def clear_history(self) -> int:
        """Delete all history rows and return the number of deleted rows."""
        self.init_db()
        with self._lock:
            with self._connect() as conn:
                cursor = conn.execute("DELETE FROM prediction_history")
                conn.commit()
                return int(cursor.rowcount)


history_service = HistoryService()
