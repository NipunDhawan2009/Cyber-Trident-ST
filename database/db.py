"""
VoxSentinel — SQLite Database Layer
Persists analysis results and speaker profile metadata.
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict
from dataclasses import asdict

from config import DATABASE_PATH


# ──────────────────────────────────────────────
# Schema
# ──────────────────────────────────────────────

CREATE_TABLES_SQL = """
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    filename TEXT NOT NULL,
    media_type TEXT DEFAULT 'audio',
    created_at TEXT NOT NULL,
    duration REAL DEFAULT 0.0,
    result TEXT NOT NULL,
    fake_probability REAL NOT NULL,
    risk_level TEXT NOT NULL,
    method TEXT DEFAULT 'heuristic',
    summary TEXT DEFAULT '',
    transcript TEXT DEFAULT '',
    speaker_match TEXT DEFAULT '',
    speaker_similarity REAL DEFAULT 0.0,
    features_json TEXT DEFAULT '{}',
    processing_time REAL DEFAULT 0.0
);

CREATE TABLE IF NOT EXISTS speaker_profiles_meta (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT UNIQUE NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    sample_count INTEGER DEFAULT 1,
    notes TEXT DEFAULT ''
);

CREATE INDEX IF NOT EXISTS idx_analyses_created ON analyses(created_at);
CREATE INDEX IF NOT EXISTS idx_analyses_result ON analyses(result);
CREATE INDEX IF NOT EXISTS idx_analyses_risk ON analyses(risk_level);
"""


# ──────────────────────────────────────────────
# Database Manager
# ──────────────────────────────────────────────

class Database:
    """SQLite database manager for VoxSentinel."""

    def __init__(self, db_path: Path = DATABASE_PATH):
        self.db_path = db_path
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        """Initialize database tables."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = self._get_conn()
        conn.executescript(CREATE_TABLES_SQL)
        conn.commit()
        conn.close()

    # ──── Analysis CRUD ────

    def save_analysis(
        self,
        filename: str,
        duration: float,
        result: str,
        fake_probability: float,
        risk_level: str,
        method: str = "heuristic",
        summary: str = "",
        transcript: str = "",
        speaker_match: str = "",
        speaker_similarity: float = 0.0,
        features_json: str = "{}",
        processing_time: float = 0.0,
        media_type: str = "audio",
    ) -> int:
        """Save an analysis result. Returns the row ID."""
        conn = self._get_conn()
        cursor = conn.execute(
            """INSERT INTO analyses 
               (filename, media_type, created_at, duration, result, fake_probability, risk_level,
                method, summary, transcript, speaker_match, speaker_similarity,
                features_json, processing_time)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                filename,
                media_type,
                datetime.now().isoformat(),
                duration,
                result,
                fake_probability,
                risk_level,
                method,
                summary,
                transcript,
                speaker_match,
                speaker_similarity,
                features_json,
                processing_time,
            ),
        )
        conn.commit()
        row_id = cursor.lastrowid
        conn.close()
        return row_id

    def get_analysis(self, analysis_id: int) -> Optional[Dict]:
        """Get a specific analysis by ID."""
        conn = self._get_conn()
        cursor = conn.execute(
            "SELECT * FROM analyses WHERE id = ?", (analysis_id,)
        )
        row = cursor.fetchone()
        conn.close()
        return dict(row) if row else None

    def list_analyses(
        self,
        limit: int = 50,
        offset: int = 0,
        risk_level: Optional[str] = None,
    ) -> tuple:
        """List analyses with optional filtering. Returns (items, total)."""
        conn = self._get_conn()

        where = "1=1"
        params = []
        if risk_level:
            where += " AND risk_level = ?"
            params.append(risk_level)

        # Count
        cursor = conn.execute(
            f"SELECT COUNT(*) as cnt FROM analyses WHERE {where}", params
        )
        total = cursor.fetchone()["cnt"]

        # Fetch
        cursor = conn.execute(
            f"""SELECT id, filename, media_type, created_at, duration, result, fake_probability,
                       risk_level, method, summary, speaker_match, processing_time
                FROM analyses WHERE {where}
                ORDER BY created_at DESC
                LIMIT ? OFFSET ?""",
            params + [limit, offset],
        )
        items = [dict(row) for row in cursor.fetchall()]
        conn.close()

        return items, total

    def delete_analysis(self, analysis_id: int) -> bool:
        """Delete an analysis by ID."""
        conn = self._get_conn()
        cursor = conn.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        conn.commit()
        deleted = cursor.rowcount > 0
        conn.close()
        return deleted

    def clear_all_analyses(self) -> int:
        """Delete all analyses. Returns count deleted."""
        conn = self._get_conn()
        cursor = conn.execute("DELETE FROM analyses")
        conn.commit()
        count = cursor.rowcount
        conn.close()
        return count

    def get_stats(self) -> Dict:
        """Get aggregate statistics."""
        conn = self._get_conn()

        cursor = conn.execute("SELECT COUNT(*) as cnt FROM analyses")
        total = cursor.fetchone()["cnt"]

        stats = {"total": total}

        for level in ["AUTHENTIC", "SUSPICIOUS", "LIKELY_FAKE", "CONFIRMED_FAKE"]:
            cursor = conn.execute(
                "SELECT COUNT(*) as cnt FROM analyses WHERE risk_level = ?",
                (level,),
            )
            stats[level.lower()] = cursor.fetchone()["cnt"]

        if total > 0:
            cursor = conn.execute(
                "SELECT AVG(fake_probability) as avg_prob FROM analyses"
            )
            stats["avg_fake_probability"] = round(
                cursor.fetchone()["avg_prob"] or 0, 1
            )

            cursor = conn.execute(
                "SELECT AVG(processing_time) as avg_time FROM analyses"
            )
            stats["avg_processing_time"] = round(
                cursor.fetchone()["avg_time"] or 0, 2
            )
        else:
            stats["avg_fake_probability"] = 0
            stats["avg_processing_time"] = 0

        conn.close()
        return stats

    def export_to_json(self) -> str:
        """Export all analyses as JSON."""
        items, _ = self.list_analyses(limit=10000)
        return json.dumps(items, indent=2, default=str)
