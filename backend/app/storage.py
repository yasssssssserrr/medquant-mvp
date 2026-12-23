"""Lightweight SQLite persistence for studies, HIPAA de-identification audits, and radiomics analyses."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class MedQuantStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn, conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS studies (
                    study_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    deid_audit_json TEXT NOT NULL,
                    default_seeds_json TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS analyses (
                    analysis_id TEXT PRIMARY KEY,
                    study_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    seg_info_json TEXT NOT NULL,
                    radiomics_json TEXT NOT NULL,
                    fhir_bundle_json TEXT NOT NULL,
                    FOREIGN KEY (study_id) REFERENCES studies(study_id)
                );
                """
            )

    def save_study(
        self,
        study_id: str,
        metadata: dict[str, Any],
        deid_audit: list[dict[str, str]],
        default_seeds: list[dict[str, Any]],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO studies (study_id, created_at, metadata_json, deid_audit_json, default_seeds_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    study_id,
                    now,
                    json.dumps(metadata),
                    json.dumps(deid_audit),
                    json.dumps(default_seeds),
                ),
            )

    def save_analysis(
        self,
        analysis_id: str,
        study_id: str,
        seg_info: dict[str, Any],
        radiomics: dict[str, Any],
        fhir_bundle: dict[str, Any],
    ) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with closing(self._connect()) as conn, conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO analyses
                (analysis_id, study_id, created_at, seg_info_json, radiomics_json, fhir_bundle_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    analysis_id,
                    study_id,
                    now,
                    json.dumps(seg_info),
                    json.dumps(radiomics),
                    json.dumps(fhir_bundle),
                ),
            )

    def list_analyses(self, study_id: str) -> list[dict[str, Any]]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT * FROM analyses WHERE study_id = ? ORDER BY created_at DESC LIMIT 20",
                (study_id,),
            ).fetchall()
        return [
            {
                "analysis_id": r["analysis_id"],
                "study_id": r["study_id"],
                "created_at": r["created_at"],
                "segmentation": json.loads(r["seg_info_json"]),
                "radiomics": json.loads(r["radiomics_json"]),
                "fhir_bundle": json.loads(r["fhir_bundle_json"]),
            }
            for r in rows
        ]
