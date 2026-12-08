"""Store for reports submitted at runtime (POST /api/reports), the equivalent of the
hospital's free-text CIRS form.

Kept strictly separate from the original data: submitted reports live in
data/submissions/ and get IDs from a reserved range (>= 900000), so they can never
overwrite or collide with an original report. The original CSV and index files are
only ever read.
"""
import threading
from datetime import date

import numpy as np
import pandas as pd

from . import config
from .ingest import report_to_text
from .retrieval import embed_passages

FIRST_SUBMITTED_ID = 900000
COLUMNS = ["id", "date_received", "date_reported", "event", "measures_taken",
           "measures_planned", "severity", "year"]


class SubmissionStore:
    def __init__(self, directory=None):
        self.dir = directory or config.SUBMISSIONS_DIR
        self._df_path = self.dir / "submitted.parquet"
        self._vec_path = self.dir / "submitted.npy"
        self._lock = threading.Lock()
        if self._df_path.exists():
            self.df = pd.read_parquet(self._df_path)
            self.vecs = np.load(self._vec_path)
        else:
            self.df = pd.DataFrame(columns=COLUMNS)
            self.vecs = None

    def _save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.df.to_parquet(self._df_path)
        np.save(self._vec_path, self.vecs if self.vecs is not None else np.zeros((0, 0), np.float32))

    def add(self, event: str, measures_taken: str = "", measures_planned: str = "",
            severity: str | None = None, reported: date | None = None) -> int:
        reported = reported or date.today()
        with self._lock:
            new_id = max(FIRST_SUBMITTED_ID - 1, int(self.df["id"].max()) if len(self.df) else 0) + 1
            row = pd.DataFrame([{
                "id": new_id,
                "date_received": pd.Timestamp(date.today()),
                "date_reported": pd.Timestamp(reported),
                "event": event.strip(),
                "measures_taken": (measures_taken or "").strip(),
                "measures_planned": (measures_planned or "").strip(),
                "severity": severity if severity in {"I", "II", "III"} else None,
                "year": reported.year,
            }])
            vec = embed_passages([report_to_text(next(row.itertuples()))])
            self.df = pd.concat([self.df, row], ignore_index=True) if len(self.df) else row
            self.vecs = vec if self.vecs is None or self.vecs.size == 0 else np.vstack([self.vecs, vec])
            self._save()
            return new_id

    def delete(self, report_id: int) -> bool:
        with self._lock:
            keep = (self.df["id"] != report_id).to_numpy()
            if keep.all():
                return False
            self.df = self.df[keep].reset_index(drop=True)
            self.vecs = self.vecs[keep] if self.vecs is not None else None
            self._save()
            return True

    def ids(self) -> set[int]:
        return set(int(i) for i in self.df["id"])
