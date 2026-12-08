"""Semantic search over the prebuilt index.

How it works: every report / PDF chunk was turned into a vector by a multilingual
embedding model during ingest. A question is embedded the same way; the most similar
vectors (cosine similarity = dot product, because vectors are normalised) are the hits.
Because the model is multilingual, an English question finds German reports.
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from . import config


@lru_cache(maxsize=1)
def _model():
    from sentence_transformers import SentenceTransformer  # heavy import, load lazily
    return SentenceTransformer(config.EMBED_MODEL)


# The e5 model family expects these prefixes to distinguish questions from documents.
def embed_passages(texts: list[str]) -> np.ndarray:
    return _model().encode([f"passage: {t}" for t in texts], normalize_embeddings=True,
                           batch_size=32, show_progress_bar=True).astype(np.float32)


def embed_query(text: str) -> np.ndarray:
    return _model().encode([f"query: {text}"], normalize_embeddings=True)[0].astype(np.float32)


class Index:
    """Loads the index files once and answers searches.

    Reports = original reports (read-only index files) + reports submitted at runtime
    (SubmissionStore, kept in a separate directory). The original files are never written.
    """

    def __init__(self, submissions=None):
        d = config.INDEX_DIR
        if not (d / "reports.parquet").exists():
            raise FileNotFoundError(
                f"No index in {d}. Run: python -m cirs_assistant.cli ingest")
        self._original = pd.read_parquet(d / "reports.parquet")
        self._original_vecs = np.load(d / "reports.npy")
        self.original_ids = set(int(i) for i in self._original["id"])
        self.guidance = pd.read_parquet(d / "guidance.parquet")
        self.guidance_vecs = np.load(d / "guidance.npy")
        if submissions is None:
            from .submissions import SubmissionStore
            submissions = SubmissionStore()
        self.submissions = submissions
        self._refresh()

    # --- original + submitted reports, swapped atomically as one tuple ----------
    def _refresh(self):
        sub = self.submissions
        if len(sub.df):
            df = pd.concat([self._original, sub.df.astype({"id": int})], ignore_index=True)
            vecs = np.vstack([self._original_vecs, sub.vecs])
        else:
            df, vecs = self._original, self._original_vecs
        self._state = (df, vecs)

    @property
    def reports(self) -> pd.DataFrame:
        return self._state[0]

    def add_report(self, **fields) -> int:
        new_id = self.submissions.add(**fields)
        self._refresh()
        return new_id

    def delete_report(self, report_id: int) -> bool:
        """Delete a *submitted* report. Original reports can't be deleted."""
        if report_id in self.original_ids:
            raise PermissionError("original reports are read-only")
        deleted = self.submissions.delete(report_id)
        self._refresh()
        return deleted

    @staticmethod
    def _top_k(vecs: np.ndarray, query_vec: np.ndarray, mask: np.ndarray, k: int):
        scores = vecs @ query_vec
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def search_reports(self, query: str, k: int = 8, severity: str | None = None,
                       year_from: int | None = None, year_to: int | None = None):
        df, report_vecs = self._state  # one consistent snapshot
        mask = np.ones(len(df), dtype=bool)
        if severity:
            mask &= (df["severity"] == severity).to_numpy()
        if year_from:
            mask &= (df["year"] >= year_from).fillna(False).to_numpy()
        if year_to:
            mask &= (df["year"] <= year_to).fillna(False).to_numpy()
        hits = self._top_k(report_vecs, embed_query(query), mask, k)
        return [(df.iloc[i], s) for i, s in hits]

    def search_guidance(self, query: str, k: int = 5, doc: str | None = None):
        df = self.guidance
        mask = np.ones(len(df), dtype=bool)
        if doc:
            mask &= (df["doc"] == doc).to_numpy()
        hits = self._top_k(self.guidance_vecs, embed_query(query), mask, k)
        return [(df.iloc[i], s) for i, s in hits]

    def get_report(self, report_id: int) -> pd.DataFrame:
        df = self.reports
        return df[df["id"] == report_id]
