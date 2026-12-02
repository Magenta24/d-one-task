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
    """Loads the index files once and answers searches."""

    def __init__(self):
        d = config.INDEX_DIR
        if not (d / "reports.parquet").exists():
            raise FileNotFoundError(
                f"No index in {d}. Run: python -m cirs_assistant.cli ingest")
        self.reports = pd.read_parquet(d / "reports.parquet")
        self.report_vecs = np.load(d / "reports.npy")
        self.guidance = pd.read_parquet(d / "guidance.parquet")
        self.guidance_vecs = np.load(d / "guidance.npy")

    @staticmethod
    def _top_k(vecs: np.ndarray, query_vec: np.ndarray, mask: np.ndarray, k: int):
        scores = vecs @ query_vec
        scores = np.where(mask, scores, -np.inf)
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order if np.isfinite(scores[i])]

    def search_reports(self, query: str, k: int = 8, severity: str | None = None,
                       year_from: int | None = None, year_to: int | None = None):
        df = self.reports
        mask = np.ones(len(df), dtype=bool)
        if severity:
            mask &= (df["severity"] == severity).to_numpy()
        if year_from:
            mask &= (df["year"] >= year_from).fillna(False).to_numpy()
        if year_to:
            mask &= (df["year"] <= year_to).fillna(False).to_numpy()
        hits = self._top_k(self.report_vecs, embed_query(query), mask, k)
        return [(df.iloc[i], s) for i, s in hits]

    def search_guidance(self, query: str, k: int = 5, doc: str | None = None):
        df = self.guidance
        mask = np.ones(len(df), dtype=bool)
        if doc:
            mask &= (df["doc"] == doc).to_numpy()
        hits = self._top_k(self.guidance_vecs, embed_query(query), mask, k)
        return [(df.iloc[i], s) for i, s in hits]

    def get_report(self, report_id: int) -> pd.DataFrame:
        return self.reports[self.reports["id"] == report_id]
