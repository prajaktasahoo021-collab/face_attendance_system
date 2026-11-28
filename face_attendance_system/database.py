"""Registered-face database: embeddings + identities, with cosine-distance matching."""
from pathlib import Path
from typing import List, Tuple

import numpy as np

import config


class FaceDatabase:
    def __init__(self, path: Path = config.DB_PATH):
        self.path = Path(path)
        self.names: List[str] = []
        self.embeddings = np.empty((0, 512), dtype=np.float32)
        if self.path.exists():
            self.load()

    # ---- persistence -------------------------------------------------
    def load(self) -> None:
        data = np.load(self.path, allow_pickle=False)
        self.embeddings = data["embeddings"].astype(np.float32)
        self.names = data["names"].astype(str).tolist()

    def save(self) -> None:
        np.savez(self.path, embeddings=self.embeddings, names=np.array(self.names))

    # ---- mutation ----------------------------------------------------
    def add(self, name: str, embeddings: np.ndarray) -> None:
        embeddings = np.atleast_2d(embeddings).astype(np.float32)
        self.embeddings = np.vstack([self.embeddings, embeddings])
        self.names.extend([name] * len(embeddings))

    def remove(self, name: str) -> int:
        keep = np.array([n != name for n in self.names], dtype=bool)
        removed = int((~keep).sum())
        self.embeddings = self.embeddings[keep]
        self.names = [n for n, k in zip(self.names, keep) if k]
        return removed

    # ---- querying ----------------------------------------------------
    def identities(self) -> List[str]:
        return sorted(set(self.names))

    def match(self, query: np.ndarray,
              threshold: float = config.MATCH_THRESHOLD) -> Tuple[str, float]:
        """Return (name, distance). Name is UNKNOWN_LABEL if above threshold.

        Distance is cosine distance (1 - cosine similarity); embeddings are
        unit-length so similarity is a dot product. Each identity is scored
        by its closest enrolled sample.
        """
        if len(self.names) == 0:
            return config.UNKNOWN_LABEL, 1.0
        dist = 1.0 - self.embeddings @ query
        best = int(np.argmin(dist))
        d = float(dist[best])
        return (self.names[best], d) if d <= threshold else (config.UNKNOWN_LABEL, d)
