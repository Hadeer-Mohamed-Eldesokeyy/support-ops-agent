"""Knowledge-base retrieval.

TF-IDF is used here because it needs no model download or extra API calls. The Retriever class is
the single place to swap for multilingual embeddings + a vector store later.

Every search is filtered by business_id, so one company never sees another company's documents.
"""
from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data_sources import Chunk
from .text import normalize

_AR_STOP = {"في", "من", "على", "الي", "او", "ان", "عن", "مع", "ما", "هل", "ده", "دي", "هو", "هي"}


@dataclass
class Hit:
    chunk: Chunk
    similarity: float
    score: float  # similarity + topic bonus (used for ranking)


class Retriever:
    TOPIC_BONUS = 0.15

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self._vectorizers: dict[str, TfidfVectorizer] = {}
        self._matrices: dict[str, object] = {}
        self._index: dict[str, list[int]] = {}
        for lang in ("en", "ar"):
            idx = [i for i, c in enumerate(chunks) if c.lang == lang]
            if not idx:
                continue
            texts = [self._prep(chunks[i].text, lang) for i in idx]
            vec = self._make_vectorizer(lang)
            self._matrices[lang] = vec.fit_transform(texts)
            self._vectorizers[lang] = vec
            self._index[lang] = idx

    @staticmethod
    def _make_vectorizer(lang: str) -> TfidfVectorizer:
        if lang == "en":
            return TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2))
        return TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), sublinear_tf=True)

    @staticmethod
    def _prep(text: str, lang: str) -> str:
        text = normalize(text)
        if lang == "ar":
            text = " ".join(w for w in text.split() if w not in _AR_STOP)
        return text

    def search(self, query: str, business_id: str, language: str,
               topic: str | None = None, top_k: int = 2) -> list[Hit]:
        """language is the customer's language; Arabizi uses the Arabic documents."""
        lang = "en" if language == "en" else "ar"
        if lang not in self._vectorizers:
            return []
        indexes = self._index[lang]
        rows = [r for r, i in enumerate(indexes) if self.chunks[i].business_id == business_id]
        if not rows:
            return []
        query_vec = self._vectorizers[lang].transform([self._prep(query, lang)])
        sims = cosine_similarity(query_vec, self._matrices[lang][rows]).ravel()
        hits = []
        for sim, row in zip(sims, rows):
            chunk = self.chunks[indexes[row]]
            bonus = self.TOPIC_BONUS if topic and chunk.topic == topic else 0.0
            hits.append(Hit(chunk, float(sim), float(sim) + bonus))
        if topic:  # the router already decided the topic: only use that topic's documents if we have any
            on_topic = [h for h in hits if h.chunk.topic == topic]
            hits = on_topic or hits
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
