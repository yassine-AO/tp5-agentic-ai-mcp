"""Lightweight TF-IDF document & figure retriever for the PX-200 manual."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from shared.config import DATA_DIR

DEFAULT_MANUAL_PATH = DATA_DIR / "px200_manual.json"


def _normalize_text(text: str) -> str:
    """Lowercase and normalize French/ASCII text for better TF-IDF matching."""
    text = text.lower()
    replacements = {
        "é": "e", "è": "e", "ê": "e", "ë": "e",
        "à": "a", "â": "a", "ä": "a",
        "î": "i", "ï": "i",
        "ô": "o", "ö": "o",
        "ù": "u", "û": "u", "ü": "u",
        "ç": "c",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return re.sub(r"[^\w\s-]", " ", text)


class ManualRetriever:
    """TF-IDF retriever indexing manual passages and figure captions with metadata."""

    def __init__(self, manual_path: Path | str = DEFAULT_MANUAL_PATH) -> None:
        self.manual_path = Path(manual_path)
        with self.manual_path.open("r", encoding="utf-8") as f:
            payload = json.load(f)

        self.manual_title: str = payload["manual_title"]
        self.records: list[dict[str, Any]] = payload["records"]

        corpus = [
            _normalize_text(
                f"{rec.get('section', '')} {rec.get('figure', '')} "
                f"{rec.get('keywords', '')} {rec.get('content', '')}"
            )
            for rec in self.records
        ]
        french_stops = [
            "a", "au", "aux", "avec", "ce", "ces", "dans", "de", "des", "du",
            "elle", "en", "et", "est", "il", "je", "la", "le", "les", "leur",
            "ma", "mais", "me", "mes", "mon", "ne", "nos", "notre", "nous",
            "on", "ou", "par", "pas", "pour", "qu", "que", "qui", "sa", "se",
            "ses", "son", "sur", "ta", "te", "tes", "ton", "tu", "un", "une",
            "vos", "votre", "vous", "y",
        ]
        self.vectorizer = TfidfVectorizer(
            ngram_range=(1, 2), min_df=1, stop_words=french_stops
        )
        self.matrix = self.vectorizer.fit_transform(corpus)

    def search(
        self, query: str, top_k: int = 3, min_score: float = 0.05
    ) -> list[dict[str, Any]]:
        """Return top_k matching manual records above min_score."""
        if not query or not query.strip():
            return []
        q_vec = self.vectorizer.transform([_normalize_text(query)])
        scores = cosine_similarity(q_vec, self.matrix).flatten()
        ranked_indices = scores.argsort()[::-1]

        results: list[dict[str, Any]] = []
        for idx in ranked_indices[:top_k]:
            score = float(scores[idx])
            if score < min_score:
                continue
            rec = dict(self.records[idx])
            rec["score"] = round(score, 4)
            rec["manual_title"] = self.manual_title
            results.append(rec)
        return results

    def format_results(self, results: list[dict[str, Any]]) -> str:
        """Format retrieved records with explicit title, page, and figure citations."""
        if not results:
            return (
                "AUCUNE_EVIDENCE: Aucun passage pertinent trouvé dans le manuel "
                f"« {self.manual_title} »."
            )
        lines: list[str] = [f"Manuel : {self.manual_title}"]
        for r in results:
            fig_part = f", {r['figure']}" if r.get("figure") else ""
            lines.append(
                f"- [Page {r['page']}{fig_part} | {r['section']} | score={r['score']}] "
                f"{r['content']}"
            )
        return "\n".join(lines)


_DEFAULT_RETRIEVER: ManualRetriever | None = None


def get_retriever() -> ManualRetriever:
    """Return a cached ManualRetriever instance."""
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None:
        _DEFAULT_RETRIEVER = ManualRetriever()
    return _DEFAULT_RETRIEVER


def search_manual(query: str, top_k: int = 3, min_score: float = 0.05) -> str:
    """Search the PX-200 manual and return formatted evidence with citations."""
    retriever = get_retriever()
    results = retriever.search(query, top_k=top_k, min_score=min_score)
    return retriever.format_results(results)
