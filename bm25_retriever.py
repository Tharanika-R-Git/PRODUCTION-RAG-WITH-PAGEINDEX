from typing import List, Dict, Any, Optional, Set
from rank_bm25 import BM25Okapi


_STOPWORDS: Set[str] = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for",
    "of", "by", "with", "from", "as", "is", "was", "are", "were", "be",
    "been", "being", "have", "has", "had", "do", "does", "did", "will",
    "would", "could", "should", "may", "might", "shall", "can", "need",
    "dare", "ought", "used", "this", "that", "these", "those", "it", "its",
    "what", "which", "who", "whom", "whose", "how", "why", "when", "where",
    "all", "each", "every", "both", "few", "some", "any", "no", "not", "only",
    "own", "same", "so", "than", "too", "very", "just", "about", "above",
    "after", "again", "against", "below", "between", "during", "before",
    "behind", "into", "through", "up", "down", "out", "off", "over", "under",
    "here", "there", "then", "else", "once", "also", "section", "based",
    "according", "main", "points", "covered", "discussed", "document", "does",
    "what", "discussed",
}


class BM25Retriever:
    def __init__(self):
        self.bm25: Optional[BM25Okapi] = None
        self.documents: List[Dict[str, Any]] = []
        self.tokenized_corpus: List[List[str]] = []

    def fit(self, documents: List[Dict[str, Any]]):
        self.documents = documents
        self.tokenized_corpus = []
        for d in documents:
            search_text = d.get("search_text") or " | ".join(
                p for p in (d.get("title", ""), d.get("summary", ""), d["text"]) if p
            )
            self.tokenized_corpus.append(self._tokenize(search_text))
        self.bm25 = BM25Okapi(self.tokenized_corpus)

    def _tokenize(self, text: str) -> List[str]:
        tokens = text.lower().split()
        cleaned = []
        for t in tokens:
            t = t.strip("\"'`.,;:!?()[]{}")
            if t and t not in _STOPWORDS and len(t) > 1:
                cleaned.append(t)
        return cleaned

    def search(self, query: str, n_results: int = 10) -> List[Dict[str, Any]]:
        if self.bm25 is None or not self.documents:
            return []
        tokenized_query = self._tokenize(query)
        if not tokenized_query:
            return self.documents[:n_results]
        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)), key=lambda i: scores[i], reverse=True
        )[:n_results]

        results = []
        for idx in top_indices:
            doc = self.documents[idx]
            results.append(
                {
                    "id": doc.get("chunk_id") or doc.get("node_id") or str(idx),
                    "text": doc["text"],
                    "metadata": {k: v for k, v in doc.items() if k not in ("text",)},
                    "score": float(scores[idx]),
                }
            )
        return results
