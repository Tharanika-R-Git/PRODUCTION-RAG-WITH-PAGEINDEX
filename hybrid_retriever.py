from typing import List, Dict, Any, Optional
import numpy as np


class HybridRetriever:
    def __init__(self, bm25_retriever, dense_retriever, alpha: float = 0.5, fusion_method: str = "normalized"):
        self.bm25 = bm25_retriever
        self.dense = dense_retriever
        self.alpha = alpha
        self.fusion_method = fusion_method

    def search(
        self,
        query: str,
        query_embedding: np.ndarray,
        n_results: int = 30,
    ) -> List[Dict[str, Any]]:
        bm25_results = self.bm25.search(query, n_results)
        dense_results = self.dense.search(query_embedding, n_results)

        if self.fusion_method == "normalized":
            return self._normalized_score_fusion(bm25_results, dense_results, n_results)
        return self._rrf_fusion(bm25_results, dense_results, n_results)

    def _normalize_meta(self, m: Dict) -> Dict:
        out = dict(m)
        hp = out.get("hierarchy_path")
        if isinstance(hp, list):
            out["hierarchy_path"] = " | ".join(str(x) for x in hp if x)
        return out

    def _min_max_normalize(self, scores: List[float]) -> List[float]:
        if not scores:
            return []
        mn, mx = min(scores), max(scores)
        if mx - mn < 1e-9:
            return [0.5] * len(scores)
        return [(s - mn) / (mx - mn) for s in scores]

    def _normalized_score_fusion(
        self,
        bm25_results: List[Dict],
        dense_results: List[Dict],
        n_results: int = 30,
    ) -> List[Dict[str, Any]]:
        combined: Dict[str, Dict] = {}

        for item in bm25_results:
            doc_id = item["id"]
            combined[doc_id] = {
                "score_bm25": item["score"],
                "text": item["text"],
                "metadata": self._normalize_meta(item["metadata"]),
                "bm25_rank": 0,
            }

        for item in dense_results:
            doc_id = item["id"]
            if doc_id in combined:
                combined[doc_id]["score_dense"] = item["score"]
            else:
                combined[doc_id] = {
                    "score_dense": item["score"],
                    "text": item["text"],
                    "metadata": self._normalize_meta(item["metadata"]),
                }

        bm25_vals = [v.get("score_bm25", 0.0) for v in combined.values()]
        dense_vals = [v.get("score_dense", 0.0) for v in combined.values()]
        bm25_norm = self._min_max_normalize(bm25_vals)
        dense_norm = self._min_max_normalize(dense_vals)

        for idx, doc_id in enumerate(combined):
            v = combined[doc_id]
            has_bm25 = "score_bm25" in v
            has_dense = "score_dense" in v
            b = bm25_norm[idx] if has_bm25 else 0.0
            d = dense_norm[idx] if has_dense else 0.0
            if has_bm25 and has_dense:
                v["score"] = self.alpha * d + (1.0 - self.alpha) * b
            elif has_bm25:
                v["score"] = b
            else:
                v["score"] = d

        sorted_items = sorted(
            combined.items(), key=lambda x: x[1]["score"], reverse=True
        )[:n_results]

        return [
            {
                "id": doc_id,
                "text": data["text"],
                "metadata": data["metadata"],
                "score": data["score"],
            }
            for doc_id, data in sorted_items
        ]

    def _rrf_fusion(
        self,
        bm25_results: List[Dict],
        dense_results: List[Dict],
        n_results: int = 30,
        k: int = 60,
    ) -> List[Dict[str, Any]]:
        scores: Dict[str, Dict] = {}

        for rank, item in enumerate(bm25_results):
            doc_id = item["id"]
            scores[doc_id] = {
                "score": 1.0 / (rank + k),
                "text": item["text"],
                "metadata": self._normalize_meta(item["metadata"]),
                "bm25_rank": rank,
            }

        for rank, item in enumerate(dense_results):
            doc_id = item["id"]
            rrf = 1.0 / (rank + k)
            if doc_id in scores:
                scores[doc_id]["score"] += rrf
                scores[doc_id].setdefault("dense_rank", rank)
            else:
                scores[doc_id] = {
                    "score": rrf,
                    "text": item["text"],
                    "metadata": self._normalize_meta(item["metadata"]),
                    "dense_rank": rank,
                }

        sorted_items = sorted(
            scores.items(), key=lambda x: x[1]["score"], reverse=True
        )[:n_results]

        return [
            {
                "id": doc_id,
                "text": data["text"],
                "metadata": data["metadata"],
                "score": data["score"],
            }
            for doc_id, data in sorted_items
        ]
