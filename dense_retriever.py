import numpy as np
from typing import List, Dict, Any
from vector_store import VectorStore


class DenseRetriever:
    def __init__(self, vector_store: VectorStore):
        self.vector_store = vector_store

    def search(
        self, query_embedding: np.ndarray, n_results: int = 10
    ) -> List[Dict[str, Any]]:
        results = self.vector_store.search(query_embedding, n_results)

        items = []
        if results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                items.append(
                    {
                        "id": doc_id,
                        "text": results["documents"][0][i],
                        "metadata": results["metadatas"][0][i],
                        "score": 1.0 - float(results["distances"][0][i]),
                    }
                )
        return items
