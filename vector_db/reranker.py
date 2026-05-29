
# reranker.py

from sentence_transformers import CrossEncoder

from vector_db.retriever import retrieve_documents

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

_reranker = None


def load_reranker():
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def rerank_documents(query: str, top_k: int = 3):
    retriever_results = retrieve_documents(query=query, n_results=15)

    if not retriever_results:
        return []

    reranker = load_reranker()

    pairs = [
        [query, item["document"]]
        for item in retriever_results
    ]

    scores = reranker.predict(pairs)

    reranked_results = []

    for item, score in zip(retriever_results, scores):
        reranked_results.append({
            "document": item["document"],
            "metadata": item["metadata"],
            "distance": item["distance"],
            "rerank_score": float(score)
        })

    reranked_results = sorted(
        reranked_results,
        key=lambda x: x["rerank_score"],
        reverse=True
    )

    return reranked_results[:top_k]


if __name__ == "__main__":
    query = "Customer lost job and cannot make payments"

    results = rerank_documents(query=query, top_k=3)

    for idx, item in enumerate(results, start=1):
        print(f"\nRank {idx}")
        print(f"Rerank Score: {item['rerank_score']}")
        print(f"Metadata: {item['metadata']}")
        print(item["document"])
        print("-" * 80)

