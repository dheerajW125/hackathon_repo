# retriever.py

import chromadb

from vector_db.ingestion import get_embedding_function, CHROMA_DB_PATH, COLLECTION_NAME

MAX_DISTANCE = 1.0


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    collection = client.get_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function()
    )

    return collection


def retrieve_documents(query: str, n_results: int = 10):
    collection = get_collection()

    n_results = min(n_results, collection.count())
    if n_results == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=n_results
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    retrieved_docs = []

    for doc, metadata, distance in zip(documents, metadatas, distances):
        if distance <= MAX_DISTANCE:
            retrieved_docs.append({
                "document": doc,
                "metadata": metadata,
                "distance": distance
            })

    return retrieved_docs


if __name__ == "__main__":
    query = "What options are available for financial hardship customers?"

    docs = retrieve_documents(query)

    for idx, item in enumerate(docs, start=1):
        print(f"\nResult {idx}")
        print(f"Distance: {item['distance']}")
        print(f"Metadata: {item['metadata']}")
        print(item["document"])
        print("-" * 80)

