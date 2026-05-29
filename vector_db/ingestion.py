import os
import glob
import uuid
import chromadb

from chromadb.utils import embedding_functions
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

CHROMA_DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "policy_knowledge_base"

DOCS_DIRECTORY = "/home/ubuntu/debt-collections-v1/policy_dataset/financial_hardship"
DOCS_DIRECTORY_2 = "/home/ubuntu/debt-collections-v1/policy_dataset/policy_docs"

def get_embedding_function():
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def load_pdf(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    return loader.load()


def split_documents(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=512,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    return text_splitter.split_documents(documents)


def get_chroma_collection():
    client = chromadb.PersistentClient(path=CHROMA_DB_PATH)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=get_embedding_function()
    )

    return collection


def get_existing_ids(collection, source_file: str):
    existing_docs = collection.get(
        where={"source": source_file},
        include=[]
    )
    return existing_docs["ids"]


def delete_existing_document(collection, source_file: str):
    ids = get_existing_ids(collection, source_file)
    if ids:
        collection.delete(ids=ids)
        print(f"Deleted old chunks for: {source_file}")


def store_chunks(collection, chunks, source_file):
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(str(uuid.uuid4()))
        documents.append(chunk.page_content)
        metadatas.append({
            "source": source_file,
            "page": chunk.metadata.get("page", 0),
            "document_type": "pdf",
            "chunk_length": len(chunk.page_content)
        })

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=metadatas
    )

    print(f"Stored {len(chunks)} chunks for {source_file}")


def ingest_pdf(collection, pdf_path: str):
    source_key = os.path.relpath(pdf_path, "/home/ubuntu/debt-collections-v1")

    print(f"\nProcessing: {source_key}")

    existing_ids = get_existing_ids(collection, source_key)
    if existing_ids:
        print(f"{source_key} already exists. Updating document...")
        collection.delete(ids=existing_ids)
    else:
        print(f"{source_key} is a new document.")

    documents = load_pdf(pdf_path)
    chunks = split_documents(documents)

    if not chunks:
        print(f"No chunks produced for {source_key}, skipping.")
        return

    print(f"Total chunks created: {len(chunks)}")

    store_chunks(collection, chunks, source_key)

    print(f"Finished processing: {source_key}")


def ingest_folder(folder_path: str):
    collection = get_chroma_collection()

    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))

    if not pdf_files:
        print("No PDF files found.")
        return

    print(f"Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:
        try:
            ingest_pdf(collection, pdf_file)
        except Exception as e:
            print(f"Error processing {pdf_file}: {e}")


if __name__ == "__main__":
    ingest_folder(DOCS_DIRECTORY)
    ingest_folder(DOCS_DIRECTORY_2)