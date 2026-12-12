"""Simple document RAG: split text, embed chunks, store in Pinecone, retrieve by meaning."""
import os
import re
import time
from functools import lru_cache
from dotenv import load_dotenv

load_dotenv()

INDEX_DIMENSION = 768
NAMESPACE = "study-buddy"
CHUNK_SIZE = 2000
CHUNK_OVERLAP = 150


def _credentials():
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    pinecone_key = os.getenv("PINECONE_API_KEY", "").strip()
    if not gemini_key or gemini_key.lower().startswith("your_"):
        raise RuntimeError("Add GEMINI_API_KEY to backend/.env before indexing study material.")
    if not pinecone_key or pinecone_key.lower().startswith("your_"):
        raise RuntimeError("Add PINECONE_API_KEY to backend/.env before using the RAG knowledge search.")
    return gemini_key, pinecone_key


@lru_cache(maxsize=1)
def _vector_store():
    gemini_key, pinecone_key = _credentials()
    from pinecone import Pinecone, ServerlessSpec
    from langchain_google_genai import GoogleGenerativeAIEmbeddings
    from langchain_core.embeddings import Embeddings
    from langchain_pinecone import PineconeVectorStore

    index_name = os.getenv("PINECONE_INDEX", "study-buddy-vectors").strip().lower()
    if not re.fullmatch(r"[a-z0-9-]{1,45}", index_name):
        raise RuntimeError("PINECONE_INDEX must use lowercase letters, numbers and hyphens (max 45 characters).")

    pc = Pinecone(api_key=pinecone_key)
    existing = pc.list_indexes().names()
    if index_name not in existing:
        cloud = os.getenv("PINECONE_CLOUD", "aws").strip().lower()
        region = os.getenv("PINECONE_REGION", "us-east-1").strip()
        pc.create_index(
            name=index_name,
            dimension=INDEX_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=cloud, region=region),
        )
        for _ in range(60):
            if pc.describe_index(index_name).status["ready"]:
                break
            time.sleep(1)
        else:
            raise RuntimeError("Pinecone index is still starting. Please try again in a minute.")

    info = pc.describe_index(index_name)
    dimension = getattr(info, "dimension", None)
    if dimension and dimension != INDEX_DIMENSION:
        raise RuntimeError(
            f"Pinecone index '{index_name}' has dimension {dimension}; Study Buddy needs {INDEX_DIMENSION}. "
            "Use a new empty index name in backend/.env."
        )

    # Gemini recommends different task types for document and query embeddings.
    document_embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=gemini_key,
        task_type="RETRIEVAL_DOCUMENT",
        output_dimensionality=INDEX_DIMENSION,
    )
    query_embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=gemini_key,
        task_type="RETRIEVAL_QUERY",
        output_dimensionality=INDEX_DIMENSION,
    )

    class StudyBuddyEmbeddings(Embeddings):
        def embed_documents(self, texts):
            return document_embeddings.embed_documents(texts)

        def embed_query(self, text):
            return query_embeddings.embed_query(text)

    return PineconeVectorStore(
        index_name=index_name,
        embedding=StudyBuddyEmbeddings(),
        namespace=NAMESPACE,
        pinecone_api_key=pinecone_key,
    )


def split_text(text: str, document_id: int, document_name: str):
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    docs = splitter.create_documents(
        [text],
        metadatas=[{"document_id": int(document_id), "document_name": document_name[:400]}],
    )
    for i, doc in enumerate(docs):
        doc.metadata["chunk_number"] = i + 1
    return docs


def index_document(document_id: int, document_name: str, content: str) -> int:
    docs = split_text(content, document_id, document_name)
    if not docs:
        raise RuntimeError("No text chunks could be created from this document.")
    ids = [f"study-doc-{document_id}-chunk-{i}" for i in range(len(docs))]
    _vector_store().add_documents(documents=docs, ids=ids, async_req=False)
    return len(docs)


def retrieve_document_chunks(document_id: int, question: str, k: int = 5):
    results = _vector_store().similarity_search(
        query=question,
        k=k,
        filter={"document_id": int(document_id)},
    )
    return results


def retrieve_document_context(document_id: int, question: str, k: int = 5) -> str:
    results = retrieve_document_chunks(document_id, question, k)
    if not results:
        return ""
    blocks = []
    for item in results:
        name = item.metadata.get("document_name", "Uploaded material")
        chunk = item.metadata.get("chunk_number", "?")
        blocks.append(f"[Source: {name}, chunk {chunk}]\n{item.page_content}")
    return "\n\n---\n\n".join(blocks)


def delete_document_vectors(document_id: int, chunk_count: int = 0):
    if chunk_count <= 0:
        return
    ids = [f"study-doc-{document_id}-chunk-{i}" for i in range(chunk_count)]
    _vector_store().delete(ids=ids)


def status() -> dict:
    try:
        _credentials()
        return {"configured": True, "index": os.getenv("PINECONE_INDEX", "study-buddy-vectors"), "embedding_model": "gemini-embedding-001", "dimension": INDEX_DIMENSION}
    except RuntimeError as exc:
        return {"configured": False, "message": str(exc)}
