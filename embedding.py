import time
import chromadb
from sentence_transformers import SentenceTransformer

EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
COLLECTION_NAME = "asteria_astrology_chunks"


def load_embed_model():
    return SentenceTransformer(EMBED_MODEL_NAME)


def embed_and_store(chunks, model, persist_dir="chroma_asteria_db", collection_name=COLLECTION_NAME):
    texts = [c["text"] for c in chunks]
    start = time.time()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    embed_time = time.time() - start

    client = chromadb.PersistentClient(path=persist_dir)
    try:
        client.delete_collection(collection_name)
    except Exception:
        pass

    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"},
    )
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=texts,
        embeddings=vectors.tolist(),
        metadatas=[c["metadata"] for c in chunks],
    )
    return vectors, embed_time, collection
