from pathlib import Path
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from rag_app.core.config import Settings, get_settings
from rag_app.ingestion.chunker import DocumentChunk, chunk_markdown_file


def create_qdrant_client(settings: Settings) -> QdrantClient:
    """Connects to Qdrant Cloud/Docker if QDRANT_URL is set, otherwise uses a local folder."""
    if settings.qdrant_url:
        return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)
    return QdrantClient(path=settings.qdrant_local_path)


def ensure_hybrid_collection(client: QdrantClient, settings: Settings) -> None:
    """Creates the Qdrant collection with both 'dense' and 'sparse' vector slots if missing."""
    if client.collection_exists(settings.qdrant_collection_name):
        return

    client.create_collection(
        collection_name=settings.qdrant_collection_name,
        vectors_config={
            "dense": models.VectorParams(
                size=settings.dense_vector_size,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams(),
        },
    )


def index_chunks(
    chunks: list[DocumentChunk],
    settings: Settings | None = None,
    client: QdrantClient | None = None,
    dense_model: TextEmbedding | None = None,
    sparse_model: SparseTextEmbedding | None = None,
) -> int:
    """Turns DocumentChunks into dense + sparse vectors and saves them into Qdrant."""
    if not chunks:
        return 0

    cfg = settings or get_settings()
    owns_client = client is None
    db = client or create_qdrant_client(cfg)

    try:
        ensure_hybrid_collection(db, cfg)

        # Load lightweight CPU embedding models if not already passed in
        dense_embedder = dense_model or TextEmbedding(model_name=cfg.dense_model_name)
        sparse_embedder = sparse_model or SparseTextEmbedding(model_name=cfg.sparse_model_name)

        texts = [c.text for c in chunks]
        dense_vectors = list(dense_embedder.embed(texts))
        sparse_vectors = list(sparse_embedder.embed(texts))

        points: list[models.PointStruct] = []
        for chunk, d_vec, s_vec in zip(chunks, dense_vectors, sparse_vectors):
            points.append(
                models.PointStruct(
                    id=chunk.chunk_id,
                    vector={
                        "dense": d_vec.tolist(),
                        "sparse": models.SparseVector(
                            indices=s_vec.indices.tolist(),
                            values=s_vec.values.tolist(),
                        ),
                    },
                    payload={
                        "text": chunk.text,
                        "source": chunk.source,
                        "section": chunk.section,
                        "chunk_index": chunk.chunk_index,
                    },
                )
            )

        # upsert = insert if new, overwrite if the same chunk_id already exists
        db.upsert(collection_name=cfg.qdrant_collection_name, points=points)
        return len(points)
    finally:
        # Cleanly release the local storage lock on Windows when done
        if owns_client:
            db.close()


def ingest_markdown_file(file_path: Path, settings: Settings | None = None) -> int:
    """Full Phase 2 pipeline: reads a Markdown file, chunks it, and indexes it into Qdrant."""
    cfg = settings or get_settings()
    chunks = chunk_markdown_file(
        file_path=file_path,
        chunk_size=cfg.chunk_size,
        chunk_overlap=cfg.chunk_overlap,
    )
    return index_chunks(chunks, settings=cfg)