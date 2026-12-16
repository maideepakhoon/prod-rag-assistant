from typing import Literal
from fastembed import SparseTextEmbedding, TextEmbedding
from pydantic import BaseModel
from qdrant_client import QdrantClient, models

from rag_app.core.config import Settings, get_settings
from rag_app.ingestion.indexer import create_qdrant_client

SearchMode = Literal["hybrid", "dense", "sparse"]


class RetrievedChunk(BaseModel):
    """Represents one search result returned by Qdrant."""

    chunk_id: str
    score: float
    text: str
    source: str
    section: str
    chunk_index: int


class HybridRetriever:
    """Runs Dense (meaning), Sparse (keyword), or Hybrid RRF search with optional filters."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: QdrantClient | None = None,
        dense_model: TextEmbedding | None = None,
        sparse_model: SparseTextEmbedding | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._owns_client = client is None
        self.client = client or create_qdrant_client(self.settings)

        # Load the ONNX models ONCE at startup so every query stays fast
        self.dense_model = dense_model or TextEmbedding(
            model_name=self.settings.dense_model_name
        )
        self.sparse_model = sparse_model or SparseTextEmbedding(
            model_name=self.settings.sparse_model_name
        )

    def _build_filter(self, source_filter: str | None) -> models.Filter | None:
        """Builds a Qdrant metadata filter if the caller restricts search to one file."""
        if not source_filter:
            return None
        return models.Filter(
            must=[
                models.FieldCondition(
                    key="source",
                    match=models.MatchValue(value=source_filter),
                )
            ]
        )

    def search(
        self,
        query: str,
        top_k: int | None = None,
        mode: SearchMode = "hybrid",
        source_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        """Finds the top matching chunks using hybrid, dense-only, or sparse-only mode."""
        limit = top_k or self.settings.top_k_results
        q_filter = self._build_filter(source_filter)

        if mode == "dense":
            dense_query = next(iter(self.dense_model.embed([query]))).tolist()
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection_name,
                query=dense_query,
                using="dense",
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )
        elif mode == "sparse":
            sparse_raw = next(iter(self.sparse_model.embed([query])))
            sparse_query = models.SparseVector(
                indices=sparse_raw.indices.tolist(),
                values=sparse_raw.values.tolist(),
            )
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection_name,
                query=sparse_query,
                using="sparse",
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )
        else:
            # Hybrid mode: run BOTH dense and sparse branches and fuse ranks with RRF
            dense_query = next(iter(self.dense_model.embed([query]))).tolist()
            sparse_raw = next(iter(self.sparse_model.embed([query])))
            sparse_query = models.SparseVector(
                indices=sparse_raw.indices.tolist(),
                values=sparse_raw.values.tolist(),
            )
            response = self.client.query_points(
                collection_name=self.settings.qdrant_collection_name,
                prefetch=[
                    models.Prefetch(
                        query=dense_query,
                        using="dense",
                        limit=self.settings.prefetch_limit,
                    ),
                    models.Prefetch(
                        query=sparse_query,
                        using="sparse",
                        limit=self.settings.prefetch_limit,
                    ),
                ],
                query=models.FusionQuery(fusion=models.Fusion.RRF),
                query_filter=q_filter,
                limit=limit,
                with_payload=True,
            )

        results: list[RetrievedChunk] = []
        for point in response.points:
            payload = point.payload or {}
            results.append(
                RetrievedChunk(
                    chunk_id=str(point.id),
                    score=float(point.score),
                    text=str(payload.get("text", "")),
                    source=str(payload.get("source", "")),
                    section=str(payload.get("section", "")),
                    chunk_index=int(payload.get("chunk_index", 0)),
                )
            )
        return results

    def close(self) -> None:
        """Releases the local Qdrant storage lock cleanly on Windows."""
        if self._owns_client:
            self.client.close()

    def __enter__(self) -> "HybridRetriever":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()