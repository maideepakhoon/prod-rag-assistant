from pydantic import BaseModel, Field

from rag_app.generation.citation_generator import Citation
from rag_app.retrieval.hybrid_retriever import SearchMode


class QueryRequest(BaseModel):
    """Incoming JSON payload for asking a question."""

    question: str = Field(
        ...,
        min_length=3,
        max_length=1000,
        examples=["What is the Section 87A tax rebate under the New Tax Regime?"],
    )
    top_k: int = Field(default=4, ge=1, le=10)
    mode: SearchMode = Field(default="hybrid")
    source_filter: str | None = Field(default=None)


class LatencyMetrics(BaseModel):
    """Breakdown of response time in milliseconds."""

    retrieval_ms: float
    generation_ms: float
    total_ms: float


class QueryResponse(BaseModel):
    """Outgoing JSON payload with grounded answer, citations, and timings."""

    question: str
    answer: str
    answered: bool
    mode: SearchMode
    citations: list[Citation]
    latency: LatencyMetrics


class IngestRequest(BaseModel):
    """Request body to index or re-index a Markdown file from the data folder."""

    file_path: str = Field(
        default="data/indian_tax_rules_fy25_26.md",
        examples=["data/indian_tax_rules_fy25_26.md"],
    )


class IngestResponse(BaseModel):
    """Confirmation after indexing chunks into Qdrant."""

    file_path: str
    chunks_indexed: int
    total_collection_points: int


class HealthResponse(BaseModel):
    """Service readiness and vector database status."""

    status: str
    collection_name: str
    indexed_chunks: int
    llm_model: str