import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, RedirectResponse
FRONTEND_FILE = Path("static/index.html")

from rag_app.core.config import Settings, get_settings
from rag_app.core.schemas import (
    HealthResponse,
    IngestRequest,
    IngestResponse,
    LatencyMetrics,
    QueryRequest,
    QueryResponse,
)
from rag_app.generation.citation_generator import CitationGenerator
from rag_app.ingestion.chunker import chunk_file
from rag_app.ingestion.indexer import ensure_hybrid_collection, index_chunks
from rag_app.retrieval.hybrid_retriever import HybridRetriever

UPLOAD_DIR = Path("data/uploads")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Loads shared retriever & LLM generator once at startup and cleans up on shutdown."""
    settings = get_settings()
    retriever = HybridRetriever(settings=settings)
    generator = CitationGenerator(settings=settings)

    # Auto-index the seed tax document on a fresh cloud deployment where qdrant_storage is empty
    ensure_hybrid_collection(retriever.client, settings)
    seed_file = Path("data/indian_tax_rules_fy25_26.md")
    existing_count = retriever.client.count(
        collection_name=settings.qdrant_collection_name,
        exact=True,
    ).count
    if existing_count == 0 and seed_file.exists():
        _ingest_local_file(seed_file, settings, retriever)

    app.state.settings = settings
    app.state.retriever = retriever
    app.state.generator = generator

    try:
        yield
    finally:
        retriever.close()


app = FastAPI(
    title="Production RAG Tax Assistant",
    description="Citation-backed Indian Income Tax Q&A with Hybrid Search (Dense + BM25 RRF)",
    version="1.1.0",
    lifespan=lifespan,
)


@app.get("/", include_in_schema=False)
async def serve_frontend():
    """Serves the interactive web UI at / (falls back to /docs if missing)."""
    if FRONTEND_FILE.exists():
        return FileResponse(FRONTEND_FILE)
    return RedirectResponse(url="/docs")


def get_app_settings(request: Request) -> Settings:
    return request.app.state.settings


def get_retriever(request: Request) -> HybridRetriever:
    return request.app.state.retriever


def get_generator(request: Request) -> CitationGenerator:
    return request.app.state.generator


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
RetrieverDep = Annotated[HybridRetriever, Depends(get_retriever)]
GeneratorDep = Annotated[CitationGenerator, Depends(get_generator)]


def _ingest_local_file(
    target: Path,
    settings: Settings,
    retriever: HybridRetriever,
) -> tuple[int, int]:
    """Chunks any supported file (.md or .pdf) and indexes it into the active Qdrant client."""
    chunks = chunk_file(
        file_path=target,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
    )
    indexed = index_chunks(
        chunks=chunks,
        settings=settings,
        client=retriever.client,
        dense_model=retriever.dense_model,
        sparse_model=retriever.sparse_model,
    )
    total = retriever.client.count(
        collection_name=settings.qdrant_collection_name,
        exact=True,
    ).count
    return indexed, total


@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check(
    settings: SettingsDep,
    retriever: RetrieverDep,
) -> HealthResponse:
    """Checks API readiness and reports how many chunks are stored in Qdrant."""
    count_res = await run_in_threadpool(
        retriever.client.count,
        collection_name=settings.qdrant_collection_name,
        exact=True,
    )
    return HealthResponse(
        status="ok",
        collection_name=settings.qdrant_collection_name,
        indexed_chunks=count_res.count,
        llm_model=settings.llm_model,
    )


@app.post("/api/v1/query", response_model=QueryResponse, tags=["RAG"])
async def query_knowledge_base(
    payload: QueryRequest,
    retriever: RetrieverDep,
    generator: GeneratorDep,
) -> QueryResponse:
    """Runs hybrid retrieval + grounded citation generation and returns latency metrics."""
    total_start = time.perf_counter()

    retrieval_start = time.perf_counter()
    chunks = await run_in_threadpool(
        retriever.search,
        query=payload.question,
        top_k=payload.top_k,
        mode=payload.mode,
        source_filter=payload.source_filter,
    )
    retrieval_ms = (time.perf_counter() - retrieval_start) * 1000

    gen_start = time.perf_counter()
    try:
        generated = await generator.generate(payload.question, chunks)
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {exc}",
        ) from exc
    generation_ms = (time.perf_counter() - gen_start) * 1000
    total_ms = (time.perf_counter() - total_start) * 1000

    return QueryResponse(
        question=payload.question,
        answer=generated.answer,
        answered=generated.answered,
        mode=payload.mode,
        citations=generated.citations,
        latency=LatencyMetrics(
            retrieval_ms=round(retrieval_ms, 2),
            generation_ms=round(generation_ms, 2),
            total_ms=round(total_ms, 2),
        ),
    )


@app.post("/api/v1/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest_document_by_path(
    payload: IngestRequest,
    settings: SettingsDep,
    retriever: RetrieverDep,
) -> IngestResponse:
    """Chunks and indexes an existing .md or .pdf file on disk."""
    target = Path(payload.file_path)
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {payload.file_path}")

    try:
        indexed_count, total_points = await run_in_threadpool(
            _ingest_local_file, target, settings, retriever
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        file_path=str(target),
        chunks_indexed=indexed_count,
        total_collection_points=total_points,
    )


@app.post("/api/v1/ingest/upload", response_model=IngestResponse, tags=["Ingestion"])
async def upload_and_ingest_document(
    settings: SettingsDep,
    retriever: RetrieverDep,
    file: UploadFile = File(..., description="Upload a .pdf or .md document to index"),
) -> IngestResponse:
    """Accepts a .pdf or .md file upload, saves it to data/uploads/, and indexes it."""
    if not file.filename:
        raise HTTPException(status_code=400, detail="Uploaded file must have a filename.")

    suffix = Path(file.filename).suffix.lower()
    if suffix not in {".pdf", ".md"}:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Please upload a .pdf or .md file.",
        )

    # Sanitize filename using Path(...).name to block directory traversal attacks
    safe_name = Path(file.filename).name
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    saved_path = UPLOAD_DIR / safe_name

    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    saved_path.write_bytes(content)

    try:
        indexed_count, total_points = await run_in_threadpool(
            _ingest_local_file, saved_path, settings, retriever
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return IngestResponse(
        file_path=str(saved_path),
        chunks_indexed=indexed_count,
        total_collection_points=total_points,
    )