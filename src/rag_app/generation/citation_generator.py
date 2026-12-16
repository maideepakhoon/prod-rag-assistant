from openai import AsyncOpenAI
from pydantic import BaseModel, Field

from rag_app.core.config import Settings, get_settings
from rag_app.retrieval.hybrid_retriever import RetrievedChunk


class Citation(BaseModel):
    """Verified source reference attached to the final answer."""

    source_number: int
    chunk_id: str
    section: str
    source: str
    relevance_score: float


class GeneratedAnswer(BaseModel):
    """Final grounded response returned by the generator."""

    answer: str
    citations: list[Citation]
    answered: bool


class _LLMJsonSchema(BaseModel):
    """Internal schema used to validate the raw JSON returned by the LLM."""

    answer: str = Field(description="Grounded answer with inline [Source N] tags.")
    cited_sources: list[int] = Field(
        default_factory=list,
        description="List of integer source numbers referenced in the answer.",
    )
    answered: bool = Field(
        description="True if answered from context; False if insufficient info."
    )


SYSTEM_PROMPT = """You are a precise, citation-backed document Q&A assistant.
Answer the user's question using ONLY the numbered context blocks provided below.

Strict rules:
1. Do NOT use outside knowledge, assumptions, or unstated facts.
2. Cite your claims inline using [Source N] matching the context block number (for example, [Source 1]).
3. If the context does not contain enough information to answer the question completely, set "answered" to false and set "answer" to: "Insufficient information in the provided documents."
4. Respond ONLY with a valid JSON object matching this exact structure:
{
  "answer": "Your concise, factual answer with [Source 1] citations.",
  "cited_sources": [1],
  "answered": true
}"""

def format_context_blocks(chunks: list[RetrievedChunk]) -> str:
    """Formats retrieved chunks as numbered [Source N] blocks for the prompt."""
    blocks: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        blocks.append(
            f"[Source {idx}] (File: {chunk.source} | Section: {chunk.section})\n{chunk.text}"
        )
    return "\n\n---\n\n".join(blocks)


class CitationGenerator:
    """Generates grounded answers and verifies every citation against retrieved chunks."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: AsyncOpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.client = client or AsyncOpenAI(
            api_key=self.settings.llm_api_key or "missing-key",
            base_url=self.settings.llm_base_url,
        )

    def _map_verified_citations(
        self, raw_indices: list[int], chunks: list[RetrievedChunk]
    ) -> list[Citation]:
        """Filters out invalid/hallucinated source numbers and attaches real metadata."""
        verified: list[Citation] = []
        seen: set[int] = set()

        for num in raw_indices:
            if num in seen or num < 1 or num > len(chunks):
                continue
            seen.add(num)
            chunk = chunks[num - 1]
            verified.append(
                Citation(
                    source_number=num,
                    chunk_id=chunk.chunk_id,
                    section=chunk.section,
                    source=chunk.source,
                    relevance_score=round(chunk.score, 4),
                )
            )
        return verified

    async def generate(
        self, question: str, chunks: list[RetrievedChunk]
    ) -> GeneratedAnswer:
        """Produces a citation-backed answer from retrieved chunks."""
        if not chunks:
            return GeneratedAnswer(
                answer="Insufficient information in the provided documents.",
                citations=[],
                answered=False,
            )

        context_text = format_context_blocks(chunks)
        user_prompt = f"Context:\n{context_text}\n\nQuestion: {question}"

        completion = await self.client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=self.settings.llm_temperature,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        )

        raw_content = completion.choices[0].message.content or "{}"
        parsed = _LLMJsonSchema.model_validate_json(raw_content)

        if not parsed.answered:
            return GeneratedAnswer(
                answer="Insufficient information in the provided documents.",
                citations=[],
                answered=False,
            )

        verified_citations = self._map_verified_citations(parsed.cited_sources, chunks)
        return GeneratedAnswer(
            answer=parsed.answer,
            citations=verified_citations,
            answered=True,
        )