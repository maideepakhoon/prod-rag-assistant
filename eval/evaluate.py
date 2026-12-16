import asyncio
import json
import sys
import time
from pathlib import Path

import numpy as np

# Ensure 'src' is on Python's import path even if PYTHONPATH wasn't set manually
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_PATH = PROJECT_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from rag_app.core.config import get_settings
from rag_app.generation.citation_generator import CitationGenerator
from rag_app.retrieval.hybrid_retriever import HybridRetriever, SearchMode


def evaluate_retrieval_modes(
    retriever: HybridRetriever,
    dataset: list[dict],
    top_k: int = 3,
) -> dict[str, dict]:
    """Benchmarks Dense, Sparse, and Hybrid retrieval on Hit Rate@K, MRR, and Latency."""
    answerable = [item for item in dataset if item["should_answer"]]
    modes: list[SearchMode] = ["dense", "sparse", "hybrid"]
    summary: dict[str, dict] = {}

    for mode in modes:
        hits = 0
        reciprocal_ranks: list[float] = []
        latencies_ms: list[float] = []

        for item in answerable:
            expected_section = (item["expected_section_keyword"] or "").lower()

            start = time.perf_counter()
            results = retriever.search(item["question"], top_k=top_k, mode=mode)
            elapsed_ms = (time.perf_counter() - start) * 1000
            latencies_ms.append(elapsed_ms)

            # Check the rank (1-based) of the first chunk matching the expected section
            found_rank = 0
            for rank, chunk in enumerate(results, start=1):
                if expected_section in chunk.section.lower():
                    found_rank = rank
                    break

            if found_rank > 0:
                hits += 1
                reciprocal_ranks.append(1.0 / found_rank)
            else:
                reciprocal_ranks.append(0.0)

        summary[mode] = {
            f"hit_rate_at_{top_k}": round(hits / len(answerable), 4),
            f"mrr_at_{top_k}": round(float(np.mean(reciprocal_ranks)), 4),
            "p50_latency_ms": round(float(np.percentile(latencies_ms, 50)), 2),
            "p95_latency_ms": round(float(np.percentile(latencies_ms, 95)), 2),
        }

    return summary


async def evaluate_end_to_end(
    retriever: HybridRetriever,
    generator: CitationGenerator,
    dataset: list[dict],
    top_k: int = 4,
) -> dict:
    """Benchmarks full Hybrid RAG: Answer Keyword Recall, Citations, Abstention, and Latency."""
    answerable_total = 0
    citation_grounded_count = 0
    keyword_recalls: list[float] = []

    trap_total = 0
    trap_abstained_count = 0

    e2e_latencies_ms: list[float] = []
    detailed_results: list[dict] = []

    for item in dataset:
        question = item["question"]
        should_answer = item["should_answer"]

        start = time.perf_counter()
        chunks = retriever.search(question, top_k=top_k, mode="hybrid")
        generated = await generator.generate(question, chunks)
        total_ms = (time.perf_counter() - start) * 1000
        e2e_latencies_ms.append(total_ms)

        if should_answer:
            answerable_total += 1
            has_valid_citations = generated.answered and len(generated.citations) >= 1
            if has_valid_citations:
                citation_grounded_count += 1

            expected_kws = item.get("expected_answer_keywords", [])
            answer_lower = generated.answer.lower()
            matched_kws = [kw for kw in expected_kws if kw.lower() in answer_lower]
            kw_recall = len(matched_kws) / len(expected_kws) if expected_kws else 1.0
            keyword_recalls.append(kw_recall)
            passed = has_valid_citations and kw_recall >= 0.5
        else:
            trap_total += 1
            passed = not generated.answered
            if passed:
                trap_abstained_count += 1

        detailed_results.append(
            {
                "id": item["id"],
                "category": item["category"],
                "question": question,
                "should_answer": should_answer,
                "model_answered": generated.answered,
                "citations_count": len(generated.citations),
                "passed": passed,
                "latency_ms": round(total_ms, 2),
            }
        )

        # Brief pause to avoid hitting free-tier LLM requests-per-minute limits
        await asyncio.sleep(1.5)

    return {
        "metrics": {
            "citation_grounding_rate": round(
                citation_grounded_count / max(answerable_total, 1), 4
            ),
            "answer_keyword_recall": round(float(np.mean(keyword_recalls)), 4),
            "out_of_scope_abstention_accuracy": round(
                trap_abstained_count / max(trap_total, 1), 4
            ),
            "e2e_p50_latency_ms": round(float(np.percentile(e2e_latencies_ms, 50)), 2),
            "e2e_p95_latency_ms": round(float(np.percentile(e2e_latencies_ms, 95)), 2),
        },
        "cases": detailed_results,
    }


async def main() -> None:
    settings = get_settings()
    dataset_path = PROJECT_ROOT / "eval" / "golden_dataset.json"
    report_path = PROJECT_ROOT / "eval" / "benchmark_report.json"

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    print(f"Running RAG Evaluation Suite on {len(dataset)} golden questions...")
    print(f"LLM Model: {settings.llm_model} | Collection: {settings.qdrant_collection_name}\n")

    with HybridRetriever(settings=settings) as retriever:
        generator = CitationGenerator(settings=settings)

        # 1. Compare Dense vs Sparse vs Hybrid Retrieval
        retrieval_summary = evaluate_retrieval_modes(retriever, dataset, top_k=3)

        print("=== 1. RETRIEVAL BENCHMARK (Top-3 across 10 Answerable Questions) ===")
        print(f"{'Mode':<10} | {'Hit Rate@3':<11} | {'MRR@3':<8} | {'P50 (ms)':<10} | {'P95 (ms)':<10}")
        print("-" * 60)
        for mode, stats in retrieval_summary.items():
            print(
                f"{mode.upper():<10} | "
                f"{stats['hit_rate_at_3']:<11.2%} | "
                f"{stats['mrr_at_3']:<8.4f} | "
                f"{stats['p50_latency_ms']:<10.2f} | "
                f"{stats['p95_latency_ms']:<10.2f}"
            )

        # 2. Evaluate Full End-to-End Hybrid Pipeline + Hallucination Safety
        print("\n=== 2. END-TO-END GENERATION & SAFETY BENCHMARK (All 12 Questions) ===")
        e2e_report = await evaluate_end_to_end(retriever, generator, dataset, top_k=4)
        m = e2e_report["metrics"]

        print(f"Citation Grounding Rate      : {m['citation_grounding_rate']:.2%}")
        print(f"Answer Keyword Recall        : {m['answer_keyword_recall']:.2%}")
        print(f"Out-of-Scope Abstention Acc. : {m['out_of_scope_abstention_accuracy']:.2%}")
        print(f"End-to-End P50 Latency       : {m['e2e_p50_latency_ms']:.2f} ms")
        print(f"End-to-End P95 Latency       : {m['e2e_p95_latency_ms']:.2f} ms")

        failed = [c for c in e2e_report["cases"] if not c["passed"]]
        print(f"\nFailed Cases: {len(failed)} / {len(dataset)}")
        for f in failed:
            print(f"  - [{f['id']}] {f['question']} (answered={f['model_answered']})")

    full_report = {
        "llm_model": settings.llm_model,
        "retrieval_comparison": retrieval_summary,
        "end_to_end": e2e_report,
    }
    report_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")
    print(f"\nFull benchmark report saved to: {report_path}")
    print("PHASE 5 COMPLETE! CONGRATULATIONS!")


if __name__ == "__main__":
    asyncio.run(main())