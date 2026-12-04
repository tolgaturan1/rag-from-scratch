"""Measure source and passage retrieval on a small set of labeled questions."""

from pathlib import Path

from src.retrieval import HybridSearch


CASES = (
    ("What is retrieval augmented generation for knowledge-intensive NLP?",
     "rag_original_paper.pdf", ("dense vector index of Wikipedia",)),
    ("How does DeepSeek-R1-Zero learn reasoning?",
     "deepseek_r1_paper.pdf", ("bypass the conventional supervised fine-tuning",)),
    ("What model sizes are available in the Qwen2.5 series?",
     "qwen2_5_tech_report.pdf", ("0.5B, 1.5B, 3B, 7B, 14B, 32B, and 72B",)),
    ("How do I install FastAPI and run a server?",
     "fastapi_readme.md", ('uv add "fastapi[standard]"', "uv run fastapi dev")),
    ("How do I install vLLM with uv?",
     "vllm_readme.md", ("uv pip install vllm",)),
    ("What is PagedAttention in vLLM?",
     "vllm_readme.md", ("Efficient management of attention key and value memory with [**PagedAttention**]",)),
)


def main() -> None:
    directory = Path(__file__).resolve().parents[1] / "data" / "raw"
    search = HybridSearch(directory)
    document_ranks = []
    passage_hits = 0
    for question, expected, snippets in CASES:
        results = search.search(question, limit=5)
        source_results = [
            (i, " ".join(chunk.text.split()))
            for i, chunk in enumerate(results, 1)
            if chunk.document.source == expected
        ]
        rank = source_results[0][0] if source_results else 0
        document_ranks.append(rank)
        found = sum(any(snippet in passage for _, passage in source_results) for snippet in snippets)
        passage_hits += found == len(snippets)
        print(f"{question} | {expected} | document rank {rank or '-'} | evidence {found}/{len(snippets)}")
    count = len(CASES)
    print(f"Document Hit@5: {sum(rank > 0 for rank in document_ranks)}/{count}")
    print(f"Document MRR@5: {sum(1 / rank for rank in document_ranks if rank) / count:.3f}")
    print(f"Full evidence coverage@5: {passage_hits}/{count}")


if __name__ == "__main__":
    main()
