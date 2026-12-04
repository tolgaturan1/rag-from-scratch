"""Run a source-grounded question and answer demo."""

import argparse
import os
from pathlib import Path

from src.answer import excerpts, generate
from src.retrieval import HybridSearch


PROJECT_DIR = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Teknik belgelerde kaynaklı arama")
    parser.add_argument("question", nargs="?", help="Tek seferlik soru")
    parser.add_argument("--model", default=os.getenv("RAG_OLLAMA_MODEL"), help="Yerel Ollama modeli")
    parser.add_argument("--embedding-model", help="Sentence Transformers model adı veya yerel yolu")
    args = parser.parse_args()

    directory = PROJECT_DIR / "data" / "raw"
    if not directory.is_dir():
        parser.exit(1, "Kaynak belgeler eksik. Önce python scripts/download_docs.py çalıştır.\n")

    print("Belgeler indeksleniyor...", flush=True)
    try:
        search = HybridSearch(directory, args.embedding_model)
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"İndeks kurulamadı: {error}\n")
    print(f"{len(search.chunks)} parça hazır.")

    def show_answer(question: str) -> None:
        chunks = search.search(question)
        if not chunks:
            print("İlgili kaynak bulunamadı.")
            return
        if args.model:
            try:
                answer = generate(question, chunks, args.model)
            except (OSError, ValueError) as error:
                print(f"Ollama cevabı alınamadı: {error}")
            else:
                if answer:
                    print(answer)
                    return
                print("Model kaynaklardan yeterli kanıt çıkaramadı.")
        print("Kaynak alıntıları:")
        print(excerpts(question, chunks))

    if args.question is not None:
        show_answer(args.question)
        return

    print("En iyi sonuç için İngilizce sor. Çıkmak için Enter'a bas.")
    while True:
        try:
            question = input("\nSoru> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not question:
            break
        show_answer(question)


if __name__ == "__main__":
    main()
