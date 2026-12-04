"""Hybrid document retrieval with FAISS, BM25 and reciprocal rank fusion."""

from collections import defaultdict
from pathlib import Path
import re

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from .chunker import recursive_chunks
from .ingestion import Chunk, read_document


def terms(text: str) -> list[str]:
    return [
        word for word in re.findall(r"[^\W_]+", text.casefold())
        if word not in ENGLISH_STOP_WORDS
    ]


class HybridSearch:
    def __init__(self, directory: Path, embedding_model: str | None = None):
        self.chunks = [
            chunk
            for path in sorted(directory.iterdir())
            if path.is_file() and path.suffix.lower() in {".pdf", ".md"}
            for page in read_document(path)
            for chunk in recursive_chunks(page)
            if terms(chunk.text)
        ]
        if not self.chunks:
            raise ValueError(f"No searchable text in {directory}")

        texts = [" ".join((*chunk.document.headings, chunk.text)) for chunk in self.chunks]
        self.bm25 = BM25Okapi([terms(text) for text in texts])
        if embedding_model:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(embedding_model)
            self.encode = model.encode
            vectors = self.encode(texts)
        else:
            vectorizer = TfidfVectorizer(
                tokenizer=terms, token_pattern=None, lowercase=False, ngram_range=(1, 2)
            )
            matrix = vectorizer.fit_transform(texts)
            components = min(128, *matrix.shape)
            if min(matrix.shape) > 1:
                svd = TruncatedSVD(n_components=components, random_state=42)
                vectors = svd.fit_transform(matrix)

                def encode(items: list[str]) -> np.ndarray:
                    return svd.transform(vectorizer.transform(items))
            else:
                vectors = matrix.toarray()

                def encode(items: list[str]) -> np.ndarray:
                    return vectorizer.transform(items).toarray()

            self.encode = encode

        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        faiss.normalize_L2(vectors)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def search(self, question: str, limit: int = 5) -> list[Chunk]:
        query_terms = terms(question)
        if not query_terms or limit <= 0:
            return []

        depth = min(max(20, limit), len(self.chunks))
        sparse_scores = self.bm25.get_scores(query_terms)
        sparse = [
            int(index)
            for index in np.argsort(-sparse_scores, kind="stable")[:depth]
            if sparse_scores[index] > 0
        ]
        vector = np.ascontiguousarray(self.encode([question]), dtype=np.float32)
        faiss.normalize_L2(vector)
        similarities, indices = self.index.search(vector, depth)
        dense = [
            int(index)
            for index, similarity in zip(indices[0], similarities[0])
            if index >= 0 and similarity > 1e-6
        ]

        fused = defaultdict(float)
        for ranking in (sparse, dense):
            for rank, index in enumerate(ranking, start=1):
                fused[index] += 1 / (60 + rank)
        return [self.chunks[index] for index in sorted(fused, key=fused.get, reverse=True)[:limit]]
