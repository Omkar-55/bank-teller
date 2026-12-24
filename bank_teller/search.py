"""Search over the policy documents. One document = one chunk."""

import hashlib
import json
import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from bank_teller.embed import embed, embed_model

# Qwen3 embedding models expect queries (not documents) to carry an instruction.
QUERY_PREFIX = "Instruct: Given a web search query, retrieve relevant passages that answer the query\nQuery:"


# Our changes to the benchmark's policies (D25). The downloaded data stays untouched.
POLICY_OVERRIDES = {
    "doc_checking_accounts_light_green_account_005": [(  # D30
        "Cash withdrawals are limited to $150 per day at ATMs.",
        "Cash withdrawals are limited to $150 per day at ATMs. Temporary increases are not offered "
        "on this account; a customer who needs more must be offered a transfer to a person.",
    )],
    "doc_checking_accounts_checking_accounts_(general)_009": [("exactly 8 times", "exactly 3 times")],
}

# Never searchable, so the model never sees them (D27). This one holds a secret code.
EXCLUDED_DOCUMENTS = {"doc_customer_support_special_support_codes_001"}


@dataclass(frozen=True)
class Document:
    id: str
    title: str
    content: str


def is_internal(title: str) -> bool:
    """Agent-only documents: the agent may apply them, the customer never sees them."""
    return "internal" in title.lower()


def load_documents() -> list[Document]:
    data_dir = os.environ.get("TAU2_DATA_DIR", "data")
    folder = Path(data_dir) / "tau2/domains/banking_knowledge/documents"
    paths = sorted(folder.glob("*.json"))
    if not paths:
        raise FileNotFoundError(f"No documents in {folder}. Run scripts/fetch_data.sh first.")
    documents = [Document(**json.loads(p.read_text())) for p in paths]
    return [apply_overrides(d) for d in documents if d.id not in EXCLUDED_DOCUMENTS]


def apply_overrides(document: Document) -> Document:
    content = document.content
    for old, new in POLICY_OVERRIDES.get(document.id, []):
        if old not in content:
            raise ValueError(f"Override text {old!r} not found in {document.id}. Did the data change?")
        content = content.replace(old, new)
    return replace(document, content=content)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Search:
    def __init__(self, documents: list[Document]):
        self.documents = documents
        self._index = BM25Okapi([tokenize(f"{d.title} {d.content}") for d in documents])

    def search(self, query: str, k: int = 10) -> list[Document]:
        scores = self._index.get_scores(tokenize(query))
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        return [self.documents[i] for i in ranked[:k] if scores[i] > 0]


def _unit(vectors: list[list[float]]) -> np.ndarray:
    matrix = np.array(vectors, dtype=np.float32)
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class EmbeddingSearch:
    """Ranks documents by cosine similarity. Document vectors are cached on disk."""

    def __init__(self, documents: list[Document], embed_fn=embed, cache_dir: Path | None = None):
        self.documents = documents
        self._embed = embed_fn
        texts = [f"{d.title}\n{d.content}" for d in documents]
        if cache_dir is None:
            self._vectors = _unit(embed_fn(texts))
            return
        # A changed document or model gives a new file name, so the cache can't go stale.
        digest = hashlib.sha256(json.dumps([embed_model(), texts]).encode()).hexdigest()[:16]
        path = cache_dir / f"embeddings-{digest}.npy"
        if not path.exists():
            cache_dir.mkdir(parents=True, exist_ok=True)
            np.save(path, _unit(embed_fn(texts)))
        self._vectors = np.load(path)

    def search(self, query: str, k: int = 10) -> list[Document]:
        scores = self._vectors @ _unit(self._embed([QUERY_PREFIX + query]))[0]
        return [self.documents[i] for i in np.argsort(-scores)[:k]]


class HybridSearch:
    """Merges rankings with reciprocal rank fusion: each list adds 1 / (60 + rank)."""

    def __init__(self, searchers: list, depth: int = 50, rrf_k: int = 60):
        self.searchers = searchers
        self.depth = depth
        self.rrf_k = rrf_k

    def search(self, query: str, k: int = 10) -> list[Document]:
        scores: dict[str, float] = {}
        found: dict[str, Document] = {}
        for searcher in self.searchers:
            for rank, doc in enumerate(searcher.search(query, self.depth), start=1):
                scores[doc.id] = scores.get(doc.id, 0.0) + 1 / (self.rrf_k + rank)
                found[doc.id] = doc
        return [found[i] for i in sorted(scores, key=scores.get, reverse=True)[:k]]


def default_search() -> HybridSearch:
    """What the agent uses (D26)."""
    documents = load_documents()
    cache = Path(os.environ.get("TAU2_DATA_DIR", "data")) / "cache"
    return HybridSearch([BM25Search(documents), EmbeddingSearch(documents, cache_dir=cache)])
