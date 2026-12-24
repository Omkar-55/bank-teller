import pytest

from bank_teller.search import (
    BM25Search,
    Document,
    EmbeddingSearch,
    HybridSearch,
    apply_overrides,
)

DOCS = [
    Document("fees", "Annual fees", "The Gold card annual fee is waived in year one."),
    Document("lost", "Lost cards", "Freeze the card and order a replacement."),
    Document("wire", "Wire transfers", "Outgoing wires settle the same business day."),
]


def test_best_match_comes_first():
    assert BM25Search(DOCS).search("is the annual fee waived?")[0].id == "fees"


def test_no_shared_words_returns_nothing():
    assert BM25Search(DOCS).search("mortgage") == []


def fake_embed(texts):
    """Stand-in for the API: one number per topic word, so no key or network is needed."""
    return [[t.lower().count("fee") + 0.01, t.lower().count("wire") + 0.01] for t in texts]


def test_embedding_search_ranks_by_similarity():
    assert EmbeddingSearch(DOCS, embed_fn=fake_embed).search("wire cutoff", k=1)[0].id == "wire"


def test_document_vectors_are_cached(tmp_path):
    calls = []

    def counting(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    EmbeddingSearch(DOCS, embed_fn=counting, cache_dir=tmp_path)
    EmbeddingSearch(DOCS, embed_fn=counting, cache_dir=tmp_path)
    assert calls == [len(DOCS)]


class FixedSearch:
    def __init__(self, *ids):
        self.docs = [Document(i, i, i) for i in ids]

    def search(self, query, k=10):
        return self.docs[:k]


def test_hybrid_prefers_documents_both_methods_rank_well():
    hybrid = HybridSearch([FixedSearch("a", "b", "c"), FixedSearch("b", "d", "a")])
    assert [d.id for d in hybrid.search("q", k=2)] == ["b", "a"]


def test_override_changes_eight_to_three():
    doc_id = "doc_checking_accounts_checking_accounts_(general)_009"
    changed = apply_overrides(Document(doc_id, "t", "ask exactly 8 times"))
    assert changed.content == "ask exactly 3 times"


def test_override_fails_loudly_if_text_is_gone():
    with pytest.raises(ValueError):
        apply_overrides(Document("doc_checking_accounts_checking_accounts_(general)_009", "t", "reworded"))
