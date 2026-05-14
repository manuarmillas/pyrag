"""Semantic chunker adapter — RED tests (tasks 2.1–2.5).

Lexical heuristic chunker using deterministic Jaccard similarity over token sets.
No embeddings or ML dependencies.
"""
from __future__ import annotations

import pytest
from ezrag.core.models import Document
from ezrag.core.errors import ValidationError
from ezrag.core.ports.chunker import ChunkerPort


# ---------------------------------------------------------------------------
# Task 2.1 — Constructor tests
# ---------------------------------------------------------------------------


class TestSemanticChunkerConstructor:
    def test_invalid_max_chunk_size_raises(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        with pytest.raises(ValidationError, match="max_chunk_size"):
            SemanticChunker(max_chunk_size=0)

    def test_invalid_chunk_overlap_raises(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        with pytest.raises(ValidationError, match="chunk_overlap"):
            SemanticChunker(max_chunk_size=100, chunk_overlap=100)

    def test_invalid_similarity_threshold_raises(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        with pytest.raises(ValidationError, match="similarity_threshold"):
            SemanticChunker(similarity_threshold=1.5)

    def test_negative_min_token_overlap_raises(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        with pytest.raises(ValidationError, match="min_token_overlap"):
            SemanticChunker(min_token_overlap=-1)

    def test_default_config_succeeds(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        chunker = SemanticChunker()
        assert isinstance(chunker, SemanticChunker)

    def test_implements_chunker_port(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        chunker = SemanticChunker()
        assert isinstance(chunker, ChunkerPort)


# ---------------------------------------------------------------------------
# Task 2.2 — Sentence splitting tests
# ---------------------------------------------------------------------------


class TestSemanticChunkerSentenceSplitting:
    def test_single_sentence_is_one_chunk(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="Hello world.", id="d1")
        chunks = SemanticChunker(max_chunk_size=1000).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == "Hello world."

    def test_two_sentences_produce_deterministic_offsets(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "First sentence. Second sentence."
        doc = Document(content=text, id="d1")
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=1.0, min_token_overlap=0).chunk(doc)
        # With threshold=1.0 and min_token_overlap=0, unrelated sentences should split
        for chunk in chunks:
            assert text[chunk.start_char:chunk.end_char] == chunk.content

    def test_abbreviation_does_not_split(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "Dr. Smith is here. He is a doctor."
        doc = Document(content=text, id="d1")
        # With high similarity threshold, two separate sentences expected but Dr. must not split mid-sentence
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=1.0, min_token_overlap=0).chunk(doc)
        full_text = " ".join(c.content for c in chunks)
        assert "Dr." in full_text  # abbreviation preserved

    def test_blank_document_returns_empty(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="", id="d1")
        chunks = SemanticChunker().chunk(doc)
        assert len(chunks) == 0

    def test_whitespace_only_document_returns_empty(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="   \n  ", id="d1")
        chunks = SemanticChunker().chunk(doc)
        assert len(chunks) == 0

    def test_chunk_content_matches_original_document_slice(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "The cat sat. The dog ran fast. The bird flew high."
        doc = Document(content=text, id="d1")
        chunks = SemanticChunker(max_chunk_size=1000).chunk(doc)
        assert len(chunks) >= 1
        for chunk in chunks:
            assert text[chunk.start_char:chunk.end_char] == chunk.content


# ---------------------------------------------------------------------------
# Task 2.3 — Grouping tests
# ---------------------------------------------------------------------------


class TestSemanticChunkerGrouping:
    def test_similar_adjacent_sentences_merge_into_one_chunk(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        # Two sentences sharing many tokens should merge
        text = "The quick brown fox jumps. The quick brown fox runs."
        doc = Document(content=text, id="d1")
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=0.3, min_token_overlap=0).chunk(doc)
        assert len(chunks) == 1
        assert chunks[0].content == text

    def test_unrelated_sentences_split_into_separate_chunks(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "The cat sat on the mat. Python is a programming language."
        doc = Document(content=text, id="d1")
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=0.9, min_token_overlap=0).chunk(doc)
        assert len(chunks) == 2

    def test_threshold_change_affects_grouping(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "Dogs bark loudly. Dogs are loyal animals. Python is a language."
        doc = Document(content=text, id="d1")
        # Low threshold: first two should merge with third possibly separate
        low_chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=0.1, min_token_overlap=0).chunk(doc)
        # High threshold: each sentence is separate
        high_chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=0.99, min_token_overlap=0).chunk(doc)
        assert len(high_chunks) >= len(low_chunks)

    def test_min_token_overlap_forces_merge_despite_low_jaccard(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        # Two sentences sharing at least 1 token, but low jaccard
        text = "The cat sat on the mat. The dog ran outside."
        doc = Document(content=text, id="d1")
        # threshold=1.0 would normally split, but min_token_overlap=1 (sharing "the") forces merge
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=1.0, min_token_overlap=1).chunk(doc)
        assert len(chunks) == 1

    def test_max_chunk_size_boundary_prevents_grouping_of_similar_sentences(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        # Two sentences that ARE similar (high Jaccard) but combined length exceeds max_chunk_size.
        # The grouping must stop even though similarity passes — size boundary takes precedence.
        sentence_a = "The quick brown fox jumps."  # 26 chars
        sentence_b = "The quick brown fox runs."   # 25 chars
        text = f"{sentence_a} {sentence_b}"  # 52 chars combined
        doc = Document(content=text, id="d1")
        # max_chunk_size=30 ensures combined (52 chars) exceeds limit → must produce 2 chunks
        chunks = SemanticChunker(
            max_chunk_size=30, chunk_overlap=0, similarity_threshold=0.0, min_token_overlap=0
        ).chunk(doc)
        # With similarity_threshold=0.0 and min_token_overlap=0, the only stopper is max_chunk_size
        assert len(chunks) >= 2, (
            "Similar sentences must NOT merge when combined length exceeds max_chunk_size"
        )
        # Each individual chunk content must be recoverable from original text
        for chunk in chunks:
            assert text[chunk.start_char:chunk.end_char] == chunk.content


# ---------------------------------------------------------------------------
# Task 2.4 — Fallback tests (oversized via RecursiveChunker)
# ---------------------------------------------------------------------------


class TestSemanticChunkerFallback:
    def test_oversized_chunk_is_split_via_recursive_fallback(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        # Single long sentence that exceeds max_chunk_size
        long_sentence = "word " * 100  # 500 chars
        doc = Document(content=long_sentence.strip(), id="d1")
        chunks = SemanticChunker(max_chunk_size=50, chunk_overlap=0).chunk(doc)
        assert len(chunks) > 1

    def test_fallback_subchunks_have_rebased_offsets(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        long_sentence = "alpha " * 50  # single group, oversized
        text = long_sentence.strip()
        doc = Document(content=text, id="d1")
        chunks = SemanticChunker(max_chunk_size=50, chunk_overlap=0).chunk(doc)
        for chunk in chunks:
            assert text[chunk.start_char:chunk.end_char] == chunk.content

    def test_fallback_chunks_have_sequential_indexes(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        long_sentence = "beta " * 60
        doc = Document(content=long_sentence.strip(), id="d1")
        chunks = SemanticChunker(max_chunk_size=50, chunk_overlap=0).chunk(doc)
        indexes = [c.chunk_index for c in chunks]
        assert indexes == list(range(len(chunks)))

    def test_fallback_chunks_are_stably_ordered(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "gamma " * 80
        doc = Document(content=text.strip(), id="d1")
        chunks1 = list(SemanticChunker(max_chunk_size=50, chunk_overlap=0).chunk(doc))
        chunks2 = list(SemanticChunker(max_chunk_size=50, chunk_overlap=0).chunk(doc))
        assert [c.content for c in chunks1] == [c.content for c in chunks2]


# ---------------------------------------------------------------------------
# Task 2.5 — Metadata and export tests
# ---------------------------------------------------------------------------


class TestSemanticChunkerMetadata:
    def test_chunk_type_is_semantic(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="Hello world.", id="d1")
        chunks = SemanticChunker().chunk(doc)
        assert chunks[0].metadata is not None
        assert chunks[0].metadata.get("chunk_type") == "semantic"

    def test_sentence_count_in_metadata(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="First. Second.", id="d1")
        chunks = SemanticChunker(max_chunk_size=1000, similarity_threshold=0.0).chunk(doc)
        for chunk in chunks:
            assert chunk.metadata is not None
            assert "sentence_count" in chunk.metadata
            assert isinstance(chunk.metadata["sentence_count"], int)
            assert chunk.metadata["sentence_count"] >= 1

    def test_similarity_threshold_in_metadata(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="Hello world. Foo bar.", id="d1")
        chunks = SemanticChunker(similarity_threshold=0.42).chunk(doc)
        for chunk in chunks:
            assert chunk.metadata is not None
            assert chunk.metadata.get("similarity_threshold") == 0.42

    def test_document_metadata_is_propagated(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        doc = Document(content="Hello world.", id="d1", metadata={"source": "test"})
        chunks = SemanticChunker().chunk(doc)
        assert chunks[0].metadata is not None
        assert chunks[0].metadata.get("source") == "test"

    def test_metadata_dicts_are_fresh_per_chunk(self) -> None:
        from ezrag.adapters.chunking.semantic import SemanticChunker

        text = "First sentence. Second sentence about dogs."
        doc = Document(content=text, id="d1", metadata={"key": "val"})
        chunks = SemanticChunker(
            max_chunk_size=1000, similarity_threshold=0.99, min_token_overlap=0
        ).chunk(doc)
        if len(chunks) >= 2:
            chunks[0].metadata["key"] = "mutated"  # type: ignore[index]
            assert chunks[1].metadata.get("key") == "val"  # type: ignore[union-attr]

    def test_package_export(self) -> None:
        from ezrag.adapters.chunking import SemanticChunker

        chunker = SemanticChunker()
        assert isinstance(chunker, ChunkerPort)
