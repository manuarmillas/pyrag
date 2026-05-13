"""Regression tests for docs/examples artifact correctness.

These are static file-content checks — no runtime execution of examples.
They verify that documentation artifacts conform to the spec contracts:
  - README.md uses `embedder=` (never `embedding=`) and stays <= 80 lines
  - Required docs/ and examples/ files exist
  - No pgvector references under docs/ or examples/
  - Examples import only public namespaces and call load_dotenv()
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent.parent

REQUIRED_DOCS = [
    "docs/quickstart.md",
    "docs/extras.md",
    "docs/environments.md",
    "docs/chunkers.md",
    "docs/stores.md",
    "docs/operations.md",
    "docs/adapters.md",
    "docs/limitations.md",
]

REQUIRED_EXAMPLES = [
    "examples/local_memory.py",
    "examples/openai_memory.py",
    "examples/ollama_memory.py",
    "examples/openai_firestore.py",
]

# Public namespaces that examples are allowed to import from
ALLOWED_IMPORT_PREFIXES = (
    "from pyrag import",
    "from pyrag.embeddings import",
    "from pyrag.stores import",
    "from pyrag.generators import",
    "from pyrag.chunkers import",
    "import pyrag",
    "import asyncio",
    "import os",
    "from dotenv",
    "from google",  # firestore example needs google.cloud.firestore
)


# ---------------------------------------------------------------------------
# Task 1.1 — README contract
# ---------------------------------------------------------------------------


class TestReadme:
    """README.md must use embedder= and stay <= 80 lines."""

    def test_readme_exists(self) -> None:
        readme = REPO_ROOT / "README.md"
        assert readme.exists(), "README.md must exist"

    def test_readme_uses_embedder_not_embedding(self) -> None:
        readme = REPO_ROOT / "README.md"
        content = readme.read_text()
        # Must never appear as a keyword argument (embedding=)
        assert "embedding=" not in content, (
            "README.md must not use 'embedding=' — use 'embedder=' instead"
        )

    def test_readme_uses_embedder_kwarg(self) -> None:
        readme = REPO_ROOT / "README.md"
        content = readme.read_text()
        assert "embedder=" in content, (
            "README.md must contain at least one 'embedder=' usage in a code snippet"
        )

    def test_readme_max_80_lines(self) -> None:
        readme = REPO_ROOT / "README.md"
        lines = readme.read_text().splitlines()
        assert len(lines) <= 80, (
            f"README.md must be <= 80 lines, currently {len(lines)} lines"
        )


# ---------------------------------------------------------------------------
# Task 1.2 — File presence + pgvector exclusion
# ---------------------------------------------------------------------------


class TestFilePresence:
    """All required docs and examples files must exist."""

    @pytest.mark.parametrize("rel_path", REQUIRED_DOCS)
    def test_docs_file_exists(self, rel_path: str) -> None:
        path = REPO_ROOT / rel_path
        assert path.exists(), f"Required doc missing: {rel_path}"

    @pytest.mark.parametrize("rel_path", REQUIRED_EXAMPLES)
    def test_example_file_exists(self, rel_path: str) -> None:
        path = REPO_ROOT / rel_path
        assert path.exists(), f"Required example missing: {rel_path}"


class TestPgvectorExclusion:
    """No pgvector references must appear under docs/ or examples/."""

    def _collect_text_files(self, subdir: str) -> list[Path]:
        base = REPO_ROOT / subdir
        if not base.exists():
            return []
        return list(base.rglob("*.md")) + list(base.rglob("*.py"))

    def test_no_pgvector_in_docs(self) -> None:
        files = self._collect_text_files("docs")
        violations: list[str] = []
        for f in files:
            if "pgvector" in f.read_text().lower():
                violations.append(str(f.relative_to(REPO_ROOT)))
        assert not violations, (
            f"pgvector references found in docs/: {violations}"
        )

    def test_no_pgvector_in_examples(self) -> None:
        files = self._collect_text_files("examples")
        violations: list[str] = []
        for f in files:
            if "pgvector" in f.read_text().lower():
                violations.append(str(f.relative_to(REPO_ROOT)))
        assert not violations, (
            f"pgvector references found in examples/: {violations}"
        )


# ---------------------------------------------------------------------------
# Task 1.3 — Example import contract + load_dotenv presence
# ---------------------------------------------------------------------------


class TestExampleImportContract:
    """Examples must import only from allowed public namespaces."""

    def _get_import_lines(self, rel_path: str) -> list[str]:
        path = REPO_ROOT / rel_path
        if not path.exists():
            return []
        return [
            line.strip()
            for line in path.read_text().splitlines()
            if re.match(r"^\s*(import |from )", line)
        ]

    @pytest.mark.parametrize("rel_path", REQUIRED_EXAMPLES)
    def test_example_only_public_imports(self, rel_path: str) -> None:
        import_lines = self._get_import_lines(rel_path)
        violations: list[str] = []
        for line in import_lines:
            if not any(line.startswith(prefix) for prefix in ALLOWED_IMPORT_PREFIXES):
                violations.append(line)
        assert not violations, (
            f"{rel_path} contains non-public imports: {violations}"
        )

    @pytest.mark.parametrize("rel_path", REQUIRED_EXAMPLES)
    def test_example_calls_load_dotenv(self, rel_path: str) -> None:
        path = REPO_ROOT / rel_path
        if not path.exists():
            pytest.skip(f"File not yet created: {rel_path}")
        content = path.read_text()
        # local_memory.py may not need dotenv — but it must at minimum import it
        # to signal that configuration is environment-based
        assert "load_dotenv" in content, (
            f"{rel_path} must call load_dotenv() for environment-based config"
        )
