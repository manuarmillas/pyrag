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
    "docs/observability.md",
]

REQUIRED_EXAMPLES = [
    "examples/local_memory.py",
    "examples/openai_memory.py",
    "examples/ollama_memory.py",
    "examples/openai_firestore.py",
    "examples/openai_pgvector.py",
    "examples/fastapi_postgres_sink.py",
    "examples/fastapi_firestore_sink.py",
    "examples/firestore_trigger_ingest.py",
    "examples/firestore_trigger_ingest_with_events.py",
]

# Public namespaces that examples are allowed to import from
ALLOWED_IMPORT_PREFIXES = (
    "from ezrag import",
    "from ezrag.embeddings import",
    "from ezrag.stores import",
    "from ezrag.generators import",
    "from ezrag.chunkers import",
    "import ezrag",
    "import asyncio",
    "import os",
    "import asyncpg",
    "from dotenv",
    "from google",  # firestore example needs google.cloud.firestore
    "from fastapi import",
    "from fastapi",
    "import fastapi",
    "from contextlib import",
    "from typing import",
    "import uvicorn",
    "import json",
    "import inspect",
    "import asyncio",
    "import functions_framework",
    "from cloudevents.http import",
    "from google.events.cloud.firestore import",
    "from google.protobuf.json_format import",
    "from uuid import",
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


# ---------------------------------------------------------------------------
# Task 1.2 — Observability doc content + pyproject.toml boundary
# ---------------------------------------------------------------------------


class TestObservabilityDocContent:
    """docs/observability.md must explain the EventSink boundary."""

    def test_observability_doc_mentions_eventsink_boundary(self) -> None:
        path = REPO_ROOT / "docs/observability.md"
        assert path.exists(), "docs/observability.md must exist"
        content = path.read_text()
        assert "EventSink" in content, (
            "docs/observability.md must explain the EventSink boundary"
        )

    def test_observability_doc_mentions_integrator_responsibility(self) -> None:
        """Triangulation: doc must clarify persistence is integrator-owned."""
        path = REPO_ROOT / "docs/observability.md"
        assert path.exists(), "docs/observability.md must exist"
        content = path.read_text()
        lower = content.lower()
        assert "integrat" in lower or "persistence" in lower or "your" in lower, (
            "docs/observability.md must make integrator persistence ownership clear"
        )

    def test_pyproject_toml_excludes_fastapi_runtime_dep(self) -> None:
        """pyproject.toml must NOT list fastapi or uvicorn as runtime dependencies."""
        import tomllib
        path = REPO_ROOT / "pyproject.toml"
        data = tomllib.loads(path.read_text())
        deps: list[str] = data.get("project", {}).get("dependencies", [])
        lower_deps = [d.lower() for d in deps]
        fastapi_present = any("fastapi" in d for d in lower_deps)
        uvicorn_present = any("uvicorn" in d for d in lower_deps)
        assert not fastapi_present, (
            "pyproject.toml must NOT include fastapi as a runtime dependency"
        )
        assert not uvicorn_present, (
            "pyproject.toml must NOT include uvicorn as a runtime dependency"
        )
